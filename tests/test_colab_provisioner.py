import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llms.colab import (  # noqa: E402
    ColabTransport,
    ProvisionOptions,
    Selection,
    SshTransport,
    Transport,
    load_catalog,
    probe_remote,
    provision,
    teardown,
)
from llms.colab.engines import engine_install_script, model_prepare_script  # noqa: E402
from llms.colab.planner import plan_provision  # noqa: E402
from llms.colab.transport import CommandResult  # noqa: E402
from llms.colab.tunnel import endpoints_path, list_sessions, register_endpoint  # noqa: E402


class FakeTransport(Transport):
    kind = "fake"

    def __init__(self, probe_json: dict):
        self.probe_json = probe_json
        self.ensured = False
        self.stopped = False
        self.scripts: list[tuple[str, dict | None]] = []
        self.uploads: dict[str, bytes] = {}
        self.tunnel_calls: list[tuple[int, int]] = []

    def ensure_instance(self):
        self.ensured = True

    def stop_instance(self):
        self.stopped = True

    def exec(self, script, *, env=None, check=True, timeout=None, stream=False):
        self.scripts.append((script, env))
        if "nvidia-smi" in script and "MemTotal:" in script:
            return CommandResult(0, json.dumps(self.probe_json) + "\n", "")
        if "cat " in script and "tunnel-cloudflared.log" in script:
            return CommandResult(0, "INF https://demo-g4.trycloudflare.com registered\n", "")
        return CommandResult(0, "ok\n", "")

    def upload_bytes(self, data, remote_path, *, mode=0o644):
        self.uploads[remote_path] = data

    def open_ssh_tunnel(self, local_port, remote_port, *, log_path):
        self.tunnel_calls.append((local_port, remote_port))
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])


class ColabProvisionerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.catalog = load_catalog()
        self.g4_probe = {
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
            "compute_capability": "120",
            "vram_gib": 96.0,
            "ram_gib": 177.0,
            "disk_free_gib": 235.0,
            "glibc_version": "2.35",
            "cuda_version": "13.0",
            "os_release": "Ubuntu 22.04.5 LTS",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_ssh_transport_parse(self):
        t1 = SshTransport.parse("root@127.0.0.1:2222")
        self.assertEqual((t1.target, t1.port), ("root@127.0.0.1", 2222))
        t2 = SshTransport.parse("ubuntu@example.internal")
        self.assertEqual((t2.target, t2.port), ("ubuntu@example.internal", 22))

    def test_colab_transport_proxy_command_uses_proxy_mode(self):
        t = ColabTransport("g4-work", colab_bin="/usr/local/bin/colab")
        self.assertIn("ssh --proxy-mode -s g4-work", t._proxy_command())

    def test_probe_remote_parses_hardware(self):
        fake = FakeTransport(self.g4_probe)
        hw = probe_remote(fake)
        self.assertEqual(hw.compute_capability, "120")
        self.assertEqual(hw.vram_gib, 96.0)
        self.assertEqual(hw.glibc_version, "2.35")

    def test_engine_scripts_cover_all_engines_and_cache_paths(self):
        hw = probe_remote(FakeTransport(self.g4_probe))
        for engine_id in ("llama.cpp", "exllamav3", "basalt", "maya", "strata", "mock"):
            spec = self.catalog.resolve_engine(engine_id)
            script = engine_install_script(
                spec,
                remote_root="/content/colab-llms",
                hardware=hw,
                basalt_models=("glm5next",),
                remote_cache_dir="/content/drive/MyDrive/colab-llms-cache",
                artifact_url="https://example.invalid/artifacts",
                save_artifacts=True,
            )
            self.assertTrue(script.strip())
            if engine_id != "mock":
                self.assertIn("CACHE_HIT", script)
                self.assertIn("colab-llms-cache", script)
            if engine_id == "basalt":
                self.assertIn("-DBASALT_MODELS=glm5next", script)
            if engine_id == "llama.cpp":
                self.assertIn("build-engine", script)
                self.assertIn("--arch 120", script)

    def test_model_prepare_script_for_basalt_converts_gguf_and_cleans_up(self):
        plan = plan_provision(
            self.catalog,
            [Selection(model="glm-5.3-flash", engine="basalt", quant="gguf:ud-iq2-xxs")],
        )
        script = model_prepare_script(plan.targets[0], remote_root="/content/colab-llms")
        self.assertIn("convert.py", script)
        self.assertIn("-name '*.gguf' -delete", script)

    def test_model_prepare_script_for_gdrive_exl3_streaming_and_disk_pull(self):
        from llms.colab.gcs_fuse import build_stream_fuse_daemon_script

        compile(build_stream_fuse_daemon_script(), "stream-fuse-mount.py", "exec")
        plan = plan_provision(self.catalog, [Selection(model="hydra-1-flash")])
        target = plan.targets[0]
        stream_script = model_prepare_script(target, remote_root="/content/colab-llms", gcs_stream=True)
        self.assertIn("--source gdrive", stream_script)
        self.assertIn("--gdrive-folder-id 1HJUrnwYpxMldzadorX8KfJ52dxzjG6cO", stream_script)
        self.assertIn("stream-fuse-mount.py", stream_script)

        disk_script = model_prepare_script(target, remote_root="/content/colab-llms", gcs_stream=False)
        self.assertIn("gdrive-pull", disk_script)
        self.assertIn("1HJUrnwYpxMldzadorX8KfJ52dxzjG6cO", disk_script)

    def test_provision_passes_gdrive_token_for_gdrive_hosted_exl3_model(self):
        cfg = self.root / "llms-cfg-gdrive"
        fake = FakeTransport(self.g4_probe)
        opts = ProvisionOptions(
            session="g4-gdrive",
            config_dir=cfg,
            tunnel_mode="none",
            gcs_stream=True,
            gdrive_cache=False,
            gcp_quota_project="demo-qp",
        )
        with patch("llms.colab.provisioner.get_access_token", return_value="tok-123"):
            provision(
                self.catalog,
                [Selection(model="hydra-1-flash")],
                fake,
                opts,
                log=lambda *_: None,
            )
        model_calls = [(s, e) for s, e in fake.scripts if "--source gdrive" in s]
        self.assertEqual(len(model_calls), 1)
        self.assertEqual(model_calls[0][1]["GDRIVE_ACCESS_TOKEN"], "tok-123")
        self.assertEqual(model_calls[0][1]["GDRIVE_QUOTA_PROJECT"], "demo-qp")

    def test_model_prepare_script_for_maya_indexes_gguf_in_place(self):
        plan = plan_provision(
            self.catalog,
            [Selection(model="hydra-1-flash", engine="maya", quant="gguf:q4-k-xl")],
        )
        script = model_prepare_script(plan.targets[0], remote_root="/content/colab-llms")
        self.assertIn("iq_pack.py", script)
        self.assertIn("--compat-bf16", script)
        self.assertNotIn("--experts-bin", script)

    def test_provision_and_teardown_ssh_tunnel_preserves_other_endpoints(self):
        cfg = self.root / "llms-cfg"
        register_endpoint(cfg, "taichi", "http://192.168.1.202:4096/v1")
        fake = FakeTransport(self.g4_probe)
        opts = ProvisionOptions(
            session="g4-test",
            config_dir=cfg,
            local_port=18181,
            tunnel_mode="ssh",
        )
        with patch("llms.colab.provisioner.wait_http_models", return_value=["tiny-smoke"]):
            state = provision(
                self.catalog,
                [Selection(model="tiny-smoke", engine="mock")],
                fake,
                opts,
                log=lambda *_: None,
            )
        try:
            self.assertTrue(fake.ensured)
            self.assertEqual(fake.tunnel_calls, [(18181, 18080)])
            self.assertIn("/content/colab-llms/config/llms/settings.json", fake.uploads)
            self.assertIn("/content/colab-llms/config/llms/registry.json", fake.uploads)
            self.assertEqual(state["discovered_models"], ["tiny-smoke"])
            endpoints = json.loads(endpoints_path(cfg).read_text())
            self.assertIn("taichi", endpoints)
            self.assertEqual(endpoints["colab-g4-test"]["baseURL"], "http://127.0.0.1:18181/v1")
            sessions = list_sessions(cfg)
            self.assertEqual(len(sessions), 1)
            self.assertTrue(sessions[0]["tunnel_alive"])
        finally:
            result = teardown("g4-test", fake, config_dir=cfg, log=lambda *_: None)

        self.assertTrue(fake.stopped)
        self.assertTrue(result["removed_endpoint"])
        endpoints_after = json.loads(endpoints_path(cfg).read_text())
        self.assertIn("taichi", endpoints_after)
        self.assertNotIn("colab-g4-test", endpoints_after)

    def test_provision_remote_https_tunnel_wires_api_key_file(self):
        cfg = self.root / "llms-cfg-https"
        fake = FakeTransport(self.g4_probe)
        opts = ProvisionOptions(
            session="g4-https",
            config_dir=cfg,
            tunnel_mode="cloudflared",
        )
        with patch("llms.colab.tunnel.wait_http_models", return_value=["tiny-smoke"]):
            state = provision(
                self.catalog,
                [Selection(model="tiny-smoke", engine="mock")],
                fake,
                opts,
                log=lambda *_: None,
            )
        self.assertEqual(state["base_url"], "https://demo-g4.trycloudflare.com/v1")
        key_path = Path(state["api_key_file"])
        self.assertTrue(key_path.is_file())
        self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)
        endpoints = json.loads(endpoints_path(cfg).read_text())
        self.assertEqual(endpoints["colab-g4-https"]["apiKeyFile"], str(key_path))
        teardown("g4-https", fake, config_dir=cfg, log=lambda *_: None)
        self.assertFalse(key_path.exists())


if __name__ == "__main__":
    unittest.main()
