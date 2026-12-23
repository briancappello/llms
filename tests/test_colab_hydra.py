import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from llms.colab.hydra import (
    DEFAULT_HYDRA_PEERS,
    build_bwrap_command,
    build_default_system_prompt,
    cmd_chat,
    discover_hydra_endpoint,
    prepare_session_workspace,
    resolve_peer_count,
    resolve_repo_mounts,
)
from llms.colab.tunnel import save_session_state


class HydraWorkflowTests(unittest.TestCase):
    def test_discover_endpoint_reads_session_state_and_model_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)
            key_file = cfg / "key.txt"
            key_file.write_text("secret-token\n", encoding="utf-8")
            save_session_state(
                cfg,
                "g4",
                {
                    "session": "g4",
                    "base_url": "http://127.0.0.1:18081/v1",
                    "api_key_file": str(key_file),
                    "targets": [
                        {"entry_name": "hydra-1-flash", "parallel": 6, "ctx": 524288}
                    ],
                },
            )

            def fake_probe(url, api_key="", timeout=5.0):
                self.assertEqual(url, "http://127.0.0.1:18081/v1")
                self.assertEqual(api_key, "secret-token")
                return True, [
                    {
                        "id": "hydra-1-flash",
                        "context_length": 524288,
                        "status": {"value": "loaded"},
                    }
                ]

            ep = discover_hydra_endpoint(session="g4", config_dir=cfg, probe_fn=fake_probe)
            self.assertTrue(ep.reachable)
            self.assertTrue(ep.loaded)
            self.assertEqual(ep.provisioned_peers, 6)
            self.assertEqual(ep.provisioned_ctx, 524288)
            self.assertEqual(ep.api_key, "secret-token")

    def test_resolve_peer_count_precedence(self):
        self.assertEqual(resolve_peer_count(3, env_peers="6", provisioned_peers=4), 3)
        self.assertEqual(resolve_peer_count(None, env_peers="6", provisioned_peers=4), 6)
        self.assertEqual(resolve_peer_count(None, env_peers="", provisioned_peers=3), 3)
        self.assertEqual(resolve_peer_count(None, env_peers=None, provisioned_peers=None), DEFAULT_HYDRA_PEERS)

    def test_resolve_repo_mounts_disambiguates_colliding_basenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "org-a" / "service"
            b = Path(tmp) / "org-b" / "service"
            c = Path(tmp) / "shared-lib"
            for d in (a, b, c):
                d.mkdir(parents=True)
            mounts = resolve_repo_mounts([str(a), str(b), str(c), str(a)])
            names = [m[0] for m in mounts]
            self.assertEqual(names, ["org-a--service", "org-b--service", "shared-lib"])

    def test_prepare_workspace_and_bwrap_command_enforces_ro_on_both_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo_a = Path(tmp) / "repo-a"
            repo_a.mkdir()
            ws = Path(tmp) / "ws"
            mounts = resolve_repo_mounts([str(repo_a)])
            out_ws, prompt_path = prepare_session_workspace(
                mounts, workspace_dir=ws, use_bwrap=True, read_only=True
            )
            self.assertEqual(out_ws, ws.resolve())
            self.assertTrue((ws / "repos" / "repo-a").is_dir())
            self.assertTrue((ws / "notes").is_dir())
            prompt_txt = prompt_path.read_text(encoding="utf-8")
            self.assertIn("READ-ONLY", prompt_txt)
            self.assertIn("repos/repo-a", prompt_txt)

            cmd = build_bwrap_command(
                ["hydra", "chat"],
                workspace_dir=out_ws,
                repo_mounts=mounts,
                read_only=True,
                bwrap_bin="/usr/bin/bwrap",
            )
            self.assertEqual(cmd[0], "/usr/bin/bwrap")
            # Both host path and workspace mountpoint are bound --ro-bind
            ro_pairs = [
                (cmd[i + 1], cmd[i + 2])
                for i, tok in enumerate(cmd)
                if tok == "--ro-bind"
            ]
            self.assertIn((str(repo_a.resolve()), str(repo_a.resolve())), ro_pairs)
            self.assertIn((str(repo_a.resolve()), str(out_ws / "repos" / "repo-a")), ro_pairs)

    def test_bwrap_kernel_read_only_actually_blocks_writes_when_available(self):
        bwrap_bin = shutil.which("bwrap")
        if not bwrap_bin:
            self.skipTest("bwrap not installed")
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "protected-repo"
            repo.mkdir()
            (repo / "keep.txt").write_text("hello\n", encoding="utf-8")
            ws = Path(tmp) / "ws"
            mounts = resolve_repo_mounts([str(repo)])
            out_ws, _ = prepare_session_workspace(mounts, workspace_dir=ws, use_bwrap=True, read_only=True)
            # Inside bwrap, writing to repos/protected-repo must fail with EROFS,
            # while writing to notes/ must succeed.
            probe = build_bwrap_command(
                [
                    "bash",
                    "-c",
                    "touch notes/ok.txt && ! touch repos/protected-repo/bad.txt 2>/dev/null",
                ],
                workspace_dir=out_ws,
                repo_mounts=mounts,
                read_only=True,
                bwrap_bin=bwrap_bin,
            )
            res = subprocess.run(probe, capture_output=True, text=True)
            if res.returncode != 0 and any(
                s in res.stderr
                for s in ("Operation not permitted", "setting up uid map", "Function not implemented")
            ):
                self.skipTest(f"nested user namespaces disallowed in sandbox: {res.stderr.strip()}")
            self.assertEqual(res.returncode, 0, f"bwrap RO check failed: {res.stderr}")
            self.assertTrue((out_ws / "notes" / "ok.txt").is_file())
            self.assertFalse((repo / "bad.txt").exists())

    def test_cmd_chat_dry_run_wires_peers_ctx_and_run_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "my-repo"
            repo.mkdir()
            buf = io.StringIO()
            with (
                mock.patch("llms.colab.hydra.shutil.which", side_effect=lambda b: f"/usr/bin/{b}"),
                mock.patch(
                    "llms.colab.hydra.discover_hydra_endpoint",
                    return_value=mock.Mock(
                        session="g4",
                        base_url="http://127.0.0.1:18081/v1",
                        model="hydra-1-flash",
                        api_key="local",
                        provisioned_peers=8,
                        provisioned_ctx=524288,
                        loaded=True,
                        reachable=True,
                    ),
                ),
                mock.patch("sys.stdout", buf),
            ):
                rc = cmd_chat(["--dry-run", "--run", "Audit contracts", "--plain", str(repo)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("/usr/bin/bwrap", out)
            self.assertIn("/usr/bin/hydra run", out)
            self.assertIn("--peers 8", out)
            self.assertIn("--effort high", out)
            self.assertIn("--context-window 524288", out)
            self.assertIn("--allow-shell", out)
            self.assertIn("--no-search", out)
            self.assertIn("Audit contracts", out)


if __name__ == "__main__":
    unittest.main()
