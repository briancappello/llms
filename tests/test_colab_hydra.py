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
                        instances=1,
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


    def test_sticky_proxy_balances_8_peers_4_and_4_with_100pct_affinity_and_sse(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        import urllib.request
        from llms.colab.sticky_proxy import PoolBackend, create_sticky_server

        def start_mock_backend(name: str, loaded: bool):
            seen = []

            class H(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    if self.path == "/v1/models":
                        raw = json.dumps({
                            "object": "list",
                            "data": [{"id": "hydra-1-flash", "status": {"value": "loaded" if loaded else "unloaded"}}],
                        }).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode())
                    sys_msg = body["messages"][0]["content"]
                    seen.append(sys_msg)
                    sse = (
                        f'data: {json.dumps({"backend": name, "peer": sys_msg})}\n\n'
                        "data: [DONE]\n\n"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            return srv, seen

        b1, seen1 = start_mock_backend("g4", True)
        b2, seen2 = start_mock_backend("g4-2", True)
        proxy, router = create_sticky_server(
            "127.0.0.1",
            0,
            [
                PoolBackend(name="g4", base_url=f"http://127.0.0.1:{b1.server_port}/v1", slots=4),
                PoolBackend(name="g4-2", base_url=f"http://127.0.0.1:{b2.server_port}/v1", slots=4),
            ],
        )
        pt = threading.Thread(target=proxy.serve_forever, daemon=True)
        pt.start()
        try:
            proxy_url = f"http://127.0.0.1:{proxy.server_port}"
            # 1. Aggregated /v1/models reports loaded when both backends are loaded
            with urllib.request.urlopen(f"{proxy_url}/v1/models", timeout=5) as r:
                mdata = json.loads(r.read().decode())
            self.assertEqual(mdata["data"][0]["status"]["value"], "loaded")

            # 2. Send 8 distinct peers x 3 turns each -> must balance 4+4 with 100% sticky affinity
            peer_backend = {}
            for turn in range(3):
                for p_idx in range(8):
                    payload = {
                        "model": "hydra-1-flash",
                        "stream": True,
                        "messages": [
                            {"role": "system", "content": f"You are peer_{p_idx} in a Hydra team."},
                            {"role": "user", "content": f"Turn {turn} question"},
                        ],
                    }
                    req = urllib.request.Request(
                        f"{proxy_url}/v1/chat/completions",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        be = resp.headers.get("X-Hydra-Backend")
                        txt = resp.read().decode()
                    self.assertIn("data: [DONE]", txt)
                    self.assertIn(f'"backend": "{be}"', txt)
                    if p_idx in peer_backend:
                        self.assertEqual(peer_backend[p_idx], be, f"peer_{p_idx} switched backend on turn {turn}!")
                    else:
                        peer_backend[p_idx] = be

            snap = router.snapshot()
            assigned = [b["assigned_peers"] for b in snap["backends"]]
            self.assertEqual(assigned, [4, 4])
            self.assertEqual(len(seen1), 12)
            self.assertEqual(len(seen2), 12)
        finally:
            proxy.shutdown()
            proxy.server_close()
            b1.shutdown()
            b1.server_close()
            b2.shutdown()
            b2.server_close()

    def test_discover_endpoint_prefers_live_multi_instance_pool(self):
        from llms.colab.hydra import instance_session_names, save_pool_state

        self.assertEqual(instance_session_names("g4", 1), ["g4"])
        self.assertEqual(instance_session_names("g4", 2), ["g4", "g4-2"])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)
            save_pool_state(
                cfg,
                "g4",
                {
                    "session": "g4",
                    "base_url": "http://127.0.0.1:18089/v1",
                    "instances": 2,
                    "sessions": ["g4", "g4-2"],
                    "peers": 8,
                    "ctx": 524288,
                },
            )
            ep = discover_hydra_endpoint(
                session="g4",
                config_dir=cfg,
                probe_fn=lambda url, api_key="": (True, [{"id": "hydra-1-flash", "status": {"value": "loaded"}}]),
            )
            self.assertEqual(ep.base_url, "http://127.0.0.1:18089/v1")
            self.assertEqual(ep.instances, 2)
            self.assertEqual(ep.provisioned_peers, 8)
            self.assertEqual(ep.backend_sessions, ("g4", "g4-2"))
            self.assertTrue(ep.loaded)


if __name__ == "__main__":
    unittest.main()
