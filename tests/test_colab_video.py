"""Unit tests for MiniMax-H3 video weight conversion and client support scripts."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from llms.colab.video import (
    VideoClient,
    VideoClientError,
    build_job_spec,
    normalize_model_name,
    upload_and_submit,
)
from llms.colab.video_weights import (
    convert_transformer_entry,
    map_transformer_key,
    strip_checkpoint_prefix,
)


class _FakeTensor:
    """Minimal tensor duck-type for offline unit testing without torch."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def split(self, size: int, dim: int = 0):
        assert dim == 0
        return tuple(
            _FakeTensor(self.rows[i : i + size]) for i in range(0, len(self.rows), size)
        )

    def chunk(self, n: int, dim: int = 0):
        assert dim == 0 and len(self.rows) % n == 0
        step = len(self.rows) // n
        return self.split(step, dim=0)

    def contiguous(self):
        return self


class VideoWeightsTests(unittest.TestCase):
    def test_strip_comfy_prefix_and_map_keys(self):
        self.assertEqual(
            strip_checkpoint_prefix("model.diffusion_model.blocks.0.norm1.weight"),
            "blocks.0.norm1.weight",
        )
        self.assertEqual(
            map_transformer_key("model.diffusion_model.blocks.12.attn.out_proj.weight"),
            "transformer_blocks.12.attn.to_out.0.weight",
        )
        self.assertEqual(
            map_transformer_key("model.diffusion_model.token_refiner.blocks.1.mlp.fc2.weight"),
            "token_refiner.refiner_blocks.1.ff.net.2.weight",
        )
        self.assertEqual(
            map_transformer_key("model.diffusion_model.video_patch_proj.weight"),
            "proj_in.weight",
        )
        self.assertEqual(
            map_transformer_key("model.diffusion_model.audio_patch_proj.bias"),
            "audio_proj_in.bias",
        )
        self.assertEqual(
            map_transformer_key("model.diffusion_model.final_layer.adaln_proj.linear.weight"),
            "norm_out.linear.weight",
        )
        self.assertIsNone(map_transformer_key("model.diffusion_model.rope.inv_freq"))

    def test_qkv_contiguous_split_without_torch(self):
        # 2 heads * head_dim 2 -> inner_dim=4, 3*inner_dim=12 rows
        raw = _FakeTensor([[float(i)] for i in range(12)])
        out = convert_transformer_entry(
            "model.diffusion_model.blocks.0.attn.qkv_proj.weight",
            raw,
            num_attention_heads=2,
            attention_head_dim=2,
            interleaved_qkv=False,
        )
        names = [k for k, _ in out]
        self.assertEqual(
            names,
            [
                "transformer_blocks.0.attn.to_q.weight",
                "transformer_blocks.0.attn.to_k.weight",
                "transformer_blocks.0.attn.to_v.weight",
            ],
        )
        self.assertEqual(out[0][1].rows, [[0.0], [1.0], [2.0], [3.0]])
        self.assertEqual(out[1][1].rows, [[4.0], [5.0], [6.0], [7.0]])
        self.assertEqual(out[2][1].rows, [[8.0], [9.0], [10.0], [11.0]])


class VideoClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

        self.uploaded: dict[str, bytes] = {}
        self.jobs: dict[str, dict] = {}
        self.poll_count = 0
        test_case = self

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _json(self, code, data):
                raw = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    self._json(200, {"status": "ok", "model": "pika-h3-flex", "workflow": "fl2va"})
                elif self.path == "/v1/videos":
                    self._json(200, {"jobs": list(test_case.jobs.values())})
                elif self.path.startswith("/v1/videos/") and "/assets/" in self.path:
                    parts = self.path.strip("/").split("/")
                    fname = parts[4]
                    blob = b"MP4DATA" if fname == "video.mp4" else b"WAVDATA" if fname == "audio.wav" else b"{}"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                elif self.path.startswith("/v1/videos/"):
                    jid = self.path.strip("/").split("/")[2]
                    test_case.poll_count += 1
                    job = dict(test_case.jobs[jid])
                    if test_case.poll_count == 1:
                        job["status"] = "running"
                        job["stage"] = "denoising"
                        job["step"] = 3
                    else:
                        job["status"] = "completed"
                        job["stage"] = "completed"
                        job["step"] = 6
                        job["assets"] = [
                            {"name": "video.mp4", "kind": "video", "size_bytes": 7},
                            {"name": "audio.wav", "kind": "audio", "size_bytes": 7},
                            {"name": "metadata.json", "kind": "metadata", "size_bytes": 2},
                        ]
                    self._json(200, job)
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n)
                if self.path == "/v1/assets":
                    aid = f"asset-{len(test_case.uploaded) + 1}"
                    test_case.uploaded[aid] = body
                    self._json(201, {"asset_id": aid, "filename": self.headers.get("X-Filename"), "size_bytes": len(body)})
                elif self.path == "/v1/videos":
                    req = json.loads(body.decode("utf-8"))
                    jid = "job-001"
                    test_case.jobs[jid] = {
                        "job_id": jid,
                        "model": "pika-h3-flex",
                        "workflow": req.get("workflow", "fl2va"),
                        "status": "queued",
                        "stage": "queued",
                        "step": 0,
                        "total_steps": 6,
                        "request": req,
                        "assets": [],
                    }
                    self._json(202, test_case.jobs[jid])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def test_normalize_model_names(self):
        self.assertEqual(normalize_model_name("pika"), "pika-h3-flex")
        self.assertEqual(normalize_model_name("Minimax-h3_Singularity_V3".replace("_", "-")), "singularity-v3")
        with self.assertRaises(VideoClientError):
            normalize_model_name("unknown-model")

    def test_build_job_spec_and_end_to_end_download(self):
        prompt_path = self.root / "prompt.txt"
        prompt_path.write_text("A cinematic sunrise over mountains.\n", encoding="utf-8")
        img_path = self.root / "frame.png"
        img_path.write_bytes(b"PNG-BYTES")
        job_json = self.root / "job.json"
        job_json.write_text(
            json.dumps({"prompt_file": "prompt.txt", "image": "frame.png", "duration": 5, "seed": 7}),
            encoding="utf-8",
        )

        spec = build_job_spec(job_file=job_json)
        self.assertEqual(spec["prompt"], "A cinematic sunrise over mountains.")
        self.assertEqual(spec["image_path"], str(img_path.resolve()))
        self.assertEqual(spec["duration"], 5)

        client = VideoClient(self.url)
        submitted = upload_and_submit(client, spec)
        self.assertEqual(submitted["job_id"], "job-001")
        self.assertEqual(self.uploaded["asset-1"], b"PNG-BYTES")
        self.assertEqual(submitted["request"]["image_asset_id"], "asset-1")

        done = client.wait_for_job("job-001", poll_interval=0.01, stream_progress=False)
        self.assertEqual(done["status"], "completed")

        out_dir = self.root / "downloads"
        files = client.download_job_assets(done, out_dir)
        self.assertEqual([p.name for p in files], ["video.mp4", "audio.wav", "metadata.json"])
        self.assertEqual((out_dir / "job-001" / "video.mp4").read_bytes(), b"MP4DATA")
        self.assertEqual((out_dir / "job-001" / "audio.wav").read_bytes(), b"WAVDATA")


if __name__ == "__main__":
    unittest.main()
