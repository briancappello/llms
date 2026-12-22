"""Tests for GCS cache/sync, Colab Public API runtime provisioning, and CLI wiring."""

import io
import json
from pathlib import Path
import tempfile
import unittest
import urllib.error

from llms.colab.catalog import DEFAULT_G4_HARDWARE, load_catalog
from llms.colab.engines import engine_install_script, model_prepare_script
from llms.colab.gcs import (
    artifact_gcs_object,
    ensure_bucket,
    find_artifact_object,
    model_gcs_prefix,
    remote_gcs_pull_script,
    remote_gcs_push_script,
    sync_hf_repo_to_gcs,
    upload_file_resumable,
)
from llms.colab.planner import Selection, plan_provision
from llms.colab.transport import ColabTransport, delete_colab_runtime, provision_colab_runtime


class _FakeResp:
    def __init__(self, body: bytes | str = b"{}", headers: dict | None = None, status: int = 200):
        self._buf = io.BytesIO(body.encode("utf-8") if isinstance(body, str) else body)
        self.headers = headers or {}
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ColabGcsAndPublicApiTests(unittest.TestCase):
    def test_gcs_prefix_and_artifact_helpers(self):
        self.assertEqual(
            model_gcs_prefix("benoitc42/nemochonk-flash-422b-exl3-mul1-3.5bpw"),
            "models/benoitc42--nemochonk-flash-422b-exl3-mul1-3.5bpw/",
        )
        self.assertEqual(
            artifact_gcs_object("/tmp/dist/exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz"),
            "artifacts/exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz",
        )

    def test_ensure_bucket_creates_when_404(self):
        calls = []

        def fake_open(req, timeout=30):
            calls.append((req.get_method(), req.full_url, dict(req.header_items())))
            if req.get_method() == "GET":
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"not found"))
            return _FakeResp(json.dumps({"name": "my-bucket", "location": "US", "storageClass": "STANDARD"}))

        meta = ensure_bucket("tok-1", "my-bucket", project="my-proj", opener=fake_open)
        self.assertEqual(meta["name"], "my-bucket")
        self.assertEqual([m for m, _, _ in calls], ["GET", "POST"])
        self.assertIn("project=my-proj", calls[1][1])

    def test_list_objects_and_find_artifact(self):
        pages = [
            {
                "items": [{"name": "artifacts/other.tar.gz", "size": "100"}],
                "nextPageToken": "p2",
            },
            {
                "items": [
                    {"name": "artifacts/exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz", "size": "2800000000"},
                ],
            },
        ]

        def fake_open(req, timeout=30):
            return _FakeResp(json.dumps(pages.pop(0)))

        found = find_artifact_object(
            "tok",
            "ortus-nova-colab-cache-us",
            ["exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz", "exllamav3-tabbyapi-cu13-sm120.tar.gz"],
            quota_project="ortus-nova-colab-cache",
            opener=fake_open,
        )
        self.assertIsNotNone(found)
        self.assertEqual(found["name"], "artifacts/exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz")
        self.assertEqual(found["size"], 2800000000)

    def test_upload_file_resumable_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            blob = Path(td) / "pack.tar.gz"
            blob.write_bytes(b"0123456789ABCDEF")
            puts = []

            def fake_open(req, timeout=30):
                if req.get_method() == "GET":
                    return _FakeResp(json.dumps({"items": []}))
                if req.get_method() == "POST":
                    return _FakeResp(b"", headers={"Location": "https://upload.example/session-1"})
                if req.get_method() == "PUT":
                    puts.append((req.get_header("Content-range"), req.data))
                    if len(puts) == 1:
                        raise urllib.error.HTTPError(req.full_url, 308, "Resume Incomplete", {}, io.BytesIO(b""))
                    return _FakeResp(json.dumps({"name": "artifacts/pack.tar.gz", "size": "16"}))
                raise AssertionError(req.get_method())

            out = upload_file_resumable(
                "tok",
                "bucket-us",
                blob,
                "artifacts/pack.tar.gz",
                chunk_bytes=10,
                log=lambda _: None,
                opener=fake_open,
            )
            self.assertEqual(out["size"], 16)
            self.assertEqual(len(puts), 2)
            self.assertEqual(puts[0][0], "bytes 0-9/16")
            self.assertEqual(puts[1][0], "bytes 10-15/16")

    def test_sync_hf_repo_to_gcs_skips_cached_and_uploads_missing(self):
        uploaded = []

        def fake_open(req, timeout=30):
            url = req.full_url
            if "huggingface.co/api/models/" in url:
                return _FakeResp(json.dumps({
                    "siblings": [
                        {"rfilename": "config.json", "size": 4},
                        {"rfilename": "weights.safetensors", "size": 12},
                    ]
                }))
            if "storage.googleapis.com/storage/v1/b/" in url and req.get_method() == "GET":
                return _FakeResp(json.dumps({
                    "items": [{"name": "models/org--m/config.json", "size": "4"}]
                }))
            if "huggingface.co/org/m/resolve/" in url:
                return _FakeResp(b"ABCDEFGHIJKL", headers={"Content-Length": "12"})
            if "uploadType=media" in url:
                uploaded.append((url, req.data))
                return _FakeResp(json.dumps({"name": "models/org--m/weights.safetensors", "size": "12"}))
            raise AssertionError(f"unexpected {req.get_method()} {url}")

        res = sync_hf_repo_to_gcs(
            "bucket-us",
            "org/m",
            quota_project="proj",
            workers=1,
            chunk_bytes=64,
            log=lambda _: None,
            token_fn=lambda: "tok",
            opener=fake_open,
        )
        self.assertEqual(res["uploaded_files"], 1)
        self.assertEqual(len(uploaded), 1)
        self.assertEqual(uploaded[0][1], b"ABCDEFGHIJKL")

    def test_remote_gcs_scripts_and_engine_integration(self):
        cat = load_catalog()
        plan = plan_provision(cat, [Selection(model="nemochonk-flash", engine="exllamav3", ctx=786432, parallel=4)])
        target = plan.targets[0]

        install = engine_install_script(
            target.engine,
            remote_root=plan.remote_root,
            hardware=DEFAULT_G4_HARDWARE,
            gcs_bucket="ortus-nova-colab-cache-us",
            gcs_object_name="artifacts/exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz",
        )
        self.assertIn("gs://ortus-nova-colab-cache-us/artifacts/exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz", install)
        self.assertIn("GCS_ACCESS_TOKEN", install)

        prep = model_prepare_script(target, remote_root=plan.remote_root, gcs_bucket="ortus-nova-colab-cache-us")
        self.assertIn("HF_XET_HIGH_PERFORMANCE=1", prep)
        self.assertIn("ortus-nova-colab-cache-us", prep)
        self.assertIn("models/benoitc42--nemochonk-flash-422b-exl3-mul1-3.5bpw/", prep)

        push = remote_gcs_push_script("ortus-nova-colab-cache-us", "/content/m", "models/org--m/")
        self.assertIn("uploadType", push)
        self.assertIn("GCS_ACCESS_TOKEN", push)
        pull = remote_gcs_pull_script("ortus-nova-colab-cache-us", "models/org--m/", "/content/m")
        self.assertIn("alt=media", pull)
        self.assertIn("GCS_ACCESS_TOKEN", pull)

    def test_colab_public_api_provision_and_delete(self):
        with tempfile.TemporaryDirectory() as td:
            sessions_file = Path(td) / "sessions.json"
            calls = []
            jwt_payload = "eyJhdWQiOiJncHUtZzQtcy11c2U1YTItem95eiJ9"

            def fake_open(req, timeout=45):
                calls.append((req.get_method(), req.full_url, req.get_header("X-goog-user-project")))
                if req.get_method() == "POST":
                    return _FakeResp(json.dumps({"name": "operations/op-1", "done": False}))
                if req.get_method() == "GET":
                    return _FakeResp(json.dumps({
                        "name": "operations/op-1",
                        "done": True,
                        "response": {
                            "name": "runtimes/r-abc",
                            "connectionInfo": {
                                "token": f"hdr.{jwt_payload}.sig",
                                "expireTime": "2026-12-22T13:55:29Z",
                                "url": "https://8080-gpu-g4-s-use5a2-zoyz-c.us-east5.prod.r.colab.dev",
                            },
                        },
                    }))
                if req.get_method() == "DELETE":
                    return _FakeResp(json.dumps({"name": "operations/del-1", "done": True}))
                raise AssertionError(req.get_method())

            info = provision_colab_runtime(
                "tok",
                session_name="g4",
                gpu="G4",
                quota_project="ortus-nova-colab-cache",
                sessions_path=sessions_file,
                opener=fake_open,
            )
            self.assertEqual(info["endpoint"], "gpu-g4-s-use5a2-zoyz")
            self.assertEqual(info["runtime_name"], "runtimes/r-abc")
            saved = json.loads(sessions_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["g4"]["endpoint"], "gpu-g4-s-use5a2-zoyz")
            self.assertEqual(saved["g4"]["runtime_name"], "runtimes/r-abc")
            self.assertEqual(saved["g4"]["url"], "https://8080-gpu-g4-s-use5a2-zoyz-c.us-east5.prod.r.colab.dev")

            delete_colab_runtime("tok", "runtimes/r-abc", quota_project="ortus-nova-colab-cache", opener=fake_open)
            self.assertEqual(calls[-1][0], "DELETE")
            self.assertIn("runtimes/r-abc?allowMissing=true", calls[-1][1])

    def test_colab_transport_uses_public_api_when_quota_project_set(self):
        with tempfile.TemporaryDirectory() as td:
            sessions_file = Path(td) / "sessions.json"
            called = []

            class _FakeProc:
                returncode = 1
                stdout = ""
                stderr = "not found"

            def fake_open(req, timeout=45):
                called.append(req.get_method())
                return _FakeResp(json.dumps({
                    "done": True,
                    "response": {
                        "name": "runtimes/r-1",
                        "connectionInfo": {
                            "token": "tok",
                            "expireTime": "2026-12-22T13:55:29Z",
                            "url": "https://8080-gpu-g4-ep-c.us-east5.prod.r.colab.dev",
                        },
                    },
                }))

            tr = ColabTransport(
                "g4",
                gpu="G4",
                colab_bin="/usr/bin/colab",
                quota_project="ortus-nova-colab-cache",
                sessions_path=sessions_file,
                runner=lambda *a, **kw: _FakeProc(),
                token_fn=lambda: "tok",
                opener=fake_open,
            )
            tr.ensure_instance()
            self.assertEqual(called, ["POST"])
            self.assertEqual(json.loads(sessions_file.read_text())["g4"]["endpoint"], "gpu-g4-ep")


if __name__ == "__main__":
    unittest.main()
