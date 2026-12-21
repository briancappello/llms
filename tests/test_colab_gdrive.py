import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llms.colab.engines import engine_install_script  # noqa: E402
from llms.colab.gdrive import (  # noqa: E402
    ensure_cache_folder,
    find_cached_file,
    upload_file_resumable,
)
from llms.colab import DEFAULT_G4_HARDWARE, load_catalog  # noqa: E402


class FakeResponse:
    def __init__(self, payload: dict | None = None, headers: dict | None = None):
        self._body = json.dumps(payload or {}).encode("utf-8")
        self.headers = headers or {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ColabGDriveTests(unittest.TestCase):
    def test_resumable_upload_chunks_and_skips_when_already_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "exllamav3-test.tar.gz"
            artifact.write_bytes(b"A" * 1024 + b"B" * 512)
            calls = []

            def fake_opener(req, timeout=30):
                calls.append((req.get_method(), req.full_url, dict(req.header_items())))
                if req.full_url.startswith("https://www.googleapis.com/drive/v3/files?"):
                    if "folder" in req.full_url:
                        return FakeResponse({"files": [{"id": "folder-1", "name": "colab-llms-cache"}]})
                    return FakeResponse({"files": []})
                if "uploadType=resumable" in req.full_url:
                    return FakeResponse({}, headers={"Location": "https://upload.example/session-1"})
                if req.full_url == "https://upload.example/session-1":
                    cr = req.get_header("Content-range")
                    if cr == "bytes 0-1023/1536":
                        raise urllib.error.HTTPError(req.full_url, 308, "Resume Incomplete", {}, io.BytesIO(b""))
                    return FakeResponse({"id": "file-123", "name": artifact.name, "size": "1536"})
                raise AssertionError(f"unexpected URL {req.full_url}")

            res = upload_file_resumable(
                "tok-1",
                artifact,
                chunk_bytes=1024,
                log=lambda *_: None,
                opener=fake_opener,
            )
            self.assertEqual(res["id"], "file-123")
            self.assertEqual(res["size"], 1536)
            put_calls = [c for c in calls if c[0] == "PUT"]
            self.assertEqual(len(put_calls), 2)

    def test_find_cached_file_and_engine_script_streams_from_gdrive(self):
        def fake_opener(req, timeout=30):
            if "mimeType" in req.full_url:
                return FakeResponse({"files": [{"id": "folder-1", "name": "colab-llms-cache"}]})
            return FakeResponse({
                "files": [
                    {"id": "file-999", "name": "exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz", "size": "2800"}
                ]
            })

        found = find_cached_file(
            "tok-1",
            ["exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz", "exllamav3-tabbyapi-cu13-sm120.tar.gz"],
            opener=fake_opener,
        )
        self.assertEqual(found["id"], "file-999")

        cat = load_catalog()
        script = engine_install_script(
            cat.resolve_engine("exllamav3"),
            remote_root="/content/colab-llms",
            hardware=DEFAULT_G4_HARDWARE,
            gdrive_file_id="file-999",
        )
        self.assertIn("https://www.googleapis.com/drive/v3/files/file-999?alt=media", script)
        self.assertIn("Authorization: Bearer $GDRIVE_ACCESS_TOKEN", script)
        self.assertIn("post-restore.sh", script)


if __name__ == "__main__":
    unittest.main()
