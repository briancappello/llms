"""Tests for disposable GCE HF -> GCS sync worker orchestration."""

import io
import json
import unittest
import urllib.error

from llms.colab.gce_sync import (
    RepoSyncSpec,
    _build_instance_body,
    ensure_bucket_writer_iam,
    render_worker_startup_script,
    sync_repos_via_gce,
)


class _FakeResp:
    def __init__(self, body, status=200):
        self._body = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestGceSync(unittest.TestCase):
    def test_startup_script_uses_hf_xet_tmpfs_and_self_delete(self):
        script = render_worker_startup_script()
        self.assertIn("HF_XET_HIGH_PERFORMANCE=1", script)
        self.assertIn("mount -t tmpfs", script)
        self.assertIn("parallel_composite_upload_enabled True", script)
        self.assertIn('"gcloud", "storage", "cp"', script)
        self.assertIn("trap self_delete EXIT", script)

    def test_build_instance_body_spot_and_standard(self):
        cfg = {"job_id": "sync-abc123", "bucket": "bkt", "repos": []}
        spot_body = _build_instance_body(
            "llms-gcs-sync-abc123",
            project="my-proj",
            zone="us-central1-a",
            machine_type="n2-standard-16",
            disk_gib=30,
            disk_type="pd-balanced",
            local_ssd=True,
            spot=True,
            image="projects/debian-cloud/global/images/family/debian-12",
            service_account_email="123-compute@developer.gserviceaccount.com",
            sync_config=cfg,
        )
        self.assertEqual(spot_body["scheduling"]["provisioningModel"], "SPOT")
        self.assertEqual(spot_body["scheduling"]["instanceTerminationAction"], "DELETE")
        self.assertEqual(len(spot_body["disks"]), 2)
        self.assertEqual(spot_body["disks"][1]["interface"], "NVME")

        std_body = _build_instance_body(
            "llms-gcs-sync-abc123",
            project="my-proj",
            zone="us-central1-a",
            machine_type="n2-standard-16",
            disk_gib=30,
            disk_type="pd-balanced",
            local_ssd=False,
            spot=False,
            image="projects/debian-cloud/global/images/family/debian-12",
            service_account_email="123-compute@developer.gserviceaccount.com",
            sync_config=cfg,
        )
        self.assertEqual(std_body["scheduling"]["provisioningModel"], "STANDARD")
        self.assertEqual(len(std_body["disks"]), 1)

    def test_ensure_bucket_writer_iam_adds_member_idempotently(self):
        policy = {"bindings": [{"role": "roles/storage.legacyBucketOwner", "members": ["projectOwner:p"]}]}
        puts = []

        def fake_opener(req, timeout=30):
            if req.get_method() == "GET":
                return _FakeResp(policy)
            body = json.loads(req.data.decode("utf-8"))
            puts.append(body)
            policy.clear()
            policy.update(body)
            return _FakeResp(policy)

        added = ensure_bucket_writer_iam("tok", "bkt", "123-compute@developer.gserviceaccount.com", opener=fake_opener)
        self.assertTrue(added)
        self.assertEqual(len(puts), 1)

        added_again = ensure_bucket_writer_iam("tok", "bkt", "123-compute@developer.gserviceaccount.com", opener=fake_opener)
        self.assertFalse(added_again)
        self.assertEqual(len(puts), 1)

    def test_sync_repos_via_gce_skips_spot_when_preemptible_quota_zero_and_verifies(self):
        calls = []
        deleted = []
        created_models = []

        def fake_opener(req, timeout=30):
            url = req.full_url
            method = req.get_method()
            calls.append((method, url))
            if "/storage/v1/b/test-bkt/iam" in url:
                return _FakeResp({"bindings": [{"role": "roles/storage.objectAdmin", "members": ["serviceAccount:1-compute@developer.gserviceaccount.com"]}]})
            if url.endswith("/storage/v1/b/test-bkt"):
                return _FakeResp({"name": "test-bkt", "location": "US"})
            if "/services/compute.googleapis.com" in url:
                return _FakeResp({"state": "ENABLED"})
            if url.endswith("/compute/v1/projects/my-proj"):
                return _FakeResp({"defaultServiceAccount": "1-compute@developer.gserviceaccount.com"})
            if "/regions/us-central1" in url:
                return _FakeResp({"quotas": [{"metric": "PREEMPTIBLE_CPUS", "usage": 0, "limit": 0}]})
            if "/instances" in url and method == "POST":
                body = json.loads(req.data.decode("utf-8"))
                created_models.append(body["scheduling"]["provisioningModel"])
                return _FakeResp({"name": "op-create-1", "status": "DONE"})
            if "/operations/op-create-1" in url:
                return _FakeResp({"name": "op-create-1", "status": "DONE"})
            if "/serialPort" in url:
                return _FakeResp({"contents": "[gce-worker] ALL REPOS SYNCED AND VERIFIED!\n", "next": 42})
            if "/o/_sync_jobs%2F" in url and "alt=media" in url:
                return _FakeResp({"state": "SUCCEEDED", "results": [{"repo": "org/m1", "files": 2, "total_bytes": 100, "verified": True}]})
            if "/instances/" in url and method == "DELETE":
                deleted.append(url)
                return _FakeResp({})
            if "/storage/v1/b/test-bkt/o?" in url:
                return _FakeResp({"items": [{"name": "models/org--m1/model.safetensors", "size": "100"}]})
            raise urllib.error.HTTPError(url, 404, "not found", {}, io.BytesIO(b"not found"))

        logs = []
        res = sync_repos_via_gce(
            "test-bkt",
            [RepoSyncSpec("org/m1")],
            project="my-proj",
            zones=("us-central1-a",),
            spot=True,
            log=logs.append,
            token_fn=lambda: "tok",
            opener=fake_opener,
        )
        self.assertEqual(created_models, ["STANDARD"])
        self.assertFalse(res["spot"])
        self.assertEqual(res["zone"], "us-central1-a")
        self.assertEqual(len(deleted), 1)
        self.assertEqual(res["verified_gcs"][0]["bytes"], 100)
        self.assertTrue(any("ALL REPOS SYNCED" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
