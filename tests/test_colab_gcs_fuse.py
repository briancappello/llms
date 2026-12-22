"""Unit tests for zero-disk GCS FUSE rolling /dev/shm streaming loader."""

from pathlib import Path
import unittest

from llms.colab.catalog import load_catalog
from llms.colab.engines import model_prepare_script
from llms.colab.gcs_fuse import build_gcs_fuse_daemon_script, remote_gcs_fuse_mount_script
from llms.colab.planner import Selection, plan_provision


class TestGcsFuseStreaming(unittest.TestCase):
    def test_daemon_script_compiles_cleanly(self):
        src = build_gcs_fuse_daemon_script()
        compile(src, "gcs-fuse-mount.py", "exec")
        self.assertIn("GcsRollingCacheFS", src)
        self.assertIn("os.pwrite", src)
        self.assertIn("_schedule_prefetch_locked", src)
        self.assertIn("_evict_if_needed_locked", src)

    def test_mount_script_and_model_prepare_integration(self):
        script = remote_gcs_fuse_mount_script(
            "ortus-nova-colab-cache-us",
            "models/MikeRoz--GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3/",
            "/content/colab-llms/models/glm-5.3-flash",
        )
        self.assertIn("fusepy", script)
        self.assertIn("gcs-fuse-mount.py", script)
        self.assertIn("--shm-budget-gib", script)

        cat = load_catalog()
        plan = plan_provision(cat, [Selection(model="glm", engine="exllamav3", ctx=524288, parallel=4)])
        prep = model_prepare_script(
            plan.targets[0],
            remote_root=plan.remote_root,
            gcs_bucket="ortus-nova-colab-cache-us",
            gcs_stream=True,
        )
        self.assertIn("gcs-fuse-mount.py", prep)
        self.assertIn("MikeRoz--GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3/", prep)
        self.assertNotIn("snapshot_download", prep)


if __name__ == "__main__":
    unittest.main()
