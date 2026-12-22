"""Unit tests for source-agnostic zero-disk FUSE streaming loader (HF + GCS)."""

import unittest

from llms.colab.catalog import load_catalog
from llms.colab.engines import model_prepare_script
from llms.colab.gcs_fuse import build_stream_fuse_daemon_script, remote_stream_fuse_mount_script
from llms.colab.planner import Selection, plan_provision


class TestStreamFuse(unittest.TestCase):
    def test_daemon_script_compiles_cleanly(self):
        src = build_stream_fuse_daemon_script()
        compile(src, "stream-fuse-mount.py", "exec")
        self.assertIn("RollingStreamFS", src)
        self.assertIn("_download_shard_hf_xet", src)
        self.assertIn("_download_shard_range_curl", src)
        self.assertIn("os.pwrite", src)
        self.assertIn("os.pread", src)
        self.assertIn("_idle_reaper_loop", src)
        self.assertIn("_effective_shm_budget_locked", src)
        self.assertIn("_mem_available_bytes", src)
        self.assertIn("cache_dir=str(stage / \".hub-cache\")", src)

    def test_hf_direct_to_ram_stream_needs_no_gcs(self):
        cat = load_catalog()
        plan = plan_provision(cat, [Selection(model="glm", engine="exllamav3", ctx=524288, parallel=4)])
        prep = model_prepare_script(
            plan.targets[0],
            remote_root=plan.remote_root,
            gcs_bucket=None,
            gcs_stream=True,
        )
        self.assertIn("stream-fuse-mount.py", prep)
        self.assertIn("--source hf", prep)
        self.assertIn("MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3", prep)
        self.assertNotIn("snapshot_download", prep)

    def test_gcs_stream_and_override_file(self):
        script = remote_stream_fuse_mount_script(
            source="hf",
            repo="benoitc42/nemochonk-flash-422b-exl3-mul1-3.5bpw",
            mountpoint="/content/colab-llms/models/nemochonk-flash",
            overrides={"tokenizer.json": "https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/resolve/main/tokenizer.json"},
            symlinks={"model-00047-of-00048.safetensors": "/content/engram/model-00047-of-00048.safetensors"},
        )
        self.assertIn("--override", script)
        self.assertIn("tokenizer.json=", script)
        self.assertIn("--symlink", script)
        self.assertIn("model-00047-of-00048.safetensors=", script)

    def test_nemochonk_overrides_tokenizer_and_chat_template(self):
        import urllib.request
        from llms.colab.engines import KNOWN_TOKENIZER_OVERRIDES
        cat = load_catalog()
        plan = plan_provision(cat, [Selection(model="nemochonk", engine="exllamav3", ctx=524288, parallel=4)])
        prep = model_prepare_script(plan.targets[0], remote_root=plan.remote_root, gcs_stream=True)
        self.assertIn("tokenizer.json=", prep)
        self.assertIn("chat_template.jinja=", prep)
        ct_url = KNOWN_TOKENIZER_OVERRIDES["benoitc42/nemochonk-flash-422b-exl3-mul1-3.5bpw"]["chat_template.jinja"]
        with urllib.request.urlopen(ct_url) as resp:
            decoded = resp.read().decode("utf-8")
        self.assertIn("[INST]", decoded)
        self.assertIn("eos_token", decoded)

    def test_deepseek_stream_downloads_external_engram_and_symlinks(self):
        cat = load_catalog()
        plan = plan_provision(cat, [Selection(model="deepseek", engine="exllamav3", ctx=524288, parallel=4)])
        prep = model_prepare_script(plan.targets[0], remote_root=plan.remote_root, gcs_stream=True)
        self.assertIn("deepseek-ai/DeepSeek-V4.1-Flash-1214", prep)
        self.assertIn("model-00047-of-00048.safetensors", prep)
        self.assertIn("model-00048-of-00048.safetensors", prep)
        self.assertIn("--symlink", prep)


if __name__ == "__main__":
    unittest.main()
