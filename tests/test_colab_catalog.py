import json
from pathlib import Path
import sys
import tempfile
import unittest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llms.colab import (  # noqa: E402
    DEFAULT_G4_HARDWARE,
    HardwareSpec,
    Selection,
    load_catalog,
    plan_provision,
)
from llms.colab.catalog import UNIFIED_COLAB_ARTIFACT_KEY  # noqa: E402
from llms.colab.planner import (  # noqa: E402
    build_tabby_config,
    parse_ctx_tokens,
    parse_target_spec,
    render_engine_run_configs,
)
from llms.errors import ManagerError  # noqa: E402


class ColabCatalogAndPlannerTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_catalog()

    def test_initial_targets_and_engines_present(self):
        for engine_id in ("exllamav3", "llama.cpp", "basalt", "maya", "strata", "mock"):
            self.assertEqual(self.catalog.resolve_engine(engine_id).id, engine_id)
        self.assertEqual(self.catalog.resolve_model("hydra").id, "hydra-1-flash")
        self.assertEqual(self.catalog.resolve_model("glm").id, "glm-5.3-flash")
        self.assertEqual(self.catalog.resolve_model("nemochonk").id, "nemochonk-flash")
        self.assertEqual(self.catalog.resolve_model("ds4.1").id, "deepseek-v4.1-flash-1214")
        # Both primary targets have 1M native context and >=3.5bpw EXL3 defaults.
        glm = self.catalog.resolve_model("glm")
        nc = self.catalog.resolve_model("nemochonk")
        self.assertEqual(glm.trained_ctx, 1048576)
        self.assertEqual(glm.default_quant, "exl3:4bpw-ablit")
        self.assertTrue(glm.variants[glm.default_quant].abliterated)
        self.assertEqual(nc.trained_ctx, 1048576)
        self.assertEqual(nc.default_quant, "exl3:3.5bpw")

    def test_parse_target_spec_and_ctx_tokens(self):
        self.assertEqual(parse_target_spec("glm"), Selection(model="glm"))
        self.assertEqual(
            parse_target_spec("glm@exl3=exl3:4bpw-ablit"),
            Selection(model="glm", engine="exl3", quant="exl3:4bpw-ablit"),
        )
        self.assertEqual(parse_ctx_tokens("1m"), 1048576)
        self.assertEqual(parse_ctx_tokens("768k"), 786432)
        self.assertEqual(parse_ctx_tokens("131072"), 131072)

    def test_glm53_abliterated_4bpw_4x1m_and_4x768k_agentic_coding_config(self):
        plan_1m = plan_provision(self.catalog, [Selection(model="glm", engine="exllamav3")])
        self.assertTrue(plan_1m.ok)
        t1 = plan_1m.targets[0]
        self.assertEqual(t1.variant.repo, "MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3")
        self.assertEqual(t1.parallel, 4)
        self.assertEqual(t1.ctx, 1048576)
        self.assertEqual(t1.sparse_kv_sysmem_layers, 999)
        self.assertLessEqual(t1.cpu_moe_split_experts, 165)

        tabby = build_tabby_config(plan_1m.remote_root, t1)
        self.assertEqual(tabby["model"]["max_seq_len"], 1048576)
        self.assertEqual(tabby["model"]["cache_size"], 4194304)
        self.assertEqual(tabby["model"]["max_batch_size"], 4)
        self.assertEqual(tabby["model"]["cpu_moe_split_experts"], t1.cpu_moe_split_experts)
        self.assertEqual(tabby["model"]["sparse_kv_sysmem_layers"], 999)
        self.assertEqual(tabby["model"]["chunk_size"], 8192)
        self.assertEqual(tabby["model"]["shared_chunk_size"], 8192)
        self.assertEqual(tabby["model"]["prefill_cooldown"], 0)
        self.assertTrue(tabby["model"]["cpu_moe_pinned_arena"])
        self.assertEqual(tabby["draft_model"]["draft_mode"], "mtp")
        self.assertEqual(tabby["draft_model"]["hybrid_draft_tokens"], 16)
        # 4x1M Q8 on 177 GiB G4 uses ~120 GiB host RAM (MoE + sparse KV), so sysmem caches
        # auto-scale below 32 GiB to keep OS/FUSE headroom.
        self.assertGreater(tabby["memory"]["sysmem_kv_cache"], 0)
        self.assertLessEqual(tabby["memory"]["sysmem_kv_cache"], 24576)

        plan_768 = plan_provision(self.catalog, [Selection(model="glm", engine="exllamav3", ctx=786432, parallel=4)])
        self.assertTrue(plan_768.ok)
        self.assertLessEqual(plan_768.targets[0].cpu_moe_split_experts, t1.cpu_moe_split_experts)
        tabby_768 = build_tabby_config(plan_768.remote_root, plan_768.targets[0])
        self.assertEqual(tabby_768["model"]["max_seq_len"], 786432)
        self.assertEqual(tabby_768["model"]["cache_size"], 3145728)

        swap = yaml.safe_load(plan_1m.rendered_swap_yaml)
        self.assertIn("glm-5.3-flash", swap["models"])
        self.assertIn("run-tabby.sh", swap["models"]["glm-5.3-flash"]["cmd"])
        # healthCheckTimeout is derived from model size / min healthy rate, not a one-size-fits-all constant.
        smoke_plan = plan_provision(self.catalog, [Selection(model="tiny-smoke", engine="mock")])
        smoke_swap = yaml.safe_load(smoke_plan.rendered_swap_yaml)
        self.assertLess(smoke_swap["healthCheckTimeout"], swap["healthCheckTimeout"])
        self.assertLessEqual(smoke_swap["healthCheckTimeout"], 180)

    def test_nemochonk_35bpw_4x1m_and_4x768k_fits_g4_with_moe_streaming(self):
        plan = plan_provision(self.catalog, [Selection(model="nemochonk", engine="exllamav3", ctx=786432, parallel=4)])
        self.assertTrue(plan.ok)
        target = plan.targets[0]
        self.assertEqual(target.variant.repo, "benoitc42/nemochonk-flash-422b-exl3-mul1-3.5bpw")
        self.assertEqual(target.sparse_kv_sysmem_layers, 999)
        self.assertLessEqual(target.cpu_moe_split_experts, 390)
        configs = render_engine_run_configs(plan)
        tabby = yaml.safe_load(configs["/content/colab-llms/config/exllamav3/nemochonk-flash.yml"])
        self.assertEqual(tabby["model"]["max_seq_len"], 786432)
        self.assertEqual(tabby["model"]["cache_size"], 3145728)
        self.assertEqual(tabby["model"]["cpu_moe_split_experts"], target.cpu_moe_split_experts)
        self.assertEqual(tabby["draft_model"]["draft_mode"], "mtp")

    def test_glm53_on_basalt_warns_single_slot_and_glibc_on_ubuntu2204(self):
        hw_u22 = HardwareSpec(
            name="colab-g4",
            gpu_name="NVIDIA RTX PRO 6000 Blackwell",
            compute_capability="120",
            vram_gib=96.0,
            ram_gib=177.0,
            disk_free_gib=260.0,
            glibc_version="2.35",
        )
        plan = plan_provision(
            self.catalog,
            [Selection(model="glm-5.3-flash", engine="basalt", quant="gguf:ud-iq2-xxs", parallel=4)],
            hardware=hw_u22,
        )
        self.assertTrue(plan.ok)
        self.assertTrue(any("1 sequence slot only" in w for w in plan.warnings))
        self.assertTrue(any("glibc 2.38+" in w for w in plan.warnings))

    def test_deepseek_large_gguf_reports_disk_overflow_on_default_g4_disk(self):
        plan = plan_provision(
            self.catalog,
            [Selection(model="deepseek-v4.1-flash-1214", engine="llama.cpp", quant="gguf:ud-iq2-xxs")],
            hardware=DEFAULT_G4_HARDWARE,
        )
        self.assertFalse(plan.ok)
        self.assertEqual(plan.targets[0].fit.status, "overflow")
        self.assertTrue(any("disk shortfall" in e for e in plan.errors))

    def test_incompatible_engine_and_format_is_rejected(self):
        with self.assertRaises(ManagerError):
            plan_provision(self.catalog, [Selection(model="nemochonk", engine="llama.cpp", quant="exl3:3.5bpw")])

    def test_custom_profiles_overlay_extends_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / "custom.json"
            overlay.write_text(
                json.dumps(
                    {
                        "models": {
                            "my-custom-moe": {
                                "id": "my-custom-moe",
                                "display": "Custom MoE",
                                "trained_ctx": 65536,
                                "default_ctx": 32768,
                                "default_quant": "gguf:q4",
                                "variants": {
                                    "gguf:q4": {
                                        "format": "gguf",
                                        "quant": "Q4_K_M",
                                        "repo": "org/custom-gguf",
                                        "engines": ["llama.cpp"],
                                        "disk_gib": 20.0,
                                        "min_vram_gib": 22.0,
                                        "total_mem_gib": 22.0,
                                    }
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            cat = load_catalog(overlay)
            plan = plan_provision(cat, [Selection(model="my-custom-moe")])
            self.assertTrue(plan.ok)
            self.assertEqual(plan.targets[0].engine.id, "llama.cpp")

    def test_hydra_default_uses_exl3_mtp_on_exllamav3_via_gdrive(self):
        plan = plan_provision(
            self.catalog,
            [Selection(model="hydra", ctx=524288, parallel=4)],
        )
        self.assertTrue(plan.ok, plan.errors)
        target = plan.targets[0]
        self.assertEqual(target.engine.id, "exllamav3")
        self.assertEqual(target.variant.id, "exl3:4bpw-mtp")
        self.assertEqual(target.variant.gdrive_folder_id, "1HJUrnwYpxMldzadorX8KfJ52dxzjG6cO")
        self.assertTrue(target.variant.has_mtp)
        self.assertEqual(target.ctx, 524288)
        self.assertEqual(target.parallel, 4)
        configs = render_engine_run_configs(plan)
        tabby = yaml.safe_load(configs["/content/colab-llms/config/exllamav3/hydra-1-flash.yml"])
        self.assertEqual(tabby["model"]["served_model_name"], "hydra-1-flash")
        self.assertEqual(tabby["model"]["max_batch_size"], 4)
        self.assertEqual(tabby["model"]["sparse_kv_sysmem_layers"], 999)
        self.assertEqual(tabby["draft_model"]["draft_mode"], "mtp")
        self.assertEqual(tabby["draft_model"]["draft_num_tokens"], 3)
        self.assertEqual(tabby["draft_model"]["draft_max_rows"], 12)

    def test_hydra_q4_k_xl_on_maya_fits_g4_ram_resident_with_parallel_peers(self):
        plan = plan_provision(
            self.catalog,
            [Selection(model="hydra", engine="maya", quant="gguf:q4-k-xl", ctx=262144, parallel=4)],
        )
        self.assertTrue(plan.ok)
        target = plan.targets[0]
        self.assertEqual(target.variant.repo, "Xylolabs/hydra-1-flash-GGUF")
        self.assertEqual(target.variant.quant, "Q4_K_XL")
        self.assertEqual(target.parallel, 4)
        configs = render_engine_run_configs(plan)
        maya_cfg = json.loads(configs["/content/colab-llms/config/maya/hydra-1-flash.json"])
        self.assertEqual(maya_cfg["exe"], "/content/colab-llms/engines/maya/build/maya")
        self.assertEqual(maya_cfg["model_name"], "hydra-1-flash")
        self.assertEqual(maya_cfg["reasoning_effort"], "max")
        self.assertFalse(maya_cfg["web_ui"])
        self.assertIn("--glm-ram-resident", maya_cfg["args"])
        self.assertIn("--kv-streaming", maya_cfg["args"])
        self.assertIn("--parallel", maya_cfg["args"])
        self.assertIn("4", maya_cfg["args"])
        swap = yaml.safe_load(plan.rendered_swap_yaml)
        self.assertIn("run-maya.sh", swap["models"]["hydra-1-flash"]["cmd"])

    def test_single_unified_colab_blackwell_image_enforced(self):
        for eid, spec in self.catalog.engines.items():
            if eid != "mock":
                self.assertEqual(spec.artifact_key, UNIFIED_COLAB_ARTIFACT_KEY)

        with tempfile.TemporaryDirectory() as tmp:
            bad_overlay = Path(tmp) / "bad.json"
            bad_overlay.write_text(
                json.dumps(
                    {
                        "engines": {
                            "rogue": {
                                "id": "rogue",
                                "kind": "custom",
                                "formats": ["gguf"],
                                "artifact_key": "rogue-separate-image",
                                "server_relpath": "engines/rogue/run.sh",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ManagerError):
                load_catalog(bad_overlay)

    def test_non_blackwell_nvidia_gpus_are_rejected_and_blackwell_accepted(self):
        for bad_cc, gpu_name in (("75", "Tesla T4"), ("80", "A100"), ("89", "L4"), ("90", "H100")):
            hw = HardwareSpec(
                name=f"colab-{gpu_name.lower()}",
                gpu_name=gpu_name,
                compute_capability=bad_cc,
                vram_gib=96.0,
                ram_gib=177.0,
                disk_free_gib=250.0,
            )
            plan = plan_provision(self.catalog, [Selection(model="hydra", engine="maya")], hardware=hw)
            self.assertFalse(plan.ok, f"expected {gpu_name} (sm_{bad_cc}) to be rejected")
            self.assertTrue(any("Blackwell GPUs only" in e for e in plan.errors))

        for ok_cc, gpu_name in (("100", "NVIDIA B200"), ("120", "NVIDIA RTX PRO 6000 Blackwell")):
            hw = HardwareSpec(
                name=f"colab-{ok_cc}",
                gpu_name=gpu_name,
                compute_capability=ok_cc,
                vram_gib=96.0,
                ram_gib=177.0,
                disk_free_gib=250.0,
            )
            plan = plan_provision(self.catalog, [Selection(model="hydra", engine="maya")], hardware=hw)
            self.assertTrue(plan.ok, f"expected {gpu_name} (sm_{ok_cc}) to succeed: {plan.errors}")

    def test_hydra_exl3_tuned_defaults_and_expert_stats_seeding(self):
        from llms.colab.engines import engine_install_script

        plan = plan_provision(self.catalog, [Selection(model="hydra", engine="exllamav3")])
        self.assertTrue(plan.ok)
        t = plan.targets[0]
        self.assertEqual(t.cpu_moe_split_experts, 141)
        tabby = build_tabby_config(plan.remote_root, t)
        self.assertEqual(tabby["model"]["cpu_moe_split_experts"], 141)
        self.assertEqual(tabby["model"]["chunk_size"], 8192)
        self.assertEqual(tabby["model"]["shared_chunk_size"], 8192)
        swap = yaml.safe_load(plan.rendered_swap_yaml)
        env = swap["models"]["hydra-1-flash"]["env"]
        self.assertIn("EXL3_MOE_CPU_PROMOTE=1", env)
        self.assertIn("EXL3_MOE_CPU_PROMOTE_BUDGET=8", env)
        self.assertIn("EXL3_MOE_CPU_PROMOTE_INTERVAL=4", env)
        self.assertIn("EXL3_MOE_CPU_SPLIT_AUTO=1", env)
        script = engine_install_script(t.engine, remote_root=plan.remote_root, hardware=plan.hardware)
        self.assertIn("expert_stats.json", script)
        self.assertIn("exllamav3', 'expert_stats'", script)
        self.assertIn("EXL3_MOE_CPU_SPLIT_AUTO", script)
        self.assertIn("EXL3_MOE_CPU_PROMOTE_INTERVAL", script)

    def test_host_ram_overflow_and_sysmem_cache_scaling_across_all_validated_archs(self):
        # 8x1M Q8 exceeds 159 GiB usable host RAM (177 GiB - 18 GiB OS/FUSE reserve) on all three validated
        # flash architectures (hydra-1-flash, glm-5.3-flash, nemochonk-flash) and must fail closed.
        for model in ("hydra", "glm-5.3-flash", "nemochonk-flash"):
            plan_8x1m_q8 = plan_provision(
                self.catalog,
                [Selection(model=model, engine="exllamav3", ctx=1048576, parallel=8, kv_mode="Q8")],
            )
            self.assertFalse(plan_8x1m_q8.ok, f"{model} 8x1M Q8 should fail closed on host RAM overflow")
            self.assertEqual(plan_8x1m_q8.targets[0].fit.status, "overflow")
            self.assertTrue(any("host RAM overflow" in e for e in plan_8x1m_q8.errors))
            self.assertTrue(any("draft_max_rows=12" in w for w in plan_8x1m_q8.warnings))

            # 8x1M Q4 and 4x1M Q8 / 8x512K Q8 fit with auto-scaled sysmem caches for every validated model.
            for ctx, par, kv in ((1048576, 8, "Q4"), (1048576, 4, "Q8"), (524288, 8, "Q8")):
                plan_ok = plan_provision(
                    self.catalog,
                    [Selection(model=model, engine="exllamav3", ctx=ctx, parallel=par, kv_mode=kv)],
                )
                self.assertTrue(plan_ok.ok, f"{model} {par}x{ctx // 1024}K {kv} should fit: {plan_ok.errors}")
                tabby = build_tabby_config(plan_ok.remote_root, plan_ok.targets[0])
                self.assertLess(tabby["memory"]["sysmem_kv_cache"], 32768)
                self.assertGreater(tabby["memory"]["sysmem_kv_cache"], 0)
                self.assertLess(tabby["memory"]["sysmem_recurrent_cache"], 16384)

        # Default Hydra 4x512K Q8 has >60 GiB host RAM headroom and retains full 32 GiB / 16 GiB caches.
        plan_default = plan_provision(self.catalog, [Selection(model="hydra", engine="exllamav3")])
        self.assertTrue(plan_default.ok)
        tabby_def = build_tabby_config(plan_default.remote_root, plan_default.targets[0])
        self.assertEqual(tabby_def["memory"]["sysmem_kv_cache"], 32768)
        self.assertEqual(tabby_def["memory"]["sysmem_recurrent_cache"], 16384)

    def test_cpu_only_host_sets_gpu_memory_mib_none(self):
        cpu_hw = HardwareSpec(
            name="cpu-container",
            gpu_name="CPU / No GPU",
            compute_capability="120",
            vram_gib=0.0,
            ram_gib=32.0,
            disk_free_gib=100.0,
        )
        plan = plan_provision(self.catalog, [Selection(model="tiny-smoke", engine="mock")], hardware=cpu_hw)
        self.assertTrue(plan.ok)
        self.assertIsNone(plan.settings_dict["gpu_memory_mib"])


if __name__ == "__main__":
    unittest.main()
