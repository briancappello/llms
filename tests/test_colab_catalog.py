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
from llms.colab.planner import parse_target_spec, render_engine_run_configs  # noqa: E402
from llms.errors import ManagerError  # noqa: E402


class ColabCatalogAndPlannerTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_catalog()

    def test_initial_targets_and_engines_present(self):
        for engine_id in ("llama.cpp", "exllamav3", "basalt", "strata", "mock"):
            self.assertEqual(self.catalog.resolve_engine(engine_id).id, engine_id)
        self.assertEqual(self.catalog.resolve_model("ds4.1").id, "deepseek-v4.1-flash-1214")
        self.assertEqual(self.catalog.resolve_model("glm").id, "glm-5.3-flash")
        self.assertEqual(self.catalog.resolve_model("nemochonk").id, "nemochonk-flash")

    def test_parse_target_spec(self):
        self.assertEqual(parse_target_spec("glm"), Selection(model="glm"))
        self.assertEqual(
            parse_target_spec("glm@basalt=gguf:ud-iq1-s"),
            Selection(model="glm", engine="basalt", quant="gguf:ud-iq1-s"),
        )
        self.assertEqual(
            parse_target_spec("nemochonk@exl3"),
            Selection(model="nemochonk", engine="exl3"),
        )

    def test_nemochonk_175bpw_fits_vram_only_on_g4_and_renders_valid_swap_yaml(self):
        plan = plan_provision(self.catalog, [Selection(model="nemochonk", engine="exllamav3", quant="exl3:1.75bpw")])
        self.assertTrue(plan.ok)
        self.assertEqual(plan.targets[0].fit.status, "vram-only")
        swap = yaml.safe_load(plan.rendered_swap_yaml)
        self.assertIn("nemochonk-flash", swap["models"])
        self.assertIn("run-tabby.sh", swap["models"]["nemochonk-flash"]["cmd"])
        configs = render_engine_run_configs(plan)
        self.assertIn("/content/colab-llms/config/exllamav3/nemochonk-flash.yml", configs)

    def test_glm53_on_basalt_flags_conversion_and_glibc_warning_on_ubuntu2204(self):
        hw_u22 = HardwareSpec(
            name="colab-g4",
            gpu_name="NVIDIA RTX PRO 6000 Blackwell",
            compute_capability="120",
            vram_gib=96.0,
            ram_gib=177.0,
            disk_free_gib=235.0,
            glibc_version="2.35",
        )
        plan = plan_provision(
            self.catalog,
            [Selection(model="glm-5.3-flash", engine="basalt", quant="gguf:ud-iq1-s")],
            hardware=hw_u22,
        )
        self.assertTrue(plan.ok)
        target = plan.targets[0]
        self.assertTrue(target.needs_basalt_convert)
        self.assertTrue(target.fit.needs_source_build_for_glibc)
        self.assertGreater(target.fit.required_disk_gib, 190.0)
        self.assertTrue(any("glibc 2.38+" in w for w in plan.warnings))
        configs = render_engine_run_configs(plan)
        basalt_cfg = json.loads(configs["/content/colab-llms/config/basalt/glm-5.3-flash.json"])
        self.assertEqual(basalt_cfg["version"], 2)
        self.assertEqual(basalt_cfg["models"][0]["alias"], "glm-5.3-flash")

    def test_deepseek_large_gguf_reports_disk_overflow_on_default_g4_disk(self):
        plan = plan_provision(
            self.catalog,
            [Selection(model="deepseek-v4.1-flash-1214", engine="llama.cpp", quant="gguf:ud-iq2-xxs")],
            hardware=DEFAULT_G4_HARDWARE,
        )
        self.assertFalse(plan.ok)
        self.assertEqual(plan.targets[0].fit.status, "overflow")
        self.assertTrue(any("disk shortfall" in e for e in plan.errors))

    def test_deepseek_exl3_2bpw_fits_default_g4(self):
        plan = plan_provision(
            self.catalog,
            [Selection(model="ds41-1214", engine="exllamav3", quant="exl3:2.0bpw")],
        )
        self.assertTrue(plan.ok)
        self.assertEqual(plan.targets[0].fit.status, "vram+ram-offload")
        self.assertEqual(plan.settings_dict["engines"]["exllamav3"]["env"]["EXL3_SKIP_ENGRAM_COPY"], "1")

    def test_incompatible_engine_and_format_is_rejected(self):
        with self.assertRaises(ManagerError):
            plan_provision(self.catalog, [Selection(model="nemochonk", engine="llama.cpp", quant="exl3:1.75bpw")])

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
