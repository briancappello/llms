import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llms.cli import main  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


class ColabCliTests(unittest.TestCase):
    def _run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_catalog_json_lists_engines_and_three_initial_targets(self):
        code, stdout, stderr = self._run_cli(["colab", "catalog", "--json"])
        self.assertEqual(code, 0, stderr)
        data = json.loads(stdout)
        engine_ids = {e["id"] for e in data["engines"]}
        model_ids = {m["id"] for m in data["models"]}
        self.assertTrue({"llama.cpp", "exllamav3", "basalt", "strata", "mock"} <= engine_ids)
        self.assertTrue({"deepseek-v4.1-flash-1214", "glm-5.3-flash", "nemochonk-flash"} <= model_ids)

    def test_plan_succeeds_for_fitting_targets_and_fails_on_disk_overflow(self):
        code, stdout, stderr = self._run_cli(["colab", "plan", "nemochonk@exl3", "--json", "--show-yaml"])
        self.assertEqual(code, 0, stderr)
        plan = json.loads(stdout)
        self.assertTrue(plan["ok"])
        self.assertIn("nemochonk-flash", plan["rendered_swap_yaml"])

        code_fail, stdout_fail, _ = self._run_cli(
            ["colab", "plan", "deepseek-v4.1-flash-1214@llama.cpp=gguf:ud-iq2-xxs", "--disk-gib", "200", "--json"]
        )
        self.assertEqual(code_fail, 1)
        plan_fail = json.loads(stdout_fail)
        self.assertFalse(plan_fail["ok"])

    def test_shell_scripts_parse_and_build_artifact_prints_plan(self):
        for rel in ("bin/colab-g4", "bin/build-colab-artifact"):
            res = subprocess.run(["/bin/bash", "-n", str(REPO / rel)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)

        res = subprocess.run(
            [str(REPO / "bin/build-colab-artifact"), "--print-plan"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("artifact_key=colab-blackwell-cu13", res.stdout)
        self.assertIn("arch=100;120", res.stdout)
        self.assertIn("build_target=colab-g4", res.stdout)
        self.assertIn("engines=exllamav3,maya,llama.cpp,basalt", res.stdout)

        # Strictly enforce ONE unified Colab Blackwell image (reject per-engine & non-Blackwell builds).
        res_split = subprocess.run(
            [str(REPO / "bin/build-colab-artifact"), "exllamav3", "--print-plan"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_split.returncode, 0)
        self.assertIn("per-engine Colab images are forbidden", res_split.stderr)

        res_non_bw = subprocess.run(
            [str(REPO / "bin/build-colab-artifact"), "--arch", "89", "--print-plan"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_non_bw.returncode, 0)
        self.assertIn("non-Blackwell CUDA arch", res_non_bw.stderr)


if __name__ == "__main__":
    unittest.main()
