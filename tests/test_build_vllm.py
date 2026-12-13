import os
import platform
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "bin" / "build-vllm"
EMBEDDINGS_SCRIPT = ROOT / "bin" / "run-vllm-embeddings"
RERANKER_SCRIPT = ROOT / "bin" / "run-vllm-reranker"


class BuildVllmTest(unittest.TestCase):
    def run_script(self, *args: str) -> str:
        env = os.environ.copy()
        env["HOME"] = "/tmp/vllm-test-home"
        return subprocess.check_output(
            [SCRIPT, *args], cwd=ROOT, env=env, text=True
        )

    def test_print_config_loads_pins(self) -> None:
        output = self.run_script("--print-config")
        self.assertIn("source=/tmp/vllm-test-home/dev/vllm", output)
        self.assertIn("arch=gfx1201", output)
        self.assertIn("openmpi=4.1.8", output)

    def test_command_line_overrides_upgradeable_pins(self) -> None:
        output = self.run_script(
            "--ref", "v1.2.3", "--arch", "gfx1100", "--jobs", "7", "--print-config"
        )
        self.assertIn("ref=v1.2.3", output)
        self.assertIn("arch=gfx1100", output)
        self.assertIn("jobs=7", output)

    @unittest.skipUnless(platform.system() == "Linux", "vLLM ROCm scripts are Linux-only")
    def test_wheel_runners_pin_wheel_ld_library_path_and_strip_inherited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "vllm-prefix"
            venv_bin = prefix / "runtime" / "bin"
            venv_bin.mkdir(parents=True)
            vllm_stub = venv_bin / "vllm"
            vllm_stub.write_text(
                "#!/usr/bin/env python3\n"
                "import os\n"
                "print('LD_LIBRARY_PATH=' + os.environ.get('LD_LIBRARY_PATH', '<UNSET>'))\n"
            )
            vllm_stub.chmod(0o755)

            site_packages = prefix / "runtime" / "lib" / "python3.14" / "site-packages"
            core_lib = site_packages / "_rocm_sdk_core" / "lib"
            libs_lib = site_packages / "_rocm_sdk_libraries" / "lib"
            extra_lib = site_packages / "_rocm_sdk_gfx1201" / "lib"
            for d in (core_lib, libs_lib, extra_lib):
                d.mkdir(parents=True)

            cfg = root / "vllm-build.env"
            cfg.write_text(
                f"VLLM_INSTALL=wheel\n"
                f"VLLM_PREFIX={prefix}\n"
                f"OPENMPI_VERSION=4.1.8\n"
            )

            env = os.environ.copy()
            env["VLLM_BUILD_CONFIG"] = str(cfg)
            env["LD_LIBRARY_PATH"] = "/opt/rocm/lib:/nix/store/fake-rocm/lib"

            expected = f"LD_LIBRARY_PATH={core_lib}:{libs_lib}:{extra_lib}"
            for script in (EMBEDDINGS_SCRIPT, RERANKER_SCRIPT):
                with self.subTest(script=script.name):
                    output = subprocess.check_output(
                        [script], cwd=ROOT, env=env, text=True
                    )
                    self.assertIn(expected, output.splitlines())
                    self.assertNotIn("/opt/rocm/lib", output)
                    self.assertNotIn("/nix/store/fake-rocm/lib", output)

    @unittest.skipUnless(platform.system() == "Linux", "vLLM ROCm scripts are Linux-only")
    def test_wheel_runners_unset_ld_library_path_when_no_rocm_sdk_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "vllm-prefix"
            venv_bin = prefix / "runtime" / "bin"
            venv_bin.mkdir(parents=True)
            vllm_stub = venv_bin / "vllm"
            vllm_stub.write_text(
                "#!/usr/bin/env python3\n"
                "import os\n"
                "print('LD_LIBRARY_PATH=' + os.environ.get('LD_LIBRARY_PATH', '<UNSET>'))\n"
            )
            vllm_stub.chmod(0o755)

            cfg = root / "vllm-build.env"
            cfg.write_text(
                f"VLLM_INSTALL=wheel\n"
                f"VLLM_PREFIX={prefix}\n"
                f"OPENMPI_VERSION=4.1.8\n"
            )

            env = os.environ.copy()
            env["VLLM_BUILD_CONFIG"] = str(cfg)
            env["LD_LIBRARY_PATH"] = "/opt/rocm/lib"

            for script in (EMBEDDINGS_SCRIPT, RERANKER_SCRIPT):
                with self.subTest(script=script.name):
                    output = subprocess.check_output(
                        [script], cwd=ROOT, env=env, text=True
                    )
                    self.assertEqual(output.strip(), "LD_LIBRARY_PATH=<UNSET>")


if __name__ == "__main__":
    unittest.main()
