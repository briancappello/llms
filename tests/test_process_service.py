import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llms import ManagerError, ModelManager, Settings  # noqa: E402
from llms.services import ProcessBackend, definition_filename, resolve_service_manager  # noqa: E402


class ProcessServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = self.root / "cfg"
        self.fake_swap = self.root / "bin" / "fake-swap"
        self.fake_swap.parent.mkdir(parents=True)
        self.fake_swap.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
        self.fake_swap.chmod(self.fake_swap.stat().st_mode | stat.S_IXUSR)
        self.settings = Settings(
            config_dir=self.cfg,
            service_manager="process",
            swap_binary=str(self.fake_swap),
            listen="127.0.0.1:19991",
            swap_url="http://127.0.0.1:19991",
            client_url="http://127.0.0.1:19991/v1",
            service={"env": {"LLMS_TEST_MARKER": "ok"}},
        )
        self.manager = ModelManager(self.settings)
        self.manager.init()
        self.manager.render()

    def tearDown(self):
        try:
            self.manager.backend.act("stop", [self.settings.unit])
        except Exception:
            pass
        self.tmp.cleanup()

    def test_resolution_and_definition_filename(self):
        self.assertEqual(resolve_service_manager("process", platform="linux"), "process")
        self.assertEqual(resolve_service_manager("process", platform="darwin"), "process")
        self.assertEqual(definition_filename("process", "llama-swap.service"), "llama-swap.json")
        self.assertIsInstance(self.manager.backend, ProcessBackend)

    def test_backend_start_verify_restart_stop_and_logs_with_real_binary(self):
        backend = self.manager.backend
        args = [
            sys.executable,
            "-c",
            "import os, signal, sys, time; "
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
            "print('marker=' + os.environ.get('LLMS_TEST_MARKER', ''), flush=True); "
            "time.sleep(30)",
        ]
        text = backend.render("demo.service", "demo process", args)
        def_path = backend.definition_path("demo.service")
        def_path.parent.mkdir(parents=True, exist_ok=True)
        def_path.write_text(text, encoding="utf-8")

        self.assertFalse(backend.verify("demo.service", args, text))
        backend.act("start", ["demo.service"])
        self.addCleanup(lambda: backend.act("stop", ["demo.service"]))
        pid = int(backend.pid_path("demo.service").read_text().strip())
        self.assertTrue(backend.verify("demo.service", args, text))

        deadline = time.monotonic() + 5
        log_path = backend.log_path("demo.service")
        while time.monotonic() < deadline and (not log_path.is_file() or "marker=ok" not in log_path.read_text()):
            time.sleep(0.05)
        self.assertIn("marker=ok", log_path.read_text())

        backend.act("restart", ["demo.service"])
        new_pid = int(backend.pid_path("demo.service").read_text().strip())
        self.assertNotEqual(pid, new_pid)
        self.assertTrue(backend.verify("demo.service", args, text))

        backend.act("stop", ["demo.service"])
        self.assertFalse(backend.verify("demo.service", args, text))
        self.assertFalse(backend.pid_path("demo.service").exists())

    @unittest.skipUnless(shutil.which("llama-swap"), "llama-swap binary required")
    def test_manager_lifecycle_with_real_llama_swap(self):
        cfg = self.root / "live-cfg"
        settings = Settings(
            config_dir=cfg,
            service_manager="process",
            swap_binary=shutil.which("llama-swap"),
            listen="127.0.0.1:19992",
            swap_url="http://127.0.0.1:19992",
            client_url="http://127.0.0.1:19992/v1",
        )
        mgr = ModelManager(settings)
        mgr.init()
        mgr.render()
        mgr.install_service()
        mgr.service("start")
        try:
            status = mgr.wait_ready(timeout=15)
            self.assertEqual(status["endpoint"], "http://127.0.0.1:19992")
            self.assertTrue(mgr._verify_service())
        finally:
            mgr.service("stop")
        self.assertFalse(mgr._verify_service())

    def test_modified_definition_is_refused(self):
        def_path = self.manager.install_service()
        def_path.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ManagerError):
            self.manager.service("start")

    def test_mismatched_live_process_is_refused(self):
        self.manager.install_service()
        decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.manager.backend.pid_path(self.settings.unit).write_text(f"{decoy.pid}\n", encoding="utf-8")
            with self.assertRaises(ManagerError):
                self.manager._verify_service()
        finally:
            decoy.terminate()
            decoy.wait(timeout=5)

    def test_stale_pidfile_is_cleaned_up(self):
        self.manager.install_service()
        short = subprocess.Popen([sys.executable, "-c", "pass"])
        short.wait(timeout=5)
        self.manager.backend.pid_path(self.settings.unit).write_text(f"{short.pid}\n", encoding="utf-8")
        self.assertFalse(self.manager._verify_service())
        self.assertFalse(self.manager.backend.pid_path(self.settings.unit).exists())

    def test_doctor_reports_process_backend_ok(self):
        checks = {c["check"]: c for c in self.manager.doctor()}
        self.assertTrue(checks["service_manager"]["ok"])
        self.assertIn("process", checks["service_manager"]["detail"])


if __name__ == "__main__":
    unittest.main()
