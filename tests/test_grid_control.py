import runpy
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException


class GridControlTest(unittest.TestCase):
    def setUp(self):
        self.task = "task(test-grid-example)"
        self.progress = SimpleNamespace(current_task=self.task)
        self.state = SimpleNamespace(interrupted=False, skipped=False, stopping_generation=False)
        self.state.interrupt = lambda: setattr(self.state, "interrupted", True)
        modules = SimpleNamespace(progress=self.progress, shared=SimpleNamespace(state=self.state), script_callbacks=Mock())
        with patch.dict("sys.modules", {
            "modules": modules,
            "modules.sd_samplers_common": SimpleNamespace(InterruptedException=InterruptedError),
        }):
            path = Path(__file__).resolve().parents[1] / "scripts" / "neo_grid_control.py"
            self.grid = runpy.run_path(str(path))

    def action(self, name):
        request = self.grid["ControlRequest"](task_id=self.task, action=name)
        return self.grid["control"](request)["phase"]

    def test_pause_resume(self):
        self.assertEqual(self.action("pause"), "pausing")
        worker = threading.Thread(target=self.grid["wait_at_denoiser"], args=(None,), daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 2
            while self.action("status") != "paused" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(self.action("status"), "paused")
        finally:
            self.action("resume")
            worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(self.state.interrupted)

    def test_stop(self):
        self.assertEqual(self.action("stop"), "stopping")
        self.assertEqual(self.action("resume"), "stopping")
        with self.assertRaises(InterruptedError):
            self.grid["wait_at_denoiser"](None)

    def test_unrelated_task(self):
        self.action("stop")
        self.progress.current_task = "task(ordinary)"
        self.grid["wait_at_denoiser"](None)
        self.assertFalse(self.state.interrupted)
        with self.assertRaises(HTTPException) as error:
            self.action("pause")
        self.assertEqual(error.exception.status_code, 409)
        self.task = self.progress.current_task
        with self.assertRaises(HTTPException):
            self.action("stop")
