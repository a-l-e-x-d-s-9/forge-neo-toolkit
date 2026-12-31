import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from neo_toolkit_runtime import GIB, Statistics, choices, integer, select_gpu


class RuntimeTests(unittest.TestCase):
    def test_preference_and_automatic_fallback(self):
        opts = NS(device="cuda:2")
        primary, fast, selected = [torch.device("cuda", n) for n in range(3)]
        free = {primary: 24 * GIB, fast: 14 * GIB, selected: 7 * GIB}

        def choose():
            return select_gpu(opts, "device", {primary}, 6 * GIB, free.__getitem__)[0]

        with patch.object(torch.cuda, "device_count", return_value=3):
            self.assertEqual(choose(), selected)
            opts.neo_secondary_reserve_gib = 2
            self.assertEqual(choose(), fast)
            opts.neo_gpu_fallback = "Primary"
            self.assertIsNone(choose())
            opts.device = "Automatic"
            self.assertEqual(choose(), fast)
            opts.device = "Primary"
            self.assertIsNone(choose())

    def test_device_labels_and_missing_device(self):
        with (patch.object(torch.cuda, "device_count", return_value=1),
              patch.object(torch.cuda, "get_device_properties", return_value=NS(name="Test GPU", total_memory=8*GIB))):
            labels = dict(choices(NS(device="cuda:3"), "device", False)["choices"])
            self.assertEqual(labels["cuda:0 · Test GPU · 8.0 GiB"], "cuda:0")
            self.assertIn("cuda:3", labels.values())
            self.assertNotIn("Primary", labels.values())
            primary = torch.device("cuda:0")
            values = dict(choices(NS(), "device", True, primary)["choices"])
            self.assertNotIn("cuda:0", values.values())
            self.assertIn("Primary GPU · cuda:0 · Test GPU · 8.0 GiB", values)

    def test_numeric_limits(self):
        self.assertEqual(integer(NS(a="broken"), "a", 3, 0, 10), 3)
        self.assertEqual(integer(NS(a=0), "a", 3, 0, 10, {"a": 34}), 10)
        self.assertEqual(integer(NS(a=-1), "a", 3, 0, 10), 0)

    def test_multiple_cells_one_snapshot_and_reset(self):
        stats = Statistics()
        stats.begin()
        stats.note("Model", "Krea 2")
        with stats.timer("Sampling"):
            stats.add("Images", 3)
        live = stats.snapshot()
        stats.add("Images", 2)
        self.assertEqual(live[3]["Images"], 3)
        stats.end()
        stats.begin()
        stats.end()
        self.assertEqual(stats.snapshot()[3]["Images"], 5)
        stats.begin()
        stats.note("Model", "Anima")
        stats.end(True)
        self.assertEqual(stats.snapshot()[0], "Interrupted")
        self.assertEqual(stats.snapshot()[3]["Images"], 0)
