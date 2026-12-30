import runpy
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

# The fake Qwen calls below resolve this module global exactly as Forge does.
dynamic_args = None


class Ticket(list):
    is_negative_prompt = False
    width = height = 512
    distilled_cfg_scale = 1.15


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        self.shared = NS(
            opts=NS(krea2_do_reference=False, moss_do_reference="Disable"),
            state=NS(interrupted=False, stopping_generation=False, skipped=False),
        )
        self.mm = Mock()
        self.proc = NS(StableDiffusionProcessingTxt2Img=NS)
        args = NS(last_extra_generation_params={})
        with patch.dict("sys.modules", {
            "backend": NS(memory_management=self.mm),
            "backend.args": NS(dynamic_args=args),
            "backend.text_processing": NS(emphasis=NS(uses_emphasis=lambda text: "(" in text)),
            "modules": NS(shared=self.shared, processing=self.proc, patches=Mock(), script_callbacks=Mock()),
        }):
            self.api = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "neo_prefetch.py"))
        self.encoder = Mock(return_value=[torch.tensor([2.0])])
        self.clip = NS(load_device=torch.device("cuda:1"))
        model = type("Krea2", (), {})()
        model.forge_objects = NS(clip=NS(patcher=self.clip), unet=NS(load_device=torch.device("cuda:0")))
        model.text_processing_engine_qwen = self.encoder
        self.p = NS(sd_model=model, enable_hr=False, is_hr_pass=False, refiner_checkpoint_info=None, iteration=0)
        self.g = NS(upcoming=iter(()), cache={}, remaining=8, preparing=False)
        self.real = Mock(return_value=["ordinary"])
        self.cond = self.api["conditioning_wrapper"](self.real)

    def plan(self):
        def prepare(g, p):
            g.preparing = True
            for _ in range(2):
                self.cond(g, Ticket(["future"]))
            g.preparing = False
        self.api["setup_wrapper"](prepare)(self.g, self.p)

    def sample(self, fn):
        with patch.object(torch.cuda, "device", return_value=nullcontext()):
            return self.api["sample_wrapper"](fn)(self.p)

    def test_parallel_single_encoding_and_real_cache_hit(self):
        self.plan()
        started = threading.Event()
        release = threading.Event()

        def encode(lines):
            started.set()
            if not release.wait(3):
                raise TimeoutError
            return [torch.tensor([7.0])]
        self.encoder.side_effect = encode

        def sample(p):
            self.assertTrue(started.wait(3))
            release.set()
            return 42
        self.assertEqual(self.sample(sample), 42)
        self.encoder.assert_called_once()
        self.assertEqual(self.g.remaining, 4)
        self.assertEqual(self.cond(self.g, Ticket(["future"]))[0].item(), 7)
        self.assertEqual(self.cond(self.g, Ticket(["changed"])), ["ordinary"])
        negative = Ticket(["future"])
        negative.is_negative_prompt = True
        self.assertEqual(self.cond(self.g, negative), ["ordinary"])

    def test_single_gpu_reference_and_disabled_bypass(self):
        for flag in ["enable_hr", "is_hr_pass", "refiner_checkpoint_info"]:
            setattr(self.p, flag, True)
            self.assertIsNone(self.api["split_encoder"](self.p))
            setattr(self.p, flag, False)
        self.shared.opts.krea2_do_reference = True
        self.assertIsNone(self.api["split_encoder"](self.p))
        self.shared.opts.krea2_do_reference = False
        self.shared.opts.neo_background_encoding = False
        self.assertIsNone(self.api["split_encoder"](self.p))
        self.shared.opts.neo_background_encoding = True
        self.clip.load_device = torch.device("cuda:0")
        self.assertIsNone(self.api["split_encoder"](self.p))

    def test_worker_failure_falls_back_and_sampling_error_wins(self):
        self.plan()
        self.encoder.side_effect = RuntimeError("worker")
        with self.assertLogs("forge-neo-toolkit", level="WARNING"), self.assertRaisesRegex(ValueError, "sample"):
            self.sample(Mock(side_effect=ValueError("sample")))
        self.assertEqual(self.cond(self.g, Ticket(["future"])), ["ordinary"])

    def test_cache_budget_and_interrupt(self):
        self.g.remaining = 3
        self.plan()
        self.sample(lambda p: None)
        self.assertEqual(self.g.cache, {})
        self.shared.state.interrupted = True
        self.plan()
        self.sample(lambda p: None)
        self.encoder.assert_called_once()

    def test_unknown_encoder_keeps_weighted_prompt_on_main_thread(self):
        self.g.preparing = True
        self.g._neo_requests = {}
        self.assertEqual(self.cond(self.g, Ticket(["(red)"])), ["ordinary"])
        self.assertFalse(self.g._neo_requests)

    def test_grid_preview_only_on_copy_and_decline_stops_lookahead(self):
        def predict(p, arg):
            p.all_prompts = [arg]
            return p.seed != 5
        script = NS(args_from=0, args_to=1, preview_prompt_prefetch=predict)
        cell = NS(seed=4, prompt="template", styles=["test"], extra_generation_params={}, is_xyz_pass=True,
                  scripts=NS(ordered_scripts=lambda _: [script]), setup_prompts=lambda: None,
                  script_args=["expanded"], all_negative_prompts=[""])
        later = NS(**{**vars(cell), "seed": 5})
        rows = list(self.api["preview_jobs"]([(cell, 0), (later, 0)]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0].prompt, ["expanded"])
        self.assertEqual(cell.prompt, "template")

    def test_reuse_only_with_matching_context_and_space(self):
        self.p.n_iter = 6
        self.proc.conditioning_batch = NS(group_size=lambda p: 3)
        self.g.context = ("patch-1",)
        self.plan()
        self.sample(lambda p: None)
        prior = self.p._neo_window
        self.p.iteration = 3
        for context, budget, reuse in [("patch-1", 4, True), ("patch-2", 4, False), ("patch-1", 3, False)]:
            with self.subTest(context=context, budget=budget):
                self.p._neo_window = prior
                prior[2].remaining = budget
                self.g = NS(upcoming=iter(()), cache={}, remaining=8, preparing=False, context=(context,))
                self.plan()
                self.assertEqual(self.g.cache is prior[2].cache, reuse)
                self.assertEqual(getattr(self.p, "_neo_pending_encoding") is None, reuse)
                self.assertFalse(hasattr(self.p, "_neo_window"))

    def weighted_engine(self, extra=False):
        class Qwen3VL4BEngine:
            __module__ = "backend.text_processing.krea2_engine"

            def __call__(self, lines):
                self.seen = lines
                dynamic_args.last_extra_generation_params["Emphasis"] = "None"
                if extra:
                    dynamic_args.last_extra_generation_params["Other"] = True
                return [torch.tensor([4.0]) for _ in lines]

        return Qwen3VL4BEngine()

    def test_weighted_worker_isolates_metadata_until_consumption(self):
        args = self.api["dynamic_args"]
        params = args.last_extra_generation_params
        engine = self.weighted_engine()
        self.p.sd_model.text_processing_engine_qwen = engine
        text = Ticket(["a (blue:1.3) vase"])
        params["prior"] = "kept"

        def prepare(group, p):
            group.preparing = True
            self.cond(group, text)
            self.assertEqual(params, {"prior": "kept", "Emphasis": "None"})
            params.clear()
            group.preparing = False

        with patch.dict(globals(), dynamic_args=args):
            self.api["setup_wrapper"](prepare)(self.g, self.p)
            self.sample(lambda p: None)
            self.assertEqual(engine.seen, tuple(text))
            self.assertEqual(params, {})
            self.assertEqual(self.cond(self.g, text), ["ordinary"])
            params["prior"] = "kept"
            self.assertEqual(self.cond(self.g, text)[0].item(), 4.0)
            self.assertEqual(params, {"prior": "kept", "Emphasis": "None"})

    def test_unexpected_encoder_writes_are_not_published(self):
        args = self.api["dynamic_args"]
        with patch.dict(globals(), dynamic_args=args):
            worker = self.api["isolated_qwen_call"](self.weighted_engine(extra=True))
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                worker(("(vase)",))
            self.assertEqual(args.last_extra_generation_params, {})

    def test_unrecognized_engine_never_uses_private_call(self):
        self.assertIsNone(self.api["isolated_qwen_call"](self.encoder))
