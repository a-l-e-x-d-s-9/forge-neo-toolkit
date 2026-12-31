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

    def test_grid_embeddings_only_cross_compatible_diffusion_rows(self):
        self.p.sd_model.forge_objects_original = self.p.sd_model.forge_objects
        self.p.extra_network_data = {"lora": ["B"]}
        self.clip.patches, self.clip.object_patches, self.clip.weight_wrapper_patches = {}, {}, {}
        previous = NS(context=("clip", "A", {"lora": ["A"]}, *range(8)), cache={"key": 1},
                      remaining=4, _neo_encoder=self.clip, _neo_has_cache=True)
        for case in ("valid", "different clip", "changed options", "disabled", "patched",
                     "other network", "different UUID", "exhausted", "unknown context"):
            with self.subTest(case=case):
                context = ["clip", "B", self.p.extra_network_data, *range(8)]
                if case == "changed options":
                    context[4] = 100
                if case == "different UUID":
                    context[0] = "new"
                if case == "unknown context":
                    context.append(3)
                current = NS(context=tuple(context), remaining=8, cache={})
                self.shared.opts.neo_grid_text = case != "disabled"
                self.clip.patches = {"te": True} if case == "patched" else {}
                self.p.extra_network_data = {"other": []} if case == "other network" else {"lora": ["B"]}
                previous.remaining = 0 if case == "exhausted" else 4
                groups = self.api["grid_groups"](lambda: [(1, previous), (2, current)])
                list(groups())
                encoder = NS() if case == "different clip" else self.clip
                self.api["grid_encoder"](current, self.p, encoder)
                self.api["inherit_grid_cache"](current)
                self.assertEqual(current.cache is previous.cache, case == "valid")
                self.assertEqual(current.remaining, 4 if case == "valid" else 8)
                self.assertEqual(getattr(current, "_neo_has_cache", False), case == "valid")
                isolated = NS()
                list(self.api["grid_groups"](lambda: [(3, isolated)])())
                self.assertFalse(hasattr(isolated, "_neo_row"))

    def test_resident_transition_and_fallback(self):
        device = torch.device("cuda:0")
        model = NS(model_lowvram=False, current_weight_patches_uuid="prev",
                   parameters=lambda: iter([NS(device=device)]))
        unet = NS(model=model, load_device=device, patches_uuid="next", unpatch_model=Mock(),
                  backup={"weight": 1}, patches={"weight": 2}, pinned=set(), object_patches={},
                  object_patches_backup={}, weight_inplace_update=False, weight_wrapper_patches={},
                  model_size=lambda: 100, loaded_size=lambda: 100, offload_device=torch.device("cpu"))
        self.p.sd_model.forge_objects.unet = unet
        self.p.is_xyz_pass, self.p.extra_network_data = True, {"lora": [1]}
        self.shared.opts.forge_unet_storage_dtype = "float8-e4m3fn"
        native = Mock(return_value="loaded")
        load = self.api["resident_load"](native)
        run = self.api["grid_sampling"](lambda p: load(unet, device, 20))
        self.assertEqual(run(self.p), "loaded")
        unet.unpatch_model.assert_called_once_with(None, unpatch_weights=True)
        native.assert_called_with(unet, device, 120, force_patch_weights=False)
        unet.unpatch_model.reset_mock()
        self.shared.opts.neo_grid_resident = True
        for obj, name, value in (
            (unet, "backup", {"other": 1}), (unet, "patches_uuid", "prev"),
            (model, "model_lowvram", True), (unet, "pinned", {"weight"}),
            (unet, "loaded_size", lambda: 10), (unet, "weight_wrapper_patches", {"a": 1}),
            (self.p, "is_xyz_pass", False), (self.shared.opts, "neo_grid_resident", False),
            (self.shared.opts, "forge_unet_storage_dtype", "Automatic"),
        ):
            with self.subTest(option=name), patch.object(obj, name, value):
                run(self.p)
                unet.unpatch_model.assert_not_called()
                native.assert_called_with(unet, device, 20, force_patch_weights=False)
        with self.assertRaises(InterruptedError):
            self.api["grid_sampling"](Mock(side_effect=InterruptedError))(self.p)
        self.assertIsNone(self.api["ACTIVE_GRID"].get())
        load(unet, device, 20)
        unet.unpatch_model.assert_not_called()

    def test_only_discard_older_batches_when_requested(self):
        sample = self.api["sample_wrapper"](lambda p: list(p.latents_after_sampling))
        self.p.latents_after_sampling = [1, 2]
        self.shared.opts.neo_limit_latent_history = True
        self.assertEqual(sample(self.p), [1, 2])
        self.p.iteration = 1
        self.shared.opts.neo_limit_latent_history = False
        self.assertEqual(sample(self.p), [1, 2])
        self.shared.opts.neo_limit_latent_history = True
        self.assertEqual(sample(self.p), [])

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

    def test_refill_at_one_third_and_skip_last_singleton(self):
        refill = self.api["refill"]
        self.p.n_iter = 25
        self.assertEqual([i for _, i in refill(self.g, self.p, 12, 0)], list(range(1, 13)))
        self.assertEqual(self.g._neo_end, 12)
        self.p.iteration = 7
        self.assertIsNone(refill(self.g, self.p, 12, 12))
        self.p.iteration = 8
        self.assertEqual([i for _, i in refill(self.g, self.p, 12, 12)], list(range(13, 21)))
        self.p.iteration = 16
        self.assertEqual([i for _, i in refill(self.g, self.p, 12, 20)], [21, 22, 23])

    def test_worker_pauses_at_prompt_boundary(self):
        pause = threading.Event()
        pause.set()
        self.g._neo_end = 9
        pending = {i: ((str(i),), False, i) for i in (4, 5, 7)}
        with patch.object(torch.cuda, "device", return_value=nullcontext()):
            self.api["encode"](self.g, self.encoder, self.clip.load_device, pending, None, pause)
        self.assertEqual(self.g._neo_end, 4)
        self.encoder.assert_called_once_with(("4",))
        self.assertEqual(self.g.remaining, 4)

    def test_script_owned_group_retains_its_sources(self):
        self.p.n_iter = 3
        self.p.all_prompts = ["blue", "red", "green"]
        self.proc.conditioning_batch = NS(group_size=lambda p: 3)
        other = NS()
        self.g.context = None
        self.g.upcoming = iter([(other, 0)])
        items = self.api["setup_wrapper"](lambda g, p: list(g.upcoming))(self.g, self.p)
        self.assertEqual(items, [(other, 0)])

    def test_hires_raw_cache_separates_direction_and_patch(self):
        model = self.p.sd_model
        self.clip.patches_uuid = "a"
        model.current_lora_hash = "network"
        model.get_learned_conditioning = self.encoder
        proxy = self.api["HiresText"](model)
        text = Ticket(["blue"])
        first = proxy.get_learned_conditioning(text)
        text.width = 1024
        second = proxy.get_learned_conditioning(text)
        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertIsNot(first[0], second[0])
        self.encoder.assert_called_once()
        self.clip.patches_uuid = "b"
        proxy.get_learned_conditioning(text)
        text.is_negative_prompt = True
        proxy.get_learned_conditioning(text)
        self.assertEqual(self.encoder.call_count, 3)

    def test_hires_declines_different_prompt_and_restores_on_error(self):
        p = self.p
        p.enable_hr = True
        p.hr_additional_modules = []
        p.hr_checkpoint_info = p._conditioning_batch = None
        p.prompts = ["a"]
        p.hr_prompts = ["b"]
        p.negative_prompts = p.hr_negative_prompts = [""]
        p.extra_network_data = p.hr_extra_network_data = {}
        setup = self.api["hires_wrapper"](lambda p: p._conditioning_batch)
        self.assertIsNone(setup(p))
        p.hr_prompts = p.prompts
        self.clip.object_patches = self.clip.weight_wrapper_patches = {}
        p.sd_model.ini_latent = None
        p.sd_model.ref_latents = []
        p.sd_model.text_processing_engine_qwen = self.weighted_engine()
        args = self.api["dynamic_args"]
        args.is_referencing = False
        args.ref_latents = []
        with patch.dict(globals(), dynamic_args=args):
            self.assertIsInstance(setup(p), self.api["HiresText"])
            with self.assertRaises(ValueError):
                self.api["hires_wrapper"](Mock(side_effect=ValueError))(p)
            self.assertIsNone(p._conditioning_batch)
            args.ref_latents = [object()]
            self.assertIsNone(setup(p))

    def test_grid_group_size_preserves_explicit_requests_and_restores_on_exception(self):
        self.p.override_settings = {}
        self.proc.conditioning_batch = NS(group_size=lambda p: 8)
        original = self.p.override_settings
        def read(p, **kw):
            return p.override_settings.get("deferred_sampling_group_size")
        draw = self.api["row_draw"](read)
        kw = dict(xs=range(14), prepare_cell=True, first_axes_processed="z", second_axes_processed="y")
        self.assertEqual(draw(self.p, **kw), 14)
        self.assertIs(self.p.override_settings, original)
        self.shared.opts.neo_group_limit = 8
        self.assertEqual(draw(self.p, **kw), 7)
        kw["first_axes_processed"] = "x"
        self.assertIsNone(draw(self.p, **kw))
        kw["first_axes_processed"] = "z"
        with self.assertRaises(InterruptedError):
            self.api["row_draw"](Mock(side_effect=InterruptedError))(self.p, **kw)
        self.assertIs(self.p.override_settings, original)
        original["neo_match_rows"] = False
        self.assertIsNone(draw(self.p, **kw))
        original.update(neo_match_rows=True, deferred_sampling_group_size=4)
        self.assertEqual(draw(self.p, **kw), 4)

    def test_limit_cache_and_refill_policy(self):
        size = self.api["limit_group"](lambda p: 16)
        self.assertEqual(size(self.p), 16)
        self.shared.opts.neo_group_limit = 6
        self.assertEqual(size(self.p), 6)
        self.p.override_settings = {"neo_group_limit": 3}
        self.assertEqual(size(self.p), 3)
        self.shared.opts.neo_cache_mib = 8
        self.plan()
        self.assertEqual(self.g.remaining, 8 * 1024**2)
        self.shared.opts.neo_refill_percent = 50
        self.p.n_iter = 30
        self.assertIsNotNone(self.api["refill"](self.g, self.p, 12, 6))
        self.shared.opts.neo_refill_percent = 20
        self.assertIsNone(self.api["refill"](self.g, self.p, 12, 6))
