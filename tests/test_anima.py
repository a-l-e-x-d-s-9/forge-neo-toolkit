import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch


class AnimaTests(unittest.TestCase):
    def setUp(self):
        self.opts = NS(neo_anima_async_vae=True, sd_vae_decode_method="Full")
        self.state = NS(interrupted=False, skipped=False, nextjob=Mock())
        self.flags = NS(cpu_vae=False, gpu_only=False, vae_device=None)
        args = NS(args=self.flags, dynamic_args=NS(wan=False, is_referencing=False, ref_latents=[]))
        self.mm = NS(VAE_ALWAYS_TILED=False)
        proc = NS(StableDiffusionProcessingTxt2Img=NS, DecodedSamples=list)
        with patch.dict(
            "sys.modules",
            {
                "backend": NS(args=args, memory_management=self.mm),
                "modules": NS(
                    shared=NS(opts=self.opts, state=self.state),
                    processing=proc,
                    patches=Mock(),
                    script_callbacks=Mock(),
                ),
            },
        ):
            self.api = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "neo_anima.py"))
        primary = torch.device("cuda:0")
        self.vae = NS(
            device=primary,
            first_stage_model=type("WanVAE", (), {"to": lambda self, *a, **kw: self})(),
            patcher=NS(patches={}, object_patches={}, weight_wrapper_patches={}),
            memory_used_decode=lambda *args: 2**30,
            latent_channels=16,
        )
        model = type("Anima", (), {})()
        model.ini_latent, model.ref_latents = None, []
        model.forge_objects = NS(
            unet=NS(load_device=primary), clip=NS(patcher=NS(load_device=primary)), vae=self.vae
        )
        self.p = NS(
            sd_model=model,
            n_iter=4,
            batch_size=1,
            enable_hr=False,
            is_hr_pass=False,
            refiner_checkpoint_info=None,
            tiling=False,
            scripts=None,
            height=960,
            width=640,
            seeds=[90],
            subseeds=[1],
            prompts=["blue"],
            negative_prompts=[""],
            extra_generation_params={},
            save_samples=lambda: not self.state.interrupted,
        )
        self.pipe = self.api["Pipeline"](self.vae, torch.device("cuda:1"))
        self.x = torch.ones(1, 16, 1, 8, 8)
        devices = patch.object(torch.cuda, "device_count", return_value=2)
        devices.start()
        self.addCleanup(devices.stop)

    def decode_job(self):
        with self.api["Pipeline"](self.vae, self.pipe.device) as pipe:
            pipe.decode = lambda x: "decoded"
            pipe.submit(self.p, 0, self.x, Mock())
            return pipe.model

    def test_cache_requires_opt_in_and_matching_source_and_patches(self):
        self.decode_job()
        self.assertFalse(self.api["_cache"])
        self.opts.neo_keep_anima_vae = True
        first = self.decode_job()
        self.assertIs(first, self.decode_job())
        self.vae.patcher.patches_uuid = "new"
        second = self.decode_job()
        self.assertIsNot(first, second)
        self.vae.first_stage_model = type(self.vae.first_stage_model)()
        self.assertIsNot(second, self.decode_job())
        self.opts.neo_keep_anima_vae = False
        self.decode_job()
        self.assertFalse(self.api["_cache"])

    def test_interrupt_drops_cached_model(self):
        self.opts.neo_keep_anima_vae = True
        self.decode_job()
        with self.pipe:
            self.assertIsNotNone(self.pipe.model)
            self.state.interrupted = True
        self.assertFalse(self.api["_cache"])

    def test_eligibility_and_placement(self):
        eligible = self.api["eligible"]
        self.assertTrue(eligible(self.p))
        for obj, key, value in [
            (self.opts, "neo_anima_async_vae", False),
            (self.p, "batch_size", 2),
            (self.p, "n_iter", 1),
            (self.p, "enable_hr", True),
            (self.mm, "VAE_ALWAYS_TILED", True),
            (self.flags, "vae_device", "cuda:0"),
            (self.p, "sd_model", object()),
        ]:
            with patch.object(obj, key, value):
                self.assertFalse(eligible(self.p))
        with patch.object(torch.cuda, "mem_get_info", return_value=(7 * 2**30, 8 * 2**30)):
            self.assertEqual(self.api["choose_device"](self.p), torch.device("cuda:1"))
            self.opts.neo_encoder_free_gib = 8
            self.assertIsNone(self.api["choose_device"](self.p))

    def test_order_snapshots_and_final_drain(self):
        finished = []

        def finish(p, n, image, **kw):
            finished.append((n, p.seeds[0], image, kw["save_samples"]))

        with self.pipe as pipe:
            pipe.decode = lambda x: "decoded"
            pipe.submit(self.p, 0, self.x, finish)
            self.assertFalse(finished)
            self.p.seeds[0] = 91
            pipe.submit(self.p, 1, self.x, finish)
            self.assertEqual(len(finished), 1)
            self.state.interrupted = True
        self.assertEqual(finished, [(0, 90, "decoded", True), (1, 91, "decoded", True)])
        self.assertEqual(self.state.nextjob.call_count, 2)
        self.assertIsNone(pipe.model)

    def test_failure_retries_latent_and_disables_worker(self):
        self.opts.neo_keep_anima_vae = True
        finish = Mock()
        with self.assertLogs("forge-neo-toolkit", level="WARNING"), self.pipe as pipe:
            pipe.decode = Mock(side_effect=RuntimeError("oom"))
            pipe.submit(self.p, 0, self.x, finish)
            pipe.submit(self.p, 1, self.x, finish)
            self.assertTrue(pipe.disabled)
            pipe.decode.assert_called_once()
        self.assertFalse(self.api["_cache"])
        self.assertEqual(finish.call_count, 2)
        self.assertIs(finish.call_args_list[0].args[2], self.x)
        self.assertFalse(finish.call_args_list[0].kwargs["advance"])

    def test_postprocessing_failure_is_not_retried(self):
        finish = Mock(side_effect=ValueError("save"))
        with self.assertRaisesRegex(ValueError, "save"), self.pipe as pipe:
            pipe.decode = lambda x: "decoded"
            pipe.submit(self.p, 0, self.x, finish)
            pipe.flush()
        finish.assert_called_once()
        self.assertIsNone(self.pipe.model)

    def test_vae_independent_minimum_and_selection(self):
        self.opts.neo_encoder_free_gib = 10
        self.opts.neo_vae_free_gib = 3
        self.opts.neo_vae_device = "cuda:1"
        with (patch.object(torch.cuda, "device_count", return_value=3),
              patch.object(torch.cuda, "mem_get_info", side_effect=lambda i: ((i+4)*2**30, 8*2**30))):
            self.assertEqual(self.api["choose_device"](self.p), torch.device("cuda:1"))
            self.p.sd_model.forge_objects.clip.patcher.load_device = torch.device("cuda:1")
            self.assertEqual(self.api["choose_device"](self.p), torch.device("cuda:2"))
            self.opts.neo_gpu_fallback = "Primary"
            self.assertIsNone(self.api["choose_device"](self.p))
