import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.primary, self.secondary = (torch.device("cuda", n) for n in (0, 1))
        self.flags = NS(text_enc_device=None, cpu_text_enc=False, gpu_only=False)
        self.mm = Mock(
            current_loaded_models=[], vram_state=0, VRAMState=NS(NORMAL_VRAM=0)
        )
        self.mm.minimum_inference_memory.return_value = 1024**3
        self.mm.get_free_memory.return_value = 7 * 1024**3
        self.mm.get_torch_device.return_value = self.primary
        self.opts = NS(
            add_option=Mock(),
            forge_optimize_text_encoder_device=True,
            neo_encoder_free_gib=6,
            neo_encoder_large_moss=True,
        )
        modules = NS(
            shared=NS(opts=self.opts, OptionInfo=Mock()),
            patches=Mock(),
            processing=NS(),
            script_callbacks=Mock(),
        )
        with patch.dict(
            "sys.modules",
            {
                "modules": modules,
                "backend": NS(args=NS(args=self.flags), memory_management=self.mm),
            },
        ):
            self.api = runpy.run_path(
                str(Path(__file__).parents[1] / "scripts" / "neo_encoder.py")
            )
        self.te = Mock(load_device=self.primary)
        self.te.model_size.return_value = 8 * 1024**3
        self.te.is_clone.side_effect = lambda other: other is self.te
        self.layer = NS(quant_format="int8_tensorwise")
        net = NS(
            storage_dtype=torch.bfloat16,
            diffusion_model=NS(modules=lambda: [self.layer]),
        )
        objects = NS(clip=NS(patcher=self.te), unet=NS(model=net))
        model = type("MOSSImage", (), {})()
        model.forge_objects_original = model.forge_objects = (
            model.forge_objects_after_applying_lora
        ) = objects
        self.p = NS(sd_model=model, width=1024, height=1536, clear_prompt_cache=Mock())

    def place(self):
        with (
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.cuda, "get_device_name", return_value="test"),
        ):
            self.api["place_encoder"](self.p)
        return self.te.load_device

    def test_resolution_change_unloads_only_resident_encoder(self):
        self.assertEqual(self.place(), self.secondary)
        loaded = Mock(model=self.te, device=self.secondary)
        loaded.model_loaded_memory.return_value = 5 * 1024**3
        other = Mock(device=self.primary)
        self.mm.current_loaded_models = [other, loaded]
        self.mm.get_free_memory.return_value = 2 * 1024**3
        self.assertEqual(self.place(), self.secondary)
        loaded.model_unload.assert_not_called()
        self.p.width = 640
        self.assertEqual(self.place(), self.primary)
        loaded.model_unload.assert_called_once()
        self.assertEqual(self.mm.current_loaded_models, [other])
        self.assertEqual(self.p.clear_prompt_cache.call_count, 2)

    def test_bf16_and_explicit_flags(self):
        self.layer.quant_format = None
        self.p.width = 640
        self.flags.text_enc_device = "cuda:0"
        self.assertEqual(self.place(), self.primary)
        self.flags.text_enc_device = None
        self.assertEqual(self.place(), self.secondary)
        self.opts.forge_optimize_text_encoder_device = False
        self.assertEqual(self.place(), self.primary)

    def test_unavailable_gpu_and_user_choice(self):
        self.mm.get_free_memory.return_value = 5 * 1024**3
        self.assertEqual(self.place(), self.primary)
        self.mm.get_free_memory.side_effect = RuntimeError("GPU unavailable")
        with self.assertLogs("forge-neo-toolkit", level="WARNING"):
            self.assertEqual(self.place(), self.primary)
        self.mm.get_free_memory.side_effect = None
        self.mm.get_free_memory.return_value = 8 * 1024**3
        self.opts.neo_encoder_large_moss = False
        self.assertEqual(self.place(), self.primary)

    def test_unknown_format_and_model(self):
        self.layer.quant_format = "other"
        self.assertEqual(self.place(), self.primary)
        self.p.sd_model = NS()
        self.assertEqual(self.place(), self.primary)

    def test_model_policy_and_threshold(self):
        self.p.width = 640
        self.opts.neo_moss_min_pixels = 0
        self.assertEqual(self.place(), self.secondary)
        self.opts.neo_encoder_device = "Primary"
        self.assertEqual(self.place(), self.primary)
        self.opts.neo_encoder_device = "Automatic"
        self.p.sd_model.text_processing_engine_qwen = NS(text_encoder=NS(transformer=NS()))
        for kind, option in [("MOSS BF16", "neo_encoder_bf16_moss"), ("Krea 2", "neo_encoder_krea")]:
            self.p.sd_model._neo_encoder_kind = kind
            setattr(self.opts, option, False)
            self.assertEqual(self.place(), self.primary)
            setattr(self.opts, option, True)
            self.assertEqual(self.place(), self.secondary)
            setattr(self.opts, option, False)
            self.assertEqual(self.place(), self.primary)

    def test_unavailable_selected_device(self):
        self.opts.neo_encoder_device = "cuda:3"
        self.opts.neo_gpu_fallback = "Primary"
        self.assertEqual(self.place(), self.primary)
        self.opts.neo_gpu_fallback = "Automatic"
        self.assertEqual(self.place(), self.secondary)
        self.opts.neo_secondary_reserve_gib = 2
        self.assertEqual(self.place(), self.primary)
