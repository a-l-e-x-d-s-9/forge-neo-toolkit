import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import neo_krea as krea


class EmbedND(torch.nn.Module):
    theta = 1000
    axes_dim = [4, 6, 6]

    def forward(self, ids):
        return ids.clone()


class KreaStepTests(unittest.TestCase):
    def test_positions_require_same_grid_and_sequence(self):
        run = krea._Run(False, False)
        embed = EmbedND()
        ids = torch.zeros(1, 24, 3)
        run.position(embed)
        token = krea._active.set(run)
        try:
            run.grid = ((4, 6), 2)
            first = embed(ids)
            self.assertIs(first, embed(ids))
            run.grid = ((6, 4), 2)
            self.assertIsNot(first, embed(ids))
            self.assertEqual(embed(ids[:, :20]).shape[1], 20)
            self.assertEqual(run.counts["Krea position hits"], 1)
        finally:
            krea._active.reset(token)
            run.close()
        self.assertNotIn("forward", vars(embed))
        self.assertIsNone(run.positions)

    def test_interrupted_sample_restores_instance(self):
        # Use a real module to ensure class dispatch is restored.
        class DiT(torch.nn.Module):
            def forward(self, x):
                return x
        model = NS(forge_objects=NS(unet=NS(model=NS())))
        module = DiT()
        module.pe_embedder, module.blocks = EmbedND(), []
        opts = dict(neo_krea_positions=True, neo_krea_fast_accum=False,
                    neo_krea_fp8_reuse=False, neo_krea_gqa=False)
        with patch.dict("sys.modules", {"backend": NS(attention=None, operations=None),
                                        "backend.args": NS(dynamic_args=None)}):
            with self.assertRaises(InterruptedError), krea.optimize(module, model, opts):
                self.assertIn("forward", vars(module.pe_embedder))
                raise InterruptedError()
        self.assertNotIn("forward", vars(module))
        self.assertNotIn("forward", vars(module.pe_embedder))

    def test_other_models_and_refiners_bypass(self):
        fn = krea.krea_sampling(lambda p: 42, lambda *args: self.fail("unexpected option lookup"))
        self.assertEqual(fn(NS(sd_model=object())), 42)
        p = NS(sd_model=type("Krea2", (), {})(), enable_hr=False, refiner_checkpoint_info="other")
        self.assertEqual(fn(p), 42)

    def test_scaled_input_reuse_respects_scale_and_projection_boundaries(self):
        run = krea._Run(False, True)
        source = torch.randn(1, 4, 8)
        saved = source.clone()
        a, b = torch.tensor(0.2), torch.tensor(0.3)
        layer = NS(layout_type="TensorCoreFP8E4M3Layout", input_scale=a)
        ops = NS(QuantizedTensor=NS(from_float=lambda x, layout, scale: (x / scale, scale)),
                 TensorCoreFP8Layout=NS(get_plain_tensors=lambda x: x))
        first, scale = run.convert(source, layer, ops, True, False)
        self.assertIs(scale, a)
        self.assertIs(run.convert(source, layer, ops, False, False)[0], first)
        layer.input_scale = b
        second, scale = run.convert(source, layer, ops, False, False)
        self.assertIs(scale, b)
        self.assertTrue(torch.equal(second, source.flatten(0, 1) / b))
        self.assertIsNot(run.convert(source.clone(), layer, ops, False, False)[0], second)
        run.convert(source, layer, ops, True, True)
        self.assertIsNone(run.pending)
        self.assertTrue(torch.equal(source, saved))
        self.assertEqual(run.counts["Krea FP8 input reuses"], 1)

    def test_scaled_layer_requires_supported_forge_layout(self):
        layer = type("Linear", (), {"__module__": "backend.operations_mixed_precision"})()
        layer.quant_format = "float8_e4m3fn"
        layer.layout_type = "TensorCoreFP8E4M3Layout"
        layer._full_precision_mm = False
        self.assertTrue(krea._scaled_layer(layer))
        for key, value in (("quant_format", "float8_e5m2"), ("_full_precision_mm", True),
                           ("layout_type", "other"), ("forge_force_cast_weights", True)):
            with patch.object(layer, key, value, create=True):
                self.assertFalse(krea._scaled_layer(layer))
