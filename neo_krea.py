"""Krea 2 inference optimizations local to one Forge txt2img sample."""

import logging
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from types import FunctionType

import torch

from neo_toolkit_runtime import stats

log = logging.getLogger("forge-neo-toolkit")
_active = ContextVar("neo_krea_call", default=None)


def _stock(module):
    return (isinstance(module, torch.nn.Module) and "forward" not in vars(module)
            and not module._forward_hooks and not module._forward_pre_hooks)


def _scaled_layer(layer):
    # Forge creates a distinct MixedPrecisionOps.Linear class for each model.
    return (type(layer).__module__ == "backend.operations_mixed_precision"
            and getattr(layer, "quant_format", None) == "float8_e4m3fn"
            and getattr(layer, "layout_type", None) == "TensorCoreFP8E4M3Layout"
            and not getattr(layer, "_full_precision_mm", True)
            and not getattr(layer, "forge_force_cast_weights", False))


class _Run:
    def __init__(self, fast, reuse):
        self.fast = fast
        self.reuse = reuse
        self.counts = Counter()
        self.installed = []
        self.scales = {}
        self.positions = self.pending = self.grid = None
        self.failed = set()

    def replace(self, module, fn):
        self.installed.append((module, fn))
        module.forward = fn

    def close(self):
        for module, fn in reversed(self.installed):
            if vars(module).get("forward") is fn:
                del module.forward
        self.installed.clear()
        self.positions = self.pending = None
        self.scales.clear()
        for name, count in self.counts.items():
            stats.add(name, count)

    def fallback(self, name, error):
        if name not in self.failed:
            self.failed.add(name)
            log.warning("Krea %s reverted to Forge for this sample (%s)", name, error)
            stats.note("Krea " + name, "Fallback to Forge")

    def position(self, embed):
        original = embed.forward

        def run(ids):
            if _active.get() is not self or self.grid is None:
                return original(ids)
            # In plain SingleStreamDiT, ids are zeros for text followed by a
            # raster. Equal token counts alone cannot distinguish portrait/landscape.
            key = (self.grid, ids.shape, ids.device, ids.dtype, embed.theta,
                   tuple(embed.axes_dim), torch.is_autocast_enabled())
            if self.positions is not None and self.positions[0] == key:
                self.counts["Krea position hits"] += 1
                return self.positions[1]
            self.positions = None
            values = original(ids)
            self.positions = (key, values)
            return values

        self.replace(embed, run)

    def attention(self, module, backend):
        # Rebind just the two global calls in this instance's original method.
        # Keep Forge's projections, normalization, RoPE and gating intact.
        original = module.forward
        fn = original.__func__
        if not {"repeat_kv_for_gqa", "attention_function"}.issubset(fn.__code__.co_names):
            return
        repeat = fn.__globals__["repeat_kv_for_gqa"]
        attention = fn.__globals__["attention_function"]
        if attention is not backend.attention_sage:
            return

        def grouped(q, k, v, heads, **kwargs):
            if (q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
                    and k.shape[1] == v.shape[1] and heads % k.shape[1] == 0
                    and q.shape[-1] <= 128 and kwargs.get("skip_reshape")
                    and kwargs.get("mask") is None and "GQA" not in self.failed):
                try:
                    out = backend.sageattn(q, k, v, tensor_layout="HND", is_causal=False)
                    self.counts["Krea native GQA calls"] += 1
                    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)
                except torch.cuda.OutOfMemoryError:
                    raise
                except (RuntimeError, ValueError, TypeError, AssertionError, NotImplementedError) as error:
                    self.fallback("GQA", error)
            k, v = repeat(k, v, heads, 1)
            return attention(q, k, v, heads, **kwargs)

        namespace = dict(fn.__globals__, attention_function=grouped,
                         repeat_kv_for_gqa=lambda k, v, heads, head_dim: (k, v))
        compact = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
        compact.__kwdefaults__ = fn.__kwdefaults__

        def run(*args, **kwargs):
            if _active.get() is self and "GQA" not in self.failed:
                return compact(module, *args, **kwargs)
            return original(*args, **kwargs)

        self.replace(module, run)

    def convert(self, x, layer, ops, first, last):
        # Reuse only within the adjacent projections of one block. Different
        # static input scales must never share an FP8 conversion.
        scale = getattr(layer, "input_scale", None) if ops else None
        cached = self.pending
        self.pending = None
        if not first and cached is not None and cached[0] is x and cached[1] is scale:
            data, scale_a = cached[2:]
            self.counts["Krea FP8 input reuses"] += 1
        else:
            flat = x.reshape(-1, x.shape[-1])
            if ops:
                # Match MixedPrecisionOps, including Forge's default when no
                # input scale was stored. Do not clamp or mutate its input.
                if scale is not None and scale.device != x.device:
                    scale = scale.to(x.device)
                activation = ops.QuantizedTensor.from_float(flat, layer.layout_type, scale=scale)
                data, scale_a = ops.TensorCoreFP8Layout.get_plain_tensors(activation)
                data = data.contiguous()
            else:
                data = flat.clamp_(-448, 448).to(torch.float8_e4m3fn).contiguous()
                if x.device not in self.scales:
                    self.scales[x.device] = torch.ones((), dtype=torch.float32, device=x.device)
                scale_a = self.scales[x.device]
        if self.reuse and not last:
            self.pending = (x, scale, data, scale_a)
        return data, scale_a

    def projection(self, layer, first, last, ops=None):
        original = layer.forward

        def run(x):
            if (_active.get() is not self or "FP8" in self.failed or layer.weight_function
                    or layer.bias_function or layer.bias is not None or not x.is_cuda
                    or layer.weight.device != x.device or x.requires_grad
                    or x.dtype not in (torch.float16, torch.bfloat16) or x.ndim != 3):
                return original(x)
            if ops:
                if (not _scaled_layer(layer) or isinstance(x, ops.QuantizedTensor)
                        or not isinstance(layer.weight, ops.QuantizedTensor)):
                    return original(x)
                # Read the current LoRA-patched weight and its own scale every call.
                weight, scale_b = ops.TensorCoreFP8Layout.get_plain_tensors(layer.weight)
                if (not torch.is_tensor(scale_b) or scale_b.device != x.device
                        or scale_b.numel() != 1 or weight.dtype != torch.float8_e4m3fn):
                    return original(x)
            else:
                weight = layer.weight
                if weight.dtype != torch.float8_e4m3fn:
                    return original(x)
            try:
                converted, scale_a = self.convert(x, layer, ops, first, last)
                out = torch._scaled_mm(converted, weight.t(), scale_a=scale_a,
                                       scale_b=scale_b if ops else scale_a,
                                       out_dtype=x.dtype, use_fast_accum=self.fast)
                if isinstance(out, tuple):
                    out = out[0]
                if self.fast:
                    self.counts["Krea fast FP8 calls"] += 1
                return out.view(*x.shape[:-1], layer.weight.shape[0])
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, ValueError, TypeError) as error:
                self.pending = None
                self.fallback("FP8", error)
            return original(x)

        self.replace(layer, run)


@contextmanager
def optimize(dit, model, options):
    from backend import attention, operations
    from backend.args import dynamic_args

    gqa = (options["neo_krea_gqa"] and getattr(attention, "sageattn", None) is not None
           and not getattr(attention, "IS_SAGE_1", True) and not getattr(attention, "IS_SAGE_3", False))
    run = _Run(options["neo_krea_fast_accum"], options["neo_krea_fp8_reuse"])
    fp8 = getattr(getattr(operations, "ForgeOperationsFP8", None), "Linear", None)
    scaled = (getattr(getattr(operations, "args", None), "fast_fp8", False)
              and hasattr(getattr(operations, "TensorCoreFP8Layout", None), "get_plain_tensors")
              and hasattr(getattr(operations, "QuantizedTensor", None), "from_float"))
    kmodel = model.forge_objects.unet.model
    original = dit.forward

    def forward(x, *args, **kwargs):
        opts = kwargs.get("transformer_options", args[3] if len(args) > 3 else {})
        patcher = model.forge_objects.unet
        enabled = (not torch.is_grad_enabled() and x.is_cuda and not dynamic_args.ref_latents
                   and patcher.model is kmodel and not kmodel.model_lowvram
                   and not patcher.object_patches and not patcher.weight_wrapper_patches
                   and not opts.get("optimized_attention_override") and not opts.get("patches"))
        token = _active.set(run if enabled else None)
        try:
            run.grid = (x.shape[-2:], dit.patch)
            return original(x, *args, **kwargs)
        finally:
            run.pending = run.grid = None
            _active.reset(token)

    try:
        if options["neo_krea_positions"] and _stock(dit.pe_embedder) and type(dit.pe_embedder).__name__ == "EmbedND":
            run.position(dit.pe_embedder)
        for block in dit.blocks:
            a, m = block.attn, block.mlp
            stock_attention = _stock(a)
            if (gqa and stock_attention and type(a).__module__ == "backend.nn.krea"
                    and a.kvheads < a.heads and hasattr(a.forward, "__func__")):
                run.attention(a, attention)
            if ((fp8 or scaled) and hasattr(torch, "_scaled_mm") and (run.fast or run.reuse)
                    and stock_attention and _stock(m) and type(a).__name__ == "Attention"
                    and type(m).__name__ == "SwiGLU"):
                for group in ((a.wq, a.wk, a.wv, a.gate), (m.gate, m.up), (a.wo,), (m.down,)):
                    if len(group) == 1 and not run.fast:
                        continue
                    if not all(_stock(layer) for layer in group):
                        continue
                    if all(type(layer) is fp8 for layer in group):
                        ops = None
                    elif scaled and all(_scaled_layer(layer) for layer in group):
                        ops = operations
                    else:
                        continue
                    for layer in group:
                        run.projection(layer, layer is group[0], layer is group[-1], ops)
        if run.installed:
            run.replace(dit, forward)
        yield
    finally:
        run.close()


def krea_sampling(original, option):
    @wraps(original)
    def sample(p, *args, **kwargs):
        model = p.sd_model
        if (type(model).__name__ != "Krea2" or p.enable_hr or p.refiner_checkpoint_info
                or model.ref_latents or model.ini_latent is not None):
            return original(p, *args, **kwargs)
        dit = getattr(model.forge_objects.unet.model, "diffusion_model", None)
        settings = {name: option(p, name, True) for name in (
            "neo_krea_gqa", "neo_krea_fast_accum", "neo_krea_fp8_reuse", "neo_krea_positions")}
        if (not any(settings.values()) or type(dit).__name__ != "SingleStreamDiT"
                or not _stock(dit) or type(dit).__module__ != "backend.nn.krea"
                or not hasattr(dit, "pe_embedder") or not hasattr(dit, "blocks")
                or any(type(block).__name__ != "SingleStreamBlock" for block in dit.blocks)):
            return original(p, *args, **kwargs)
        with optimize(dit, model, settings):
            return original(p, *args, **kwargs)
    return sample
