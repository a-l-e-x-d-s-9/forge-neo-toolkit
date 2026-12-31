"""Overlap Forge's speculative conditioning with sampling on a second GPU."""
import logging
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from copy import copy
from functools import wraps
from itertools import chain
from threading import Event
from types import FunctionType, SimpleNamespace

import torch

from neo_krea import krea_sampling
from neo_toolkit_runtime import integer, stats

from backend import memory_management as mm
from backend.args import dynamic_args
from backend.text_processing import emphasis
from modules import patches, processing, script_callbacks, shared

log = logging.getLogger("forge-neo-toolkit")
OPTION = "neo_background_encoding"
PENDING = "_neo_pending_encoding"
CACHE = object()
ACTIVE_GRID = ContextVar("neo_krea_grid", default=None)


def option(p, key, default):
    return (getattr(p, "override_settings", None) or {}).get(key, getattr(shared.opts, key, default))


def supports_groups(p):
    return (option(p, "forge_preset", "") in ("krea", "moss")
            or type(getattr(p, "sd_model", None)).__name__ in ("Krea2", "MOSSImage"))


def limit_group(original):
    @wraps(original)
    def size(p):
        value = original(p)
        if value > 1 and supports_groups(p):
            maximum = integer(shared.opts, "neo_group_limit", 0, 0, 32,
                              override=(getattr(p, "override_settings", None) or {}))
            value = min(maximum or 32, value)
        return value
    return size


def row_draw(original):
    """Set the size before Forge creates groups and copies the per-cell overrides."""
    @wraps(original)
    def draw(p, *args, **kwargs):
        overrides = getattr(p, "override_settings", None)
        width = len(kwargs.get("xs", ()))
        if (not kwargs.get("prepare_cell") or width < 1 or overrides is None
                or "deferred_sampling_group_size" in overrides
                or "x" in (kwargs.get("first_axes_processed"), kwargs.get("second_axes_processed"))
                or not option(p, "neo_match_rows", True) or not supports_groups(p)
                or processing.conditioning_batch.group_size(p) <= 1):
            return original(p, *args, **kwargs)
        limit = integer(shared.opts, "neo_group_limit", 0, 0, 32, override=overrides) or 32
        # For wide rows use equal subgroups where possible.
        size = next((n for n in range(min(width, limit), 1, -1) if width % n == 0), min(width, limit))
        p.override_settings = dict(overrides, deferred_sampling_group_size=size)
        try:
            return original(p, *args, **kwargs)
        finally:
            p.override_settings = overrides
    draw._neo_with_renderer = lambda render: row_draw(render(original))
    return draw


def install_plot(*args):
    from pathlib import Path
    from modules import scripts

    for data in scripts.scripts_data:
        if Path(data.path).name != "xyz_grid.py":
            continue
        plot = data.module
        if not hasattr(plot, "draw_xyz_grid") or patches.original(__file__, plot, "draw_xyz_grid") is not None:
            continue
        patches.patch(__file__, plot, "draw_xyz_grid", row_draw(plot.draw_xyz_grid))
        script_callbacks.on_script_unloaded(
            lambda plot=plot: patches.undo(__file__, plot, "draw_xyz_grid"))


def grid_groups(original):
    """Keep just one bounded cache within a single call to grouped_jobs."""
    @wraps(original)
    def grouped(*args, **kwargs):
        previous = None
        for entry, group in original(*args, **kwargs):
            if group is not None and group is not previous:
                if previous is not None and getattr(previous, "_neo_encoder", None) is not None:
                    group._neo_row = (previous._neo_encoder, previous.context, previous.cache,
                                      previous.remaining, getattr(previous, "_neo_has_cache", False))
            previous = group
            yield entry, group
    return grouped


def grid_encoder(group, p, patcher):
    if type(p.sd_model).__name__ != "Krea2":
        return
    if not getattr(shared.opts, "neo_grid_text", True):
        reason = "Disabled"
    elif patcher is None:
        reason = "Requires compatible background encoding"
    elif (patcher is not p.sd_model.forge_objects_original.clip.patcher
          or patcher.patches or patcher.object_patches or patcher.weight_wrapper_patches):
        reason = "Text encoder changed or has patches"
    elif set(p.extra_network_data or {}) - {"lora"}:
        reason = "Additional networks may change the prompt"
    else:
        reason = None
    if reason:
        stats.note("Grid reuse", reason)
        vars(group).pop("_neo_row", None)
        return
    stats.note("Grid reuse", "Waiting for matching prompts")
    group._neo_encoder = patcher


def inherit_grid_cache(group):
    prior = vars(group).pop("_neo_row", None)
    if prior is None:
        return
    encoder, context, cache, remaining, background = prior
    current = group.context
    # Forge includes the diffusion LoRA hash and network arguments at offsets
    # 1 and 2. Only ignore those fields for the same untouched text encoder.
    if (encoder is getattr(group, "_neo_encoder", None) and context and current
            and len(context) == len(current) == 11 and context[0] == current[0]
            and context[3:] == current[3:] and not group.cache and 0 < remaining <= group.remaining):
        group.cache, group.remaining = cache, remaining
        group._neo_has_cache = background
        group._neo_inherited_keys = set(cache)


ACTIVE_FUSION = ContextVar("neo_krea_fusion", default=None)


def krea_step_cache(original):
    """Reuse Krea's text-only layers within one txt2img sampling call."""
    @wraps(original)
    def sample(p, *args, **kwargs):
        model = p.sd_model
        if (type(model).__name__ != "Krea2" or not option(p, "neo_krea_step_cache", True)
                or p.enable_hr or p.refiner_checkpoint_info or model.ref_latents
                or model.ini_latent is not None or set(p.extra_network_data or {}) - {"lora"}):
            return original(p, *args, **kwargs)

        kmodel = model.forge_objects.unet.model
        dit = getattr(kmodel, "diffusion_model", None)
        fusion = getattr(dit, "txtfusion", None)
        mlp = getattr(dit, "txtmlp", None)
        if (type(dit).__name__ != "SingleStreamDiT" or type(fusion).__name__ != "TextFusionTransformer"
                or type(mlp) is not torch.nn.Sequential
                or any("forward" in vars(m) or m._forward_hooks or m._forward_pre_hooks
                       for root in (fusion, mlp) for m in root.modules())):
            return original(p, *args, **kwargs)

        # Forge builds fresh concatenated tensors each step. Object identity or
        # a CUDA address cannot establish equality across denoiser calls.
        fuse, project = fusion.forward, mlp.forward
        source = fused = projected = signature = None
        owner = object()

        def cached_fusion(x, mask=None, transformer_options=None):
            nonlocal source, fused, projected, signature
            options = transformer_options if transformer_options is not None else {}
            patcher = model.forge_objects.unet
            if (ACTIVE_FUSION.get() is not owner or torch.is_grad_enabled() or mask is not None
                    or dynamic_args.ref_latents or patcher.model is not kmodel or kmodel.model_lowvram
                    or patcher.object_patches or patcher.weight_wrapper_patches
                    or options.get("optimized_attention_override") or options.get("patches")
                    or x.ndim != 4 or x.numel() * x.element_size() > 64 * 1024**2):
                source = fused = projected = signature = None
                return fuse(x, mask=mask, transformer_options=options)

            key = (patcher.patches_uuid, kmodel.current_weight_patches_uuid,
                   x.device, x.dtype, x.shape, x.stride(), torch.is_autocast_enabled())
            if signature == key and projected is not None and torch.equal(source, x):
                return fused

            # TextFusionBlock uses in-place residuals. Snapshot before fusion.
            source = fused = projected = signature = None
            source = x.detach().clone()
            fused = fuse(x, mask=mask, transformer_options=options)
            signature = key
            return fused

        def cached_projection(x):
            nonlocal projected
            # SingleStreamDiT feeds txtfusion straight into txtmlp. Keep this
            # identity check local to that pair, never to the sampler input.
            if x is not fused or ACTIVE_FUSION.get() is not owner:
                return project(x)
            if projected is None:
                projected = project(x)
                stats.add("Krea text computations")
            else:
                stats.add("Krea step cache hits")
            return projected

        token = ACTIVE_FUSION.set(owner)
        try:
            fusion.forward = cached_fusion
            mlp.forward = cached_projection
            return original(p, *args, **kwargs)
        finally:
            # Restore class dispatch even on interruption, OOM or sampler errors.
            for module, wrapper in ((fusion, cached_fusion), (mlp, cached_projection)):
                if vars(module).get("forward") is wrapper:
                    del module.forward
            source = fused = projected = signature = None
            ACTIVE_FUSION.reset(token)
    return sample


def grid_sampling(original):
    @wraps(original)
    def sample(p, *args, **kwargs):
        if not (getattr(p, "is_xyz_pass", False) and type(p.sd_model).__name__ == "Krea2"
                and getattr(shared.opts, "neo_grid_resident", True)
                and shared.opts.forge_unet_storage_dtype == "float8-e4m3fn"
                and not p.enable_hr and not p.refiner_checkpoint_info
                and set(p.extra_network_data or {}) == {"lora"}):
            return original(p, *args, **kwargs)
        token = ACTIVE_GRID.set(p.sd_model.forge_objects.unet.model)
        try:
            return original(p, *args, **kwargs)
        finally:
            ACTIVE_GRID.reset(token)
    return sample


def resident_load(original):
    @wraps(original)
    def load(patcher, device_to, extra_memory=0, force_patch_weights=False):
        model = ACTIVE_GRID.get()
        if (model is not None and model is patcher.model and device_to.type == "cuda"
                and device_to == patcher.load_device and not force_patch_weights and extra_memory > 0
                and next(model.parameters()).device == device_to
                and not model.model_lowvram and model.current_weight_patches_uuid is not None
                and model.current_weight_patches_uuid != patcher.patches_uuid
                and patcher.loaded_size() == patcher.model_size()
                and patcher.patches and patcher.backup.keys() == patcher.patches.keys()
                and not patcher.weight_wrapper_patches and not patcher.object_patches
                and not patcher.object_patches_backup and not patcher.weight_inplace_update
                and not patcher.pinned and patcher.offload_device.type == "cpu"):
            # Restore the original patched tensors from Forge's CPU backup.
            # None leaves all other layers where they are. The native loader
            # will reapply the new LoRAs and handle failures as usual.
            stats.add("Resident layer transitions")
            extra_memory += patcher.loaded_size()
            patcher.unpatch_model(None, unpatch_weights=True)
        return original(patcher, device_to, extra_memory, force_patch_weights=force_patch_weights)
    return load


def split_encoder(p):
    if not isinstance(p, processing.StableDiffusionProcessingTxt2Img):
        return None
    if not getattr(shared.opts, OPTION, True) or p.enable_hr or p.is_hr_pass or p.refiner_checkpoint_info:
        return None
    model = p.sd_model
    kind = type(model).__name__
    if kind == "Krea2":
        if shared.opts.krea2_do_reference:
            return None
    elif kind == "MOSSImage":
        if shared.opts.moss_do_reference != "Disable":
            return None
    else:
        return None
    objects = model.forge_objects
    enc = objects.clip.patcher.load_device
    unet = objects.unet.load_device
    if enc.type == unet.type == "cuda" and enc != unet:
        return objects.clip.patcher
    return None


def preview_jobs(upcoming):
    """Expand predictable templates on copies only. Never run ordinary script hooks."""
    for source, index in upcoming:
        if getattr(source, "is_xyz_pass", False) and source.scripts is not None:
            scripts = source.scripts
            hooks = [s for s in scripts.ordered_scripts("process")
                     if callable(getattr(s, "preview_prompt_prefetch", None))]
            if hooks:
                source = copy(source)
                source.extra_generation_params = source.extra_generation_params.copy()
                source.setup_prompts()
                for script in hooks:
                    args = source.script_args[script.args_from:script.args_to]
                    if script.preview_prompt_prefetch(source, *args) is False:
                        return
                # Native grouping calls setup_prompts again on a fresh copy.
                source.prompt, source.negative_prompt = source.all_prompts, source.all_negative_prompts
                source.styles = []
        yield source, index


def isolated_qwen_call(engine):
    """Give only the supported text-only engines a worker-local metadata sink."""
    cls = type(engine)
    if (cls.__module__, cls.__name__) not in {
        ("backend.text_processing.krea2_engine", "Qwen3VL4BEngine"),
        ("backend.text_processing.moss_image_engine", "Qwen359BEngine"),
    }:
        return None
    call = cls.__call__
    if not isinstance(call, FunctionType) or call.__globals__.get("dynamic_args") is not dynamic_args:
        return None
    # These engines tokenize the literal text with weights disabled. Reuse
    # their exact implementation without rebinding globals on the live model.
    metadata = {}
    local = SimpleNamespace(last_extra_generation_params=metadata)
    private = FunctionType(call.__code__, {**call.__globals__, "dynamic_args": local},
                           call.__name__, call.__defaults__, call.__closure__)
    private.__kwdefaults__ = call.__kwdefaults__

    def encode_weighted(lines):
        metadata.clear()
        values = private(engine, lines)
        if metadata != {"Emphasis": "None"}:
            raise RuntimeError("Unexpected Qwen emphasis metadata")
        return values, metadata.copy()

    return encode_weighted


def refill(group, p, high, end):
    """Preview a group at a time. Count future iterations, not unique strings."""
    # Forge bypasses ConditioningBatch on a final singleton.
    last = p.n_iter - 1 - int(p.n_iter % high == 1)
    percent = integer(shared.opts, "neo_refill_percent", 33, 0, 90)
    threshold = high // 3 if percent == 33 else high * percent // 100
    if end >= last or end - p.iteration > threshold:
        return None
    start = max(end, p.iteration) + 1
    stop = min(last, p.iteration + high)

    def upcoming():
        for index in range(start, stop + 1):
            group._neo_index = index
            yield p, index
            group._neo_end = index
    return upcoming()


def setup_wrapper(original):
    @wraps(original)
    def setup(group, p):
        setattr(p, PENDING, None)
        fresh = group.upcoming is not None
        if not fresh and not hasattr(group, "_neo_end"):
            return original(group, p)
        patcher = split_encoder(p)
        if fresh and supports_groups(p):
            budget = integer(shared.opts, "neo_cache_mib", 0, 0, 2048)
            if budget and not group.cache:
                group.remaining = budget * 1024**2
        if getattr(p, "is_xyz_pass", False) and fresh:
            group.upcoming = preview_jobs(group.upcoming)
            grid_encoder(group, p, patcher)
        if patcher is None:
            return original(group, p)

        # Only advance within a single txt2img job. Grid and Replay inputs
        # belong to their scripts and must retain their native boundaries.
        previous = vars(p).pop("_neo_window", None) if fresh else None
        multi = getattr(p, "n_iter", 1) > 1
        high = processing.conditioning_batch.group_size(p) if multi else 0
        if fresh and previous and p.iteration and previous[0] == p.iteration and previous[1] == patcher.load_device:
            group._neo_previous = previous[2]
        rolling = (multi and high > 1 and hasattr(p, "all_prompts")
                   and not getattr(p, "is_xyz_pass", False)
                   and getattr(shared.opts, "neo_adaptive_prefetch", True))
        if rolling and fresh:
            # Script-supplied groups can contain unrelated processing objects.
            iterator = iter(group.upcoming)
            first = next(iterator, None)
            group.upcoming = chain((first,), iterator) if first is not None else iterator
            rolling = first is not None and first[0] is p and first[1] == p.iteration + 1
        if rolling:
            prior = getattr(group, "_neo_previous", group)
            end = getattr(prior, "_neo_end", p.iteration)
            if prior is not group and prior.remaining < group.remaining // 2:
                end = p.iteration
            group._neo_end = end
            group.upcoming = refill(group, p, high, end)
            if not fresh and group.upcoming is None:
                return original(group, p)

        pending = {}
        weighted_call = isolated_qwen_call(p.sd_model.text_processing_engine_qwen)
        group._neo_weighted = weighted_call is not None
        group._neo_requests = pending
        try:
            result = original(group, p)
        finally:
            del group._neo_requests, group._neo_weighted
            vars(group).pop("_neo_previous", None)
            vars(group).pop("_neo_index", None)
        if multi and group.context is not None:
            following = (p.iteration // high + 1) * high
            if following + 1 < p.n_iter:
                p._neo_window = (following, patcher.load_device, group)
        if pending:
            setattr(p, PENDING, (p.iteration, group, patcher, pending, weighted_call))
        return result
    return setup


def conditioning_wrapper(original):
    @wraps(original)
    def conditioning(group, texts):
        inherit_grid_cache(group)
        requests = getattr(group, "_neo_requests", None)
        if requests is None and not getattr(group, "_neo_has_cache", False):
            return original(group, texts)
        # Forge has validated the patch UUID, networks and conditioning
        # options by now. Leave at least half the budget for new prompts.
        previous = vars(group).pop("_neo_previous", None)
        if (previous is not None and previous.context == group.context
                and not group.cache and previous.remaining >= group.remaining // 2):
            group.cache = previous.cache
            group.remaining = previous.remaining
            group._neo_has_cache = getattr(previous, "_neo_has_cache", False)
        params = dynamic_args.last_extra_generation_params
        key = (tuple(texts), texts.is_negative_prompt, texts.width, texts.height,
               texts.distilled_cfg_scale, tuple(params.items()))
        if not group.preparing:
            cached_key = key if key in group.cache else (CACHE, key)
            if cached_key in group.cache:
                stats.add("Prompt cache hits")
                if cached_key in getattr(group, "_neo_inherited_keys", ()):
                    stats.add("Cross-row cache hits")
        if key in group.cache:
            return original(group, texts)
        cached = group.cache.get((CACHE, key))
        if cached is not None:
            tensors, metadata = cached
            params.update(metadata)
            return [value if group.preparing else value.to(device, copy=True) for value, device in tensors]
        if requests is None or not group.preparing or not group.remaining:
            return original(group, texts)
        weighted = any(emphasis.uses_emphasis(line) for line in texts)
        if weighted:
            if not getattr(group, "_neo_weighted", False):
                return original(group, texts)
            # Match Forge's preview state for subsequent AND components.
            # Forge discards this state when previewing ends.
            params["Emphasis"] = "None"
        requests.setdefault(key, (tuple(texts), weighted, getattr(group, "_neo_index", None)))
        # The preview parser only indexes these values. Its temporary c/uc
        # objects are discarded by Forge and never passed to sampling.
        return [None] * len(texts)
    return conditioning


def encode(group, engine, device, pending, weighted_call, pause):
    state = shared.state
    with torch.cuda.device(device), torch.inference_mode():
        for position, (key, (lines, weighted, index)) in enumerate(pending.items()):
            # Yield only between complete requests. Reparse the unconsumed
            # window next pass, hitting the cache for finished components.
            if position and index is not None and pause.is_set():
                group._neo_end = index - 1
                break
            if state.interrupted or state.stopping_generation or state.skipped or not group.remaining:
                break
            with stats.timer("Background encoding"):
                values, metadata = weighted_call(lines) if weighted else (engine(lines), {})
            stats.add("Prompts encoded in background", len(lines))
            if len(values) != len(lines):
                continue
            size = sum(t.numel() * t.element_size() for t in values)
            if size > group.remaining:
                break
            # Share Forge's byte budget and lifetime, but avoid depending on
            # the internal format used to store native conditioning trees.
            tensors = [(t.to("cpu", copy=True), t.device) for t in values]
            group.cache[CACHE, key] = (tensors, metadata)
            group.remaining -= size
            group._neo_has_cache = True


def sample_wrapper(original):
    @wraps(original)
    def sample(p, *args, **kwargs):
        if p.iteration and getattr(shared.opts, "neo_limit_latent_history", False):
            history = getattr(p, "latents_after_sampling", None)
            if isinstance(history, list):
                history.clear()
        task = vars(p).pop(PENDING, None)
        if not task or task[0] != p.iteration:
            return original(p, *args, **kwargs)
        _, group, patcher, pending, weighted_call = task
        if split_encoder(p) is not patcher:
            return original(p, *args, **kwargs)
        try:
            # Model loading changes shared state and must finish before sampling.
            mm.load_model_gpu(patcher)
        except Exception:
            log.warning("Could not prepare secondary encoder", exc_info=True)
            return original(p, *args, **kwargs)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="prompt-prefetch") as pool:
            pause = Event()
            work = pool.submit(encode, group, p.sd_model.text_processing_engine_qwen,
                               patcher.load_device, pending, weighted_call, pause)
            try:
                return original(p, *args, **kwargs)
            finally:
                try:
                    if hasattr(group, "_neo_end"):
                        pause.set()
                    work.result()
                except Exception:
                    log.warning("Background encoding failed, using on-demand encoding", exc_info=True)
    return sample


class HiresText:
    """Reuse raw text features only within one pair of setup calls."""
    preparing = False

    def __init__(self, model):
        self.model = model
        self.cache = {}

    def get_learned_conditioning(self, texts):
        patcher = self.model.forge_objects.clip.patcher
        params = dynamic_args.last_extra_generation_params
        key = (patcher.patches_uuid, self.model.current_lora_hash, tuple(texts),
               texts.is_negative_prompt, tuple(params.items()))
        if key in self.cache:
            stats.add("Hires cache hits")
            tensors, metadata = self.cache[key]
            params.update(metadata)
            return [value.clone() for value in tensors]
        values = self.model.get_learned_conditioning(texts)
        if (len(self.cache) < 2 and isinstance(values, list) and all(torch.is_tensor(t) for t in values)
                and sum(t.nbytes for t in values) <= 64 * 1024**2):
            self.cache[key] = (values, params.copy())
        return values


def hires_wrapper(original):
    @wraps(original)
    def setup(p):
        if (not p.enable_hr or p.is_hr_pass or p.hr_checkpoint_info or p.refiner_checkpoint_info
                or getattr(p, "txt2img_upscale", False)
                or (p.hr_additional_modules and "Use same choices" not in p.hr_additional_modules)
                or p._conditioning_batch is not None or not getattr(shared.opts, "neo_hires_text", True)
                or p.extra_network_data != p.hr_extra_network_data
                or p.prompts != p.hr_prompts or p.negative_prompts != p.hr_negative_prompts):
            return original(p)
        model = p.sd_model
        kind = type(model).__name__
        if not ((kind == "Krea2" and not shared.opts.krea2_do_reference)
                or (kind == "MOSSImage" and shared.opts.moss_do_reference == "Disable")):
            return original(p)
        patcher = model.forge_objects.clip.patcher
        if (patcher.object_patches or patcher.weight_wrapper_patches or model.ref_latents
                or model.ini_latent is not None or dynamic_args.is_referencing or dynamic_args.ref_latents
                or isolated_qwen_call(model.text_processing_engine_qwen) is None):
            return original(p)
        p._conditioning_batch = HiresText(model)
        try:
            return original(p)
        finally:
            p._conditioning_batch = None
    return setup


def install():
    batch = getattr(getattr(processing, "conditioning_batch", None), "ConditioningBatch", None)
    if batch is None:
        return
    hooks = ((batch, "setup_conds", setup_wrapper),
             (batch, "get_learned_conditioning", conditioning_wrapper),
             (processing.StableDiffusionProcessingTxt2Img, "setup_conds", hires_wrapper),
             (processing.StableDiffusionProcessingTxt2Img, "sample", lambda fn: grid_sampling(krea_sampling(krea_step_cache(sample_wrapper(fn)), option))))
    if not all(hasattr(cls, name) for cls, name, _ in hooks):
        return
    if hasattr(processing.conditioning_batch, "grouped_jobs"):
        hooks += ((processing.conditioning_batch, "grouped_jobs", grid_groups),
                  (processing.conditioning_batch, "group_size", limit_group))
        script_callbacks.on_before_ui(install_plot)
        script_callbacks.on_app_started(install_plot)
    try:
        from backend.patcher.base import ModelPatcher
    except ImportError:
        ModelPatcher = None
    if hasattr(ModelPatcher, "partially_load"):
        hooks += ((ModelPatcher, "partially_load", resident_load),)
    for cls, name, wrap in hooks:
        if patches.original(__file__, cls, name) is None:
            patches.patch(__file__, cls, name, wrap(getattr(cls, name)))
            script_callbacks.on_script_unloaded(
                lambda cls=cls, name=name: patches.undo(__file__, cls, name))


install()
