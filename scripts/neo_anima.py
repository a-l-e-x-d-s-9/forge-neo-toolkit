"""One pending Anima decode per job. Only the private FP16 decoder runs off-thread."""

import logging
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from functools import wraps
from weakref import WeakKeyDictionary

import torch

from neo_toolkit_runtime import integer, select_gpu, stats

from backend import args, memory_management as mm
from modules import patches, processing, script_callbacks, shared

log = logging.getLogger("forge-neo-toolkit")
OPTION = "neo_anima_async_vae"
GIB = 1024**3
# Forge serializes generation. A worker owns its decoder exclusively until shutdown.
_cache = WeakKeyDictionary()


def reuse_enabled():
    return getattr(shared.opts, OPTION, False) and getattr(shared.opts, "neo_keep_anima_vae", False)


def decoder_key(vae, device):
    return device, getattr(vae.patcher, "patches_uuid", None)


def eligible(p):
    flags = args.args
    return (
        getattr(shared.opts, OPTION, False)
        and isinstance(p, processing.StableDiffusionProcessingTxt2Img)
        and p.n_iter > 1
        and p.batch_size == 1
        and not (
            p.enable_hr
            or p.is_hr_pass
            or p.refiner_checkpoint_info
            or p.tiling
            or getattr(p, "is_xyz_pass", False)
            or getattr(p, "txt2img_upscale", False)
            or getattr(p, "restore_faces", False)
        )
        and type(p.sd_model).__name__ == "Anima"
        and not (
            args.dynamic_args.wan or args.dynamic_args.is_referencing or args.dynamic_args.ref_latents
        )
        and not (p.sd_model.ref_latents or p.sd_model.ini_latent is not None)
        and shared.opts.sd_vae_decode_method == "Full"
        and not (mm.VAE_ALWAYS_TILED or flags.cpu_vae or flags.gpu_only or flags.vae_device is not None)
        and not (getattr(flags, "fp32_vae", False) or getattr(flags, "bf16_vae", False))
        and torch.cuda.device_count() > 1
    )


def choose_device(p):
    # Nested generation from a postprocessor can replace the active model.
    if p.scripts is not None:
        for script in p.scripts.ordered_scripts("postprocess_image"):
            enabled = getattr(script, "is_ad_enabled", None)
            if callable(enabled) and enabled(*p.script_args[script.args_from : script.args_to]):
                stats.note("Anima decoder", "An image postprocessor can start nested generation")
                return None
    objects = p.sd_model.forge_objects
    primary = objects.unet.load_device
    vae = objects.vae
    if (
        primary.type != "cuda"
        or vae.device != primary
        or vae.patcher.object_patches
        or vae.patcher.weight_wrapper_patches
        or vae.patcher.patches
        or type(vae.first_stage_model).__name__ != "WanVAE"
    ):
        stats.note("Anima decoder", "Requires an unpatched Wan VAE on the primary CUDA device")
        return None
    required = max(
        (integer(shared.opts, "neo_vae_free_gib", 0, 0, 128)
         or integer(shared.opts, "neo_encoder_free_gib", 6, 1, 128)) * GIB,
        GIB
        + vae.memory_used_decode(
            (1, vae.latent_channels, 1, p.height // 8, p.width // 8), torch.float16
        ),
    )
    device, reason = select_gpu(
        shared.opts, "neo_vae_device", {primary, objects.clip.patcher.load_device},
        required, lambda gpu: torch.cuda.mem_get_info(gpu.index)[0],
    )
    stats.note("Anima decoder", f"{device} · {reason}" if device else reason)
    return device


class Pipeline:
    def __init__(self, vae, device):
        self.device = device
        self.vae = vae
        self.pool = self.pending = self.model = None
        self.disabled = False

    def __enter__(self):
        self.source = self.vae.first_stage_model
        self.key = decoder_key(self.vae, self.device)
        cached = _cache.pop(self.source, None) if reuse_enabled() else None
        _cache.clear()
        if cached and cached[0] == self.key:
            self.model = cached[1]
            stats.add("Decoder reuses")
        return self

    def __exit__(self, exc_type, exc, tb):
        clean = False
        try:
            self.flush()
            clean = exc_type is None
        except Exception:
            if exc is None:
                raise
            log.exception("Failed to finish a pending Anima image during cleanup")
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            if (
                clean and not self.disabled and self.model is not None and reuse_enabled()
                and not shared.state.interrupted and not shared.state.skipped
                and self.source is self.vae.first_stage_model
                and self.key == decoder_key(self.vae, self.device)
            ):
                _cache.clear()
                _cache[self.source] = (self.key, self.model)
            self.model = None

    def decode(self, latent):
        with stats.timer("VAE decode"), torch.inference_mode(), torch.cuda.device(self.device):
            z = self.model.process_out(latent)
            pixels = self.model.decode(z.to(self.device, dtype=torch.float16))
            pixels = pixels.to("cpu", dtype=torch.float32, copy=True)
            if (
                pixels.shape != (1, 3, 1, latent.shape[-2] * 8, latent.shape[-1] * 8)
                or not torch.isfinite(pixels).all()
            ):
                raise ValueError("Invalid Anima VAE output")
            pixels = self.vae.process_output(pixels)
            pixels = pixels.movedim(1, 2).mul_(2).sub_(1).to(latent.dtype)
            return processing.DecodedSamples(pixels)

    def flush(self):
        if self.pending is None:
            return
        future, p, n, latent, finish, save = self.pending
        self.pending = None
        try:
            result = future.result()
        except Exception:
            self.disabled = True
            stats.note("Anima decoder", "Fell back to standard decoding")
            self.model = None
            log.warning("Anima VAE failed, retrying on the primary GPU", exc_info=True)
            result = latent
        # Only the generation thread runs Forge callbacks and saves images.
        finish(p, n, result, advance=False, save_samples=save)

    def submit(self, p, n, latent, finish):
        self.flush()
        if (
            self.disabled
            or not eligible(p)
            or p.sd_model.forge_objects.vae.first_stage_model is not self.vae.first_stage_model
            or not torch.is_tensor(latent)
            or latent.ndim != 5
            or latent.shape[0] != 1
            or latent.shape[2] != 1
            or getattr(latent, "already_decoded", False)
            or shared.state.interrupted
            or shared.state.skipped
        ):
            self.disabled = True
            stats.note("Anima decoder", "Fell back to standard decoding")
            return finish(p, n, latent)
        try:
            if self.pool is None:
                # Never move Forge's live model or use its global loader from the worker.
                if self.model is None:
                    self.model = deepcopy(self.source).to(self.device, dtype=torch.float16)
                self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anima-vae")
                log.info("Anima asynchronous FP16 VAE on %s", self.device)
            batch = copy(p)
            for key in ("seeds", "subseeds", "prompts", "negative_prompts", "extra_generation_params"):
                setattr(batch, key, copy(getattr(p, key)))
            future = self.pool.submit(self.decode, latent.to("cpu", copy=True))
        except Exception:
            self.disabled = True
            stats.note("Anima decoder", "Fell back to standard decoding")
            log.warning("Cannot start Anima decoder, using Forge decoding", exc_info=True)
            return finish(p, n, latent)
        self.pending = future, batch, n, latent, finish, p.save_samples()
        shared.state.nextjob()


def install():
    name = "batch_decoder"
    if not hasattr(processing, name) or patches.original(__file__, processing, name) is not None:
        return
    original = processing.batch_decoder

    @wraps(original)
    def select(p):
        try:
            if type(p.sd_model).__name__ == "Anima":
                stats.note("Anima decoder", "Disabled" if not getattr(shared.opts, OPTION, False)
                           else "Requires compatible multi-iteration txt2img, Full VAE and a free CUDA GPU")
            if eligible(p):
                device = choose_device(p)
                if device is not None:
                    return Pipeline(p.sd_model.forge_objects.vae, device)
        except Exception:
            log.warning("Cannot select a secondary Anima decoder", exc_info=True)
        _cache.clear()
        return original(p)

    unload = mm.unload_all_models

    @wraps(unload)
    def release():
        _cache.clear()
        return unload()

    def clear_decoder():
        count = len(_cache)
        _cache.clear()
        return count

    stats.clear_decoder = clear_decoder

    def uninstall():
        stats.clear_decoder = None
        _cache.clear()
        patches.undo(__file__, mm, "unload_all_models")
        patches.undo(__file__, processing, name)

    patches.patch(__file__, mm, "unload_all_models", release)
    patches.patch(__file__, processing, name, select)
    script_callbacks.on_script_unloaded(uninstall)


install()
