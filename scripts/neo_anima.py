"""One pending Anima decode per job. Only the private FP16 decoder runs off-thread."""

import logging
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from functools import wraps

import torch

from backend import args, memory_management as mm
from modules import patches, processing, script_callbacks, shared

log = logging.getLogger("forge-neo-toolkit")
OPTION = "neo_anima_async_vae"
GIB = 1024**3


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
        return None
    required = max(
        getattr(shared.opts, "neo_encoder_free_gib", 6) * GIB,
        GIB
        + vae.memory_used_decode(
            (1, vae.latent_channels, 1, p.height // 8, p.width // 8), torch.float16
        ),
    )
    candidates = []
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        if device in (primary, objects.clip.patcher.load_device):
            continue
        free = torch.cuda.mem_get_info(index)[0]
        if free >= required:
            candidates.append((free, index))
    return torch.device("cuda", max(candidates)[1]) if candidates else None


class Pipeline:
    def __init__(self, vae, device):
        self.device = device
        self.vae = vae
        self.pool = self.pending = self.model = None
        self.disabled = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.flush()
        except Exception:
            if exc is None:
                raise
            log.exception("Failed to finish a pending Anima image during cleanup")
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            self.model = None

    def decode(self, latent):
        with torch.inference_mode(), torch.cuda.device(self.device):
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
            return finish(p, n, latent)
        try:
            if self.pool is None:
                # Never move Forge's live model or use its global loader from the worker.
                self.model = deepcopy(self.vae.first_stage_model).to(self.device, dtype=torch.float16)
                self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anima-vae")
                log.info("Anima asynchronous FP16 VAE on %s", self.device)
            batch = copy(p)
            for key in ("seeds", "subseeds", "prompts", "negative_prompts", "extra_generation_params"):
                setattr(batch, key, copy(getattr(p, key)))
            future = self.pool.submit(self.decode, latent.to("cpu", copy=True))
        except Exception:
            self.disabled = True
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
            if eligible(p):
                device = choose_device(p)
                if device is not None:
                    return Pipeline(p.sd_model.forge_objects.vae, device)
        except Exception:
            log.warning("Cannot select a secondary Anima decoder", exc_info=True)
        return original(p)

    patches.patch(__file__, processing, name, select)
    script_callbacks.on_script_unloaded(lambda: patches.undo(__file__, processing, name))


install()
