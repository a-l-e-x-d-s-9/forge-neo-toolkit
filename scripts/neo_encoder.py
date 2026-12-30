"""Place the text encoder after Forge selects the checkpoint, before conditioning."""

import logging
import sys
from functools import wraps

import gradio as gr
import torch

from backend import args
from backend import memory_management as mm
from modules import patches, processing, script_callbacks, shared

logger = logging.getLogger("forge-neo-toolkit")
OPTION = "forge_optimize_text_encoder_device"
MIN_FREE = "neo_encoder_free_gib"
LARGE = "neo_encoder_large_moss"
BACKGROUND = "neo_background_encoding"
ADAPTIVE = "neo_adaptive_prefetch"
HIRES = "neo_hires_text"
RESIDENT = "neo_grid_resident"
GRID_TEXT = "neo_grid_text"
LIMIT = "neo_limit_latent_history"
KEEP = "neo_keep_anima_vae"
ANIMA = "neo_anima_async_vae"
PIXELS = 1024 * 1536
GIB = 1024**3


def register_settings():
    section = ("neo_toolkit_gpu", "Forge Neo Toolkit GPU")
    for key, info in (
        (
            OPTION,
            shared.OptionInfo(
                False,
                "Automatically use a secondary GPU for Krea 2 and MOSS text encoders",
            ).info(
                "Keeps diffusion on the primary GPU. Explicit launch device flags take precedence."
            ),
        ),
        (
            MIN_FREE,
            shared.OptionInfo(
                6,
                "Minimum free memory on secondary GPU (GiB)",
                gr.Slider,
                {"minimum": 1, "maximum": 48, "step": 1},
            ),
        ),
        (
            LARGE,
            shared.OptionInfo(
                True, "Include INT8 MOSS at 1024 × 1536 pixels or larger"
            ).info(
                "Uses total image area. Changing encoder devices can change results for the same seed."
            ),
        ),
        (
            BACKGROUND,
            shared.OptionInfo(
                True, "Encode upcoming Krea 2 and MOSS prompts during sampling"
            ).info("Requires a separate CUDA text encoder and Batch Prompt Encoding above 1."),
        ),
        (
            ADAPTIVE,
            shared.OptionInfo(
                True, "Refill groups of upcoming prompts during sampling"
            ).info("For multi-iteration Krea 2 and MOSS jobs with background encoding. Refill at one third of Batch Prompt Encoding."),
        ),
        (
            RESIDENT,
            shared.OptionInfo(True, "Keep unchanged Krea 2 layers on the GPU between grid rows").info(
                "For fully loaded FP8 models when the same diffusion weights are patched again."
            ),
        ),
        (
            GRID_TEXT,
            shared.OptionInfo(True, "Reuse matching Krea 2 text embeddings between grid rows").info(
                "Requires background encoding and an unchanged, unpatched text encoder."
            ),
        ),
        (
            HIRES,
            shared.OptionInfo(
                True, "Reuse matching Krea 2 and MOSS text features during Hires fix"
            ).info("Only within one image batch using the same prompts, checkpoint and networks."),
        ),
        (
            LIMIT,
            shared.OptionInfo(False, "Keep only the latest txt2img batch of latents").info(
                "Reduces memory use in long jobs. Leave off for scripts that need older latents."
            ),
        ),
        (
            ANIMA,
            shared.OptionInfo(
                False, "Decode Anima images on a secondary GPU while sampling the next image"
            ).info(
                "Experimental FP16 VAE. Can change pixels for the same seed. Requires at least two "
                "txt2img iterations, batch size 1 and a separate CUDA GPU with enough free memory."
            ),
        ),
        (
            KEEP,
            shared.OptionInfo(False, "Reuse the secondary Anima decoder across compatible jobs").info(
                "Keeps a private FP16 decoder on the secondary GPU until model unload or an incompatible job."
            ),
        ),
    ):
        if key in (ANIMA, KEEP) and not hasattr(processing, "batch_decoder"):
            continue
        if key in (BACKGROUND, ADAPTIVE, HIRES, LIMIT, GRID_TEXT, RESIDENT) and not hasattr(processing, "conditioning_batch"):
            continue
        info.section = section
        info.category_id = "sd"
        shared.opts.add_option(key, info)


def model_kind(model):
    if type(model).__name__ == "Krea2":
        return "Krea 2"
    if type(model).__name__ != "MOSSImage":
        return None
    unet = model.forge_objects_original.unet.model
    # Forge also reports BF16 storage for quantized checkpoints.
    formats = {
        getattr(layer, "quant_format", None) for layer in unet.diffusion_model.modules()
    }
    formats.discard(None)
    if formats == {"int8_tensorwise"}:
        return "MOSS INT8"
    if not formats and unet.storage_dtype == torch.bfloat16:
        return "MOSS BF16"
    return None


def select_device(primary, patcher, minimum):
    # The loader may use partial offload in normal VRAM mode.
    size = patcher.model_size()
    required = size // 2 if mm.vram_state == mm.VRAMState.NORMAL_VRAM else size
    limit = max(minimum * GIB, mm.minimum_inference_memory() + required)
    best, most = primary, 0
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        if device == primary:
            continue
        try:
            free = mm.get_free_memory(device)
            # Count our own resident weights, otherwise the second job can
            # evict its own encoder merely because the first job loaded it.
            for loaded in mm.current_loaded_models:
                if loaded.device == device and patcher.is_clone(loaded.model):
                    free += loaded.model_loaded_memory()
        except RuntimeError as exc:
            logger.warning("Cannot check %s for encoder placement (%s)", device, exc)
            continue
        if free >= limit and free > most:
            best, most = device, free
    return best


def _vision_input(module, inputs):
    # Qwen3VL prepares reference pixels on Forge's global encoder device.
    # The current CUDA context here belongs to the actual token embeddings.
    return (
        inputs[0].to(torch.device("cuda", torch.cuda.current_device())),
        *inputs[1:],
    )


def place_encoder(p):
    flags = args.args
    if flags.text_enc_device is not None or flags.cpu_text_enc or flags.gpu_only:
        return
    model = p.sd_model
    primary = mm.get_torch_device()
    if primary.type != "cuda" or torch.cuda.device_count() < 2:
        return
    managed = getattr(model, "_neo_encoder_device", None)
    enabled = getattr(shared.opts, OPTION, False)
    if not enabled and managed is None:
        return
    if not hasattr(model, "_neo_encoder_kind"):
        model._neo_encoder_kind = model_kind(model)
    kind = model._neo_encoder_kind
    if not kind:
        return
    patcher = model.forge_objects_original.clip.patcher
    if patcher.load_device != (managed or primary):
        return
    if kind == "MOSS INT8":
        enabled = (
            enabled and getattr(shared.opts, LARGE) and p.width * p.height >= PIXELS
        )
    target = (
        select_device(primary, patcher, getattr(shared.opts, MIN_FREE))
        if enabled
        else primary
    )
    if target == patcher.load_device:
        return

    # LoadedModel stores a separate device. Retire only this encoder and
    # its LoRA clones before changing the load target on the shared weights.
    for loaded in list(mm.current_loaded_models):
        if patcher.is_clone(loaded.model):
            loaded.model_unload()
            mm.current_loaded_models.remove(loaded)
    for name in (
        "forge_objects_original",
        "forge_objects",
        "forge_objects_after_applying_lora",
    ):
        other = getattr(model, name).clip.patcher
        if patcher.is_clone(other):
            other.load_device = target
    model._neo_encoder_device = target if target != primary else None
    p.clear_prompt_cache()
    if kind == "Krea 2":
        handle = getattr(model, "_neo_vision_hook", None)
        if handle is not None:
            handle.remove()
            model._neo_vision_hook = None
        if target != primary:
            visual = getattr(
                model.text_processing_engine_qwen.text_encoder.transformer,
                "visual",
                None,
            )
            if visual is not None:
                model._neo_vision_hook = visual.register_forward_pre_hook(_vision_input)
    logger.info(
        "%s text encoder on %s (%s), diffusion on %s",
        kind,
        target,
        torch.cuda.get_device_name(target),
        primary,
    )


def install():
    name = "manage_model_and_prompt_cache"
    original = getattr(processing, name, None)
    if original is None or not hasattr(mm, "get_all_torch_devices"):
        logger.warning("Update Forge Neo for automatic encoder placement")
        return
    # Some Forge builds import the API schema before extensions are loaded.
    # FastAPI filters GET /options through that schema, even for data in opts.
    models = sys.modules.get("modules.api.models")
    if models is not None and hasattr(models, "OptionsModel"):
        from pydantic import create_model

        schema = models.OptionsModel
        fields = {
            key: (
                type(shared.opts.data_labels[key].default),
                shared.opts.data_labels[key].default,
            )
            for key in (OPTION, MIN_FREE, LARGE, BACKGROUND, ADAPTIVE, HIRES, ANIMA, KEEP, LIMIT, GRID_TEXT, RESIDENT)
            if key in shared.opts.data_labels and key not in schema.model_fields
        }
        if fields:
            extended = create_model("ToolkitOptions", __base__=schema, **fields)
            patches.patch(__file__, models, "OptionsModel", extended)
            script_callbacks.on_script_unloaded(
                lambda: patches.undo(__file__, models, "OptionsModel")
            )

    if patches.original(__file__, processing, name) is not None:
        return

    @wraps(original)
    def after_load(p):
        result = original(p)
        place_encoder(p)
        return result

    patches.patch(__file__, processing, name, after_load)
    script_callbacks.on_script_unloaded(
        lambda: patches.undo(__file__, processing, name)
    )


# Register before Forge snapshots the options for its API, including --nowebui.
register_settings()
install()
