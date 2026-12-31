"""Place the text encoder after Forge selects the checkpoint, before conditioning."""

import logging
import sys
from functools import wraps

import gradio as gr
import torch

from neo_toolkit_runtime import integer, select_gpu, stats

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
    from neo_toolkit_runtime import AUTO, PRIMARY, choices

    try:
        from modules.options import categories
        categories.register_category("neo_toolkit", "Forge Neo Toolkit")
    except ImportError:
        pass  # Older Forge builds use the Extensions category.

    has_groups = hasattr(processing, "conditioning_batch")
    has_decoder = hasattr(processing, "batch_decoder")
    result = []

    def add(key, default, label, help_text, component=None, args=None):
        info = shared.OptionInfo(default, label, component, args).info(help_text)
        info.section = section
        info.category_id = "neo_toolkit"
        shared.opts.add_option(key, info)
        result.append(key)

    def slider(key, default, label, help_text, low, high):
        add(key, default, label, help_text, gr.Slider, {"minimum": low, "maximum": high, "step": 1})

    section = ("neo_toolkit_gpu", "GPU management")
    add(OPTION, False, "Automatically use a secondary GPU for Krea 2 and MOSS text encoders",
        "Keeps diffusion on Forge’s primary GPU. Requires two visible CUDA devices. Launch flags take priority. "
        "Changing encoder devices can change pixels for the same seed.")
    add("neo_encoder_device", AUTO, "Text encoder GPU",
        "Automatic chooses the eligible GPU with most available memory. Primary keeps encoding with diffusion. "
        "CUDA indices follow the launcher's visible device order.",
        gr.Dropdown, lambda: choices(shared.opts, "neo_encoder_device", True, mm.get_torch_device()))
    slider(MIN_FREE, 6, "Minimum available memory for the text encoder (GiB)",
           "Counts this encoder’s reusable weights. Forge also checks model size and inference memory. "
           "Raise this if other applications need more VRAM.", 1, 128)
    add("neo_gpu_fallback", AUTO, "If a selected secondary GPU is unavailable",
        "Automatic tries another eligible device. Primary returns to Forge’s normal processing. "
        "This applies to both encoding and Anima decoding.", gr.Dropdown,
        {"choices": [AUTO, PRIMARY]})
    slider("neo_secondary_reserve_gib", 0, "Extra secondary GPU headroom (GiB)",
           "Added to each minimum when selecting a GPU. This does not allocate memory or prevent other applications using it.",
           0, 128)

    section = ("neo_toolkit_models", "Model optimizations")
    add("neo_encoder_krea", True, "Allow secondary encoding for Krea 2",
        "Requires automatic secondary placement. Turn off if moving the encoder costs more than it saves.")
    if has_groups:
        add("neo_krea_gqa", True, "Use native grouped-query attention for Krea 2 (experimental)",
            "SageAttention 2 can use the original key and value heads. Other attention backends use Forge defaults.")
        add("neo_krea_fast_accum", True, "Use fast FP8 accumulation for Krea 2 (experimental)",
            "Requires --fast-fp8 with plain or tensor-scaled E4M3 weights. Reduced accumulation precision can change image quality.")
        add("neo_krea_fp8_reuse", True, "Reuse Krea 2 FP8 input conversions (experimental)",
            "Convert shared inputs once for projections with matching input scales. Requires --fast-fp8.")
        add("neo_krea_positions", True, "Reuse Krea 2 rotary embeddings across steps (experimental)",
            "Keep one positional tensor for the current grid size and token count during sampling.")
        add("neo_krea_step_cache", True, "Reuse Krea 2 text processing across sampling steps (experimental)",
            "Keeps one matching text input and its processed features during a txt2img batch. "
            "Uses extra GPU memory. Skips Hires fix, references, refiners and on-the-fly LoRAs. "
            "Check Krea step cache hits in Toolkit status.")
    add("neo_encoder_bf16_moss", True, "Allow secondary encoding for BF16 MOSS",
        "Requires automatic secondary placement. Frees primary VRAM for diffusion at all image sizes.")
    add(LARGE, True, "Allow secondary encoding for tensor-wise INT8 MOSS",
        "Requires automatic secondary placement. Turn off to keep INT8 MOSS on the primary GPU at all sizes.")
    slider("neo_moss_min_pixels", PIXELS, "Minimum INT8 MOSS image area (pixels)",
           "Width × height. The default matches 1024 × 1536 in either orientation. Set 0 for all resolutions. "
           "Smaller images may be faster on a single GPU.", 0, 16777216)
    if has_groups:
        add(HIRES, True, "Reuse matching Krea 2 and MOSS text features during Hires fix",
            "Reuses text features within one batch when prompts, checkpoint and networks match between passes.")

        section = ("neo_toolkit_encoding", "Text encoding")
        add(BACKGROUND, True, "Encode upcoming Krea 2 and MOSS prompts during sampling",
            "Overlaps text encoding and diffusion on different CUDA GPUs. Requires a group size above one. "
            "Reference inputs, refiners and Hires fix use normal encoding.")
        add(ADAPTIVE, True, "Refill groups of upcoming prompts during sampling",
            "For multi-iteration txt2img jobs. Starts the next group before the previous one runs out. "
            "Grid and Replay scripts retain their own boundaries.")
        slider("neo_group_limit", 0, "Maximum prompts per group",
               "0 follows Forge or the request. A lower limit reduces lookahead and memory use. "
               "1 disables grouped encoding for supported jobs.", 0, 32)
        slider("neo_refill_percent", 33, "Refill when this percentage of the group remains",
               "33 means one third. Higher values prepare prompts earlier and may spend more work on cancelled jobs.",
               0, 90)

        section = ("neo_toolkit_grids", "Grid optimizations")
        add("neo_match_rows", True, "Match prompt groups to X/Y/Z grid rows",
            "For compatible Krea 2 and MOSS plots with X processed first within a row. Requires Forge grouping above one. "
            "Honors explicit request sizes and the group limit. Forge supports up to 32 prompts.")
        add(RESIDENT, True, "Keep unchanged Krea 2 layers on the GPU between grid rows",
            "Saves transfers when FP8 LoRAs target the same diffusion weights. Requires a fully loaded model "
            "and float8-e4m3fn without on-the-fly LoRA patching.")
        add(GRID_TEXT, True, "Reuse matching Krea 2 text embeddings between grid rows",
            "Uses the group cache for diffusion-only LoRA changes. Requires background encoding and the same unpatched text encoder.")

        section = ("neo_toolkit_memory", "Memory management")
        add(LIMIT, False, "Keep only the latest txt2img batch of latents",
            "Reduces memory growth in long jobs. Images and live previews remain available. "
            "Leave off if a script reads older latents.")
        slider("neo_cache_mib", 0, "Prompt cache limit per group (MiB)",
               "0 follows Forge (currently 256 MiB). Smaller limits save system RAM. Larger limits can avoid "
               "re-encoding long prompts. Active and previous groups may coexist.", 0, 2048)

    if has_decoder:
        section = ("neo_toolkit_experimental", "Experimental features")
        add(ANIMA, False, "Decode Anima images on a secondary GPU while sampling the next image",
            "Experimental FP16 decoding can change pixels. Requires Full VAE, at least two txt2img iterations, "
            "batch size 1 and a separate GPU. Hires fix and grids use normal decoding.")
        add("neo_vae_device", AUTO, "Anima decoder GPU",
            "Automatic prefers the most free VRAM. Devices running diffusion or the text encoder are excluded. "
            "Explicit VAE placement disables this feature.", gr.Dropdown,
            lambda: choices(shared.opts, "neo_vae_device", False, mm.get_torch_device()))
        slider("neo_vae_free_gib", 0, "Minimum free memory for the Anima decoder (GiB)",
               "0 inherits the text encoder minimum. Set a separate value for smaller cards. "
               "The VAE memory estimate and extra headroom still apply.", 0, 128)
        add(KEEP, False, "Reuse the secondary Anima decoder across compatible jobs",
            "Requires asynchronous decoding. Keeps a private decoder in VRAM between jobs (about 242 MiB in testing). "
            "Release it from Toolkit status or unload the model.")

    section = ("neo_toolkit_diagnostics", "Diagnostics")
    add("neo_diagnostics", True, "Collect generation statistics for Toolkit status",
        "Open the Toolkit status tab to refresh the current or last job. Counters stay in memory and contain no "
        "prompts or images. Overlapping durations are approximate and must not be added together.")
    return result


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

    def available(device):
        # Credit the encoder's own weights so the next job doesn't evict it.
        free = mm.get_free_memory(device)
        for loaded in mm.current_loaded_models:
            if loaded.device == device and patcher.is_clone(loaded.model):
                free += loaded.model_loaded_memory()
        return free

    if getattr(shared.opts, "neo_encoder_device", None) == str(primary):
        stats.note("Encoder placement", "Selected device is the primary GPU")
        return primary
    device, reason = select_gpu(shared.opts, "neo_encoder_device", {primary}, limit, available)
    stats.note("Encoder placement", reason)
    return device or primary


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
        stats.note("Encoder placement", "Controlled by launch flags")
        return
    model = p.sd_model
    primary = mm.get_torch_device()
    if primary.type != "cuda" or torch.cuda.device_count() < 2:
        stats.note("Encoder placement", "Requires two visible CUDA devices")
        return
    managed = getattr(model, "_neo_encoder_device", None)
    enabled = getattr(shared.opts, OPTION, False)
    if not enabled and managed is None:
        stats.note("Encoder placement", "Automatic placement disabled")
        return
    if not hasattr(model, "_neo_encoder_kind"):
        model._neo_encoder_kind = model_kind(model)
    kind = model._neo_encoder_kind
    if not kind:
        stats.note("Encoder placement", "Unsupported model or storage format")
        return
    stats.note("Model", kind)
    patcher = model.forge_objects_original.clip.patcher
    if patcher.load_device != (managed or primary):
        stats.note("Encoder placement", "Encoder already managed by another device policy")
        return
    allowed = {"Krea 2": "neo_encoder_krea", "MOSS BF16": "neo_encoder_bf16_moss", "MOSS INT8": LARGE}
    threshold = integer(shared.opts, "neo_moss_min_pixels", PIXELS, 0, 16777216)
    target = primary
    if not enabled or not getattr(shared.opts, allowed[kind], True):
        stats.note("Encoder placement", f"Secondary placement disabled for {kind}")
    elif kind == "MOSS INT8" and p.width * p.height < threshold:
        stats.note("Encoder placement", f"Below INT8 threshold of {threshold:,} pixels")
    else:
        target = select_device(primary, patcher, integer(shared.opts, MIN_FREE, 6, 1, 128))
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
            for key in SETTINGS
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
        stats.note("Model", type(p.sd_model).__name__)
        place_encoder(p)
        objects = getattr(p.sd_model, "forge_objects_original", None)
        if objects is not None:
            stats.note("Diffusion", getattr(getattr(objects, "unet", None), "load_device", "Forge"))
            clip = getattr(getattr(objects, "clip", None), "patcher", None)
            stats.note("Text encoder", getattr(clip, "load_device", "Forge"))
        return result

    patches.patch(__file__, processing, name, after_load)
    script_callbacks.on_script_unloaded(
        lambda: patches.undo(__file__, processing, name)
    )


# Register before Forge snapshots the options for its API, including --nowebui.
SETTINGS = register_settings()
install()
