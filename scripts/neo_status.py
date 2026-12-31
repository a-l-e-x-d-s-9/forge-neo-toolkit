"""Lightweight wall-clock measurements for the current or last generation."""

from functools import wraps
from html import escape

import gradio as gr
import torch

from backend import memory_management as mm
from modules import patches, processing, script_callbacks, shared
from modules.call_queue import queue_lock
from neo_toolkit_runtime import device_label, stats


def hook(obj, name, factory):
    if hasattr(obj, name) and patches.original(__file__, obj, name) is None:
        patches.patch(__file__, obj, name, factory(getattr(obj, name)))
        script_callbacks.on_script_unloaded(lambda: patches.undo(__file__, obj, name))


def begin(original):
    @wraps(original)
    def start(*args, **kwargs):
        result = original(*args, **kwargs)
        if getattr(shared.opts, "neo_diagnostics", True):
            stats.begin()
        return result
    return start


def end(original):
    @wraps(original)
    def finish(*args, **kwargs):
        stats.end(shared.state.interrupted or shared.state.stopping_generation)
        return original(*args, **kwargs)
    return finish


def measure(label):
    def decorate(original):
        @wraps(original)
        def measured(*args, **kwargs):
            if not stats.active:
                return original(*args, **kwargs)
            with stats.timer(label):
                return original(*args, **kwargs)
        return measured
    return decorate


def generation(original):
    @wraps(original)
    def run(p, *args, **kwargs):
        if not stats.active:
            return original(p, *args, **kwargs)
        model = p.sd_model
        kind = type(model).__name__
        stats.note("Model", getattr(model, "_neo_encoder_kind", None) or kind)
        stats.note("Image size", f"{p.width} × {p.height}")
        cb = getattr(processing, "conditioning_batch", None)
        if cb is not None:
            size = cb.group_size(p)
            stats.note("Prompt group size", size)
            if not getattr(shared.opts, "neo_background_encoding", True):
                stats.note("Background encoding", "Disabled")
            elif kind not in ("Krea2", "MOSSImage"):
                stats.note("Background encoding", "Requires Krea 2 or MOSS")
            elif size <= 1:
                stats.note("Background encoding", "Requires grouped prompts without Hires fix or a refiner")
            else:
                obj = model.forge_objects
                if obj.unet.load_device == obj.clip.patcher.load_device:
                    reason = "Encoder and diffusion share a device"
                elif getattr(model, "ini_latent", None) is not None or getattr(shared.opts, "krea2_do_reference", False) and kind == "Krea2":
                    reason = "Image reference active"
                elif getattr(p, "n_iter", 1) == 1 and not getattr(p, "is_xyz_pass", False):
                    reason = "No additional iterations or compatible group"
                else:
                    reason = "No eligible upcoming prompts yet"
                stats.note("Background encoding", reason)
        else:
            stats.note("Background encoding", "Forge lacks Batched Conditioning")
        if not hasattr(processing, "batch_decoder"):
            stats.note("Anima decoder", "Forge lacks the batch decoder hook")
        stats.note("Latent history", "Latest batch" if getattr(shared.opts, "neo_limit_latent_history", False)
                   and isinstance(p, processing.StableDiffusionProcessingTxt2Img) and cb else "Forge default")
        result = original(p, *args, **kwargs)
        count = max(0, len(result.images) - result.index_of_first_image)
        stats.add("Images", min(count, len(result.all_seeds)))
        return result
    return run


def release():
    if not queue_lock.acquire(blocking=False):
        return "Forge is busy. Try again when the job finishes."
    try:
        if shared.state.job or stats.active:
            return "A job is active. Try again when it finishes."
        clear = stats.clear_decoder
        if clear and clear():
            return "Released the cached Anima decoder. PyTorch may retain reusable GPU memory."
        return "No idle Toolkit decoder is cached."
    finally:
        queue_lock.release()


def table(title, rows):
    cells = "".join(
        f'<tr><th scope="row" style="text-align:left;padding:6px 16px 6px 0">{escape(str(k))}</th>'
        f'<td style="padding:6px 0">{escape(str(v))}</td></tr>' for k, v in rows
    )
    return f"<h3>{escape(title)}</h3><table>{cells}</table>"


def generation_devices():
    """Report process visibility without loading models or touching the queue."""
    from backend import args

    flags = args.args
    primary = mm.get_torch_device()
    return {
        "primary": str(primary),
        "devices": [device_label(i) for i in range(torch.cuda.device_count())],
        "encoder_fixed": flags.text_enc_device is not None or flags.cpu_text_enc or flags.gpu_only,
        "vae_fixed": bool(mm.VAE_ALWAYS_TILED or flags.cpu_vae or flags.gpu_only or flags.vae_device is not None
                          or getattr(flags, "fp32_vae", False) or getattr(flags, "bf16_vae", False)),
    }


def register_device_api(_demo, app):
    # Only expose this alongside Forge's API, with the same authentication.
    options = next((r for r in app.routes if r.path == "/sdapi/v1/options" and "GET" in r.methods), None)
    if options is not None:
        app.add_api_route("/sdapi/v1/neo-toolkit/devices", generation_devices,
                          methods=["GET"], dependencies=options.dependencies)


def status():
    devices = [(f"Device {i}", device_label(i)) for i in range(torch.cuda.device_count())]
    hardware = table("Visible hardware", devices or [("CUDA", "No visible devices")])
    if not getattr(shared.opts, "neo_diagnostics", True):
        return hardware, "<p>Statistics are disabled in Settings → Forge Neo Toolkit → Diagnostics.</p>"
    snapshot = stats.snapshot()
    if not snapshot:
        return hardware, "<p>Start a generation, then refresh to see measurements.</p>"
    phase, elapsed, details, counts = snapshot
    if counts["Prompts encoded in background"]:
        details["Background encoding"] = "Used during this job"
    if counts["Cross-row cache hits"]:
        details["Grid reuse"] = "Used during this job"
    hardware += table("Last observed settings", details.items())
    rows = [("Elapsed", f"{elapsed:.2f} s"), ("Images returned", counts["Images"])]
    if counts["Images"]:
        rows.append(("Average per image", f'{elapsed / counts["Images"]:.2f} s'))
    for key in ("Prompt cache hits", "Cross-row cache hits", "Prompts encoded in background",
                "Krea native GQA calls", "Krea fast FP8 calls", "Krea FP8 input reuses", "Krea position hits",
                "Krea text computations", "Krea step cache hits",
                "Resident layer transitions", "Hires cache hits", "Decoder reuses"):
        rows.append((key, counts[key]))
    for key in ("Sampling", "Prompt setup", "Background encoding", "VAE decode", "Model loading"):
        rows.append((key, f"{counts[key]:.3f} s" if key in counts else "—"))
    return hardware, table(phase, rows)


def ui():
    with gr.Blocks(analytics_enabled=False) as panel:
        gr.Markdown("## Forge Neo Toolkit\nRefresh to inspect the current or most recent generation. "
                    "Change options under **Settings → Forge Neo Toolkit**.")
        refresh = gr.Button("Refresh status", variant="primary")
        initial = status()
        with gr.Row():
            devices = gr.HTML(initial[0])
            results = gr.HTML(initial[1])
        refresh.click(status, outputs=[devices, results], queue=False, api_name=False)
        gr.Markdown("Timings measure host calls and can overlap. Sampling can include model loading. "
                    "Cache hits count text requests, including components of compound prompts. "
                    "Cross-row hits are included in the total. A dash means no measurement.")
        with gr.Accordion("Cache management", open=False):
            gr.Markdown("Releases only the idle Toolkit Anima decoder. Forge keeps its checkpoint and text encoder. "
                        "Prompt caches expire with each generation.")
            clear = gr.Button("Release cached Anima decoder")
            message = gr.Textbox(label="Cache status", interactive=False)
            clear.click(release, outputs=message, queue=False, api_name=False)
    return [(panel, "Toolkit status", "neo_toolkit_status")]


hook(shared.state, "begin", begin)
hook(shared.state, "end", end)
hook(processing, "process_images_inner", generation)
hook(processing, "decode_latent_batch", measure("VAE decode"))
hook(mm, "load_models_gpu", measure("Model loading"))
for cls in (processing.StableDiffusionProcessingTxt2Img, processing.StableDiffusionProcessingImg2Img):
    hook(cls, "sample", measure("Sampling"))
    hook(cls, "setup_conds", measure("Prompt setup"))
script_callbacks.on_ui_tabs(ui)
script_callbacks.on_app_started(register_device_api)
