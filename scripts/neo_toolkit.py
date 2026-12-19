"""On-demand batch grids for Forge Neo's output galleries."""

import json
import re
import tempfile
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
from PIL import Image

from modules import images, patches, script_callbacks, shared, ui_tempdir
from modules.ui_common import plaintext_to_html
from modules.ui_components import ToolButton

GRID_KEY = "neo_toolkit_grid"


# Keep previews for the lifetime of the UI, including open browser tabs.
_preview_cache = None


def preview_file(grid, data, info):
    global _preview_cache
    opts = shared.opts
    if _preview_cache is None:
        root = opts.temp_dir or None
        if root:
            Path(root).mkdir(parents=True, exist_ok=True)
        _preview_cache = tempfile.TemporaryDirectory(prefix="neo-grids-", dir=root)

    # A distinct URL avoids stale browser caches, even with numbering disabled.
    folder = Path(tempfile.mkdtemp(dir=_preview_cache.name)).resolve()
    p = SimpleNamespace(**data)
    p.batch_index = p.index_of_first_image - 1
    names = images.FilenameGenerator(p, p.all_seeds[0], p.all_prompts[0], grid, basename="grid")
    decoration = ""
    if opts.grid_extended_filename:
        pattern = opts.samples_filename_pattern or ("[seed]" if opts.save_to_dirs else "[seed]-[prompt_spaces]")
        decoration = names.apply(pattern)

    if opts.save_images_add_number or not decoration:
        target = Path(opts.outdir_save)
        if opts.use_save_to_dirs_for_ui:
            target /= names.apply(opts.directories_filename_pattern or "[prompt_words]").strip(" /\\")
        number = images.get_next_sequence_number(str(target), "grid") if target.is_dir() else 0
        decoration = f"grid-{number:04}" + (f"-{decoration}" if decoration else "")

    # A gallery filename must be a single, URL-safe path component.
    stem = re.sub(r'[/\\?#%\x00-\x1f]', "_", decoration)
    stem = stem.encode("utf-8")[:240].decode("utf-8", errors="ignore")
    fmt = opts.grid_format
    if (fmt in ("jpg", "jpeg") and max(grid.size) > 65535) or (fmt == "webp" and max(grid.size) > 16383):
        fmt = "png"
    path = folder / f"{stem}.{fmt}"
    images.save_image_with_geninfo(grid, info, str(path), extension=f".{fmt}")
    if fmt != "png":
        # Toolbar Save should encode from the original pixels, not a decoded JPEG.
        grid.save(folder / ".source.png")
    ui_tempdir.register_tmp_file(shared.demo, str(path))
    return str(path)


def cleanup_previews():
    global _preview_cache
    if _preview_cache is not None:
        _preview_cache.cleanup()
        _preview_cache = None


script_callbacks.on_script_unloaded(cleanup_previews)


def make_grid(gallery, generation_info):
    if not gallery or not generation_info:
        raise gr.Error("Generate a batch of images first.")

    data = json.loads(generation_info)
    # Preserve native grids. Forge's Save treats selecting one of those as
    # "save all", so our preview goes in the first individually savable slot.
    slot = data.get("index_of_first_image", 0)
    replacing = data.get(GRID_KEY) is True
    start = slot + int(replacing)
    samples = [image for image, _ in gallery[start:]]
    if len(samples) < 2:
        raise gr.Error("The gallery needs at least two individual images.")

    texts = data.get("infotexts", [])
    if len(texts) <= start:
        raise gr.Error("This gallery is missing generation information.")
    info = texts[start]
    grid = images.image_grid(samples, batch_size=data.get("batch_size", 1))

    if not replacing:
        texts.insert(slot, info)
        for key in ("all_prompts", "all_negative_prompts", "all_seeds", "all_subseeds"):
            if data.get(key):
                data[key].insert(0, data[key][0])
        data[GRID_KEY] = True

    # Reuse the original gallery files, keeping their metadata and captions.
    items = [(image.filename, caption) for image, caption in gallery]
    items[slot:start] = [(preview_file(grid, data, info), "Batch grid")]
    return (
        gr.update(value=items, selected_index=slot, preview=True),
        json.dumps(data),
        plaintext_to_html(info),
    )


@wraps(images.save_image)
def save_image(*args, **kwargs):
    # ui_common.save_files passes (image, path, basename) positionally and
    # sets batch_index to the gallery index minus one, even without a grid.
    p = kwargs.get("p")
    if (len(args) == 3 and args[2] == ""
            and getattr(p, GRID_KEY, False) is True
            and p.batch_index + 1 == p.index_of_first_image):
        image, path, _ = args
        # Match processing.py's automatic grid save. Keep the toolbar's
        # destination and subdirectory choice, including for ZIP exports.
        kwargs.update(
            seed=p.all_seeds[0],
            prompt=p.all_prompts[0],
            extension=shared.opts.grid_format,
            short_filename=not shared.opts.grid_extended_filename,
            grid=True,
        )
        if _preview_cache and getattr(image, "filename", None):
            folder = Path(image.filename).resolve().parent
            source = folder / ".source.png"
            if folder.parent == Path(_preview_cache.name).resolve() and source.is_file():
                with Image.open(source) as original:
                    return _original_save(original, path, "grid", **kwargs)
        return _original_save(image, path, "grid", **kwargs)
    return _original_save(*args, **kwargs)


_original_save = patches.patch(__file__, images, "save_image", save_image)
script_callbacks.on_script_unloaded(lambda: patches.undo(__file__, images, "save_image"))


_panels = {}


def after_component(component, **kwargs):
    element = getattr(component, "elem_id", None)
    for tab in ("txt2img", "img2img"):
        if element == f"{tab}_gallery":
            _panels[tab] = {"gallery": component}
        elif tab in _panels:
            panel = _panels[tab]
            if element == f"save_zip_{tab}":
                panel["button"] = ToolButton(
                    "▦", elem_id=f"neo_toolkit_grid_{tab}",
                    tooltip="Create a grid from the current batch and preview it",
                )
            elif element == f"html_info_{tab}":
                panel["info"] = component
            elif element == f"generation_info_{tab}":
                _panels.pop(tab)
                panel["button"].click(
                    fn=make_grid,
                    inputs=[panel["gallery"], component],
                    outputs=[panel["gallery"], component, panel["info"]],
                    show_progress=False,
                    api_name=False,
                )


script_callbacks.on_after_component(after_component)
