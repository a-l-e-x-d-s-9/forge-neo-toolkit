"""Long-side sizing for individual images and mixed-orientation batches."""

from inspect import signature

import gradio as gr

from modules import script_callbacks, scripts


def long_side_size(size, target):
    from modules.ui import sRound

    width, height = size
    scale = target / max(width, height)
    return max(64, sRound(width * scale)), max(64, sRound(height * scale))


class BatchImages:
    """Keep original dimensions through Forge's preliminary batch resize."""

    def __init__(self, images):
        self.images = images

    def __getattr__(self, name):
        return getattr(self.images, name)

    def resize_image(self, resize_mode, im, *args, **kwargs):
        result = self.images.resize_image(resize_mode, im, *args, **kwargs)
        result._toolkit_source_size = im.size
        return result


def track_batch_sizes():
    from modules import img2img, patches

    # Only intercept img2img's local reference. Other image consumers and the
    # pixel data returned by the original resize function remain unchanged.
    if patches.original(__file__, img2img, "images") is None:
        patches.patch(__file__, img2img, "images", BatchImages(img2img.images))
        script_callbacks.on_script_unloaded(lambda: patches.undo(__file__, img2img, "images"))


script_callbacks.on_before_ui(track_batch_sizes)


class SourceAspect(scripts.Script):
    create_group = False

    def title(self):
        return "Toolkit source aspect ratio"

    def show(self, is_img2img):
        if not is_img2img:
            return False
        from modules import img2img

        # Some installations already have the original core modification.
        if "preserve_source_aspect" in signature(img2img.img2img_function).parameters:
            return False
        self.checkbox = None
        return scripts.AlwaysVisible

    def after_component(self, component, **kwargs):
        if component.elem_id == "img2img_height":
            self.ensure_checkbox()

    def ensure_checkbox(self):
        if self.checkbox is None:
            self.checkbox = gr.Checkbox(
                label="Preserve source aspect ratio",
                value=False,
                elem_id="img2img_preserve_source_aspect",
                info="Use the larger dimension as the long side of each source image.",
            )
        return self.checkbox

    def ui(self, is_img2img):
        # Also support users who move Scripts above Dimensions in UI settings.
        return [self.ensure_checkbox()]

    def before_process(self, p, enabled=False):
        if enabled and p.init_images and p.init_images[0] is not None:
            image = p.init_images[0]
            size = getattr(image, "_toolkit_source_size", image.size)
            p.width, p.height = long_side_size(size, max(p.width, p.height))


_sliders = {}


def adjust_limits(component, **kwargs):
    element = component.elem_id
    if element in ("img2img_width", "img2img_height"):
        _sliders[element] = component
    elif element == "footer":
        # Forge restores saved slider bounds before building the footer.
        for slider in _sliders.values():
            if slider.maximum == 2048:
                slider.maximum = 4048
        _sliders.clear()


script_callbacks.on_after_component(adjust_limits)
