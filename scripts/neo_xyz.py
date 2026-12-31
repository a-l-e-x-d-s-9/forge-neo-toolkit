"""A second Forge XYZ plot with readable row labels and themed gutters."""

import math
import re
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import NamedTuple

import gradio as gr
from PIL import Image, ImageDraw

from modules import images, scripts


class Palette(NamedTuple):
    header: str
    odd: str
    even: str
    text: str
    accent: str


THEMES = {
    "Midnight": Palette("#131922", "#202c3b", "#2c3b50", "#f6f8fc", "#80ded1"),
    "Charcoal": Palette("#111113", "#242426", "#242426", "#fafafa", "#ffca84"),
    "Light stripes": Palette("#dce7ef", "#ffffff", "#edf4f8", "#172534", "#006b65"),
    "Classic": Palette("white", "white", "white", "black", "black"),
}


def wrap(text, font, width):
    lines = []
    for paragraph in re.split(r"\n|(?<=>)\s*(?=<)", text):
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}".strip()
            if font.getlength(candidate) <= width:
                line = candidate
                continue
            if line:
                lines.append(line)
            line = ""
            for char in word:
                if line and font.getlength(line + char) > width:
                    lines.append(line)
                    line = ""
                line += char
        if line:
            lines.append(line)
    return lines


def labels(groups):
    return ["\n".join(str(item.text) for item in group) for group in groups]


def draw_label(draw, x, y, lines, font, color, centered=True):
    if not lines:
        return
    text = "\n".join(lines)
    opts = dict(font=font, spacing=font.size // 4, align="center" if centered else "left")
    left, top, right, bottom = draw.multiline_textbbox((0, 0), text, **opts)
    x -= (left + right) // 2 if centered else left
    draw.multiline_text((x, y - (top + bottom) // 2), text, fill=color, **opts)


class Legend:
    def __init__(self, theme, large, repeat, alignment, size, y_axis, split):
        self.colors = THEMES[theme]
        self.large = large
        self.repeat = repeat
        self.alignment = alignment
        self.size = max(8, min(96, int(size)))
        self.y_axis = y_axis
        self.split = split

    def annotate(self, grid, width, height, horizontal, vertical, margin=None):
        # Forge supplies a margin for each XY plane and omits it for the Z title strip.
        titles = labels(horizontal)
        colors = self.colors
        if margin is None and not any(titles):
            return grid.convert("RGB")
        font = images.get_font(max(14, min(48, width // 20)))
        pad = font.size // 2
        headers = [wrap(t, font, width - 2 * pad) for t in titles]
        axis_lines = wrap(self.y_axis.upper(), font, max(160, round(width * 0.78))) if margin is not None else []
        head = max(map(len, [*headers, axis_lines])) * math.ceil(font.size * 1.55)
        if head:
            head += 2 * pad
        if margin is None:
            out = Image.new("RGB", (grid.width, head + grid.height), colors.header)
            out.paste(grid, (0, head))
            draw = ImageDraw.Draw(out)
            for col, lines in enumerate(headers):
                draw_label(draw, col * width + width // 2, head // 2, lines, font, colors.text)
            return out

        margin = int(margin)
        count = len(titles)
        cols = count
        rows = len(vertical)
        if self.split is not None:
            cols = math.ceil(count / (self.split or math.isqrt(count)))
            rows = math.ceil(count / cols)
        large = images.get_font(min(height, 2 * font.size))
        small = images.get_font(min(height, self.size))
        digits = len(str(rows))
        index_width = math.ceil(large.getlength("8" * digits)) + 2 * pad if self.large else 0
        descriptions = labels(vertical)
        text_width = max(160, round(width * 0.78)) if any(descriptions) or self.y_axis else 0
        left = text_width + (2 * pad if text_width else 0) + index_width
        positions = [left + col * (width + margin) for col in range(cols)]
        # Keep extremely dense labels inside their own row, even at minimum size.
        bodies = []
        for desc in descriptions:
            for size in range(font.size, 7, -1):
                body = images.get_font(size)
                lines = wrap(desc, body, text_width)
                if len(lines) * size * 1.55 <= height - 2 * pad:
                    break
            bodies.append((body, lines))
        row_height = max(
            height, max((math.ceil(len(lines) * body.size * 1.55) + 2 * pad for body, lines in bodies), default=0)
        )
        band = row_height + (head if self.split is not None else 0)
        top = head if self.split is None else 0
        out = Image.new("RGB", (positions[-1] + width, top + rows * band + (rows - 1) * margin), colors.header)
        draw = ImageDraw.Draw(out)
        if self.y_axis and head:
            draw_label(draw, left // 2, head // 2, axis_lines, font, colors.accent)
        for row in range(rows):
            y = head + row * (band + margin)
            mid = y + row_height // 2
            color = colors.even if row % 2 else colors.odd
            draw.rectangle((0, y, out.width - 1, y + row_height - 1), fill=color)
            number = [str(row + 1)]
            if self.large:
                draw_label(draw, left - index_width // 2, mid, number, large, colors.accent)
            if text_width:
                body, lines = bodies[row]
                draw_label(draw, pad, mid, lines, body, colors.text, centered=False)
            for col, x in enumerate(positions):
                source = row * cols + col if self.split is not None else col
                if source >= count:
                    break
                if head and (row == 0 or self.split is not None):
                    draw_label(draw, x + width // 2, y - head // 2, headers[source], font, colors.text)
                sx = source * width
                sy = 0 if self.split is not None else row * height
                out.paste(grid.crop((sx, sy, sx + width, sy + height)), (x, mid - height // 2))
                if self.repeat and col % 2:
                    inset = min(height // 2, small.size)
                    cy = {"Top": mid - height // 2 + inset, "Middle": mid, "Bottom": mid + height // 2 - inset}[
                        self.alignment
                    ]
                    # Both neighbors are in place. Only the badge may overlap their edges.
                    cx = x - margin // 2
                    bx0, by0, bx1, by1 = draw.textbbox((0, 0), number[0], font=small)
                    half_w = (bx1 - bx0 + 1) // 2 + 4
                    half_h = min(height // 2, (by1 - by0 + 1) // 2 + 3)
                    draw.rounded_rectangle(
                        (cx - half_w, cy - half_h, cx + half_w - 1, cy + half_h - 1),
                        radius=3, fill=colors.header, outline=color,
                    )
                    draw_label(draw, cx, cy, number, small, colors.accent)
        return out


def native_plot():
    return next(data.module for data in scripts.scripts_data if Path(data.path).name == "xyz_grid.py")


def with_globals(fn, **overrides):
    # Give this call its own bindings. Other scripts and concurrent jobs keep Forge's defaults.
    return FunctionType(fn.__code__, {**fn.__globals__, **overrides}, fn.__name__, fn.__defaults__, fn.__closure__)


# Keep styles with the script for the tester's standalone remote copy.
PANEL_STYLE = """
<style>
.neo-plot-panels { gap: 10px !important; margin-top: 10px; }
.neo-plot-panels .neo-layout { --neo-tone: 59, 147, 222; }
.neo-plot-panels .neo-output { --neo-tone: 156, 121, 225; }
.neo-plot-panels .neo-numbers { --neo-tone: 31, 173, 151; }
.neo-plot-panels :is(.neo-layout, .neo-output, .neo-numbers) {
    background: rgba(var(--neo-tone), .075) !important;
    border: 1px solid rgba(var(--neo-tone), .35) !important;
    border-top: 3px solid rgb(var(--neo-tone)) !important;
    border-radius: 9px !important;
    padding: 10px 12px !important;
    gap: 8px !important;
}
.neo-plot-panels .block {
    background: transparent !important;
    padding: 0 !important;
    border: 0 !important;
    box-shadow: none !important;
}
.neo-plot-panels strong { font-size: 1em; color: var(--body-text-color); }
</style>
"""


class Script(scripts.Script):
    def title(self):
        return "X/Y/Z plot (Neo Toolkit)"

    def ui(self, is_img2img):
        with gr.Group() as group:
            controls = native_plot().Script.ui(self, is_img2img)

        # Forge hardcodes IDs on the swap and fill buttons and their rows.
        def scope_ids(container):
            for child in container.children:
                if child.elem_id and not child.elem_id.startswith(self.elem_id("")):
                    child.elem_id = self.elem_id(child.elem_id)
                if hasattr(child, "children"):
                    scope_ids(child)

        scope_ids(group)
        # Replace the two native option rows, retaining callbacks and API order.
        group.children.remove(controls[16].parent)
        group.children.remove(controls[9].parent.parent)
        controls[16].label = "Rows (0 = auto)"
        controls[17].label = "Grid margins (px)"
        controls[16].info = controls[17].info = None
        controls[17].value = 10
        controls[18].label = "Use text inputs"
        with gr.Row(elem_classes=["neo-plot-panels"]):
            with gr.Column(variant="compact", min_width=250, elem_classes=["neo-layout"]) as layout:
                gr.HTML(PANEL_STYLE + "<strong>Grid layout</strong>")
                theme = gr.Dropdown(list(THEMES), value="Midnight", label="Theme")
                layout.add(controls[16])
                layout.add(controls[17])
                layout.add(controls[9])
            with gr.Column(variant="compact", min_width=250, elem_classes=["neo-output"]) as output:
                gr.HTML("<strong>Seeds &amp; output</strong>")
                output.add(controls[12])
                with gr.Row(variant="compact") as axes:
                    for axis, control in zip("XYZ", controls[13:16]):
                        control.label = f"Vary {axis}"
                        control.min_width = 65
                        axes.add(control)
                for i in (10, 11, 18):
                    output.add(controls[i])
            with gr.Column(variant="compact", min_width=270, elem_classes=["neo-numbers"]):
                gr.HTML("<strong>Row numbers</strong>")
                large = gr.Checkbox(value=True, label="Large index beside label")
                repeat = gr.Checkbox(value=True, label="Index between pairs")
                alignment = gr.Radio(["Top", "Middle", "Bottom"], value="Middle", label="Position")
                size = gr.Slider(8, 96, value=22, step=1, label="Between-image size (px)")
        return [*controls, theme, large, repeat, alignment, size]

    def run(self, p, *args):
        native = native_plot()
        base = list(args[:19])
        if not base[9]:
            return native.Script.run(self, p, *base)
        y, z = base[3], base[6]
        split = None
        if not y and not z:
            # Split before annotation so Forge never slices through a numbered gutter.
            split, base[16] = int(base[16]), 1
        axis = self.current_axis_options[y].label if y else ""
        legend = Legend(*args[19:], axis, split)
        renderer = SimpleNamespace(
            GridAnnotation=images.GridAnnotation, image_grid=images.image_grid, draw_grid_annotations=legend.annotate
        )
        # Keep Toolkit's optional row sizing around the custom grid renderer.
        draw = native.draw_xyz_grid
        if hasattr(draw, "_neo_with_renderer"):
            draw = draw._neo_with_renderer(lambda fn: with_globals(fn, images=renderer))
        else:
            draw = with_globals(draw, images=renderer)
        run = with_globals(native.Script.run, draw_xyz_grid=draw)
        return run(self, p, *base)
