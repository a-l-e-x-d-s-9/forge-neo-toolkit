import json
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr
from PIL import Image


class GridTest(unittest.TestCase):
    def setUp(self):
        self.render = Mock(side_effect=lambda imgs, batch_size: Image.new("RGB", (4, 4)))
        self.original = Mock()
        self.opts = SimpleNamespace(enable_pnginfo=True, grid_format="jpeg", grid_extended_filename=True)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.opts.temp_dir = self.opts.outdir_save = tmp.name
        self.opts.save_images_add_number = True
        self.opts.use_save_to_dirs_for_ui = False
        self.opts.save_to_dirs = False
        self.opts.samples_filename_pattern = "[seed]"
        self.images = SimpleNamespace(
            image_grid=self.render, save_image=self.original,
            FilenameGenerator=Mock(return_value=Mock(apply=Mock(return_value="42"))),
            get_next_sequence_number=Mock(return_value=7),
            save_image_with_geninfo=lambda grid, info, path, extension: grid.save(path),
        )
        modules = SimpleNamespace(
            ui_tempdir=Mock(),
            patches=SimpleNamespace(patch=Mock(return_value=self.original)),
            images=self.images,
            shared=SimpleNamespace(opts=self.opts, demo=Mock()),
            script_callbacks=Mock(),
        )
        with patch.dict("sys.modules", {
            "modules": modules,
            "modules.ui_common": SimpleNamespace(plaintext_to_html=str),
            "modules.ui_components": Mock(),
        }):
            path = Path(__file__).resolve().parents[1] / "scripts" / "neo_toolkit.py"
            extension = runpy.run_path(str(path))
            self.addCleanup(extension["cleanup_previews"])
            self.make_grid = extension["make_grid"]
            self.save_image = extension["save_image"]
        self.items = [(SimpleNamespace(filename=name), name) for name in ("a", "b")]
        self.data = dict(index_of_first_image=0, infotexts=["a", "b"], all_seeds=[1, 2], all_prompts=["a", "b"], batch_size=2)

    def test_repeated_click_preserves_samples(self):
        gallery = self.items
        data = json.dumps(self.data)
        for _ in range(2):
            update, data, text = self.make_grid(gallery, data)
            self.render.assert_called_with([i for i, _ in self.items], batch_size=2)
            self.assertEqual(update["selected_index"], 0)
            self.assertEqual(update["value"][1:], [("a", "a"), ("b", "b")])
            preview = Path(update["value"][0][0])
            self.assertEqual(preview.name, "grid-0007-42.jpeg")
            with Image.open(preview) as image:
                self.assertEqual(image.format, "JPEG")
            self.assertEqual(json.loads(data)["infotexts"], ["a", "a", "b"])
            self.assertEqual(json.loads(data)["all_seeds"], [1, 1, 2])
            gallery = [(SimpleNamespace(filename="grid"), None)] + self.items

    def test_skip_native_grid(self):
        self.data.update(index_of_first_image=1, infotexts=["native", "a", "b"])
        gallery = [(SimpleNamespace(filename="native"), None)] + self.items
        result, data, _ = self.make_grid(gallery, json.dumps(self.data))
        self.render.assert_called_once_with([i for i, _ in self.items], batch_size=2)
        self.assertEqual(result["selected_index"], 1)
        self.assertEqual(json.loads(data)["infotexts"], ["native", "a", "a", "b"])

    def test_short_gallery(self):
        for gallery in (None, self.items[:1]):
            with self.assertRaises(gr.Error):
                self.make_grid(gallery, json.dumps(self.data))
        self.render.assert_not_called()

    def test_grid_save_uses_native_naming_options(self):
        for extended in (True, False):
            self.opts.grid_extended_filename = extended
            p = SimpleNamespace(neo_toolkit_grid=True, batch_index=-1, index_of_first_image=0,
                                all_seeds=[42], all_prompts=["sky"])
            self.save_image("preview", "manual", "", p=p, extension="png", grid=False,
                            save_to_dirs=False, seed="42", prompt="parsed")
            self.original.assert_called_with(
                "preview", "manual", "grid", p=p, extension="jpeg", grid=True,
                save_to_dirs=False, seed=42, prompt="sky", short_filename=not extended,
            )

    def test_other_images_keep_their_names(self):
        for index, marked in ((0, False), (0, True), (2, True)):
            p = SimpleNamespace(neo_toolkit_grid=marked, batch_index=index - 1, index_of_first_image=1)
            self.save_image("image", "manual", "", p=p, extension="png", grid=index == 0)
            self.original.assert_called_with("image", "manual", "", p=p, extension="png", grid=index == 0)

    def test_preview_naming_options(self):
        for extended, numbered, name in (
            (False, False, "grid-0007.png"),
            (True, False, "42.png"),
            (True, True, "grid-0007-42.png"),
        ):
            self.opts.grid_format = "png"
            self.opts.grid_extended_filename = extended
            self.opts.save_images_add_number = numbered
            result, _, _ = self.make_grid(self.items, json.dumps(self.data))
            preview = Path(result["value"][0][0])
            self.assertEqual(preview.name, name)
            self.assertFalse((Path(self.opts.outdir_save) / name).exists())
