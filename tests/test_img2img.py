import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class SourceAspectTest(unittest.TestCase):
    def setUp(self):
        self.img2img = SimpleNamespace(img2img_function=lambda: None)
        scripts = SimpleNamespace(Script=object, AlwaysVisible=object())
        modules = SimpleNamespace(scripts=scripts, img2img=self.img2img, script_callbacks=Mock())
        ui = SimpleNamespace(sRound=lambda value: int(value / 8 + 0.5) * 8)
        stubs = patch.dict("sys.modules", {"modules": modules, "modules.ui": ui, "gradio": Mock()})
        stubs.start()
        self.addCleanup(stubs.stop)
        path = Path(__file__).resolve().parents[1] / "scripts" / "neo_img2img.py"
        extension = runpy.run_path(str(path))
        self.batch_images = extension["BatchImages"]
        self.adjust = extension["adjust_limits"]
        self.script = extension["SourceAspect"]()
        self.assertFalse(self.script.show(False))
        self.assertIs(self.script.show(True), scripts.AlwaysVisible)

    def test_mixed_batch_and_rounding(self):
        for source, expected in [
            ((800, 400), (1024, 512)),
            ((400, 800), (512, 1024)),
            ((600, 400), (1024, 680)),
            ((1, 200), (64, 1024)),
            ((500, 500), (1024, 1024)),
        ]:
            p = SimpleNamespace(width=768, height=1024, init_images=[SimpleNamespace(size=source)])
            self.script.before_process(p, False)
            self.assertEqual((p.width, p.height), (768, 1024))
            self.script.before_process(p, True)
            self.assertEqual((p.width, p.height), expected)

    def test_batch_uses_original_size_before_forge_rounds_input(self):
        images = Mock()
        images.resize_image.return_value = SimpleNamespace(size=(832, 384))
        proxy = self.batch_images(images)
        image = proxy.resize_image(1, SimpleNamespace(size=(800, 400)), 832, 384)
        self.assertIs(proxy.read, images.read)
        self.assertEqual(image.size, (832, 384))
        p = SimpleNamespace(width=1024, height=768, init_images=[image])
        self.script.before_process(p, True)
        self.assertEqual((p.width, p.height), (1024, 512))

    def test_no_duplicate_on_patched_forge(self):
        self.img2img.img2img_function = lambda preserve_source_aspect: None
        self.assertFalse(self.script.show(True))

    def test_scripts_before_dimensions(self):
        checkbox, = self.script.ui(True)
        self.script.after_component(SimpleNamespace(elem_id="img2img_height"))
        self.assertIs(self.script.checkbox, checkbox)

    def test_saved_limits(self):
        width = SimpleNamespace(elem_id="img2img_width", maximum=2048)
        height = SimpleNamespace(elem_id="img2img_height", maximum=8192)
        text = SimpleNamespace(elem_id="txt2img_width", maximum=2048)
        for component in (width, height, text, SimpleNamespace(elem_id="footer")):
            self.adjust(component)
        self.assertEqual((width.maximum, height.maximum, text.maximum), (4048, 8192, 2048))
