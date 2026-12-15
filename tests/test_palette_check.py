"""Exercise actual BT.709 streams and the same per-shot checks used at delivery."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from film_worker import media, palette_check, production_palette, quality
from film_worker.settings import atomic_json


class PaletteTests(unittest.TestCase):
    def test_formal_palette_and_rejection_of_washed_out_or_wrong_hues(self):
        reference = dict(lead="#D63A3A", second="#2962D9", third="#2E9E57", fourth="#D49917",
                         foreground="#8C5F38", background="#A9A9A9", distant_interactive="#D1649A",
                         nearby_interactive="#D87929", light="#F5F5F5", special="#7848C2")
        for role, target in reference.items():
            self.assertEqual(production_palette.PALETTE[role][1], target)
            self.assertTrue(palette_check.matches(bytes.fromhex(target[1:]), target))
        for rgb in ("FF8099", "FB919E", "FF9999", "C8A2A0", "D1649A", "01C7E7", "FFFFFF", "2962D9"):
            self.assertFalse(palette_check.matches(bytes.fromhex(rgb), reference["lead"]), rgb)
        self.assertTrue(palette_check.matches((132, 52, 51), reference["lead"]))
        self.assertIsNone(palette_check.matches((24, 20, 20), reference["lead"]))
        self.assertTrue(palette_check.matches((100, 104, 99), "#787878"))
        self.assertFalse(palette_check.matches((100, 43, 41), "#787878"))

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "meta/palette.json"
        self.index = dict(palette_version=production_palette.PALETTE_VERSION, frame_count=9)
        self.data = dict(version=self.index["palette_version"], size=[96, 54], cuts=[1, 7],
                         base_srgb={"lead": "#D63A3A"}, samples=[dict(frame=n, role="lead", part="torso", x=x, y=27)
                                                             for n in range(1, 10) for x in (14, 44, 78)])
        atomic_json(self.path, self.data)
        atomic_json(self.root / "meta/actor-geometry.json", dict(appearance={"torso": ["actor", "lead", []]}))

    def test_insufficient_samples_do_not_block_empty_cast_or_occlusion(self):
        self.data["samples"] = []
        result = palette_check.audit_samples(self.data)
        self.assertEqual(result["summary"]["white"]["lead"]["status"], "insufficient")
        self.data["base_srgb"] = {}
        self.assertFalse(palette_check.audit_samples(self.data)["summary"]["white"])

    def test_a_short_pink_shot_cannot_be_hidden_by_a_longer_red_one(self):
        for row in self.data["samples"]:
            row.update(png=[170, 54, 56], comparison=[166, 53, 55], white=[169, 52, 54])
            if row["frame"] >= 7:
                row["white"] = [200, 162, 160]
        with self.assertRaisesRegex(ValueError, "F7.*white"):
            palette_check.audit_samples(self.data)

    def test_encoded_streams_and_lower_pane_checked_during_black_scan(self):
        audit = palette_check.PaletteAudit(self.path)
        timeline = dict(pts=list(range(9)), time_base="1/24", end=9, fps="24")
        red = Image.new("RGB", (96, 54), "#D63A3A")
        pair = Image.new("RGB", (96, 108), "#FF9999")
        pair.paste(red, (0, 54))
        for channel, image in (("white_video", red), ("comparison_video", pair)):
            path = self.root / (channel + ".mp4")
            media.encode_images(path, timeline, image.size,
                                lambda n: audit.png(n, red) if channel == "white_video" else pair, preview=True)
            self.assertFalse(quality.detect_black_frames(path, 0, 9,
                             on_frame=lambda n, frame: audit.video(channel, n, frame)))
        audit.finish()
        entries = {"meta/palette.json"}
        result = palette_check.delivery_palette(self.root, self.index, entries)
        for channel, values in result.items():
            self.assertEqual(values["lead"]["matched"], 27, channel)
        self.assertIsNone(palette_check.delivery_palette(self.root, {}, set()))
        with self.assertRaisesRegex(ValueError, "缺少配色核验"):
            palette_check.delivery_palette(self.root, self.index, set())
        data = media.read_json(self.path)
        data["shots"]["1"]["white"]["lead"]["matched"] = 0
        atomic_json(self.path, data)
        with self.assertRaisesRegex(ValueError, "分镜取样不一致"):
            palette_check.delivery_palette(self.root, self.index, entries)

    def test_incomplete_sample_and_unexpected_base_color_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "缺少对应"):
            palette_check.audit_samples(self.data)
        self.data["base_srgb"]["lead"] = "#D63E3D"
        with self.assertRaisesRegex(ValueError, "基础色"):
            palette_check.audit_samples(self.data)
