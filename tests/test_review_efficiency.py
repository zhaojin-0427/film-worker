import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from film_worker import media, visual_plan


class ReviewEfficiencyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        timeline = dict(time_base='1/24', end=19, fps='24', pts=list(range(19)), audio_index=None)
        self.worker = SimpleNamespace(root=root, stage=root, count=19, final_size=(160, 90), timeline=timeline,
                                      request=dict(local_batch=True, model_slots=1), profile={}, env={}, progress=Mock())
        self.plan = dict(objects={'A': dict(kind='actor')}, shots=[
            dict(start=1, end=19, description='演员', camera=[dict(f=1)], tracks={'A': [dict(f=1)]})])

        def pair(n):
            image = Image.new('RGB', (160, 180), (80 + n * 8,) * 3)
            image.paste((220 - n * 8,) * 3, (0, 90, 160, 180))
            return image

        media.encode_images(root / visual_plan.draft_review.MOVIE, timeline, (160, 180), pair, preview=True)

    def review(self, focus, scope=None):
        media.write_json(self.worker.stage / 'contacts.json', dict(focus_frames=focus))
        labels = []
        draw_text = ImageDraw.ImageDraw.text

        def record(draw, xy, text, **kwargs):
            labels.append(int(text[1:]))
            return draw_text(draw, xy, text, **kwargs)

        with (patch.object(ImageDraw.ImageDraw, 'text', record),
              patch.object(visual_plan, 'review_scope', return_value=(scope, None)),
              patch.object(visual_plan, 'sample_track', side_effect=AssertionError('read-only')),
              patch.object(visual_plan, 'invoke', return_value=dict(action='pass', notes='已核对')) as call):
            visual_plan.refine(self.worker, 'codex-self-review', self.plan, '')
        call.assert_called_once()
        prompt, paths = call.call_args.args[2:]
        self.assertIn('按源帧号', prompt)
        self.assertIn('禁止改动轨道', prompt)
        return labels, paths

    def check_pairs(self, paths, numbers, *, detail):
        width, height = (480, 270) if detail else (224, 126)
        row = height * 2 + 18
        remaining = list(numbers)
        for path in paths:
            with Image.open(path) as image:
                for y in range(0, image.height, row):
                    for x in range(width // 2, image.width, width):
                        if not remaining:
                            return
                        n = remaining.pop(0)
                        self.assertAlmostEqual(image.getpixel((x, y + height // 2))[0], 80 + n * 8, delta=5)
                        self.assertAlmostEqual(image.getpixel((x, y + height * 3 // 2))[0], 220 - n * 8, delta=5)
        self.assertFalse(remaining)

    def test_focus_and_neighbours_keep_full_detail_once_with_matching_frame_numbers(self):
        labels, paths = self.review([14, 1, 4])
        detail = [1, 2, 3, 4, 5, 13, 14, 15]
        standard = [n for n in range(1, 20) if n not in detail]
        self.assertEqual(labels, standard + detail)
        self.assertEqual(len(paths), 2)
        self.check_pairs(paths[:1], standard, detail=False)
        self.check_pairs(paths[1:], detail, detail=True)
        with Image.open(paths[0]) as image:
            self.assertEqual(image.width * image.height, 12 * 224 * 270)

    def test_sparse_segment_with_all_pairs_in_detail_needs_no_empty_overview(self):
        scope = {1, 2, 6, 7, 8, 15, 16, 17}
        labels, paths = self.review([1, 7, 16], scope)
        self.assertEqual(labels, sorted(scope))
        self.assertEqual(len(paths), 1)
        self.check_pairs(paths, sorted(scope), detail=True)

    def test_last_page_compacts_without_changing_previous_page_or_labels(self):
        self.worker.count = 59
        frames = visual_plan.Frames(self.worker, True)
        frames.decoded = iter([SimpleNamespace(to_image=lambda: Image.new('RGB', (160, 180)))] * 59)
        paths = visual_plan.sheets(self.worker.root, frames, paired=True, single_pass=True)
        frames.finish()
        self.assertEqual(len(paths), 2)
        with Image.open(paths[0]) as first, Image.open(paths[1]) as last:
            self.assertEqual(first.size, (8 * 224, 6 * 270))
            self.assertEqual(last.size, (6 * 224, 2 * 270))
