"""Use the encoder's exact measurements without skipping decoded image checks."""
import tempfile
import unittest
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from film_worker import media, quality


class PairMeasurementsTests(unittest.TestCase):
    def test_only_current_encoded_bytes_are_reused_and_both_outputs_still_get_scanned(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        timeline = dict(pts=[0, 1], time_base='1/24', duration='1/12', audio_index=None)
        white = root / '白模.mp4'
        comparison = root / '上下对比.mp4'
        report = root / 'meta/report.jsonl'
        report.parent.mkdir()
        sizes = {white: (160, 90), comparison: (160, 180)}
        frame = Image.new('RGB', sizes[white], 'red')

        def measure(path):
            w, h = sizes[path]
            stream = dict(index=0, codec_type='video', width=w, height=h, codec_name='h264', bit_rate='30000000')
            return dict(streams=[stream], format={'format_name': 'mp4'}), stream, [0, 1], Fraction(1, 24), Fraction(1, 12), ''

        def mux(silent, path, timeline, source):
            path.write_bytes(path.name.encode())

        files = [('white_video', white), ('comparison_video', comparison)]
        checked = {}
        with (patch.object(media.intake, 'measure', side_effect=measure) as probe,
              patch.object(media, 'image_writer', side_effect=lambda *a, **k: nullcontext(Mock())),
              patch.object(media, 'comparison', return_value=frame), patch.object(media, 'add_audio', side_effect=mux),
              patch.object(quality, 'detect_black_frames', return_value=[]) as scan):
            media.encode_pair(root, root / 'original', timeline, frame.size, lambda n: frame, white, comparison,
                              gpu=False, threads=2, progress=Mock(), measurements=checked)
            quality.media_report(report, 'job', files, formal=False, measurements=checked, on_frame=Mock())
            self.assertEqual(probe.call_count, 2)
            self.assertEqual([c.args[0] for c in scan.call_args_list], [white, comparison])
            self.assertTrue(all(c.kwargs['on_frame'] for c in scan.call_args_list))
            scan.return_value = [2]
            with self.assertRaisesRegex(ValueError, '黑帧'):
                quality.media_report(report, 'job', files, formal=False, measurements=checked)
            white.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, '视频已变化'):
                quality.media_report(report, 'job', files, formal=False, measurements=checked)
            quality.read_video('white_video', white)
            self.assertEqual(probe.call_count, 3)
