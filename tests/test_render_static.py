"""Local, within-run frame reuse must preserve every output and its pixels."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from film_worker import blender_author, render_static, settings


class StaticTests(unittest.TestCase):
    def test_candidate_requires_exact_adjacent_channels_and_no_cut(self):
        scene = SimpleNamespace(timeline_markers=[SimpleNamespace(frame=6, camera=True)])
        movement = SimpleNamespace(evaluate=lambda n: 0 if n < 3 else 1e-8)
        with patch.object(render_static, 'rigid_channels', return_value=[movement]):
            self.assertEqual(render_static.static_neighbors(scene, None, [1, 2, 3, 5, 6, 7]), {2, 7})
        with patch.object(render_static, 'rigid_channels', return_value=None):
            self.assertFalse(render_static.static_neighbors(scene, None, range(1, 8)))

    @unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires Blender')
    def test_final_pixels_resume_and_unsupported_scenes(self):
        blender = os.getenv('FILM_TEST_BLENDER') or settings.resolve_tools(settings.DEFAULTS)['blender']
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        setup = '''
import bpy
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.render.image_settings.file_format = 'PNG'
s.render.use_stamp_frame = s.render.use_stamp_time = s.render.use_stamp_marker = True
s.cycles.samples = 4
s.cycles.use_denoising = True
s.cycles.denoiser = 'OPENIMAGEDENOISE'
s.frame_start, s.frame_end = 1, 8
s.objects['Light'].data.type = 'SUN'
cube = s.objects['Cube']
for n, x in [(1,0), (3,0), (5,1), (8,1)]:
    cube.location.x = x
    cube.keyframe_insert(data_path='location', frame=n)
for n, lens in [(1,50), (6,50), (7,52), (8,52)]:
    s.camera.data.lens = lens
    s.camera.data.keyframe_insert(data_path='lens', frame=n)
'''

        def render(folder, *args, extra=''):
            command = [blender, '-b', '--disable-autoexec', '--python-exit-code', '1', '--python-expr', setup + extra,
                       '-P', str(Path(render_static.__file__).with_name('render_frames.py')),
                       '--', str(folder), 'cpu', '128', '72', '2', *args]
            with blender_author.background_environment(blender) as env:
                proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            if '--reuse-static' in args:
                return json.loads((folder / '.render-stats.json').read_bytes())
            self.assertFalse((folder / '.render-stats.json').exists())

        full, fast = root / 'full', root / 'fast'
        render(full)
        self.assertEqual(render(fast, '--reuse-static'), dict(rendered=4, reused=4, existing=0))
        for n in range(1, 9):
            name = f'{n:04d}.png'
            with Image.open(full / name) as reference, Image.open(fast / name) as result:
                self.assertEqual(reference.tobytes(), result.tobytes(), name)
                self.assertEqual(reference.info['Frame'], str(n))
                self.assertFalse({'Time', 'Frame', 'Marker'} & result.info.keys())
        self.assertFalse((fast / '0001.png').samefile(fast / '0002.png'))
        (fast / '0002.png').unlink()
        self.assertEqual(render(fast, '--reuse-static'), dict(rendered=1, reused=0, existing=7))
        self.assertEqual(render(fast, '--reuse-static'), dict(rendered=0, reused=0, existing=8))
        for key, extra in [('stamp', 's.render.use_stamp = True'), ('seed', 's.cycles.use_animated_seed = True'),
                           ('blur', 's.render.use_motion_blur = True'),
                           ('shape', 'cube.shape_key_add(name="Basis")'), ('driver', 'cube.driver_add("scale", 1)'),
                           ('light', 's.objects["Light"].data.keyframe_insert(data_path="energy", frame=1)'),
                           ('material', 'cube.active_material.keyframe_insert(data_path="diffuse_color", frame=1)')]:
            with self.subTest(key=key):
                counts = render(root / key, '--reuse-static', '--frames', '1', '2', extra=extra)
                self.assertEqual(counts, dict(rendered=2, reused=0, existing=0))
                with Image.open(root / key / '0002.png') as result:
                    self.assertEqual(result.info['Frame'], '2')
