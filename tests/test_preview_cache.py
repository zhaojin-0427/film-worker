"""A verified scene can lend PNGs to a new draft, never an unverified render directory."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from film_worker import blender_author, draft_review as draft, media, preview_cache as cache, settings
from film_worker.production_palette import PALETTE_VERSION


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stage = self.root / 'scene'
        self.stage.mkdir()
        self.source = self.root / 'source.mp4'
        self.source.write_bytes(b'source')
        self.timeline_path = self.root / 'intake/timeline.json'
        self.timeline = dict(pts=list(range(8)), fps='24', width=160, height=90,
                             duration='1/3', time_base='1/24', end=8, audio_index=None,
                             source_sha256=media.intake.digest(self.source))
        settings.atomic_json(self.timeline_path, self.timeline)
        self.source_dir = self.timeline_path.parent / 'frames'
        self.source_dir.mkdir()
        for n in range(1, 9):
            Image.new('RGB', (160, 90), (n * 11, 0, 0)).save(media.frame_path(self.source_dir, n))
        self.scene = self.stage / 'scene.blend'
        self.keys = [cache.checksum(n) for n in range(1, 9)]
        self.rendered = []

    def compile(self, generation, keys=None):
        self.scene.write_bytes(generation.encode())
        payload = dict(scene=media.intake.digest(self.scene), renderer=cache.renderer_version(),
                       timeline=cache.checksum(self.timeline), frames=keys or self.keys)
        media.write_json(self.stage / cache.SIGNATURES, dict(payload, digest=cache.checksum(payload)))

    def generate(self, **kwargs):
        def blender(args, **options):
            if '--draft' not in args:
                return
            frames = Path(args[args.index('--') + 1])
            frames.mkdir()
            targets = list(map(int, args[args.index('--frames') + 1:])) if '--frames' in args else list(range(1, 9))
            self.rendered.append(targets)
            for n in targets:
                green = int(self.keys[n - 1][:2], 16)
                Image.new('RGB', (160, 90), (0, green, n)).save(media.frame_path(frames, n))

        with patch.object(draft.subprocess, 'run', side_effect=blender), patch.object(draft, 'validate_encoded'):
            movie = draft.generate(self.stage, self.source, 'blender', 2, timeline_path=self.timeline_path, **kwargs)
        with media.av.open(str(movie)) as video:
            frames = list(video.decode(video=0))
            self.assertEqual([(im.width, im.height) for im in frames], [(160, 180)] * 8)
        self.assertTrue(draft.current(self.stage))
        return media.read_json(self.stage / draft.STAMP)

    def test_only_changed_low_resolution_frames_are_rendered(self):
        self.compile('first')
        self.assertEqual(self.generate()['changed_frames'], list(range(1, 9)))
        self.keys[3] = cache.checksum('new pose')
        self.compile('second')
        stamp = self.generate()
        self.assertEqual(self.rendered, [list(range(1, 9)), [4]])
        self.assertEqual((stamp['rendered_frames'], stamp['reused_frames'], stamp['changed_frames']), (1, 7, [4]))
        self.compile('only annotations')
        # Source-only changes require visual verification, but not a Cycles render.
        Image.new('RGB', (160, 90), 'red').save(media.frame_path(self.source_dir, 2))
        progress = Mock()
        stamp = self.generate(progress=progress)
        self.assertEqual((stamp['rendered_frames'], stamp['changed_frames']), (0, [2]))
        self.assertEqual(len(self.rendered), 2)
        self.assertEqual(len(draft.pair_signatures(self.stage, 8)), 8)
        self.assertEqual([call.args[0] for call in progress.call_args_list], ['encode_draft', 'verify_draft'])

    def test_corrupt_or_missing_png_is_rebuilt_and_stale_indexes_are_ignored(self):
        self.compile('first')
        self.generate()
        folder = self.stage / draft.CACHE
        media.frame_path(folder, 5).write_bytes(b'cut short')
        media.frame_path(folder, 8).unlink()
        self.compile('second')
        self.assertEqual(self.generate()['reused_frames'], 6)
        self.assertEqual(self.rendered[-1], [5, 8])
        (folder / draft.INDEX).write_text('{}')
        self.assertIsNone(draft.pair_signatures(self.stage, 8))
        self.compile('third')
        self.assertEqual(self.generate()['reused_frames'], 0)
        self.scene.write_bytes(b'direct edit')
        self.assertEqual(self.generate()['reused_frames'], 0)
        self.compile('fourth')
        self.assertEqual(self.generate()['reused_frames'], 0)
        self.compile('different device')
        self.assertEqual(self.generate(backend='optix', device_id='test')['reused_frames'], 0)

    def test_mismatched_or_unsupported_signatures_cannot_be_used(self):
        self.compile('first')
        sha = cache.file_hash(self.scene)
        self.assertEqual(cache.read_signatures(self.stage, sha, self.timeline), self.keys)
        self.assertIsNone(cache.read_signatures(self.stage, sha, dict(self.timeline, fps='30')))
        path = self.stage / cache.SIGNATURES
        data = media.read_json(path)
        data['frames'][0] = data['frames'][1]
        media.write_json(path, data)
        self.assertIsNone(cache.read_signatures(self.stage, sha, self.timeline))
        self.compile('first')
        (self.stage / 'scene_details.py').write_text('')
        self.assertIsNone(cache.read_signatures(self.stage, sha, self.timeline))

    @unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires Blender and FFprobe')
    def test_real_blender_interpolation_camera_palette_and_full_video(self):
        blender = os.getenv('FILM_TEST_BLENDER') or settings.resolve_tools(settings.DEFAULTS)['blender']
        here = Path(draft.__file__).parent
        context = dict(timeline=str(self.timeline_path), model=str(here / 'assets/基础模型.blend'),
                       palette_version=PALETTE_VERSION)
        settings.atomic_json(self.stage / 'draft-context.json', context)
        actor = dict(kind='actor', palette_role='lead')
        track = [dict(f=f, at=[0, 0, 0]) for f in [1, 3, 5, 8]]
        camera = [dict(f=f, eye=[0, -4, 1], aim=[0, 0, 1], lens=42) for f in [1, 5, 6, 7]]
        shot = dict(start=1, end=8, description='Actor', tracks={'A': track}, camera=camera)

        def build():
            settings.atomic_json(self.stage / 'shot-plan.json', dict(objects={'A': actor}, shots=[shot]))
            with blender_author.background_environment(blender) as env:
                proc = subprocess.run([blender, '-b', '--disable-autoexec', '--python-exit-code', '1',
                                      '-P', str(here / 'compile_shots.py'), '--', str(self.stage)],
                                      env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            return cache.read_signatures(self.stage, cache.file_hash(self.scene), self.timeline)

        original = build()
        self.assertTrue(original)
        draft.generate(self.stage, self.source, blender, 2, reuse_static=True)
        stamp = media.read_json(self.stage / draft.STAMP)
        self.assertGreater(stamp['reused_frames'], 0)
        self.assertEqual(stamp['rendered_frames'] + stamp['reused_frames'], 8)
        self.assertEqual(len(set(draft.pair_signatures(self.stage, 8))), 8)
        frames = [media.frame_path(self.stage / draft.CACHE, n) for n in range(1, 9)]
        optimized = [media.rgb(path).tobytes() for path in frames]
        (self.stage / draft.STAMP).unlink()
        draft.generate(self.stage, self.source, blender, 2)
        self.assertEqual(optimized, [media.rgb(path).tobytes() for path in frames])
        track[1]['at'][0] = .35
        changed = build()
        self.assertEqual([n for n, (a, b) in enumerate(zip(original, changed), 1) if a != b], [2, 3, 4])
        draft.generate(self.stage, self.source, blender, 2, reuse_static=True)
        stamp = media.read_json(self.stage / draft.STAMP)
        self.assertEqual((stamp['rendered_frames'], stamp['reused_frames'], stamp['changed_frames']), (3, 5, [2, 3, 4]))
        camera[2]['lens'] = 50
        zoom = build()
        self.assertEqual([n for n, (a, b) in enumerate(zip(changed, zoom), 1) if a != b], [6])
        actor['palette_role'] = 'second'
        self.assertTrue(all(a != b for a, b in zip(zoom, build(), strict=True)))
        (self.stage / 'scene_details.py').write_text('scene.objects["Key"].data.energy = 1.2')
        self.assertIsNone(build())
