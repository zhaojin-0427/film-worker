"""Render and encode a full-timeline comparison for the first authoring pass."""
import argparse
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from film_worker.actor_guard import ACTOR_GEOMETRY
from film_worker.artifact_staging import staging_directory
from film_worker.contact_checks import REVIEW_MOVIE as MOVIE
from film_worker.media import (add_audio, comparison, encode_images, even, frame_path, intake,
                               read_json, rgb, signature, validate_encoded, write_json)
from film_worker.preview_cache import read_signatures, renderer_version, valid_hashes
from film_worker.progress import Progress
from film_worker.render_stats import read_counts

BASE = Path(__file__).resolve().parent


STAMP = ".draft-review.json"
REVIEW_VERSION = 4
CACHE = '.draft-frames'
INDEX = 'frames.json'


def current(stage):
    movie, stamp, scene = (stage / name for name in (MOVIE, STAMP, "scene.blend"))
    if not (movie.is_file() and stamp.is_file() and scene.is_file()):
        return False
    try:
        recorded = read_json(stamp)
    except (OSError, ValueError):
        return False
    return (isinstance(recorded, dict) and recorded.get('version') == REVIEW_VERSION
            and recorded.get('scene') == intake.digest(scene) and recorded.get('movie') == intake.digest(movie))


def cached_frames(stage, count):
    """Use only an intact index from a completed, validated preview publication."""
    try:
        stamp = read_json(stage / STAMP)
        path = stage / CACHE / INDEX
        if (isinstance(stamp, dict) and stamp.get('version') == REVIEW_VERSION
                and stamp.get('index') == intake.digest(path)):
            data = read_json(path)
            if (isinstance(data, dict) and data.get('scene') == stamp.get('scene')
                    and data.get('movie') == stamp.get('movie') and valid_hashes(data.get('pairs'), count)):
                return data
    except (OSError, ValueError):
        pass
    return {}


def pair_signatures(stage, count):
    if current(stage):
        return cached_frames(stage, count).get('pairs')
    return None


def reusable_frames(cache, previous, keys, settings):
    if (not keys or previous.get('settings') != settings or not valid_hashes(previous.get('keys'), len(keys))
            or not valid_hashes(previous.get('png'), len(keys))):
        return set()
    reused = set()
    for n, key in enumerate(keys, 1):
        if key == previous['keys'][n - 1]:
            try:
                if intake.digest(frame_path(cache, n)) == previous['png'][n - 1]:
                    reused.add(n)
            except OSError:
                pass
    return reused


def generate(stage, source, blender, threads, backend="cpu", *, progress=None, timeline_path=None, device_id=None,
             reuse_static=False):
    if current(stage):
        return stage / MOVIE
    scene = stage / "scene.blend"
    scene_hash = intake.digest(scene)
    if timeline_path is None:
        timeline_path = Path(read_json(stage / "draft-context.json")["timeline"])
    timeline = read_json(timeline_path)
    if intake.digest(source) != timeline["source_sha256"]:
        raise ValueError("自检片原片与作业时间线不一致")
    size = (timeline["width"], timeline["height"])
    scale = min(Fraction(1), Fraction(480, max(size)))
    width, height = (even(dimension * scale) for dimension in size)
    pair_size = width, 2 * height
    count = len(timeline['pts'])
    cache = stage / CACHE
    settings = dict(size=[width, height], backend=backend, device=device_id,
                    blender=str(blender), renderer=renderer_version())
    previous = cached_frames(stage, count)
    keys = read_signatures(stage, scene_hash, timeline)
    reused = reusable_frames(cache, previous, keys, settings)
    needed = [n for n in range(1, count + 1) if n not in reused]

    with staging_directory(stage, prefix=".draft-review-") as folder:
        frames = folder / "frames"
        candidate = folder / "scene.blend"
        shutil.copyfile(scene, candidate)
        command = [sys.executable, str(BASE / "blender_author.py"), blender, "-b",
                   "--disable-autoexec", str(candidate), "--python-exit-code", "1", "-P"]
        subprocess.run([*command, str(BASE / "prepare_render.py")],
                       env=dict(os.environ, MOVIE_JOB_TIMELINE=str(timeline_path), MOVIE_BUILTIN_RULES="1",
                                MOVIE_ACTOR_GEOMETRY=str(stage / ACTOR_GEOMETRY)), check=True)
        render = [*command, str(BASE / "render_frames.py"), "--", str(frames), backend,
                  str(width), str(height), str(threads), "--draft",
                  "--cache-dir", str(stage.parent / ".gpu-cache")]
        if device_id:
            render += ["--device-id", device_id]
        if reuse_static:
            render.append('--reuse-static')
        if reused and needed:
            render += ['--frames', *map(str, needed)]
        if needed and progress is None:
            subprocess.run(render, check=True)
        elif needed:
            render_stage = "render_draft_" + backend
            progress(render_stage, len(reused), count, render_size=(width, height))
            with subprocess.Popen(render) as child:
                while True:
                    try:
                        child.wait(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        done = sum(1 for path in frames.glob("*.png") if path.stem.isdecimal())
                        progress(render_stage, len(reused) + done, count)
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, render)
        # The staging directory is new for each preview, so it cannot contain stale counts.
        if reuse_static and needed:
            counts = read_counts(frames, len(needed))
            metrics = (dict(rendered_frames=counts['rendered'], reused_frames=len(reused) + counts['reused'])
                       if counts else dict(unknown_frames=len(needed), reused_frames=len(reused)))
        else:
            metrics = dict(rendered_frames=len(needed), reused_frames=len(reused))
        if progress is not None:
            progress('encode_draft')
        silent, encoded = folder / "silent.mp4", folder / MOVIE
        pairs, png = [], []

        def pair(number):
            path = frame_path(cache if number in reused else frames, number)
            sha = intake.digest(path)
            if number in reused and sha != previous['png'][number - 1]:
                raise ValueError(f'复用期间 F{number} 缓存发生变化，请重新试渲')
            image = comparison(timeline_path.parent / 'frames', rgb(path), number)
            png.append(sha)
            pairs.append(signature(image, timeline, number))
            return image

        encode_images(silent, timeline, pair_size, pair, preview=True)
        add_audio(silent, encoded, timeline, source)
        if progress is not None:
            progress("verify_draft")
        validate_encoded(encoded, timeline, pair_size, preview=True)
        if intake.digest(scene) != scene_hash:
            raise ValueError("生成自检片时工程发生变化，请再次生成")
        movie_hash = intake.digest(encoded)
        changed = [n for n, pair_sha in enumerate(pairs, 1) if not previous or previous['pairs'][n - 1] != pair_sha]
        write_json(folder / INDEX, dict(scene=scene_hash, movie=movie_hash, settings=settings, keys=keys,
                                        png=png, pairs=pairs))
        write_json(folder / STAMP, dict(version=REVIEW_VERSION, scene=scene_hash, movie=movie_hash,
                                        index=intake.digest(folder / INDEX), changed_frames=changed, **metrics))
        cache.mkdir(exist_ok=True)
        for number in needed:
            frame_path(frames, number).replace(frame_path(cache, number))
        (folder / INDEX).replace(cache / INDEX)
        encoded.replace(stage / MOVIE)
        (folder / STAMP).replace(stage / STAMP)
    return stage / MOVIE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("blender")
    parser.add_argument("threads", type=int)
    parser.add_argument("--backend", default="cpu", choices=("cpu", "metal", "cuda", "optix", "hip", "oneapi"))
    parser.add_argument("--device-id")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--report-progress", action="store_true")
    parser.add_argument("--reuse-static", action="store_true")
    parser.add_argument("--timeline", type=Path)
    args = parser.parse_args()
    for name in ("ffmpeg", "ffprobe"):
        if executable := getattr(args, name):
            os.environ["FILM_WORKER_" + name.upper()] = executable
    stage = args.stage.resolve()
    progress = Progress(stage.parent) if args.report_progress else None
    print(generate(stage, args.source.resolve(), args.blender, args.threads, args.backend, progress=progress,
                   timeline_path=args.timeline, device_id=args.device_id, reuse_static=args.reuse_static))
