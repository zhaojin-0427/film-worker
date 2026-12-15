"""Render one specified size from the immutable prepared Blender scene."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engineering_checks import require_cycles
from hardware_blender import check_backend, select_device, set_gpu_cache
from render_static import static_neighbors


def render(output, backend, width, height, threads, *, draft=False, cache_dir=None, numbers=None, device_id=None,
           reuse_static=False):
    scene = bpy.context.scene
    require_cycles(scene.render.engine)
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    if (scene.render.resolution_x, scene.render.resolution_y) != (width, height):
        raise ValueError(f"Blender 不支持该渲染尺寸 {width}×{height}")
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    if draft:
        scene.cycles.samples = 2
    set_gpu_cache(cache_dir or output.parent / ".gpu-cache", backend)
    select_device(scene, bpy.context.preferences.addons["cycles"].preferences, backend, device_id)

    output.mkdir(parents=True, exist_ok=True)
    check_backend(output, backend)
    temporary = output / "rendering.png"
    if numbers and any(not scene.frame_start <= n <= scene.frame_end for n in numbers):
        raise ValueError("试渲帧号超出工程时间线")
    numbers = numbers or range(scene.frame_start, scene.frame_end + 1)
    if reuse_static:
        stats = output / '.render-stats.json'
        stats.unlink(missing_ok=True)
        missing = [n for n in numbers if not (output / f"{n:04d}.png").exists()]
        static = static_neighbors(scene, bpy.app.handlers, missing)
        if static:
            # Blender embeds these PNG text fields even with visible stamps off.
            # The numbered output paths and original timeline carry frame identity.
            scene.render.use_stamp_frame = False
            scene.render.use_stamp_time = False
            scene.render.use_stamp_marker = False
        counts = dict(rendered=0, reused=0, existing=0)
    previous = None
    for number in numbers:
        target = output / f"{number:04d}.png"
        if target.exists():
            if reuse_static:
                counts['existing'] += 1
                previous = None
            continue
        temporary.unlink(missing_ok=True)
        scene.frame_set(number)
        if reuse_static and previous == number - 1 and number in static:
            shutil.copyfile(output / f"{previous:04d}.png", temporary)
            temporary.replace(target)
            counts['reused'] += 1
            previous = number
            continue
        scene.render.filepath = str(temporary)
        if "FINISHED" not in bpy.ops.render.render(write_still=True):
            raise RuntimeError(f"第 {number} 帧渲染未完成")
        temporary.replace(target)
        if reuse_static:
            counts['rendered'] += 1
            previous = number
    if reuse_static:
        pending = stats.with_suffix('.partial')
        pending.write_text(json.dumps(counts), encoding='utf-8')
        pending.replace(stats)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("backend", choices=("metal", "cpu", "cuda", "optix", "hip", "oneapi"))
parser.add_argument("width", type=int)
parser.add_argument("height", type=int)
parser.add_argument("threads", type=int)
parser.add_argument("--draft", action="store_true")
parser.add_argument("--reuse-static", action="store_true")
parser.add_argument("--cache-dir", type=Path)
parser.add_argument("--device-id")
parser.add_argument("--frames", nargs="+", type=int)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
render(args.output.resolve(), args.backend, args.width, args.height, args.threads, draft=args.draft,
       cache_dir=args.cache_dir, numbers=args.frames, device_id=args.device_id, reuse_static=args.reuse_static)
