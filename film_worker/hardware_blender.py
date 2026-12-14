"""Cycles selection shared by the Blender probe and the production renderer."""
import json
import os
import sys
import time
from pathlib import Path


def candidates(preferences, backend):
    kind = backend.upper()
    preferences.compute_device_type = kind
    return [(device.id, device.name) for device in preferences.get_devices_for_type(kind) or ()
            if device.type == kind and device.id and getattr(device, "meets_driver_requirement", True)]


def select_device(scene, preferences, backend, device_id=None):
    if backend == "cpu":
        if device_id:
            raise ValueError("CPU 渲染不能绑定显卡")
        scene.cycles.device = "CPU"
        scene.cycles.denoising_use_gpu = False
        return

    devices = candidates(preferences, backend)
    if not devices or (device_id and device_id not in dict(devices)):
        raise RuntimeError(f"未找到指定的 {backend.upper()} 渲染设备 {device_id or ''}")
    selected = device_id or devices[0][0]
    # The list also contains CPU and stale entries from previous sessions.
    for device in preferences.devices:
        device.use = device.type == backend.upper() and device.id == selected
    if preferences.get_num_gpu_devices() != 1:
        raise RuntimeError(f"无法独占选择 {backend.upper()} 渲染设备 {selected}")
    scene.cycles.device = "GPU"
    scene.cycles.denoising_use_gpu = True
    if scene.render.resolution_x * scene.render.resolution_y <= 3840 * 2160:
        scene.cycles.use_auto_tile = False


def set_gpu_cache(directory, backend):
    if backend in {"optix", "cuda"}:
        cache = directory / backend
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["OPTIX_CACHE_PATH" if backend == "optix" else "CUDA_CACHE_PATH"] = str(cache)


def check_backend(output, backend):
    marker = output / "checkpoint.json"
    if marker.is_file():
        if json.loads(marker.read_text(encoding="utf-8")).get("backend") != backend:
            raise RuntimeError("已有帧使用了不同的渲染后端")
    elif any(output.glob("[0-9]*.png")):
        raise RuntimeError("已有帧缺少渲染后端记录")
    else:
        marker.write_text(json.dumps(dict(backend=backend)), encoding="utf-8")


def trial(backend, folder):
    import bpy

    set_gpu_cache(folder, backend)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = 192, 108
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.cycles.samples = 2
    scene.cycles.use_denoising = True
    preferences = bpy.context.preferences.addons["cycles"].preferences
    results = []
    for index, (identity, name) in enumerate(candidates(preferences, backend)):
        try:
            select_device(scene, preferences, backend, identity)
            target = folder / f"{backend}-{index}.png"
            scene.render.filepath = str(target)
            start = time.monotonic()
            status = bpy.ops.render.render(write_still=True)
            if "FINISHED" in status and target.stat().st_size > 0:
                results.append(dict(id=identity, name=name, backend=backend,
                                    trial_ms=round(1000 * (time.monotonic() - start))))
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"{backend} {name}: {exc}", flush=True)
    print("FILM_WORKER_DEVICES=" + json.dumps(results, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    requested, directory = sys.argv[sys.argv.index("--") + 1:]
    trial(requested, Path(directory))
