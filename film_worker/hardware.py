"""Bounded Cycles trials and local resource budgets for a worker instance."""
import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

from . import blender_author


MIB = 1024 ** 2
GIB = 1024 ** 3
PRESETS = ("balanced", "performance", "batch", "manual")
LIMIT_FIELDS = ("slots", "model_slots", "render_slots", "transfer_slots", "cpu_threads")
GPU_BACKENDS = ("optix", "cuda", "hip", "oneapi")
BACKENDS = ("auto", "cpu", "metal", *GPU_BACKENDS)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def memory_mib():
    """Return physical RAM and currently available RAM, never swap or pagefile."""
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                        ("other", ctypes.c_uint64 * 5)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total // MIB, status.available // MIB
        return None, None
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // MIB, None
    except (OSError, ValueError):
        return None, None


def nvidia_memory():
    executable = shutil.which("nvidia-smi")
    if not executable and os.name == "nt":
        location = Path(os.getenv("ProgramFiles", "C:/Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"
        if location.is_file():
            executable = str(location)
    if not executable:
        return []
    try:
        result = subprocess.run([executable, "--query-gpu=pci.bus_id,name,memory.total,memory.free",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                errors="replace", timeout=4, check=True, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) == 4 and row[2].isdigit() and row[3].isdigit():
            rows.append((row[0].lower().split(".")[0][-10:], row[1], int(row[2]), int(row[3])))
    return rows


def attach_memory(devices):
    rows = nvidia_memory() if devices[0]["backend"] in {"cuda", "optix"} else []
    for device in devices:
        matches = [row for row in rows if row[0] and row[0] in device["id"].lower()]
        if not matches:
            matches = [row for row in rows if row[1] == device["name"]]
        total, free = matches[0][2:] if len(matches) == 1 else (None, None)
        device.update(vram_mib=total, free_mib=free)


def blender_trial(blender, backend, timeout):
    script = Path(__file__).with_name("hardware_blender.py")
    command = [blender, "-b", "--disable-autoexec"]
    if not blender_author.bundled_profile(blender):
        command.append("--factory-startup")
    with tempfile.TemporaryDirectory(prefix="film-cycles-") as folder, blender_author.background_environment(blender) as env:
        result = subprocess.run([*command, "--python-exit-code", "1", "-P", str(script), "--", backend, folder],
                                env=env, capture_output=True, timeout=timeout, creationflags=NO_WINDOW,
                                encoding="utf-8", errors="replace")
    if result.returncode:
        raise ValueError(f"Blender 试渲退出码 {result.returncode}")
    match = re.search(r"FILM_WORKER_DEVICES=([^\r\n]+)", result.stdout)
    if not match:
        raise ValueError("Blender 未返回试渲结果")
    devices = json.loads(match[1])
    if not isinstance(devices, list) or any(not isinstance(d, dict) or d.get("backend") != backend
                                            or not d.get("id") or not d.get("name") for d in devices):
        raise ValueError("Blender 设备信息无效")
    return devices


def probe(blender, requested="auto"):
    """Keep a single Cycles backend for an entire scheduler session."""
    if requested not in BACKENDS:
        raise ValueError("未知 Blender 计算后端")
    if requested == "cpu":
        return "cpu", [], []
    choices = ("metal",) if platform.system() == "Darwin" else GPU_BACKENDS
    notes = []
    deadline = time.monotonic() + 65
    for backend in choices if requested == "auto" else (requested,):
        remaining = deadline - time.monotonic()
        if not blender or remaining <= 0:
            break
        try:
            devices = blender_trial(blender, backend, min(remaining, 35))
        except subprocess.TimeoutExpired:
            notes.append(f"{backend.upper()} 试渲超时")
        except (OSError, ValueError) as exc:
            notes.append(f"{backend.upper()} 试渲失败（{exc}）")
        else:
            if devices:
                attach_memory(devices)
                return backend, devices, notes
            notes.append(f"{backend.upper()} 没有通过试渲的设备")
    if requested != "auto":
        raise ValueError(f"Blender 无可用的 {requested.upper()} GPU。" + "。".join(notes))
    notes.append("自动选择 CPU 渲染")
    return "cpu", [], notes


def delivery_bytes(order, timeline):
    """One local delivery, including the original, both 30 Mbps videos, rig and evidence."""
    try:
        duration = Fraction(timeline.get("duration", 0))
    except (TypeError, ValueError, ZeroDivisionError):  # ffprobe can report N/A before intake.
        duration = 0
    if duration <= 0:
        count = len(timeline.get("pts", [])) or timeline.get("frame_count") or 120
        duration = Fraction(count, 24)
    inputs = sum(item["size_bytes"] for item in order.get("artifacts", []))
    return inputs + math.ceil(duration * 8 * MIB) + 64 * MIB


def estimate_bytes(config, order=None, timeline=None, *, local_batch=False, source_ready=False,
                   intake_ready=False, shared_output=True, dual_role=False):
    """Working space excluding the operator's free-space reserve, refined at intake."""
    order, timeline = order or {}, timeline or {}
    width = timeline.get("width") or (order.get("profile") or {}).get("final_width") or config.get("final_width", 1920)
    height = timeline.get("height") or width * 9 // 16
    display = timeline.get("display_size") or timeline.get("source_size") or (1920, 1080)
    if isinstance(display, dict):
        display = (display["width"], display["height"])
    count = len(timeline.get("pts", [])) or timeline.get("frame_count") or 120
    source_pixels = display[0] * display[1]
    inputs = sum(item["size_bytes"] for item in order.get("artifacts", []))
    if local_batch:
        # The draft PNG cache and comparison movie use a 480-pixel long edge.
        scale = min(Fraction(1), Fraction(480, max(width, height)))
        preview_w, preview_h = (max(2, 2 * round(axis * scale / 2)) for axis in (width, height))
        preview = preview_w * preview_h
        frame_bytes = 4 * width * height + 6 * preview
        if dual_role:  # Independent preview and sampled JPEGs from the final comparison.
            frame_bytes += 4 * preview + width * height
        if not intake_ready:
            frame_bytes += 3 * source_pixels
        # Staging + ZIP peak at two copies. After staging is removed the output
        # retains its own ZIP and unpacked files alongside the worker's ZIP.
        packages = (3 if shared_output else 2) * delivery_bytes(order, timeline)
        return 256 * MIB + (0 if source_ready else inputs) + count * frame_bytes + packages
    review_pixels = min(width * height, 1920 * 1080)
    final = order.get("kind") == "finalize" or not order
    render_pixels = width * height if final and order.get("export_quality") != "1080p" else review_pixels
    # RGB source, rendered PNGs, staging copies, paired JPEGs and packaging.
    frame_bytes = 3 * source_pixels + 4 * render_pixels + 6 * review_pixels
    return 256 * MIB + 2 * inputs + count * frame_bytes


def limits(config, cpus, total, available, devices):
    preset = config["performance_preset"]
    manual = preset == "manual"
    # One resident author/intake per job, plus the concurrent Blender processes.
    job_mib = 1536
    render_mib = 2560 if config["final_width"] > 1920 else 1536
    ram = (total or 6144) - 2048
    if available is not None:
        ram = min(ram, available - 1024)
    slot_target = {"balanced": 2, "performance": 4, "batch": 8, "manual": config["slots"]}[preset]
    slots = max(1, min(slot_target, cpus // 2, (ram - render_mib) // job_mib))
    render_target = config["render_slots"] if manual else slots
    render_capacity = len(devices) if devices else max(1, cpus // 6)
    renders = max(1, min(slots, render_target, render_capacity, (ram - slots * job_mib) // render_mib))
    models = {"balanced": 1, "performance": 2, "batch": max(2, slots - 1), "manual": config["model_slots"]}[preset]
    transfers = {"balanced": 1, "performance": 2, "batch": 3, "manual": config["transfer_slots"]}[preset]
    spare = {"balanced": max(2, cpus // 3), "performance": 1,
             "batch": 2 * min(slots, models), "manual": 0}[preset]
    threads = max(1, min((cpus - spare) // renders, config["cpu_threads"] if manual else 128))
    return dict(slots=slots, model_slots=min(slots, models), render_slots=renders,
                transfer_slots=min(slots, transfers), cpu_threads=threads)


def scene_threads(config, plan):
    """Budget a single non-rendering Blender process alongside GPU work in local batches."""
    budget = plan['limits']
    cpus = plan.get('logical_cpus', 0)
    if (not plan.get('devices') or plan.get('preset') == 'manual' or cpus < 8
            or budget['slots'] <= budget['render_slots']):
        return 0
    render_mib = 2560 if config['final_width'] > 1920 else 1536
    required = 1024 + (budget['slots'] + 1) * 1536 + budget['render_slots'] * render_mib
    if (plan.get('available_mib') or 0) < required or (plan.get('ram_mib') or 0) < required + 1024:
        return 0
    return min(4, cpus // 4)


def configure(config, tools, root):
    """Produce an effective config without writing machine-specific choices to disk."""
    requested = config["render_backend"]
    backend, devices, notes = probe(tools.get("blender"), requested)
    cpus = os.cpu_count() or 1
    total, available = memory_mib()
    if devices:
        threshold = 3072 if config["final_width"] > 1920 else 2048
        eligible = []
        for device in devices:
            free = device.get("free_mib")
            if free is not None and free < threshold:
                notes.append(f"{device['name']} 空闲显存不足 {threshold} MiB")
            else:
                eligible.append(device)
        devices = sorted(eligible, key=lambda d: (-(d.get("free_mib") or 0), d["id"]))
        if not devices:
            if requested != "auto":
                raise ValueError("。".join(notes))
            backend = "cpu"
            notes.append("自动选择 CPU 渲染")
    budget = limits(config, cpus, total, available, devices)
    if config["performance_preset"] == "manual" and any(config[k] != budget[k] for k in LIMIT_FIELDS):
        notes.append("已按本机 CPU、内存和渲染设备数量限制并发")
    gpu = ", ".join(d["name"] for d in devices[:budget["render_slots"]]) or "CPU"
    estimate = estimate_bytes(config)
    plan = dict(preset=config["performance_preset"], backend=backend, gpu=gpu, devices=devices,
                logical_cpus=cpus, ram_mib=total, available_mib=available, limits=budget, notes=notes,
                disk_free_gib=round(shutil.disk_usage(root).free / GIB, 2),
                disk_estimate_gib=round(estimate / GIB, 2), disk_estimate_bytes=estimate)
    return dict(config, **budget, render_backend=backend, gpu=gpu), plan


def available_slots(config, plan, root, active_count):
    """Recheck volatile resources before advertising or claiming more work."""
    free = shutil.disk_usage(root).free - config["disk_reserve_gib"] * GIB
    disk_slots = free // plan["disk_estimate_bytes"]
    capacity = min(config["slots"], disk_slots) - active_count
    _, available = memory_mib()
    if available is not None:
        capacity = min(capacity, (available - 1024) // 1536)
    return max(0, capacity)


def device_args(request, index):
    """The cross-process Blender lock index identifies the exclusively leased GPU."""
    plan = request.get("hardware")
    if not plan:
        return []
    backend = request["environment"]["render_backend"]
    if backend != plan["backend"]:
        raise ValueError("工单渲染后端和设备分配不符")
    if backend == "cpu":
        return []
    devices = plan["devices"]
    if type(index) is not int or not 0 <= index < min(len(devices), request["render_slots"]):
        raise ValueError("没有为该渲染槽分配显卡")
    if devices[index]["backend"] != backend:
        raise ValueError("渲染槽和显卡后端不符")
    return ["--device-id", devices[index]["id"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    args = parser.parse_args()
    backend, devices, notes = probe(args.blender, args.backend)
    total, available = memory_mib()
    print(json.dumps(dict(backend=backend, devices=devices, notes=notes, logical_cpus=os.cpu_count(),
                          ram_mib=total, available_mib=available), indent=2))
