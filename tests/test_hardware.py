import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from film_worker import blender_author, hardware, hardware_blender, settings
from film_worker.state import slot


def gpu(bus="01", free=7384):
    name = "NVIDIA GeForce RTX 3070 Ti"
    return dict(id=f"CUDA_{name}_0000:{bus}:00_OptiX", name=name, backend="optix",
                trial_ms=1279, vram_mib=8192, free_mib=free)


class HardwareTests(unittest.TestCase):
    def configure(self, config, devices=None, ram=(16225, 7231)):
        with patch.object(hardware, "probe", return_value=("optix", devices or [gpu()], [])), \
             patch.object(hardware, "memory_mib", return_value=ram), \
             patch.object(hardware.os, "cpu_count", return_value=20):
            return hardware.configure(settings.validate_config(config), {"blender": "blender.exe"}, Path.cwd())

    def test_auto_uses_successful_trial_and_registers_effective_limits(self):
        config = {"performance_preset": "batch"}
        effective, plan = self.configure(config)
        self.assertEqual(plan["limits"], dict(slots=3, model_slots=2, render_slots=1,
                                              transfer_slots=3, cpu_threads=16))
        capabilities = settings.registration(effective, "fixture", {})["capabilities"]
        self.assertEqual(capabilities["environment"]["gpu"], gpu()["name"])
        self.assertEqual(capabilities["environment"]["render_backend"], "optix")
        self.assertEqual(capabilities["slots"], 3)
        self.assertEqual(config, {"performance_preset": "batch"})
        self.assertEqual(json.loads(json.dumps(plan)), plan)

    def test_presets_limit_threads_and_preserve_lower_manual_values(self):
        values = {name: self.configure({"performance_preset": name})[0] for name in hardware.PRESETS}
        self.assertLess(values["balanced"]["cpu_threads"], values["performance"]["cpu_threads"])
        self.assertLess(values["balanced"]["slots"], values["batch"]["slots"])
        legacy, _ = self.configure(dict(cpu_threads=3, slots=2))
        self.assertEqual((legacy["performance_preset"], legacy["cpu_threads"]), ("manual", 3))
        manual, _ = self.configure(dict.fromkeys(hardware.LIMIT_FIELDS, 128))
        self.assertEqual(manual["render_slots"], 1)
        self.assertLessEqual(manual["cpu_threads"] * manual["render_slots"], 20)
        self.assertLessEqual(manual["model_slots"], manual["slots"])
        with self.assertRaisesRegex(ValueError, "性能预设"):
            settings.validate_config({"performance_preset": []})

    def test_only_separate_cpu_scene_passes_with_memory_and_concurrent_gpu_work(self):
        config, plan = self.configure({'performance_preset': 'performance'}, ram=(16225, 12500))
        self.assertEqual(hardware.scene_threads(config, plan), 4)
        for override in (dict(devices=[]), dict(available_mib=6000), dict(preset='manual'),
                         dict(logical_cpus=4), dict(limits=dict(plan['limits'], slots=1))):
            self.assertEqual(hardware.scene_threads(config, dict(plan, **override)), 0)

    def test_windows_backend_priority_timeout_and_manual_failure(self):
        cuda = dict(gpu(), backend="cuda")
        with patch.object(hardware.platform, "system", return_value="Windows"), \
             patch.object(hardware, "nvidia_memory", return_value=[]), \
             patch.object(hardware, "blender_trial", side_effect=[subprocess.TimeoutExpired("probe", 35), [cuda]]) as trial:
            backend, devices, notes = hardware.probe("blender")
            self.assertEqual((backend, devices), ("cuda", [cuda]))
            self.assertIn("超时", notes[0])
            self.assertEqual([call.args[1] for call in trial.call_args_list], ["optix", "cuda"])
        with patch.object(hardware, "blender_trial", return_value=[]) as trial:
            self.assertEqual(hardware.probe("blender", "cpu"), ("cpu", [], []))
            trial.assert_not_called()
            with self.assertRaisesRegex(ValueError, "OPTIX"):
                hardware.probe("blender", "optix")
            self.assertEqual(trial.call_count, 1)
            self.assertEqual(hardware.probe("blender")[0], "cpu")

    def test_trial_requires_successful_blender_exit_and_device_marker(self):
        with patch.object(hardware.subprocess, "run") as run:
            for result in (SimpleNamespace(returncode=1), SimpleNamespace(returncode=0, stdout="no trial")):
                run.return_value = result
                with self.assertRaises(ValueError):
                    hardware.blender_trial("blender", "optix", 8)
            run.return_value = SimpleNamespace(returncode=0, stdout="FILM_WORKER_DEVICES=" + json.dumps([gpu()]))
            self.assertEqual(hardware.blender_trial("blender", "optix", 8), [gpu()])
            self.assertEqual(run.call_args.kwargs["timeout"], 8)
            command = run.call_args.args[0]
            self.assertLess(command.index("--python-exit-code"), command.index("-P"))
            self.assertIn("--disable-autoexec", command)

    def test_gpu_memory_is_matched_by_pci_bus_even_with_identical_models(self):
        devices = [gpu("02"), gpu("01")]
        rows = ("00000000:01:00.0, NVIDIA GeForce RTX 3070 Ti, 8192, 7183\n"
                "00000000:02:00.0, NVIDIA GeForce RTX 3070 Ti, 8192, 6777\n")
        with patch.object(hardware.shutil, "which", return_value="nvidia-smi"), \
             patch.object(hardware.subprocess, "run", return_value=SimpleNamespace(stdout=rows)) as run:
            hardware.attach_memory(devices)
        self.assertEqual([d["free_mib"] for d in devices], [6777, 7183])
        self.assertLessEqual(run.call_args.kwargs["timeout"], 5)

    def test_slots_lease_different_devices_and_reject_backend_mismatch(self):
        effective, plan = self.configure({"performance_preset": "batch"}, [gpu(), gpu("02")], (65536, 48000))
        request = dict(hardware=plan, environment=dict(render_backend="optix"), render_slots=effective["render_slots"])
        self.assertEqual(request["render_slots"], 2)
        with tempfile.TemporaryDirectory() as folder:
            with slot(Path(folder), "blender", 2) as first, slot(Path(folder), "blender", 2) as second:
                self.assertEqual(hardware.device_args(request, first), ["--device-id", gpu()["id"]])
                self.assertEqual(hardware.device_args(request, second), ["--device-id", gpu("02")["id"]])
        with self.assertRaisesRegex(ValueError, "渲染槽"):
            hardware.device_args(request, 2)
        request["environment"]["render_backend"] = "cpu"
        with self.assertRaisesRegex(ValueError, "后端"):
            hardware.device_args(request, 0)

    def test_renderer_disables_cpu_and_every_other_gpu(self):
        first, second = [SimpleNamespace(**gpu(bus), type="OPTIX", use=True) for bus in ("01", "02")]
        cpu = SimpleNamespace(type="CPU", use=True)
        prefs = Mock(devices=[first, second, cpu])
        prefs.get_devices_for_type.return_value = prefs.devices
        prefs.get_num_gpu_devices.return_value = 1
        scene = SimpleNamespace(cycles=SimpleNamespace(), render=SimpleNamespace(resolution_x=1920, resolution_y=1080))
        hardware_blender.select_device(scene, prefs, "optix", second.id)
        self.assertEqual([d.use for d in prefs.devices], [False, True, False])
        self.assertEqual(scene.cycles.device, "GPU")
        with self.assertRaises(RuntimeError):
            hardware_blender.select_device(scene, prefs, "optix", "missing-device")
        hardware_blender.select_device(scene, prefs, "cpu")
        self.assertEqual(scene.cycles.device, "CPU")
        self.assertFalse(scene.cycles.denoising_use_gpu)

    def test_insufficient_vram_only_allows_automatic_cpu_fallback(self):
        cfg, plan = self.configure(dict(final_width=3840), [gpu(free=2300)])
        self.assertEqual((cfg["render_backend"], plan["devices"]), ("cpu", []))
        with self.assertRaisesRegex(ValueError, "显存"):
            self.configure(dict(render_backend="optix"), [gpu(free=512)])
        cfg, plan = self.configure({}, [gpu(free=1000), gpu("02")])
        self.assertEqual(plan["devices"], [gpu("02")])

    def test_memory_and_disk_pressure_suspend_new_claims(self):
        cfg, plan = self.configure({})
        reserve = cfg["disk_reserve_gib"] * hardware.GIB
        estimate = hardware.estimate_bytes(cfg)
        disk = SimpleNamespace(free=reserve + estimate - 1)
        with patch.object(hardware.shutil, "disk_usage", return_value=disk), \
             patch.object(hardware, "memory_mib", return_value=(16225, 8192)) as memory:
            self.assertEqual(hardware.available_slots(cfg, plan, ".", 0), 0)
            disk.free += 1
            self.assertEqual(hardware.available_slots(cfg, plan, ".", 0), 1)
            self.assertEqual(hardware.available_slots(cfg, plan, ".", 1), 0)
            disk.free += estimate
            memory.return_value = (16225, 1024)
            self.assertEqual(hardware.available_slots(cfg, plan, ".", 0), 0)
            memory.return_value = (16225, 8192)
            self.assertEqual(hardware.available_slots(cfg, plan, ".", 1), 1)

    def test_disk_estimate_scales_with_artifacts_frame_count_and_resolution(self):
        cfg = settings.DEFAULTS
        order = dict(kind="finalize", artifacts=[dict(size_bytes=10 * hardware.MIB)])
        short = dict(width=1920, height=1080, pts=[0, 1], display_size=[1920, 1080])
        size = hardware.estimate_bytes(cfg, order, short)
        self.assertGreater(size, hardware.estimate_bytes(cfg, {"kind": "finalize"}, short))
        for extra in (dict(width=3840, height=2160), dict(pts=[0, 1, 2]), dict(display_size=[3840, 2160])):
            self.assertGreater(hardware.estimate_bytes(cfg, order, dict(short, **extra)), size)

    def test_local_preview_uses_480_long_edge_and_remote_review_stays_full_size(self):
        order = dict(kind="prepare", artifacts=[dict(size_bytes=hardware.MIB)])
        count = 240
        pixels = 1920 * 1080
        for width, height in ((1920, 1080), (1080, 1920)):
            timeline = dict(width=width, height=height, frame_count=count, duration="10")
            estimate = lambda **options: hardware.estimate_bytes({}, order, timeline, **options)
            local = estimate(local_batch=True)
            remote = estimate()
            self.assertEqual(remote, 258 * hardware.MIB + count * 13 * pixels)
            self.assertEqual(remote, estimate(source_ready=True, intake_ready=True, shared_output=False))
            self.assertLess(local, remote)
            self.assertGreater(estimate(local_batch=True, dual_role=True), local)
            package = hardware.delivery_bytes(order, timeline)
            self.assertEqual(local - estimate(local_batch=True, shared_output=False), package)
            self.assertEqual(local - 3 * package, 257 * hardware.MIB + count * (7 * pixels + 6 * 480 * 270))

    def test_local_package_accounts_for_both_encoded_movies_and_the_original(self):
        order = dict(artifacts=[dict(size_bytes=100 * hardware.MIB)])
        baseline = hardware.delivery_bytes(order, dict(frame_count=240, duration="N/A"))
        self.assertEqual(baseline, hardware.delivery_bytes(order, dict(duration="30/3")))
        self.assertGreaterEqual(baseline, 100 * hardware.MIB + 2 * 30_000_000 // 8 * 10)
        self.assertGreater(hardware.delivery_bytes(order, dict(duration="1001/100")), baseline)

    def test_never_reuses_png_from_another_backend(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hardware_blender.check_backend(root, "optix")
            (root / "0001.png").touch()
            hardware_blender.check_backend(root, "optix")
            with self.assertRaisesRegex(RuntimeError, "不同"):
                hardware_blender.check_backend(root, "cpu")
            (root / "checkpoint.json").unlink()
            with self.assertRaisesRegex(RuntimeError, "缺少"):
                hardware_blender.check_backend(root, "cpu")

    @unittest.skipUnless(os.getenv("FILM_WORKER_TEST_MEDIA") == "1", "requires Blender and media tools")
    def test_real_renderer_selects_probed_device_and_outputs_a_nonblank_frame(self):
        tools = settings.resolve_tools(settings.DEFAULTS)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, plan = hardware.configure(settings.DEFAULTS, tools, root)
            request = dict(hardware=plan, environment=settings.environment(cfg, {}), render_slots=cfg["render_slots"])
            setup = "import bpy; bpy.context.scene.render.engine='CYCLES'; bpy.context.scene.frame_end=1"
            command = [tools["blender"], "-b", "--disable-autoexec", "--python-exit-code", "1", "--python-expr", setup,
                       "-P", str(settings.ROOT / "film_worker/render_frames.py"), "--", str(root), plan["backend"],
                       "192", "108", "2", "--draft", *hardware.device_args(request, 0)]
            with blender_author.background_environment(tools["blender"]) as env:
                subprocess.run(command, env=env, check=True, timeout=60, capture_output=True)
            with Image.open(root / "0001.png") as frame:
                self.assertEqual(frame.size, (192, 108))
                low, high = frame.convert("L").getextrema()
                self.assertGreater(high - low, 20)
