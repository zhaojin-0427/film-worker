"""Check platform-specific motion dependencies without downloading wheels or models."""
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from film_worker import selftest
from scripts import build_portable as portable


class PortableMotionTests(unittest.TestCase):
    def test_shipped_delivery_verifier_runs_outside_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / "python"
            stub.mkdir()
            args = SimpleNamespace(target="windows-x86_64", output=root, python_root=stub, tools=None)
            with (patch.object(portable.subprocess, "run", side_effect=[Mock(stdout=""), Mock(stdout="a" * 40)]),
                  patch.object(portable, "get_uv"), patch.object(portable, "package_wheels", return_value=[])):
                portable.bundle(args)
            with zipfile.ZipFile(next(root.glob("*.zip"))) as archive:
                for name in ("scripts/verify_delivery.py", "film_worker/__init__.py", "film_worker/rig_checks.py",
                             "film_worker/palette_check.py", "film_worker/production_palette.py",
                             "film_worker/engineering_checks.py", "film_worker/contact_checks.py"):
                    archive.extract("film-worker/" + name, root)
            result = subprocess.run([sys.executable, "-I", "film-worker/scripts/verify_delivery.py", "--help"],
                                    cwd=root, capture_output=True, timeout=20, check=True)
            self.assertIn(b"--source", result.stdout)

    def test_windows_pins_and_release_digest(self):
        root = portable.ROOT
        release = json.loads((root / "release.json").read_text(encoding="utf-8"))
        self.assertEqual(release["lock_sha256"], portable.sha(root / "uv.lock"))
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        locked = {p["name"]: p["version"] for p in portable.target_packages("windows-x86_64")}
        requirements = (root / "requirements-motion.txt").read_text(encoding="utf-8").splitlines()
        for pin in requirements:
            if pin and not pin.startswith("#"):
                name, version = pin.split("==")
                self.assertIn(f"{pin}; sys_platform == 'win32'", project["dependencies"])
                self.assertEqual(locked[name], version)

    def test_offline_wheels_follow_target_including_indirect_dependencies(self):
        def placeholder(url, expected, cache):
            path = cache / url.rsplit("/", 1)[1]
            path.touch()
            return path

        windows_only = {"numpy", "onnxruntime", "opencv-python-headless", "pywin32", "pyreadline3",
                        "flatbuffers", "coloredlogs", "humanfriendly", "protobuf", "packaging", "sympy", "mpmath"}
        for target in portable.TARGETS:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                runtime = Path(directory)
                with patch.object(portable, "fetch", side_effect=placeholder):
                    sources = portable.package_wheels(runtime, target, runtime)
                names = {item["name"] for item in sources}
                self.assertIn("av", names)
                self.assertEqual(names & windows_only, windows_only if target.startswith("windows") else set())
                lines = (runtime / "wheels.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual({line.split("==")[0] for line in lines}, names)
                for line in lines:
                    self.assertRegex(line, r" --hash=sha256:[a-f0-9]{64}$")

    def test_motion_selftest_rejects_missing_library_or_cpu_provider(self):
        with patch.dict(sys.modules, {"cv2": None}), self.assertRaisesRegex(ValueError, "动作分析运行库"):
            selftest.check_motion_runtime()
        ort = Mock()
        ort.get_available_providers.return_value = []
        with patch.dict(sys.modules, {"cv2": Mock(), "numpy": Mock(), "onnxruntime": ort}):
            with self.assertRaisesRegex(ValueError, "CPU"):
                selftest.check_motion_runtime()
