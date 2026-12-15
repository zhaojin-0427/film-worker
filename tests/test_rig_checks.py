"""Validate individual L3 instances in legacy Windows reports and new local deliveries."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from film_worker import batch, bundles, contact_checks, media
from film_worker.protocol import digest
from film_worker.production_palette import PALETTE_VERSION
from film_worker.rig_checks import PARENT, SNAPSHOT, validate_rig
from film_worker.settings import atomic_json


def rig_fixture():
    actors, geometry, appearance = [], {}, {}
    for suffix in ("", ".001"):
        name = "舞者" + suffix
        parts = {tag: f"舞者 · {tag}{suffix}" if parent else name for tag, parent in PARENT.items()}
        actors.append(dict(name=name, armature=name + " · 骨架", bones=11, parts=parts))
        for tag, parent in PARENT.items():
            if parent:
                geometry[parts[tag]] = ["fixture", [1, 1, 1], [], 0]
                appearance[parts[tag]] = [parts[parent], "lead", []]
    rig = dict(verified=True, armatures=2, frames=482, bones_per_actor=11, objects_checked=1656,
               bones_checked=22, max_matrix_error=8.344650268554688e-7, tolerance=.0001, actors=actors)
    return rig, dict(schema_version=2, geometry=geometry, appearance=appearance)


class RigChecks(unittest.TestCase):
    def test_windows_reports_allow_both_generations_of_actor_snapshot(self):
        rig, snapshot = rig_fixture()
        for baseline in (None, snapshot["geometry"], snapshot):
            validate_rig(rig, 482, baseline)

    def test_reject_missing_actor_even_with_consistent_report_totals(self):
        rig, snapshot = rig_fixture()
        rig.update(armatures=1, bones_checked=11, actors=rig["actors"][:1])
        for baseline in (snapshot, snapshot["geometry"]):
            with self.assertRaises(ValueError):
                validate_rig(rig, 482, baseline)
        rig.update(armatures=0, bones_checked=0, actors=[], objects_checked=0, max_matrix_error=0)
        for baseline in (None, snapshot, snapshot["geometry"]):
            with self.assertRaises(ValueError):
                validate_rig(rig, 482, baseline)
        validate_rig(rig, 482, {})

    def test_reject_invalid_totals_and_tolerances(self):
        rig, snapshot = rig_fixture()
        for key, value in (("frames", 481), ("verified", 1), ("armatures", 2.0), ("bones_per_actor", 10),
                           ("bones_checked", 11), ("objects_checked", 21), ("tolerance", .01),
                           ("max_matrix_error", .001), ("max_matrix_error", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_rig({**rig, key: value}, 482, snapshot)

    def test_reject_wrong_joint_duplicate_and_cross_actor_bindings(self):
        for defect in ("misnamed", "swapped", "duplicate", "armature", "root", "count", "foreign"):
            rig, snapshot = rig_fixture()
            a, b = rig["actors"]
            parts = a["parts"]
            if defect == "misnamed":
                parts["neck"] = parts.pop("head")
            elif defect == "swapped":
                parts["thigh.L"], parts["thigh.R"] = parts["thigh.R"], parts["thigh.L"]
            elif defect == "duplicate":
                parts["head"] = b["parts"]["head"]
            elif defect == "armature":
                a["armature"] = b["armature"]
            elif defect == "root":
                a["name"] = b["name"]
            elif defect == "count":
                a["bones"] = 10
            else:
                parts["head"], b["parts"]["head"] = b["parts"]["head"], parts["head"]
            for baseline in (None, snapshot, snapshot["geometry"]):
                with self.subTest(defect=defect), self.assertRaises(ValueError):
                    validate_rig(rig, 482, baseline)

    def test_local_export_checks_and_packages_original_cast(self):
        rig, snapshot = rig_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp4"
            source.write_bytes(b"original")
            worker = batch.LocalProduction(root, dict(local_batch=True, paths={"source_video": str(source)},
                tools={"blender": "blender"}, environment={}, resources=str(root / "slots"), render_slots=1,
                assignment=dict(input_manifest=dict(kind="prepare", job_id="job"))))
            worker.count = 482
            worker.final_size = (1920, 1080)
            worker.timeline = {"source_sha256": digest(source)}
            atomic_json(root / "intake/timeline.json", worker.timeline)
            scene = worker.stage / "scene.blend"
            meta = worker.stage / "meta.jsonl"
            scene.write_bytes(b"approved")
            measured = dict(frames=worker.count, contacts=[], severe_frames=0, max_penetration_m=0.)
            clear = dict(corrected_numbers=[], before=measured, after=measured)
            contacts = contact_checks.summarize(dict(
                source_sha256=digest(source), version=contact_checks.VERSION, frames=worker.count,
                verified=True, prepared=digest(scene), actors=[dict(name=a['name'], start=1, end=worker.count,
                body=clear, support=clear) for a in rig['actors']]))
            atomic_json(worker.stage / contact_checks.REPORT, contacts)
            meta.write_bytes(b"{}\n")
            (worker.stage / "制作记录.md").write_bytes(b"fixture")
            worker.render = Mock()
            worker.encode_pair = Mock(return_value="libx264")

            def bind(name, command):
                self.assertEqual(name, "bind-rig")
                Path(command[-2]).write_bytes(b"bound")
                atomic_json(Path(command[-1]), rig)

            worker.run_tool = bind
            with patch.object(batch.quality, "media_report"):
                with self.assertRaisesRegex(ValueError, "人物快照"):
                    worker.package_review(scene, meta)
                worker.render.assert_not_called()
                atomic_json(worker.stage / ".actor-geometry.json", snapshot)
                with self.assertRaisesRegex(ValueError, "配色采样报告"):
                    worker.package_review(scene, meta)

                def bind_with_palette(name, command):
                    bind(name, command)
                    self.assertIn("--local-palette", command)
                    atomic_json(Path(command[-1]).with_name("palette.json"), dict(version=PALETTE_VERSION,
                                size=[1920, 1080], base_srgb={"lead": "#D63A3A"}, cuts=[1, 98], samples=[]))

                worker.run_tool = bind_with_palette
                result = worker.package_review(scene, meta)
                self.assertEqual(result["report"]["schema_version"], 3)
                bundles.extract(worker.output / "delivery.zip", root / "unpacked", indexed=True)
                self.assertEqual(media.read_json(root / "unpacked" / SNAPSHOT), snapshot)
                rig["actors"][0]["bones"] = 10
                with self.assertRaisesRegex(ValueError, "11"):
                    worker.package_review(scene, meta)
