"""Offline technical checks and observed review status for one local batch delivery."""
import argparse
import hashlib
import json
import sys
import zipfile
from contextlib import ExitStack, closing
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image, ImageChops, ImageStat

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from film_worker.palette_check import delivery_palette
from film_worker.rig_checks import delivery_rig
from film_worker.contact_checks import delivery_contacts


WHITE = "white_model/white.mp4"
PAIR = "comparison/comparison.mp4"
REQUIRED = {WHITE, PAIR, "model_3d/scene.blend", "meta/rig.json", "meta/motion/report.json",
            "meta/video-technical.jsonl", "meta/timeline.json"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def package(root, original):
    folder = root / "files"
    receipt = json.loads((root / "receipt.json").read_bytes())
    report = receipt["report"]
    path = root / "delivery.zip"
    check(digest(path) == receipt["sha256"], "delivery.zip SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        raw = archive.read("index.json")
        check(raw == (folder / "index.json").read_bytes(), "index.json mismatch")
        index = json.loads(raw)
        rows = index.pop("files")
        check(index == report and report["type"] == "local_batch", "receipt report mismatch")
        entries = {row["path"]: row for row in rows}
        check(len(entries) == len(rows) == len(archive.infolist()) - 1 and REQUIRED <= entries.keys()
              and set(archive.namelist()) == {"index.json", *entries}, "missing or duplicate package entries")
        for name, row in entries.items():
            file = (folder / name).resolve()
            check(file.is_relative_to(folder.resolve()) and file.is_file(), f"invalid file: {name}")
            check(file.stat().st_size == row["size_bytes"] == archive.getinfo(name).file_size
                  and digest(file) == row["sha256"], f"file mismatch: {name}")
            with archive.open(name) as member:
                check(hashlib.file_digest(member, "sha256").hexdigest() == row["sha256"], f"ZIP mismatch: {name}")
    targets = [name for name in entries if name.startswith("target/source.")]
    check(len(targets) == 1 and entries[targets[0]]["sha256"] == report["source_sha256"], "source mismatch")
    if original is not None:
        check(digest(original) == report["source_sha256"], "original source SHA-256 mismatch")
    return report, targets[0], entries


def audio(path, role, timeline):
    with av.open(str(path)) as container:
        tracks = container.streams.audio
        expected = timeline["audio_index"]
        if role == "source":
            check((tracks[0].index if tracks else None) == expected, "source audio index mismatch")
        else:
            check(len(tracks) == int(expected is not None), f"{role} audio track count mismatch")
        if not tracks:
            return None
        stream = tracks[0]
        codec = stream.codec_context
        if role != "source":
            check((codec.name, codec.sample_rate, codec.channels) == ("aac", 48000, 2), f"{role} audio format")
        samples = 0
        for frame in container.decode(stream):
            check(not frame.is_corrupt, f"{role} corrupt audio")
            if role != "source":
                check(frame.pts is not None and frame.pts * frame.time_base == Fraction(samples, 48000),
                      f"{role} discontinuous audio at sample {samples}")
            samples += frame.samples
        check(samples > 0, f"{role} empty audio")
        if role != "source":
            # A decoder may emit the padded tail of the final AAC access unit.
            target = round(Fraction(timeline["duration"]) * 48000)
            check(abs(samples - target) <= codec.frame_size, f"{role} audio duration mismatch")
        return dict(codec=codec.name, channels=codec.channels, rate=codec.sample_rate, samples=samples)


def decoded(path, role, size, times, summary):
    with av.open(str(path)) as container:
        video = [s for s in container.streams.video if not s.disposition & av.stream.Disposition.attached_pic]
        check(video and (role == "source" or len(video) == 1), f"{role} video stream count")
        stream = video[0]
        check(role == "source" or stream.codec_context.name == "h264", f"{role} video codec")
        summary.update(size=size, codec=stream.codec_context.name, bitrate=stream.bit_rate, frames=0)
        for i, frame in enumerate(container.decode(stream)):
            check(i < len(times) - 1, f"{role} extra frame {i + 1}")
            check(not frame.is_corrupt and (frame.width, frame.height) == size, f"{role} invalid frame {i + 1}")
            check(frame.pts is not None, f"{role} missing PTS at frame {i + 1}")
            pts = frame.pts * frame.time_base
            if i == 0:
                start = pts if role == "source" else 0
            check(pts - start == times[i], f"{role} PTS mismatch at frame {i + 1}")
            summary["frames"] += 1
            yield frame
        check(summary["frames"] == len(times) - 1, f"{role} frame count mismatch: {summary['frames']}")
        origin = stream.start_time * stream.time_base if stream.start_time is not None else start
        end = origin + stream.duration * stream.time_base if stream.duration else None
        if end is None or end <= pts:
            end = pts + frame.duration * frame.time_base
        check(end - start == times[-1], f"{role} end time mismatch")
        summary.update(pts_verified=True, duration_s=str(end - start))


def thumbnail(frame, pair=False):
    width, height = 128, 144 if pair else 72
    if frame.rotation % 180 == 90:
        width, height = height, width
    image = frame.to_image(width=width, height=height, interpolation="AREA")
    return image.rotate(frame.rotation, expand=True) if frame.rotation else image


def mae(a, b):
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3


class Alignment:
    def __init__(self):
        self.errors = []
        self.other = self.previous = self.following = 0.0
        self.last = None

    def add(self, pane, reference, other):
        self.errors.append(mae(pane, reference))
        self.other += mae(pane, other)
        if self.last:
            past_pane, past_reference = self.last
            self.previous += mae(pane, past_reference)
            self.following += mae(past_pane, reference)
        self.last = pane, reference

    def result(self):
        n = len(self.errors)
        peak = max(self.errors)
        result = dict(mean=round(sum(self.errors) / n, 4), max=round(peak, 4),
                      worst_frame=self.errors.index(peak) + 1, other_reference=round(self.other / n, 4))
        if n > 1:
            result.update(previous_reference=round(self.previous / (n - 1), 4),
                          next_reference=round(self.following / (n - 1), 4))
        return result


def inspect_frames(streams, times):
    upper, lower = Alignment(), Alignment()
    black = {name: [] for name in ("source", "white", "comparison", "top", "bottom")}
    runs, anchors = {name: [] for name in ("source", "white", "top", "bottom")}, {}
    for i, frames in enumerate(zip(*streams, strict=True)):
        for role, frame in zip(("source", "white", "comparison"), frames):
            gray = frame.reformat(format="gray")
            plane = gray.planes[0]
            luma = Image.frombuffer("L", (gray.width, gray.height), plane, "raw", "L", plane.line_size, 1)
            if luma.getextrema()[1] <= 5:
                black[role].append(i + 1)
            if role == "comparison":
                # H.264 filtering may bleed into the first two lines across the join.
                mid = gray.height // 2
                pad = min(2, mid - 1)
                for name, y, end in (("top", 0, mid - pad), ("bottom", mid + pad, gray.height)):
                    if luma.crop((0, y, gray.width, end)).getextrema()[1] <= 5:
                        black[name].append(i + 1)
        source, white, pair = thumbnail(frames[0]), thumbnail(frames[1]), thumbnail(frames[2], True)
        top, bottom = pair.crop((0, 0, 128, 72)), pair.crop((0, 72, 128, 144))
        upper.add(top, source, white)
        lower.add(bottom, white, source)
        for name, image in zip(runs, (source, white, top, bottom)):
            if name not in anchors or mae(anchors[name], image) > 0.5:
                anchors[name] = image
                runs[name].append([i + 1, i + 1])
            runs[name][-1][1] = i + 1
    still = {key: [[a, b] for a, b in spans if b > a and times[b] - times[a - 1] >= 1]
             for key, spans in runs.items()}
    return dict(black_frames=black, still_ranges_1s_mae_le_0_5=still,
                rgb_mae_128x72=dict(top_vs_source=upper.result(), bottom_vs_white=lower.result()))


def verify(root, original=None):
    report, source, entries = package(root, original)
    folder = root / "files"
    timeline = json.loads((folder / "meta/timeline.json").read_bytes())
    motion = json.loads((folder / "meta/motion/report.json").read_bytes())
    count = report["frame_count"]
    check(motion["frame_count"] == count and motion["status"] in ("ok", "review") and
          motion["source_sha256"] == timeline["source_sha256"] == report["source_sha256"], "motion report mismatch")
    try:
        rig = delivery_rig(folder, report, entries)
    except ValueError as exc:
        raise ValueError(f"rig report mismatch: {exc}") from exc
    palette = delivery_palette(folder, report, entries)
    contacts = delivery_contacts(folder, report, entries, rig)
    times = [t * Fraction(timeline["time_base"]) for t in timeline["pts"] + [timeline["end"]]]
    check(len(times) == count + 1 and count > 0 and times[0] == 0 and times[-1] == Fraction(timeline["duration"])
          and all(a < b for a, b in zip(times, times[1:])), "invalid timeline")
    width, height = timeline["width"], timeline["height"]
    check(report["final_size"] == dict(width=width, height=height), "final size mismatch")
    videos = {}
    with ExitStack() as stack:
        streams = []
        for role, name, size in (("source", source, tuple(timeline["source_size"])),
                                 ("white", WHITE, (width, height)), ("comparison", PAIR, (width, 2 * height))):
            videos[role] = dict(audio=audio(folder / name, role, timeline))
            frames = decoded(folder / name, role, size, times, videos[role])
            streams.append(stack.enter_context(closing(frames)))
        metrics = inspect_frames(streams, times)
    black = metrics["black_frames"]
    # The local producer can only package a scene after full-timeline self-review.
    author_checked = (report.get("production_method") == "codex_trial"
                      and report.get("environment", {}).get("model_evidence") == "observed"
                      and entries.get("meta/制作记录.md", {}).get("size_bytes", 0) > 0)
    independent_checked = bool(report.get("automatic_review", {}) and report["automatic_review"].get("inspected"))
    review_missing = not author_checked or bool(report.get("dual_role_review") and not independent_checked)
    return dict(technical_passed=not (black["white"] or black["comparison"]), job_id=report["job_id"],
                source_sha256=report["source_sha256"], original_checked=original is not None, videos=videos,
                motion_status=motion["status"], contacts=contacts, palette=palette,
                rig_report={k: v for k, v in rig.items() if k != "actors"},
                author_review_recorded=author_checked, independent_review_recorded=independent_checked,
                visual_review_required=review_missing, **metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path, help="Check against the original input file as well")
    args = parser.parse_args(argv)
    try:
        result = verify(args.directory, args.source)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError, zipfile.BadZipFile) as exc:
        result = dict(technical_passed=False, error=str(exc))
    print(json.dumps(result, allow_nan=False))
    return int(not result["technical_passed"])


if __name__ == "__main__":
    sys.exit(main())
