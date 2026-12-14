"""Analyze a local video and publish auditable source-frame motion references."""
import argparse
import json
from collections import Counter, deque
from pathlib import Path
from statistics import median

from .artifact_staging import staging_directory
from .motion_pose import DETECTION_THRESHOLD, JOINT_THRESHOLD, MODELS, MotionUnavailable, PoseEngine
from .motion_tracking import MAX_GAP, MAX_GAP_SECONDS, GapRepair, IdTracker, camera_shift, scene_flow
from .protocol import check_review_frame_limit, digest


def _decode(source, selected=None):
    import av
    import cv2
    import numpy as np

    with source.open("rb") as handle, av.open(handle) as video:
        stream = next((s for s in video.streams.video if not s.disposition & s.disposition.attached_pic), None)
        if stream is None:
            raise ValueError("原片没有可用的视频流")
        sar = float(stream.sample_aspect_ratio or 1)
        first = previous = None
        for number, frame in enumerate(video.decode(stream), 1):
            check_review_frame_limit(number)
            if frame.pts is None or (previous is not None and frame.pts <= previous):
                raise ValueError(f"原片 F{number} 时间戳缺失或顺序异常")
            previous = frame.pts
            if first is None:
                first = frame.pts
            if selected is not None and number not in selected:
                continue
            image = frame.to_ndarray(format="bgr24")
            if sar > 0 and sar != 1:
                image = cv2.resize(image, (max(1, round(frame.width * sar)), frame.height))
            if frame.rotation % 90:
                raise ValueError("原片的显示旋转角度不是直角，请按制作时间线解码后再分析")
            if frame.rotation:
                image = np.ascontiguousarray(np.rot90(image, frame.rotation // 90))
            yield number, frame.pts - first, frame.time_base, image


def _extract(source, engine, cuts, progress):
    import cv2

    tracker, repair = IdTracker(), GapRepair()
    recent = deque(maxlen=8)
    prior = thumbnail = None
    rows = []
    starts = []
    for number, pts, base, image in _decode(source):
        height, width = image.shape[:2]
        if number == 1:
            size, time_base = (width, height), base
            ratio = min(1., 720 / max(size))
            flow_size = max(1, round(width * ratio)), max(1, round(height * ratio))
            scale = flow_size[0] / width, flow_size[1] / height
        elif size != (width, height) or time_base != base:
            raise ValueError("视频尺寸或时间基在片中变化")
        small = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
        delta = float(cv2.absdiff(small, thumbnail).mean()) if thumbnail is not None else 0.
        thumbnail = small
        cut = number == 1 or (number in cuts if cuts is not None else
                              delta >= 16 and delta > 2.6 * median(recent or [0.]))
        if cut:
            starts.append(number)
            recent.clear()
        else:
            recent.append(delta)
        gray = cv2.cvtColor(cv2.resize(image, flow_size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        shift = None if cut else camera_shift(prior, gray, scale)
        try:
            people, excluded = engine.detect(image)
        except Exception as exc:
            raise MotionUnavailable(f"F{number} 人体姿态推理失败 ({exc})") from exc
        elapsed = float(pts * base)
        tracker.assign(people, elapsed, cut=cut)
        vectors = scene_flow(prior, gray, scale) if not cut and not people else []
        prior = gray
        row = dict(frame=number, pts=pts, time_s=elapsed, shot=len(starts), people=people,
                   camera_shift=shift, scene_flow=vectors, excluded=excluded)
        repair.add(row, gray, scale)
        rows.append(row)
        if progress:
            progress(number)
    if not rows:
        raise ValueError("原片没有可解码的画面")
    if cuts and max(cuts) > len(rows):
        raise ValueError("镜头起点超出原片帧数")
    return rows, dict(width=size[0], height=size[1], time_base=str(time_base), cuts=starts)


def _analyze(source, stage, models, cuts, progress):
    from .motion_qc import CHECKS, inspect_tracks, review_frames, save_evidence

    report = dict(schema_version=1, source_sha256=digest(source), frame_count=0, track_count=0,
                  tracks="tracks.jsonl", status="degraded", reason="", issues=[], evidence=[], review_frames=[])
    rows = []
    try:
        engine = PoseEngine(models)
        rows, metadata = _extract(source, engine, cuts, progress)
    except MotionUnavailable as exc:
        report["reason"] = str(exc)
    else:
        issues = inspect_tracks(rows, metadata["width"], metadata["height"])
        frames = review_frames(rows, issues, metadata["cuts"])
        evidence = []
        (stage / "evidence").mkdir()
        for number, pts, base, image in _decode(source, set(frames)):
            row = rows[number - 1]
            if row["pts"] != pts or metadata["time_base"] != str(base):
                raise ValueError("动作证据与原片时间戳不一致")
            relative = f"evidence/F{number:05d}.jpg"
            save_evidence(image, row, stage / relative)
            evidence.append(relative)
        if len(evidence) != len(frames) or digest(source) != report["source_sha256"]:
            raise ValueError("动作分析期间原片或证据发生变化")
        counts = Counter(joint["source"] for row in rows for p in row["people"] for joint in p["joints"].values())
        ids = {p["id"] for row in rows for p in row["people"]}
        report.update(metadata, status="review" if issues else "ok", issues=issues, evidence=evidence,
                      review_frames=frames, frame_count=len(rows), track_count=len(ids),
                      detected_frames=sum(any(p["detection_confidence"] for p in row["people"]) for row in rows),
                      scene_flow_frames=sum(bool(row["scene_flow"]) for row in rows),
                      joint_counts=dict(counts), models=MODELS, runtime=engine.versions, checks=CHECKS,
                      thresholds=dict(detection=DETECTION_THRESHOLD, joint=JOINT_THRESHOLD,
                                      max_gap_frames=MAX_GAP, max_gap_seconds=MAX_GAP_SECONDS),
                      coordinates="COCO17, display pixels, top-left origin, anatomical left/right")
        if not ids:
            report["reason"] = "未检出可靠人体，请核对原片的遮挡、出画或无人镜头"
    with (stage / "tracks.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    report["tracks_sha256"] = digest(stage / "tracks.jsonl")
    (stage / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding="utf-8")
    return report


def analyze_motion(source, output, *, models=None, cuts=None, progress=None):
    """Analyze local source frames. `cuts` contains 1-based shot starts, `progress` receives a frame number."""
    source = Path(source).resolve(strict=True)
    output = Path(output)
    if cuts is not None:
        cuts = set(cuts)
        if any(type(n) is not int or n < 1 for n in cuts):
            raise ValueError("切镜帧号须为从 1 开始的整数")
    output.mkdir(parents=True, exist_ok=True)
    with staging_directory(output, prefix="motion-") as stage:
        report = _analyze(source, stage, models, cuts, progress)
        if report["evidence"]:
            (output / "evidence").mkdir(exist_ok=True)
        # The report is the publication marker. It only references files from this run.
        (output / "report.json").unlink(missing_ok=True)
        for name in [*report["evidence"], "tracks.jsonl", "report.json"]:
            (stage / name).replace(output / name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--cuts", type=int, nargs="+")
    args = parser.parse_args()
    report = analyze_motion(args.source, args.output, models=args.models, cuts=args.cuts)
    print(json.dumps({key: report[key] for key in ("status", "frame_count", "track_count", "reason")}))
    return 2 if report["status"] == "degraded" else 0


if __name__ == "__main__":
    raise SystemExit(main())
