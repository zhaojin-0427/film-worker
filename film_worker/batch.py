"""Unattended local production. No remote leases or approval manifests are created."""
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

from . import bundles, contact_checks, hardware, job_metrics, media, model, model_recovery, quality, settings
from .artifact_staging import staging_directory
from .processes import ProcessTree
from .production import Production, VIDEO_SUFFIXES, dimensions
from .protocol import digest
from .settings import atomic_json, object_hash
from .state import slot


class LocalProduction(Production):
    """Local jobs use a single read-only self-review plus an optional independent auditor."""

    def run_model(self, text, name, *, resume=None, context_hash=None):
        phase = {'codex-self-review': 'self_review', 'codex-repair': 'engineering_repair',
                 'codex-visual-repair': 'visual_repair'}.get(name, 'author')
        if phase in ('engineering_repair', 'visual_repair'):
            job_metrics.record(self.root, repairs=1)
        with job_metrics.timed(self.root, phase):
            return self.author_segment(text, name, resume=resume, context_hash=context_hash)

    def author_segment(self, text, name, *, resume=None, context_hash=None):
        if os.name != "nt" and name != 'codex-self-review':
            return super().run_model(text, name, resume=resume, context_hash=context_hash)
        from .visual_plan import author
        extra = ""
        if name == "codex-repair":
            extra = text.partition("工程核验")[2][:700]
        elif name == "codex-visual-repair":
            extra = text.partition("独立审核结论如下")[2]
        elif name == "codex-self-review":
            extra = text.split("以下是本工单")[0]
        return author(self, name, extra)

    def package_review(self, scene, meta):
        from .actor_guard import ACTOR_GEOMETRY
        from .palette_check import PaletteAudit
        from .production_palette import PALETTE_VERSION
        from .rig_checks import SNAPSHOT

        source = self.sources["source_video"]
        if digest(source) != self.timeline["source_sha256"]:
            raise ValueError("制作途中原片已更改，停止交付")
        size = self.final_size
        contacts = media.read_json(self.stage / contact_checks.REPORT)
        contact_checks.check(contacts, self.count, self.timeline['source_sha256'], scene=scene,
                             record=self.stage / '制作记录.md')
        if not (self.stage / ACTOR_GEOMETRY).is_file():
            raise ValueError('本地工程缺少 L3 人物快照，无法核验交付骨架')
        with job_metrics.timed(self.root, 'render'):
            frames = self.render(scene, size, "final")
        source = self.root / ("source" + source.suffix.lower())
        with staging_directory(self.root, prefix="local-") as stage:
            for name in ("target", "white_model", "comparison", "model_3d", "meta"):
                (stage / name).mkdir()
            original = stage / "target" / source.name
            white = stage / "white_model/white.mp4"
            comparison = stage / "comparison/comparison.mp4"
            shutil.copyfile(source, original)
            with job_metrics.timed(self.root, 'bind'):
                self.export_scene(scene, stage)
            contacts['rigged'] = digest(stage / 'model_3d/scene.blend')
            atomic_json(stage / 'meta' / contact_checks.REPORT, contacts)
            palette = PaletteAudit(stage / "meta/palette.json")
            read = lambda n: palette.png(n, media.rgb(media.frame_path(frames, n)))
            measurements = {}
            with job_metrics.timed(self.root, 'encode'):
                codec = self.encode_pair(original, size, read, white, comparison, measurements=measurements)
            self.progress("verify_technical")
            with job_metrics.timed(self.root, 'verify'):
                quality.media_report(stage / "meta/video-technical.jsonl", self.order["job_id"],
                                     [("source_video", original), ("white_video", white), ("comparison_video", comparison)],
                                     formal=False, on_frame=palette.video, measurements=measurements)
            palette.finish()
            approved = self.audit_delivery(scene, meta, comparison)
            shutil.copyfile(scene.parent / ACTOR_GEOMETRY, stage / SNAPSHOT)
            shutil.copyfile(meta, stage / "meta/scene.jsonl")
            shutil.copyfile(self.root / "intake/timeline.json", stage / "meta/timeline.json")
            shutil.copyfile(self.stage / "制作记录.md", stage / "meta/制作记录.md")
            if (self.root / "motion").is_dir():
                shutil.copytree(self.root / "motion", stage / "meta/motion")
            atomic_json(stage / 'meta' / job_metrics.FILE, job_metrics.snapshot(self.root))
            report = dict(schema_version=3, type="local_batch", job_id=self.order["job_id"],
                          contact_version=contact_checks.VERSION,
                          source_sha256=self.timeline["source_sha256"], frame_count=self.count,
                          final_size=dimensions(size), environment=self.env, encoder=codec,
                          production_method="codex_trial", dual_role_review=self.dual_role,
                          automatic_review=approved, palette_version=PALETTE_VERSION)
            self.progress("package_delivery")
            archive = self.output / "delivery.zip"
            bundles.build(stage, report, archive)
            return dict(report=report, sha256=digest(archive))


def discover(inputs, *, errors=None):
    """Return files in input order. A batch also keeps failed paths as retryable panel rows."""
    files = {}

    def failed(path, exc):
        message = f"无法扫描输入 {path}，{exc}"[:1024]
        if errors is None:
            logging.warning('%s', message)
        else:
            files.setdefault(path.absolute(), message)

    for item in inputs:
        entries = []
        try:
            if not item.is_dir():
                files[item.resolve()] = None
                continue
            entries.extend(item.iterdir())
        except (OSError, RuntimeError) as exc:
            failed(item, exc)
        # An interrupted directory listing can still yield usable files before the error.
        for path in sorted(entries):
            try:
                if path.suffix.lower() in VIDEO_SUFFIXES.values() and path.is_file():
                    files[path.resolve()] = None
            except (OSError, RuntimeError) as exc:
                failed(path, exc)
    if errors is not None:
        errors.update((path, message) for path, message in files.items() if message)
    return list(files)


def job_request(source, root, config, tools, plan, versions):
    from .motion_pose import MODELS
    from .production_palette import PALETTE_VERSION

    kind = next((mime for mime, suffix in VIDEO_SUFFIXES.items() if suffix == source.suffix.lower()), None)
    if not kind or not source.is_file():
        raise ValueError(f"不支持或找不到视频 {source.name}")
    sha = digest(source)
    profile = settings.production_settings(config, versions, {})
    # Local comparisons use fixed encoding settings. Only remote JPEGs use review_clarity.
    review = dict(dual_role_review=config["dual_role_review"])
    models = config.get("motion_models") or os.getenv("FILM_WORKER_MOTION_MODELS")
    if not models:
        raise ValueError("请指定动作模型目录（--models），本地批量制作需要姿态分析")
    # The inference loader verifies these exact weight digests regardless of installation path.
    key = object_hash([sha, profile, review, plan["backend"], MODELS, "local-11-v18", PALETTE_VERSION,
                       contact_checks.VERSION])
    order = dict(kind="prepare", job_id=key, target_version=1, artifacts=[dict(
        role="source_video", media_type=kind, sha256=sha, size_bytes=source.stat().st_size)])
    return dict(local_batch=True, assignment=dict(input_manifest=order, input_manifest_sha256=object_hash(order)),
                production=profile, tools=tools, review_settings=review, hardware=plan,
                paths={"source_video": str(source)}, environment=settings.environment(config, versions, profile),
                motion_models=str(Path(models).resolve()), resources=str(root / "resources"),
                disk_reserve_gib=config["disk_reserve_gib"], **plan["limits"])


def job_timeline(directory, request):
    cached = directory / "intake/timeline.json"
    if cached.is_file():
        return media.read_json(cached)
    elif probe := request["tools"].get("ffprobe"):
        # Count packets without decoding frames, including containers with no declared frame count.
        command = [probe, "-v", "error", "-select_streams", "V:0", "-count_packets", "-show_entries",
                   "stream=width,height,sample_aspect_ratio,nb_frames,nb_read_packets,duration:stream_side_data=rotation",
                   "-of", "json", request["paths"]["source_video"]]
        try:
            result = subprocess.run(command, capture_output=True, check=True, timeout=30, creationflags=hardware.NO_WINDOW)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("无法读取视频信息，文件可能已损坏或格式不受支持") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("读取视频信息超时") from exc
        streams = json.loads(result.stdout)["streams"]
        if not streams:
            raise ValueError("未找到视频流")
        video = streams[0]
        count = max((int(video[k]) for k in ("nb_frames", "nb_read_packets") if str(video.get(k)).isdigit()),
                    default=0)
        if not count:
            raise ValueError("无法读取视频帧数")
        dw, dh, width, height = media.source_dimensions(video, request["production"]["final_width"])
        return dict(frame_count=count, display_size=[round(dw), round(dh)], width=width, height=height,
                    duration=video.get("duration", 0))
    return {}


def job_disk_bytes(directory, request, timeline=None):
    if timeline is None:
        timeline = job_timeline(directory, request)
    if not timeline:
        return request["hardware"]["disk_estimate_bytes"]
    order = request["assignment"]["input_manifest"]
    source = directory / ("source" + Path(request["paths"]["source_video"]).suffix.lower())
    # Size is sufficient for budgeting. Production still verifies the actual source hash.
    copied = source.is_file() and source.stat().st_size == order["artifacts"][0]["size_bytes"]
    return hardware.estimate_bytes(request["production"], order, timeline, local_batch=True,
                                   source_ready=copied, intake_ready="pts" in timeline,
                                   shared_output=request.get("shared_output", True),
                                   dual_role=request["review_settings"]["dual_role_review"])


def output_volume(root, output):
    """Find the destination volume without creating an empty output directory on failure."""
    while not output.exists() and output != output.parent:
        output = output.parent
    return root if root.stat().st_dev == output.stat().st_dev else output


def execute(directory, request, cancelled):
    atomic_json(directory / "request.json", request)
    for filename in ("error.json", "result.json"):
        (directory / filename).unlink(missing_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for name in ("FILM_WORKER_TOKEN", "OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET",
                 "ALIBABA_CLOUD_ACCESS_KEY_ID", "ALIBABA_CLOUD_ACCESS_KEY_SECRET"):
        env.pop(name, None)
    with (directory / "worker.log").open("ab") as log:
        process = ProcessTree([sys.executable, "-m", "film_worker", "child", str(directory)],
                              cwd=settings.ROOT, env=env, log=log)
        deadline = time.monotonic() + 24 * 3600
        try:
            while process.child.poll() is None:
                if cancelled.wait(.5):
                    raise InterruptedError("已停止批量制作，保留断点")
                if time.monotonic() > deadline:
                    raise TimeoutError("工单超过 24 小时未完成")
        finally:
            process.close(wait_for_children=True)
    if process.child.returncode:
        error = directory / "error.json"
        issue = media.read_json(error) if error.is_file() else {"message": "制作进程中断，详见 worker.log"}
        raise (RuntimeError if issue.get("retryable", True) else ValueError)(issue["message"])
    return media.read_json(directory / "result.json")


def pending_delivery(directory, request):
    """Recover a finished child result after the parent stopped before publication."""
    try:
        result = media.read_json(directory / 'result.json')
        previous = media.read_json(directory / 'request.json')
        order = request['assignment']['input_manifest']
        report = result['report']
        if (previous['assignment'] == request['assignment'] and report['type'] == 'local_batch'
                and report['job_id'] == order['job_id'] and report['source_sha256'] == order['artifacts'][0]['sha256']
                and report['dual_role_review'] == request['review_settings']['dual_role_review']
                and result['sha256'] == digest(directory / 'out/delivery.zip')):
            return result
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    return None


def deliver(directory, dest, result):
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = media.read_json(directory / "request.json")
    # Local ZIPs use ZIP_STORED. Recheck the actual size before copying and unpacking.
    package = directory / "out/delivery.zip"
    required = 2 * package.stat().st_size + request.get("disk_reserve_gib", 0) * hardware.GIB
    if shutil.disk_usage(dest.parent).free < required:
        raise ValueError(f"交付磁盘空间不足，复制和解压后无法保留预设空间 {dest.parent}")
    with staging_directory(dest.parent, prefix=".delivery-") as staging:
        temp = staging / "ready"
        temp.mkdir()
        archive = temp / "delivery.zip"
        shutil.copyfile(package, archive)
        if digest(archive) != result["sha256"]:
            raise ValueError("交付包摘要不一致")
        index = bundles.extract(archive, temp / "files", indexed=True)
        key = request["assignment"]["input_manifest"]["job_id"]
        # The archive and every expanded file have just been hashed here and
        # by indexed extraction. Only a later reuse needs to read them all again.
        validate_package(temp, key, result, index)
        atomic_json(temp / "receipt.json", result)
        # Publish a complete directory in one same-volume rename.
        temp.replace(dest)


def validate_package(path, key, receipt, index):
    from .palette_check import delivery_palette
    from .rig_checks import delivery_rig

    index = dict(index)
    files = index.pop("files")
    entries = {row["path"] for row in files}
    required = {"model_3d/scene.blend", "white_model/white.mp4", "comparison/comparison.mp4", "meta/rig.json",
                "meta/video-technical.jsonl", "meta/motion/report.json", "meta/timeline.json"}
    if (receipt["report"] != index or index["type"] != "local_batch" or index["job_id"] != key
            or len(entries) != len(files) or not required <= entries):
        raise ValueError(f"已有交付内容发生变化，保留原文件 {path}")
    rig = delivery_rig(path / "files", index, entries)
    contact_checks.delivery_contacts(path / 'files', index, entries, rig)
    delivery_palette(path / "files", index, entries)


def completed(path, key):
    if not path.exists():
        return False
    receipt = media.read_json(path / "receipt.json")
    with zipfile.ZipFile(path / "delivery.zip") as archive:
        original = archive.read("index.json")
    index = json.loads(original)
    if ((path / "files/index.json").read_bytes() != original
            or digest(path / "delivery.zip") != receipt["sha256"]
            or any(digest(path / "files" / bundles.safe_path(row["path"])) != row["sha256"] for row in index['files'])):
        raise ValueError(f"已有交付内容发生变化，保留原文件 {path}")
    validate_package(path, key, receipt, index)
    return True


def run_batch(root, config, inputs, output, retries=1, *, cancelled=None, notify=None):
    root = root.resolve()
    output = output.resolve()
    cancelled = cancelled or threading.Event()
    scan_errors = {}
    sources = discover(inputs, errors=scan_errors)
    if not sources:
        raise ValueError("输入目录中没有支持的视频")
    batch = root / "batch"
    batch.mkdir(parents=True, exist_ok=True)
    rows = [dict(source=str(p), state='failed', error=scan_errors[p]) if p in scan_errors
            else dict(source=str(p), state='queued') for p in sources]
    lock = threading.Lock()
    plan, versions = None, {}

    def change(row=None, **updates):
        with lock:
            if row is not None:
                row.update(updates)
            summary = dict(hardware=plan, items=rows, output=str(output), versions=versions,
                           dual_role_review=config["dual_role_review"])
            try:
                atomic_json(batch / "latest.json", summary)
                if notify:
                    notify(summary)
                else:
                    changed = [row] if row is not None else (r for r in rows if r['state'] == 'failed')
                    for item in changed:
                        print(json.dumps(item, ensure_ascii=False), flush=True)
            except Exception:
                logging.exception("批量任务状态发布失败，继续处理其他工单")

    if scan_errors:
        change()
        if len(scan_errors) == len(sources):
            return 1
    tools = settings.resolve_tools(config)
    versions = settings.inspect_tools(tools)
    cfg, plan = hardware.configure(config, tools, root)
    scene_threads = hardware.scene_threads(cfg, plan)
    if scene_threads:
        plan['scene_threads'] = scene_threads
        per_render = max(1, (plan['logical_cpus'] - scene_threads - 1) // cfg['render_slots'])
        cfg['cpu_threads'] = plan['limits']['cpu_threads'] = min(cfg['cpu_threads'], per_render)
    cfg.update({k: v for k, v in model.production_profile(cfg, "白模制作员").items() if k in settings.MODEL_FIELDS})
    capacity = threading.Condition()
    minimum_free = cfg["disk_reserve_gib"] * hardware.GIB
    destination = output_volume(root, output)
    active_bytes = Counter()

    @contextmanager
    def reserve_disk(required):
        with capacity:
            while True:
                if cancelled.is_set():
                    raise InterruptedError("已停止批量制作，保留断点")
                for volume, size in required.items():
                    free = shutil.disk_usage(volume).free
                    if free < minimum_free + active_bytes[volume] + size:
                        if not active_bytes[volume]:
                            raise ValueError(f"磁盘空间不足 {volume}，剩余 {free / hardware.GIB:.2f} GiB，"
                                             f"本单预计用量 {size / hardware.GIB:.2f} GiB，须另预留 {cfg['disk_reserve_gib']} GiB")
                        break
                else:
                    active_bytes.update(required)
                    break
                capacity.wait(.25)
        try:
            yield
        finally:
            with capacity:
                active_bytes.subtract(required)
                capacity.notify_all()

    def process(source, row):
        start = time.monotonic()
        directory = None
        try:
            if cancelled.is_set():
                return change(row, state="cancelled")
            request = job_request(source, root, cfg, tools, plan, versions)
            request["shared_output"] = destination == root
            order = request["assignment"]["input_manifest"]
            key = order["job_id"]
            directory = batch / key[:20]
            target = output / f"{source.stem[:48]}-{key[:12]}"
            with slot(directory, "local", 1, cancelled):
                if completed(target, key):
                    return change(row, state="reused", output=str(target), stats=job_metrics.snapshot(target / 'files/meta'))
                # A new batch gets a fresh bounded retry budget, never reset it inside this run.
                for folder in (model_recovery.location(directory), model_recovery.location(directory) / "auditor"):
                    checkpoint = folder / "state.json"
                    if model_recovery.read_state(checkpoint).get("state") == "timed_out":
                        checkpoint.replace(folder / "last-timeout.json")
                result = pending_delivery(directory, request)
                resumed = result is not None
                if resumed:
                    # Apply the current destination and disk reserve, even on a different volume.
                    atomic_json(directory / 'request.json', request)
                for attempt in range(1, retries + 2):
                    if cancelled.is_set():
                        return change(row, state="cancelled")
                    try:
                        if result is None:
                            timeline = job_timeline(directory, request)
                            required = {root: job_disk_bytes(directory, request, timeline)}
                            if destination != root:
                                required[destination] = 2 * hardware.delivery_bytes(order, timeline)
                        else:
                            required = {destination: 2 * (directory / "out/delivery.zip").stat().st_size}
                        with reserve_disk(required):
                            change(row, state="running", directory=str(directory), attempt=attempt)
                            if result is None:
                                result = execute(directory, request, cancelled)
                            deliver(directory, target, result)
                    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                        if attempt > retries or cancelled.is_set():
                            raise
                        change(row, state="retry", last_error=str(exc))
                        cancelled.wait(2 ** attempt)
                    else:
                        return change(row, state="reused" if resumed else "done", output=str(target), stats=job_metrics.snapshot(directory),
                                      seconds=round(time.monotonic() - start, 2))
        except Exception as exc:
            stats = job_metrics.snapshot(directory) if directory and row.get('directory') else None
            change(row, state="cancelled" if cancelled.is_set() else "failed", error=str(exc)[:1024],
                   seconds=round(time.monotonic() - start, 2), stats=stats)

    with ThreadPoolExecutor(max_workers=cfg["slots"]) as pool:
        futures = [pool.submit(process, source, row) for source, row in zip(sources, rows) if source not in scan_errors]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            cancelled.set()
            raise
    return int(any(row["state"] not in {"done", "reused"} for row in rows))
