"""Node supervisor, lease watchdogs and reconciliation."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import bundles, hardware, oss_delivery, quality
from .model_recovery import ResumeLease, location as recovery_location
from .progress import Progress, panel_details
from .processes import ProcessTree
from .protocol import (LOCAL_REVIEW_MODE, REJECTED_FRAMES_MODE, REVIEW_STORAGE_HEADER, REVIEW_UPLOAD_HEADER,
                       Client, Interrupted, ProtocolError, ReviewFrameLimitError, Transfer,
                       check_review_frame_limit, digest, key, opaque, valid_digest)
from .secrets import read_oss_keys
from .settings import (KINDS, REVIEW_FIELDS, REVIEW_JPEG, ROOT, atomic_json, environment, inspect_tools, object_hash,
                       production_settings, registration, resolve_tools, validate_config)
from .state import State, StateBusy, identity, slot


MAX_PRODUCTION_SECONDS = 24 * 60 * 60
ROLE_TYPES = {
    "scene_bundle": "application/zip", "review_bundle": "application/zip", "version_manifest": "application/json",
    "source_timeline": "application/json", "production_report": "application/json", "shot_metadata": "application/x-ndjson",
    "delivery_bundle": "application/zip", "white_video": "video/mp4", "comparison_video": "video/mp4",
}

OUTPUT_ROLES = {
    "prepare": {"source_timeline", "scene_bundle", "shot_metadata", "review_bundle", "version_manifest", "production_report"},
    "revise": {"scene_bundle", "shot_metadata", "review_bundle", "version_manifest", "production_report"},
    "finalize": {"white_video", "comparison_video", "delivery_bundle"},
}


def read(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("本机作业记录格式错误")
    return value


def saved_assignment(row):
    assignment = json.loads(row["assignment"])
    opaque(assignment["job_id"])
    opaque(assignment["work_id"])
    opaque(assignment["lease"]["lease_id"])
    if identity(assignment) != (row["work"], row["number"]) or assignment["kind"] not in KINDS:
        raise ValueError("本机工单身份不符")
    return assignment


def output_roles(assignment):
    roles = OUTPUT_ROLES[assignment["kind"]]
    if oss_delivery.uses_objects(assignment) and assignment["kind"] != "finalize":
        return (roles - {"scene_bundle"}) | {"review_index"}
    return roles - {"scene_bundle"} if "review_storage" in assignment["input_manifest"] else roles


def archive_hashes(archive, stopped, *, exclude=()):
    entries = archive.infolist()
    if len(entries) > bundles.MAX_FILES or sum(item.file_size for item in entries) > bundles.MAX_EXPANDED:
        raise ValueError("交付归档超过允许大小")
    actual, seen = {}, set()
    for item in entries:
        name = bundles.safe_path(item.orig_filename).as_posix()
        if name.casefold() in seen or item.file_size > max(item.compress_size, 1) * 1000:
            raise ValueError("交付归档存在重复路径或异常压缩率")
        seen.add(name.casefold())
        if name in exclude:
            continue
        checksum = hashlib.sha256()
        with archive.open(item) as source:
            while block := source.read(4 * 1024**2):
                if stopped.is_set():
                    raise Interrupted
                checksum.update(block)
        actual[name] = dict(size_bytes=item.file_size, sha256=checksum.hexdigest())
    return actual


def attempt_history(root, state):
    history = []
    pending = state.rows(limit=18, states=oss_delivery.DELIVERY_STATES)
    seen = {(row["work"], row["number"]) for row in pending}
    recent = [row for row in state.rows(limit=18) if (row["work"], row["number"]) not in seen]
    for row in (pending + recent)[:18]:
        try:
            assignment = saved_assignment(row)
        except (ValueError, KeyError, TypeError):
            history.append(dict(job_id="?", work_id=row["work"], attempt=row["number"], kind="?",
                                status="failed", message="本机工单记录损坏，已隔离"))
            continue
        status = state.setting("job:" + assignment["job_id"]) or {}
        details = dict(job_id=assignment["job_id"], work_id=row["work"], attempt=row["number"],
                       kind=assignment["kind"], status=row["status"], message=row["message"],
                       job_state=status.get("job_state"), delivery_versions=status.get("delivery_versions", []))
        if isinstance(assignment.get("oss"), dict):
            details["oss_delivery"] = assignment["oss"].get("delivery")
            if details["oss_delivery"] == "manual" and row["status"] in oss_delivery.DELIVERY_STATES:
                directory = root / "work" / opaque(row["work"]) / str(row["number"])
                path = oss_delivery.manual_path(directory, assignment)
                if path.is_file():
                    details["submission_path"] = str(path)
        history.append(details)
    return history


class LeaseWatch:
    def __init__(self, transfer, seconds, deadline, progress, events):
        self.transfer = transfer
        self.stop = transfer.stop
        self.seconds = seconds
        self.progress = progress
        self.events = events
        self.deadline = deadline
        self.closed = threading.Event()
        self.confirmed = threading.Event()
        self.directive = ""
        self.worker = threading.Thread(target=self.watch, daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.closed.set()
        self.worker.join(timeout=12)

    def wait_for_confirmation(self):
        while self.worker.is_alive() and not self.stop.is_set():
            if self.confirmed.wait(0.1) and not self.stop.is_set():
                return
        raise Interrupted

    def watch(self):
        resume = getattr(self.transfer, "resume_lease", None)
        while not self.closed.is_set() and not self.stop.is_set():
            before = time.monotonic()
            if before >= self.deadline:
                break
            try:
                status = self.progress()
                ticket = resume.pending() if resume is not None else None
                response, _ = self.transfer.api.json("POST", f"/work/{self.transfer.work}/heartbeat",
                                                     body=status, headers=self.transfer.headers,
                                                     timeout=max(0.2, min(7, self.deadline - before)))
                directive = response["directive"]
                if directive != "continue":
                    self.directive = directive
                    break
                now = datetime.fromisoformat(response["server_time"])
                expires = datetime.fromisoformat(response["expires_at"])
                self.deadline = before + (expires - now).total_seconds() - 2
                if self.deadline <= time.monotonic():
                    self.directive = "lease_expired"
                    break
                if ticket and not self.stop.is_set():
                    resume.grant(ticket, self.deadline)
                self.confirmed.set()
                self.events.send(status)
                next_pulse = min(time.monotonic() + self.seconds, self.deadline)
                while not self.stop.is_set() and time.monotonic() < next_pulse:
                    if self.closed.wait(min(1.0, max(0, next_pulse - time.monotonic()))):
                        break
                    if resume is not None and resume.pending():
                        break
            except ProtocolError as exc:
                if not exc.retryable or exc.status in {401, 403, 409}:
                    self.directive = exc.code
                    break
                self.closed.wait(max(0, min(2, self.deadline - time.monotonic())))
            except (KeyError, ValueError, OSError, TypeError, OverflowError):
                self.directive = "invalid_control"
                break
        if not self.closed.is_set():
            self.stop.set()


class Events:
    def __init__(self, state, assignment, transfer):
        self.state = state
        self.assignment = assignment
        self.transfer = transfer
        self.lock = threading.Lock()

    def send(self, status, *, level="info", message=None):
        with self.lock:
            try:
                self.state.event(self.assignment, status, level=level, message=message)
                batch = self.state.queued_events(self.assignment)
                if not batch or self.transfer.stop.is_set():
                    return
                token = key(self.transfer.work, self.transfer.headers["X-Lease-Id"], batch)
                result, _ = self.transfer.api.json("POST", f"/work/{self.transfer.work}/events", body={"events":batch},
                                                  headers={**self.transfer.headers, "Idempotency-Key":token}, timeout=4)
                acknowledged = result["accepted_through"]
                if batch[0]["sequence"] <= acknowledged <= batch[-1]["sequence"]:
                    self.state.accept_events(self.assignment, acknowledged)
            except (ProtocolError, KeyError, ValueError, TypeError, StateBusy):
                # Retry any persisted events on the next pulse. Progress reporting is optional.
                pass


class Scheduler:
    def __init__(self, config, root, token, *, test_http=False):
        config = validate_config(config)
        self.root = root
        self.state = State(root)
        self.api = Client(config["server"], token, test_http=test_http, certificates=root / "certificates")
        self.tools = resolve_tools(config)
        self.versions = inspect_tools(self.tools)
        self.cfg, self.hardware = hardware.configure(config, self.tools, root)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.cfg["slots"])
        self.active = {}
        self.stop = threading.Event()
        self.drain = threading.Event()
        if self.state.setting("claims_paused") is True:
            self.drain.set()
        self.stop_after_drain = threading.Event()
        self.lock = threading.Lock()
        self.staleness = {}
        self.delivery_checks = {}
        self.recover_requested = threading.Event()
        self.status = dict(connection="connecting", last_success=None)
        self.session = {}
        scope = key(config["server"], config["node_key"])
        previous = self.state.setting("node_instance")
        if previous and previous["scope"] == scope:
            self.instance_id = previous["id"]
        else:
            self.instance_id = str(uuid.uuid4())
            self.state.set("node_instance", {"scope": scope, "id": self.instance_id})

    def summary(self):
        with self.lock:
            active = list(self.active.items())
            state = {**self.status, "draining": self.drain.is_set(), "stopping": self.stop_after_drain.is_set(),
                     "slots": self.cfg["slots"], "free_gib": shutil.disk_usage(self.root).free // 1024**3,
                     "versions": self.versions, "hardware": self.hardware}
        attempts = []
        for (work, number), attempt in active:
            directory, kind = attempt["directory"], attempt["kind"]
            progress = self.current(directory, attempt["progress"])
            attempts.append(dict(work_id=work, attempt=number, job_id=attempt["job_id"], kind=kind,
                                 **progress, details=panel_details(directory, progress, kind)))
        return {**state, "active": attempts, "history": attempt_history(self.root, self.state)}

    @staticmethod
    def current(directory, fallback):
        path = directory / "progress.json"
        try:
            saved = read(path)
            if isinstance(saved.get("stage"), str) and {"completed", "total"} <= saved.keys():
                return saved
        except (OSError, ValueError):
            pass
        return fallback.copy()

    def note(self, status, success=False, *, detail=None):
        with self.lock:
            self.status["connection"] = status
            self.status["detail"] = detail
            if success:
                self.status["last_success"] = datetime.now(timezone.utc).isoformat()

    def run(self):
        retry = 1
        next_poll = 0
        heartbeat_at = 0
        next_reconcile = 0
        next_delivery_check = 0
        accept = True
        try:
            while not self.stop.is_set():
                with self.lock:
                    if self.stop_after_drain.is_set() and not self.active:
                        break
                try:
                    if not self.session:
                        payload = registration(self.cfg, self.instance_id, self.versions)
                        self.work_kinds = payload["capabilities"]["work_kinds"]
                        self.session, _ = self.api.json("POST", "/workers/register", body=payload,
                                                         headers={"Idempotency-Key": key(self.instance_id, payload, LOCAL_REVIEW_MODE,
                                                                                         REJECTED_FRAMES_MODE),
                                                                  REVIEW_STORAGE_HEADER: LOCAL_REVIEW_MODE,
                                                                  REVIEW_UPLOAD_HEADER: REJECTED_FRAMES_MODE})
                        self.recover()
                    now = time.monotonic()
                    with self.lock:
                        ids = [w for w, n in self.active]
                    if now >= heartbeat_at:
                        body = dict(instance_id=self.instance_id,
                                    available_slots=hardware.available_slots(self.cfg, self.hardware, self.root, len(ids)),
                                    active_work_ids=ids)
                        if self.drain.is_set():
                            body["available_slots"] = 0
                        answer, _ = self.api.json("POST", f"/workers/{opaque(self.session['worker_id'])}/heartbeat", body=body)
                        accept = answer["accept_claims"]
                        heartbeat_at = now + self.session["heartbeat_seconds"]
                        self.note("connected", True)
                    if now >= next_reconcile or self.recover_requested.is_set():
                        self.recover_requested.clear()
                        self.recover()
                        self.reconcile()
                        next_reconcile = time.monotonic() + 60
                    if now >= next_delivery_check:
                        self.poll_deliveries()
                        next_delivery_check = time.monotonic() + 4
                    if accept and now >= next_poll and not (
                            self.drain.is_set() or self.stop_after_drain.is_set()):
                        with self.lock:
                            active = len(self.active)
                        free = hardware.available_slots(self.cfg, self.hardware, self.root, active)
                        wait = self.claim() if free > 0 else 1
                        next_poll = time.monotonic() + wait
                    retry = 1
                    self.stop.wait(0.25)
                except StateBusy as exc:
                    self.recover_requested.set()
                    self.note("state_busy", detail=str(exc))
                    self.stop.wait(1)
                except ProtocolError as exc:
                    self.note(exc.code)
                    if exc.status in (401, 403, 404) or exc.code == "worker_unknown":
                        self.session = {}
                    self.stop.wait(max(retry, min(exc.retry_after or 0, 60)))
                    retry = min(30, retry * 2)
                except ValueError as exc:
                    self.note("configuration_error",detail=str(exc))
                    self.stop.wait(5)
                except (OSError, KeyError, TypeError) as exc:
                    self.note("configuration_error",detail=type(exc).__name__)
                    self.stop.wait(5)
        finally:
            with self.lock:
                for active in self.active.values():
                    active["stop"].set()
            self.pool.shutdown(wait=True, cancel_futures=True)

    def claim(self):
        pending = self.state.setting("claim")
        if not pending or (pending["body"]["instance_id"], pending["body"]["worker_id"]) != (
                self.instance_id, self.session["worker_id"]):
            # Short polls allow a node heartbeat and drain even behind a slow server.
            pending = {"key": str(uuid.uuid4()), "body": dict(worker_id=self.session["worker_id"],
                       instance_id=self.instance_id, wait_seconds=min(5, self.session["claim_wait_max_seconds"]),
                       work_kinds=self.work_kinds)}
            self.state.set("claim", pending)
        start = time.monotonic()
        assignment, wait = self.api.json("POST", "/work/claim", body=pending["body"],
                                         headers={"Idempotency-Key": pending["key"]}, timeout=10)
        if assignment:
            try:
                work, attempt = identity(assignment)
                lease = assignment["lease"]
                opaque(work)
                opaque(assignment["job_id"])
                opaque(lease["lease_id"])
                if (lease["worker_id"] != self.session["worker_id"] or assignment["kind"] not in KINDS or
                        type(attempt) is not int or attempt < 1 or type(lease["fence"]) is not int or lease["fence"] < 1):
                    raise ValueError("服务端返回的租约身份无效")
            except (KeyError, TypeError, ValueError):
                # An unusable response would otherwise be replayed on every claim.
                self.state.set("claim", None)
                raise
            if self.state.start(assignment):
                self.launch(assignment, start + self.session["lease_seconds"] - 2)
        self.state.set("claim", None)
        return wait or 0

    def check_assignment(self, assignment):
        order = assignment["input_manifest"]
        expected = (assignment["job_id"], assignment["work_id"], assignment["kind"])
        if (order["job_id"], order["work_id"], order["kind"]) != expected or assignment["kind"] not in KINDS:
            raise ValueError("工单和输入清单的标识不一致")
        if object_hash(order) != assignment["input_manifest_sha256"]:
            raise ValueError("输入清单摘要不匹配")
        profile = production_settings(self.cfg, self.versions, order)
        if quality.policy(profile) not in {"codex_trial", "human_required"} or not quality.may_author(profile, order["kind"]):
            raise WorkFailure(dict(code="input_invalid", message="工单的制作策略不允许自动制作", retryable=False))
        if "oss" in assignment:
            oss_delivery.validate_assignment(assignment)
            if assignment["oss"]["delivery"] == "auto" and not read_oss_keys(self.root):
                raise WorkFailure(dict(code="dependency_unavailable", message="请在本机节点配置中保存 OSS AccessKey",
                                       retryable=True))
        if "review_upload" in order and (order["kind"] != "revise" or order["review_upload"] != REJECTED_FRAMES_MODE):
            raise WorkFailure(dict(code="input_invalid", message="工单的审核包上传模式不受支持", retryable=False))
        roles = {artifact["role"]: artifact for artifact in order["artifacts"]}
        if roles["source_video"]["size_bytes"] <= 0 or len(roles) != len(order["artifacts"]):
            raise ValueError("工单包含空原片或重复的工件角色")
        inputs = {role: artifact for role, artifact in roles.items() if role not in {"rules_bundle", "workflow_bundle"}}
        if assignment["kind"] == "finalize" and not {"source_timeline", "version_manifest", "approval_manifest"} <= inputs.keys():
            raise WorkFailure(dict(code="input_invalid", message="出片缺少时间线、基版或审批清单", retryable=False))
        if "review_storage" in order:
            if order["review_storage"] != {"mode": LOCAL_REVIEW_MODE, "instance_id": self.instance_id}:
                raise WorkFailure(dict(code="input_invalid", message="本地审片工单未派给绑定的执行端实例", retryable=False))
            required = {"source_video"}
            if assignment["kind"] != "prepare":
                required |= {"source_timeline", "shot_metadata", "version_manifest", "approval_manifest"}
            if assignment["kind"] == "revise":
                required.add("feedback_manifest")
            if set(inputs) != required:
                raise WorkFailure(dict(code="input_invalid", message="本地审片工单的输入角色不符", retryable=False))
        return profile, inputs

    def local_review_directory(self, assignment, sha):
        sha = valid_digest(sha)
        try:
            retained = read(self.root / "local-reviews" / opaque(assignment["job_id"]) / (sha + ".json"))
            number = retained["attempt"]
            if type(number) is not int or number < 1:
                raise ValueError("无效的本地尝试号")
            folder = self.root / "work" / opaque(retained["work_id"]) / str(number)
            manifest = folder / "out/version.json"
            version = read(manifest)
            if digest(manifest) != sha or version["review_storage"] != assignment["input_manifest"]["review_storage"]:
                raise ValueError("本地版本摘要或执行端实例不符")
            if not self.has_local_review(folder, version):
                raise ValueError("本地审片产物不完整")
            return folder
        except (OSError, ValueError, KeyError, TypeError):
            raise WorkFailure(dict(code="input_invalid", message="本机缺少可核验的基版产物，请恢复本机作业目录后重试",
                                   retryable=False)) from None

    @staticmethod
    def has_local_review(folder, version):
        scene = folder / "out/scene.zip"
        return (scene.is_file() and digest(scene) == version["scene_bundle_sha256"]
                and (folder / "out/review.zip").is_file()
                and all((folder / "local-review" / bundles.safe_path(frame["white_png_path"])).is_file()
                        for frame in version["frames"]))

    def launch(self, assignment, deadline, pending=None):
        ident = identity(assignment)
        folder = self.root / "work" / opaque(assignment["work_id"]) / str(assignment["lease"]["attempt"])
        current = {"directory": folder, "stop": threading.Event(),
                   "job_id": assignment["job_id"], "kind": assignment["kind"],
                   "progress": dict(stage="received", completed=0, total=None)}
        with self.lock:
            if any(work == ident[0] for work, _ in self.active) or len(self.active) >= self.cfg["slots"]:
                return False
            self.active[ident] = current
        heartbeat_seconds = self.session["lease_heartbeat_seconds"]
        self.pool.submit(self.execute, assignment, deadline, heartbeat_seconds, current, pending)
        return True

    def work_status(self, assignment):
        current = self.api.json("GET", f"/jobs/{opaque(assignment['job_id'])}/status?work_id={opaque(assignment['work_id'])}")[0]
        if (not isinstance(current, dict) or current.get("job_id") != assignment["job_id"]
                or current.get("work_id") != assignment["work_id"] or type(current.get("attempt")) is not int
                or not isinstance(current.get("job_state"), str) or not isinstance(current.get("work_state"), str)):
            raise ProtocolError(0, "invalid_work_status")
        return current

    def saved_attempts(self, rows):
        for row in rows:
            try:
                assignment = saved_assignment(row)
            except (ValueError, KeyError, TypeError):
                if row["status"] == "active" or row["status"] in oss_delivery.DELIVERY_STATES:
                    self.state.mark(dict(work_id=row["work"], lease=dict(attempt=row["number"])),
                                    status="failed", message="本机工单记录损坏，已隔离")
                continue
            yield row, assignment

    def settled(self, assignment, current, pending=None):
        if current["attempt"] == assignment["lease"]["attempt"]:
            if current["work_state"] == "leased":
                return False
            if current["work_state"] == "succeeded":
                self.accept_receipt(assignment, current.get("receipt"), pending)
                return True
            if self.update_delivery(assignment, current):
                return True
        status = "failed" if current["work_state"] == "failed" else "interrupted"
        self.state.mark(assignment, status=status, message=current.get("failure_message") or current["work_state"])
        return True

    def accept_receipt(self, assignment, receipt, pending=None):
        if (not isinstance(receipt, dict) or receipt.get("attempt") != assignment["lease"]["attempt"]
                or not receipt.get("receipt_id")):
            raise ValueError("提交回执不属于本次尝试")
        if "oss" not in assignment:
            if isinstance(pending, str):
                pending = json.loads(pending)
            if (receipt.get("state") != "succeeded" or any(receipt.get(k) != assignment[k] for k in ("work_id", "job_id", "kind"))
                    or receipt.get("version") != assignment["input_manifest"]["target_version"]):
                raise ValueError("提交回执与工单不符")
            outputs = {item["role"]: item for item in receipt["artifacts"]}
            if (len(receipt["artifacts"]) != len(outputs) or outputs.keys() != output_roles(assignment)
                    or pending is not None and outputs != {item["role"]: item for item in pending["outputs"]}):
                raise ValueError("提交回执与产物不符")
        self.state.mark(assignment, status="succeeded", receipt=receipt)

    def recover(self):
        with self.lock:
            active = set(self.active)
        free = self.cfg["slots"] - len(active)
        for row, assignment in self.saved_attempts(self.state.rows(only_open=True)):
            if (row["work"], row["number"]) in active:
                continue
            try:
                current = self.work_status(assignment)
                if self.settled(assignment, current, row["pending"]) or free <= 0:
                    continue
                transfer = Transfer(self.api, assignment, self.stop, self.root / "cache/sha256")
                start = time.monotonic()
                control, _ = self.api.json("POST", f"/work/{transfer.work}/heartbeat", headers=transfer.headers,
                                           body=dict(stage="recover", completed=0, total=None))
                if control["directive"] == "continue":
                    seconds = (datetime.fromisoformat(control["expires_at"]) -
                               datetime.fromisoformat(control["server_time"])).total_seconds()
                    if self.launch(assignment, start+seconds-2, row["pending"]):
                        free -= 1
                else:
                    self.state.mark(assignment, status="interrupted", message=control["directive"])
            except ProtocolError as exc:
                if exc.status in (401, 403):
                    raise
                self.state.mark(assignment, status="active" if exc.retryable else "interrupted", message=exc.code)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.state.mark(assignment, status="failed", message=f"恢复工单失败 · {type(exc).__name__}")

    def update_delivery(self, assignment, current):
        if "oss" not in assignment or current["attempt"] != assignment["lease"]["attempt"]:
            return False
        state = current["work_state"]
        if state in oss_delivery.DELIVERY_STATES:
            message = ("云端校验未通过，请在 247 查看原因并重新上传正确批次的 ZIP"
                       if state == "awaiting_manual" and current.get("failure") == "integrity_failed" else None)
            self.state.mark(assignment, status=state, message=message)
        elif state == "succeeded" and (receipt := current.get("receipt")) and receipt["attempt"] == current["attempt"]:
            self.state.mark(assignment, status="succeeded", receipt=receipt)
        elif state == "failed":
            self.state.mark(assignment, status="failed", message=(current.get("failure_message") or current.get("failure")
                                                                   or "云端交付校验失败"))
        else:
            return False
        return True

    def poll_deliveries(self):
        rows = self.state.rows(states=oss_delivery.DELIVERY_STATES)
        due = sorted(rows, key=lambda row: self.delivery_checks.get((row["work"], row["number"]), 0))
        tracked = {(row["work"], row["number"]) for row in rows}
        self.delivery_checks = {ident: when for ident, when in self.delivery_checks.items() if ident in tracked}
        for row, assignment in self.saved_attempts(due[:8]):
            ident = (row["work"], row["number"])
            now = time.monotonic()
            interval = 4 if row["status"] == "verifying" else 20
            if now - self.delivery_checks.get(ident, -interval) < interval:
                continue
            self.delivery_checks[ident] = now
            try:
                current = self.work_status(assignment)
            except ProtocolError as exc:
                if exc.status != 404:
                    raise
                self.state.mark(assignment, status="interrupted", message=exc.code)
                continue
            self.state.set("job:" + assignment["job_id"], current)
            if (current["attempt"] == row["number"] and current["work_state"] == row["status"]
                    and not current.get("failure") and not row["message"]):
                continue
            if not self.update_delivery(assignment, current) and (current["attempt"] != row["number"]
                    or current["work_state"] in {"stopped", "deleted", "queued", "paused"}):
                self.state.mark(assignment, status="interrupted", message=current["work_state"])

    def reconcile(self):
        # Query one prior work per job. Old work terminal is distinct from job delivery.
        with self.lock:
            active = set(self.active)
        assignments = {}
        latest = {}
        for row, assignment in self.saved_attempts(self.state.rows()):
            job = assignment["job_id"]
            assignments.setdefault(job, []).append(assignment)
            if (row["work"], row["number"]) in active or row["status"] == "active":
                continue
            latest.setdefault(job, assignment)
        due = sorted(latest, key=lambda job: self.staleness.get(job, -3600))
        for job in due[:8]:
            if time.monotonic() - self.staleness.get(job, -3600) < 120:
                break
            self.staleness[job] = time.monotonic()
            try:
                result = self.work_status(latest[job])
            except ProtocolError as exc:
                if exc.status == 404:
                    continue
                raise
            self.state.set("job:" + job, result)
            if result["job_state"] == "deleted" and not any(identity(a) in active for a in assignments[job]):
                self.prune_deleted(job, assignments)

    def prune_deleted(self, job, assignments):
        def hashes(records):
            return {valid_digest(item["sha256"]) for a in records for item in a["input_manifest"]["artifacts"]}

        records = assignments[job]
        protected = set()
        for other_job, others in assignments.items():
            if other_job == job:
                continue
            status = self.state.setting("job:" + other_job)
            if not status or status["job_state"] != "deleted":
                protected.update(hashes(others))
        for sha in hashes(records) - protected:
            try:
                (self.root / "cache/sha256" / sha).unlink(missing_ok=True)
            except PermissionError:
                # A Windows file may still be open. A later reconciliation retries cleanup.
                pass
        for work in {opaque(a["work_id"]) for a in records}:
            shutil.rmtree(self.root / "work" / work, ignore_errors=True)
        shutil.rmtree(self.root / "local-reviews" / opaque(job), ignore_errors=True)

    def execute(self, assignment, deadline, heartbeat_seconds, current, pending):
        needs_recovery = False
        try:
            self.execute_attempt(assignment, deadline, heartbeat_seconds, current, pending)
        except StateBusy as exc:
            self.note("state_busy", detail=str(exc))
            needs_recovery = True
        except Exception as exc:
            # A future's exception is otherwise invisible to the supervisor and
            # the same broken attempt would be launched on every recovery pass.
            self.state.mark(assignment, status="failed", message=f"执行工单初始化或收尾失败 · {type(exc).__name__}")
        finally:
            with self.lock:
                del self.active[identity(assignment)]
            if needs_recovery:
                self.recover_requested.set()

    def stage_pending(self, assignment, directory, result, payload):
        signature = object_hash([assignment["lease"]["lease_id"], result, payload])
        atomic_json(directory / "pending-submit.json", dict(sha256=signature))
        self.state.mark(assignment, pending=payload)
        return payload

    @staticmethod
    def verify_oss_pending(assignment, directory, checkpoint, pending, stopped):
        oss_delivery.validate_assignment(assignment)
        automatic = assignment["oss"]["delivery"] == "auto"
        expected = dict(input_manifest_sha256=assignment["input_manifest_sha256"])
        outputs = checkpoint["outputs"]
        archive = oss_delivery.manual_path(directory, assignment)
        if not oss_delivery.uses_objects(assignment):
            saved = read(directory / "submission-info.json")
            header = saved["identity"]["header"]
            if (saved["identity"]["outputs"] != outputs or header["attempt"] != assignment["lease"]["attempt"]
                    or any(header[k] != assignment[k] for k in ("job_id", "work_id", "input_manifest_sha256"))
                    or header.get("final_verification") != checkpoint.get("final_verification")
                    or saved["size_bytes"] != archive.stat().st_size or saved["sha256"] != digest(archive)):
                raise ValueError("交付 ZIP 与原上传记录不符")
            if automatic:
                expected.update(size_bytes=saved["size_bytes"], sha256=saved["sha256"])
        else:
            paths = {role: Scheduler.checkpoint_path(directory, checkpoint["attempt"], item)
                     for role, item in outputs.items()}
            files = oss_delivery.object_files(assignment, outputs, paths, stopped)
            if automatic:
                upload = opaque(pending["upload_id"])
                journal = directory / "oss-objects" / upload
                objects = {}
                for name, item in files.items():
                    saved = read(journal / bundles.safe_path(name + ".json"))
                    if (not oss_delivery.valid_version(saved["version_id"]) or not saved["key"].endswith(f"/{upload}/{name}")
                            or any(saved[k] != v for k, v in item.declaration().items())):
                        raise ValueError("OSS 版本与原上传记录不符")
                    objects[name] = dict(item.declaration(), version_id=saved["version_id"])
                expected.update(upload_id=upload, objects=objects)
                if assignment["kind"] == "finalize":
                    expected["final_verification"] = checkpoint["final_verification"]
            elif assignment["kind"] == "finalize":
                if digest(archive) != files["delivery.zip"].sha256:
                    raise ValueError("手动交付包已变化")
            else:
                with zipfile.ZipFile(archive) as bundle:
                    if archive_hashes(bundle, stopped) != {name: item.declaration() for name, item in files.items()}:
                        raise ValueError("手动审核包已变化")
        if pending != expected:
            raise ValueError("OSS 待提交记录与交付方式不符")

    @staticmethod
    def resume_pending(assignment, directory, pending, stopped=None):
        # Staged artifacts already belong to this lease. Only replay the same body.
        pending = json.loads(pending) if isinstance(pending, str) else pending
        checkpoint = read(directory.parent / "outputs.json")
        manifest_sha = assignment["input_manifest_sha256"]
        if (not isinstance(pending, dict) or pending.get("input_manifest_sha256") != manifest_sha
                or checkpoint.get("input_manifest_sha256") != manifest_sha or checkpoint.get("human_review") is not None
                or object_hash(assignment["input_manifest"]) != manifest_sha):
            raise WorkFailure(dict(code="integrity_failed", message="待提交工单或审核结论不符", retryable=False))
        # Earlier releases persisted just the payload. Check their upload journals
        # too, without applying new production settings to already staged work.
        binding = directory / "pending-submit.json"
        if binding.exists() and read(binding).get("sha256") != object_hash([assignment["lease"]["lease_id"], checkpoint, pending]):
            raise WorkFailure(dict(code="integrity_failed", message="待提交工单或产物记录已变化", retryable=False))
        if "oss" in assignment:
            try:
                Scheduler.verify_oss_pending(assignment, directory, checkpoint, pending, stopped or threading.Event())
            except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile):
                raise WorkFailure(dict(code="integrity_failed", message="OSS 待提交产物或版本记录不符", retryable=False)) from None
        else:
            staged = {item["role"]: item["sha256"] for item in pending["outputs"]}
            if (staged.keys() != output_roles(assignment) or len(staged) != len(pending["outputs"])
                    or staged != {role: item["sha256"] for role, item in checkpoint["outputs"].items()}
                    or pending.get("final_verification") != checkpoint.get("final_verification")):
                raise WorkFailure(dict(code="integrity_failed", message="待提交产物记录已损坏", retryable=False))
        return pending

    def execute_attempt(self, assignment, deadline, heartbeat_seconds, current, pending):
        directory = current["directory"]
        transfer = Transfer(self.api, assignment, current["stop"], self.root / "cache/sha256")
        transfer.resume_lease = ResumeLease(recovery_location(directory), uuid.uuid4().hex)
        progress = lambda: self.current(directory, current["progress"])
        events = Events(self.state, assignment, transfer)
        watch = LeaseWatch(transfer, heartbeat_seconds, deadline, progress, events)
        try:
            with watch:
                watch.wait_for_confirmation()
                committing = False
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                    report = Progress(directory)
                    if pending is None:
                        profile, artifacts = self.check_assignment(assignment)
                        self.review_settings(directory)
                        checkpoint = self.load_checkpoint(assignment, directory, transfer.stop)
                        if checkpoint is None:
                            # Never re-sign a leftover child result without its verified checkpoint.
                            (directory / "result.json").unlink(missing_ok=True)
                            required = hardware.estimate_bytes(self.cfg, assignment["input_manifest"])
                            if shutil.disk_usage(self.root).free < required + self.cfg["disk_reserve_gib"] * 1024**3:
                                raise WorkFailure(dict(code="disk_full", message="本机剩余空间不足以制作该工单", retryable=True))
                            report("download")
                            source_url = assignment.get("oss", {}).get("source_url")
                            with slot(self.root / "resources", "transfer", self.cfg["transfer_slots"], transfer.stop):
                                paths = {role: str(transfer.download(artifact, directory,
                                             source_url=source_url if role == "source_video" else None))
                                         for role, artifact in artifacts.items()}
                            if "review_storage" in assignment["input_manifest"] and assignment["kind"] != "prepare":
                                paths["local_version"] = str(self.local_review_directory(assignment, artifacts["version_manifest"]["sha256"]))
                            if transfer.stop.is_set():
                                raise Interrupted
                            pending = self.produce(assignment, profile, paths, directory, transfer, progress)
                        else:
                            report("reuse_outputs")
                            pending = self.upload_result(assignment, profile, checkpoint, directory, transfer)
                    else:
                        pending = self.resume_pending(assignment, directory, pending, transfer.stop)
                    report("commit_result")
                    events.send(dict(stage="commit_result", completed=0, total=None))
                    committing = True
                    if "oss" in assignment:
                        expected = "verifying" if assignment["oss"]["delivery"] == "auto" else "awaiting_manual"
                        response = transfer.json("POST", f"/work/{transfer.work}/oss/submit", pending, "oss-submit")
                        if response["state"] != expected:
                            raise ValueError("OSS 提交回执状态错误")
                        self.state.mark(assignment, status=expected)
                    else:
                        receipt = transfer.json("POST", f"/work/{transfer.work}/complete", pending, "complete")
                        self.accept_receipt(assignment, receipt, pending)
                except (Interrupted, StateBusy):
                    raise
                except Exception as exc:
                    if isinstance(exc, ProtocolError) and exc.status in {401, 403, 409}:
                        raise
                    if committing and self.settled(assignment, self.work_status(assignment), pending):
                        return
                    if isinstance(exc, WorkFailure):
                        error = exc.body
                    elif isinstance(exc, ProtocolError):
                        error = dict(code="other", message=str(exc), retryable=exc.retryable)
                    else:
                        error = {"code": "input_invalid" if isinstance(exc, (ValueError, KeyError, TypeError)) else "other",
                                 "message": str(exc) if isinstance(exc, ReviewFrameLimitError)
                                 else f"{progress().get('stage', 'received')} · {type(exc).__name__}", "retryable": isinstance(exc, OSError)}
                    events.send(dict(stage="report_failure", completed=0, total=None),
                                level="error", message=error["message"])
                    transfer.json("POST", f"/work/{transfer.work}/fail", error, "fail")
                    self.state.mark(assignment, status="failed", message=error["message"])
        except (Interrupted, ProtocolError) as exc:
            try:
                if self.settled(assignment, self.work_status(assignment), pending):
                    return
            except ProtocolError as lookup:
                if pending is not None and lookup.retryable:
                    # Neither submission nor reconciliation confirmed the result.
                    # Keep the durable body but release the execution slot.
                    self.state.mark(assignment, status="active", message="等待恢复连接后核对提交回执")
                    return
            except (KeyError, ValueError, TypeError):
                pass
            if isinstance(exc, Interrupted):
                status = "active" if self.stop.is_set() else "interrupted"
            else:
                status = "interrupted" if exc.status in {401, 403, 409} else "failed"
            self.state.mark(assignment, status=status, message=watch.directive or str(exc) or "租约已中断")

    def produce(self, assignment, profile, paths, directory, transfer, progress):
        result_file = directory / "result.json"
        if not result_file.is_file():
            request = dict(assignment=assignment, paths=paths, tools=self.tools,
                           environment=environment(self.cfg, self.versions, profile),
                           production=profile, hardware=self.hardware, disk_reserve_gib=self.cfg["disk_reserve_gib"],
                           motion_models=self.cfg.get("motion_models") or os.getenv("FILM_WORKER_MOTION_MODELS"),
                           resources=str(self.root / "resources"), cpu_threads=self.cfg["cpu_threads"],
                           model_slots=self.cfg["model_slots"], render_slots=self.cfg["render_slots"],
                           review_settings=self.review_settings(directory),
                           codex_lease_owner=transfer.resume_lease.owner)
            credentials = {"FILM_WORKER_TOKEN", "OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET",
                           "ALIBABA_CLOUD_ACCESS_KEY_ID", "ALIBABA_CLOUD_ACCESS_KEY_SECRET"}
            env = {name: value for name, value in os.environ.items() if name.upper() not in credentials}
            env["PYTHONUTF8"] = "1"
            with (slot(directory.parent, "production", 1, transfer.stop),
                  (directory / "worker.log").open("ab") as log):
                (directory / "error.json").unlink(missing_ok=True)
                atomic_json(directory / "request.json", request)
                deadline = time.monotonic() + MAX_PRODUCTION_SECONDS
                tree = ProcessTree([sys.executable, "-m", "film_worker", "child", str(directory)],
                                   cwd=ROOT, env=env, log=log)
                try:
                    while tree.child.poll() is None:
                        if transfer.stop.wait(0.25):
                            raise Interrupted
                        if time.monotonic() >= deadline:
                            raise WorkFailure(dict(code="render_failed", message="制作超过单次时限，工程已保留", retryable=False))
                finally:
                    tree.close(wait_for_children=True)
            if tree.child.returncode or not result_file.is_file():
                error_file = directory / "error.json"
                error = read(error_file) if error_file.is_file() else dict(code="render_failed", message="制作进程中止")
                raise WorkFailure({"retryable": error["code"] not in {"input_invalid", "profile_mismatch"}, **error})
        result = read(result_file)
        if set(result["outputs"]) != output_roles(assignment):
            raise ValueError("产物角色与工单类型不符")
        artifacts = {}
        for role, raw in result["outputs"].items():
            path = Path(raw).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.is_file() or not path.stat().st_size:
                raise ValueError("产物路径越界、文件不存在或为空")
            if transfer.stop.is_set():
                raise Interrupted
            artifacts[role] = {"name": str(path.relative_to(directory.resolve())), "sha256": digest(path),
                               "size": path.stat().st_size}
        checkpoint = dict(result, outputs=artifacts, attempt=assignment["lease"]["attempt"],
                          settings_sha256=self.checkpoint_settings(profile, directory),
                          input_manifest_sha256=assignment["input_manifest_sha256"], versions=self.versions)
        return self.upload_result(assignment, profile, checkpoint, directory, transfer)

    def review_settings(self, directory):
        path = directory / "review-settings.json"
        if not path.is_file():
            prior = directory / "request.json"
            saved = read(prior).get("review_settings") if prior.is_file() else None
            if saved is None:
                saved = {field: self.cfg[field] for field in REVIEW_FIELDS}
            atomic_json(path, saved)
        saved = read(path)
        if type(saved.get("dual_role_review")) is not bool or saved.get("review_clarity") not in REVIEW_JPEG:
            raise WorkFailure(dict(code="input_invalid", message="本机审核配置损坏，已停止当前工单", retryable=False))
        return saved

    def checkpoint_settings(self, profile, directory):
        return object_hash(dict(production=profile, review=self.review_settings(directory),
                                render_backend=self.cfg["render_backend"],
                                motion_models=self.cfg.get("motion_models") or os.getenv("FILM_WORKER_MOTION_MODELS")))

    def load_checkpoint(self, assignment, directory, stopped):
        try:
            checkpoint = read(directory.parent / "outputs.json")
            attempt = checkpoint["attempt"]
            profile = production_settings(self.cfg, self.versions, assignment["input_manifest"])
            if (type(attempt) is not int or not 1 <= attempt <= assignment["lease"]["attempt"] or
                    checkpoint["input_manifest_sha256"] != assignment["input_manifest_sha256"] or
                    checkpoint["versions"] != self.versions or
                    checkpoint.get("settings_sha256") != self.checkpoint_settings(profile, directory) or
                    not isinstance(checkpoint.get("outputs"), dict) or
                    set(checkpoint["outputs"]) != output_roles(assignment) or
                    checkpoint.get("verified_sha256") != {k: v["sha256"] for k, v in checkpoint["outputs"].items()}):
                return None
            for artifact in checkpoint["outputs"].values():
                if stopped.is_set():
                    raise Interrupted
                path = self.checkpoint_path(directory, attempt, artifact)
                if digest(path) != artifact["sha256"]:
                    return None
            return checkpoint
        except (KeyError, OSError, ValueError, TypeError):
            return None

    @staticmethod
    def checkpoint_path(directory, attempt, artifact):
        version = (directory.parent / str(attempt)).resolve()
        path = (version / artifact["name"]).resolve()
        if (not path.is_relative_to(version) or not path.is_file() or type(artifact["size"]) is not int
                or artifact["size"] <= 0 or path.stat().st_size != artifact["size"]):
            raise ValueError("产物路径或长度与检查点不符")
        return path

    @staticmethod
    def verify_final(proof, inputs):
        count = proof["frame_count"]
        check_review_frame_limit(count)
        counts = ("verified_review_frames", "white_frame_count", "comparison_frame_count")
        white, comparison = proof.get("white_size", {}), proof.get("comparison_size", {})
        if (any(type(proof.get(k)) is not int or proof[k] != count for k in counts)
                or proof.get("pts_verified") is not True or proof.get("audio_verified") is not True
                or proof.get("render_source") not in {"approved_native_white", "locked_scene_native_render"}
                or any(type(white.get(k)) is not int or white[k] <= 0 for k in ("width", "height"))
                or comparison != dict(width=white["width"], height=2 * white["height"])
                or proof.get("timeline_sha256") != inputs["source_timeline"]
                or proof.get("version_manifest_sha256") != inputs["version_manifest"]
                or proof.get("approval_manifest_sha256") != inputs["approval_manifest"]):
            raise WorkFailure(dict(code="integrity_failed", message="成片技术校验或冻结清单不匹配", retryable=False))

    def verify_delivery(self, assignment, directory, result, inputs, stopped):
        proof = result["final_verification"]
        outputs = result["outputs"]
        archive = self.checkpoint_path(directory, result["attempt"], outputs["delivery_bundle"])
        try:
            # The approved version, not the child's statement, pins the scene.
            manifest = self.root / "cache/sha256" / valid_digest(inputs["version_manifest"])
            frozen = manifest.read_bytes()
            version = json.loads(frozen)
            if (hashlib.sha256(frozen).hexdigest() != inputs["version_manifest"]
                    or version["scene_sha256"] != proof["scene_sha256"] or version["frame_count"] != proof["frame_count"]
                    or version["job_id"] != assignment["job_id"] or version["version"] != assignment["input_manifest"]["base_version"]):
                raise ValueError("出片工程与基版不符")
            with zipfile.ZipFile(archive) as bundle:
                if bundle.getinfo("index.json").file_size > oss_delivery.MAX_METADATA:
                    raise ValueError("交付索引过大")
                index = json.loads(bundle.read("index.json"))
                expected = dict(job_id=assignment["job_id"], version=assignment["input_manifest"]["target_version"],
                                version_manifest_sha256=inputs["version_manifest"], approval_manifest_sha256=inputs["approval_manifest"],
                                timeline_sha256=inputs["source_timeline"], final_size=proof["white_size"])
                if any(index.get(k) != v for k, v in expected.items()):
                    raise ValueError("交付索引与工单不符")
                if oss_delivery.uses_objects(assignment):
                    if (bundle.getinfo("delivery-proof.json").file_size > 1024**2
                            or json.loads(bundle.read("delivery-proof.json")) != dict(
                                input_manifest_sha256=assignment["input_manifest_sha256"], final_verification=proof)):
                        raise ValueError("交付凭证与工单不符")
                actual = archive_hashes(bundle, stopped, exclude={"index.json"})
            declared = {row["path"]: dict(size_bytes=row["size_bytes"], sha256=row["sha256"]) for row in index["files"]}
            if (len(declared) != len(index["files"]) or actual != declared
                    or [v["sha256"] for k, v in actual.items() if k.startswith("target/")] != [inputs["source_video"]]
                    or actual["model_3d/scene.blend"]["sha256"] != version["scene_sha256"]
                    or actual["white_model/white.mp4"]["sha256"] != outputs["white_video"]["sha256"]
                    or actual["comparison/comparison.mp4"]["sha256"] != outputs["comparison_video"]["sha256"]):
                raise ValueError("交付归档与工件不符")
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, zipfile.BadZipFile) as exc:
            raise WorkFailure(dict(code="integrity_failed", message="交付包、已校验视频或冻结工程不匹配", retryable=False)) from exc

    @staticmethod
    def verify_version(assignment, version, inputs, outputs):
        count = version["frame_count"]
        check_review_frame_limit(count)
        expected = dict(job_id=assignment["job_id"], version=assignment["input_manifest"]["target_version"],
                        input_manifest_sha256=assignment["input_manifest_sha256"], source_sha256=inputs["source_video"],
                        timeline_sha256=outputs.get("source_timeline") or inputs["source_timeline"])
        expected.update({role + "_sha256": sha for role, sha in outputs.items()
                         if role in {"scene_bundle", "shot_metadata", "review_bundle", "review_index", "production_report"}})
        frames = version.get("frames", [])
        if (any(version.get(k) != v for k, v in expected.items()) or len(frames) != count
                or any(frame.get("number") != i for i, frame in enumerate(frames, 1))):
            raise WorkFailure(dict(code="integrity_failed", message="版本帧序或产物摘要与工单不符", retryable=False))
        for frame in frames:
            valid_digest(frame["review_signature"])

    def upload_result(self, assignment, profile, result, directory, transfer):
        if result.get("human_review") is not None:
            raise WorkFailure(dict(code="integrity_failed", message="独立审核未通过，未上传产物", retryable=False))
        inputs = {item["role"]: item["sha256"] for item in assignment["input_manifest"]["artifacts"]}
        expected = {role: item["sha256"] for role, item in result["outputs"].items()}
        if result.get("verified_sha256") != expected:
            raise WorkFailure(dict(code="integrity_failed", message="产物与制作进程校验时的摘要不符", retryable=False))
        if assignment["kind"] == "finalize":
            proof = result["final_verification"]
            self.verify_final(proof, inputs)
            self.verify_delivery(assignment, directory, result, inputs, transfer.stop)
        else:
            path = self.checkpoint_path(directory, result["attempt"], result["outputs"]["version_manifest"])
            proof = read(path)
            self.verify_version(assignment, proof, inputs, expected)
        scene_sha = valid_digest(proof["scene_sha256"])
        if self.review_settings(directory)["dual_role_review"] and quality.policy(profile) != "human_required":
            approved = result.get("automatic_review")
            if (not isinstance(approved, dict) or approved.get("outputs_sha256") != expected
                    or approved.get("scene_sha256") != scene_sha or not isinstance(approved.get("inspected"), list)
                    or not approved["inspected"] or any(type(n) is not int or not 1 <= n <= proof["frame_count"]
                                                       for n in approved["inspected"])):
                raise WorkFailure(dict(code="integrity_failed", message="送审产物与独立审核结论不匹配", retryable=False))
            valid_digest(approved["evidence_sha256"])
        outputs = []
        if "review_storage" in assignment["input_manifest"] and "version_manifest" in result["outputs"]:
            manifest = result["outputs"]["version_manifest"]
            if not self.has_local_review(path.parent.parent, proof):
                raise WorkFailure(dict(code="input_invalid", message="本机送审版的无损帧或工程缺失，已停止送审", retryable=False))
            atomic_json(self.root / "local-reviews" / opaque(assignment["job_id"]) / (manifest["sha256"] + ".json"),
                        dict(work_id=transfer.work, attempt=result["attempt"]))
        atomic_json(directory.parent / "outputs.json", result)
        report = Progress(directory)
        report("waiting_for_upload")
        with slot(self.root / "resources", "transfer", self.cfg["transfer_slots"], transfer.stop):
            if "oss" in assignment:
                paths = {role: self.checkpoint_path(directory, result["attempt"], artifact)
                         for role, artifact in result["outputs"].items()}
                payload = dict(input_manifest_sha256=assignment["input_manifest_sha256"])
                automatic_delivery = assignment["oss"]["delivery"] == "auto"
                if automatic_delivery:
                    credentials = read_oss_keys(self.root)
                    if not credentials:
                        raise WorkFailure(dict(code="dependency_unavailable", message="请先保存本机 OSS AccessKey",
                                               retryable=True))
                try:
                    if oss_delivery.uses_objects(assignment):
                        files = oss_delivery.object_files(assignment, result["outputs"], paths, transfer.stop)
                        if automatic_delivery:
                            target = oss_delivery.begin_objects(assignment, payload, transfer)
                            payload.update(upload_id=target["upload_id"], objects=oss_delivery.upload_objects(
                                target, credentials, files, directory, transfer.stop, report))
                            if assignment["kind"] == "finalize":
                                payload["final_verification"] = result["final_verification"]
                        else:
                            oss_delivery.package_manual_objects(assignment, directory, files, result.get("final_verification"),
                                                                transfer.stop, report)
                    else:
                        archive, metadata = oss_delivery.submission(assignment, result, directory, paths, transfer.stop, report)
                        if automatic_delivery:
                            oss_delivery.upload(archive, assignment["oss"]["upload"], credentials, transfer.stop, report)
                            payload.update(metadata)
                except oss_delivery.UploadFailure as exc:
                    raise WorkFailure(dict(code="other", message=str(exc), retryable=exc.retryable)) from None
                return self.stage_pending(assignment, directory, result, payload)
            for role, artifact in result["outputs"].items():
                path = self.checkpoint_path(directory, result["attempt"], artifact)
                stage = "upload_" + role
                report(stage, 0, artifact["size"])
                def update(done, total):
                    report(stage, done, total)
                outputs.append(transfer.upload(role, path, ROLE_TYPES[role], update, expected_sha=artifact["sha256"]))
        payload = dict(input_manifest_sha256=assignment["input_manifest_sha256"],
                       environment=result["environment"], outputs=outputs)
        if "profile_hash" in profile:
            payload["profile_hash"] = profile["profile_hash"]
        if "final_verification" in result:
            payload["final_verification"] = result["final_verification"]
        return self.stage_pending(assignment, directory, result, payload)


class WorkFailure(RuntimeError):
    def __init__(self, body):
        super().__init__(body["message"])
        self.body = body
