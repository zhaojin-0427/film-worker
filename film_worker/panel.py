"""Loopback-only control panel."""
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
import webbrowser
from contextlib import ExitStack
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import batch, hardware, job_metrics, model, startup
from .model_recovery import location as recovery_location, write_state as write_recovery_state
from .progress import panel_details
from .releases import RESTART_FOR_UPDATE, Releases
from .scheduler import Scheduler, attempt_history
from .secrets import read_oss_keys, read_token, store_oss_keys, store_token
from .settings import REVIEW_FIELDS, atomic_json, inspect_tools, load, resolve_tools, validate_config
from .state import InstanceBusy, State, StateBusy, instance_lock


WEB = Path(__file__).with_name("web")


def local_path(text):
    if not isinstance(text, str) or not text.strip() or "\0" in text:
        raise ValueError("请填写本机文件或目录的完整路径")
    path = Path(text.strip().strip('"')).expanduser()
    if not path.is_absolute():
        raise ValueError(f"需要绝对路径：{text}")
    return path


def choose_paths(kind):
    if os.name != "nt" or kind not in ("videos", "folder"):
        raise ValueError("请直接填写本机路径")
    dialog = ("$d=New-Object System.Windows.Forms.OpenFileDialog; $d.Multiselect=$true; "
              "$d.Filter='Video|*.mp4;*.mov;*.mkv;*.webm;*.avi';" if kind == "videos" else
              "$d=New-Object System.Windows.Forms.FolderBrowserDialog;")
    result = "$d.FileNames" if kind == "videos" else "$d.SelectedPath"
    script = ("$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
              "Add-Type -AssemblyName System.Windows.Forms; " + dialog +
              "if ($d.ShowDialog() -eq 'OK') { ConvertTo-Json -InputObject @(" + result + ") }")
    try:
        reply = subprocess.run(["powershell.exe", "-NoProfile", "-STA", "-Command", script],
                               capture_output=True, encoding="utf-8-sig", timeout=300, check=True,
                               creationflags=hardware.NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("无法选择路径，请直接填写本机路径") from exc
    return json.loads(reply.stdout) if reply.stdout.strip() else []


class LocalBatch:
    def __init__(self, root):
        self.root = root
        self.latest = root / "batch/latest.json"
        self.latest_stamp = None
        self.output = root / "deliveries"
        self.inputs = []
        self.cancelled = threading.Event()
        self.review = None
        self.models = None
        self.runner = None
        self.error = None
        self.snapshot = None

    @property
    def running(self):
        return bool(self.runner and self.runner.is_alive())

    def start(self, config, payload):
        raw = payload.get("inputs")
        if not isinstance(raw, list) or not raw:
            raise ValueError("请选择视频或素材目录")
        self.inputs = [local_path(item) for item in raw]
        models = payload.get("motion_models", config["motion_models"]) or os.getenv("FILM_WORKER_MOTION_MODELS")
        if not models:
            raise ValueError("请先设置动作模型目录")
        config["motion_models"] = self.models = str(local_path(models))
        self.review = config["dual_role_review"]
        self.output = local_path(payload["output"]) if payload.get("output") else self.output
        self.snapshot = {"items": []}
        self.runner = start_locked(self.root, lambda: self.run(config))

    def run(self, config):
        def notify(snapshot):
            # run_batch mutates rows in place. Publish a stable copy for HTTP readers.
            self.snapshot = {**snapshot, "items": [dict(row) for row in snapshot["items"]]}

        try:
            code = batch.run_batch(self.root, config, self.inputs, self.output, retries=1,
                                   cancelled=self.cancelled, notify=notify)
            if code and not self.snapshot["items"] and not self.cancelled.is_set():
                self.error = "批次未完成，未能读取工单状态"
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self.latest_stamp = self.stamp()

    def stamp(self):
        try:
            return self.latest.stat().st_mtime_ns
        except OSError:
            return None

    def summary(self, *, node_running=False):
        running = self.running
        external = False
        snapshot = self.snapshot
        saved = snapshot is None or (not running and self.latest_stamp != self.stamp())
        if saved:
            try:
                snapshot = json.loads(self.latest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                snapshot = {}
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("items"), list):
            snapshot = {"items": []}
        pending = ("queued", "running", "retry")
        if saved and not node_running and any(isinstance(row, dict) and row.get("state") in pending
                                              for row in snapshot["items"]):
            # A command-line batch owns this same lock. An unlocked pending row is stale.
            try:
                with instance_lock(self.root / "batch"):
                    pass
            except InstanceBusy:
                external = True
            except OSError:
                pass
        rows = []
        output = snapshot.get("output") or self.output
        for entry in snapshot["items"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("source"), str):
                continue
            row = dict(entry)
            if not (running or external) and row.get("state") in pending:
                row["state"] = "interrupted"
            if row.get("state") == "running" and isinstance(row.get("directory"), str):
                directory = Path(row["directory"])
                if directory.parent == self.latest.parent:
                    progress = Scheduler.current(directory, {"stage": "received", "completed": 0, "total": None})
                    row["progress"] = progress
                    row["details"] = panel_details(directory, progress, "prepare")
                    row['stats'] = job_metrics.snapshot(directory)
            elif row.get('state') == 'failed' and isinstance(row.get('directory'), str):
                directory = Path(row['directory'])
                if directory.parent == self.latest.parent:
                    row['stats'] = job_metrics.snapshot(directory)
            if saved and not snapshot.get("output") and isinstance(row.get("output"), str):
                output = Path(row["output"]).parent
            rows.append(row)
        return dict(items=rows, output=str(output), hardware=snapshot.get("hardware"), versions=snapshot.get("versions"),
                    inputs=[] if saved else list(map(str, self.inputs)), motion_models=None if saved else self.models,
                    dual_role_review=snapshot.get("dual_role_review", None if saved else self.review),
                    running=running or external, external=external, cancelling=running and self.cancelled.is_set(),
                    error=None if saved else self.error)

    def open_delivery(self, path):
        available = any(row.get("state") in ("done", "reused") and row.get("output") == path
                        for row in self.summary()["items"])
        if not available or not path or not local_path(path).is_dir():
            raise ValueError("交付目录不存在或批次已变更")
        if os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(["open", path])


def start_locked(root, target, *, setup=None):
    # Acquire before replying so command-line work and both panel modes cannot race.
    stack = ExitStack()

    def run():
        with stack:
            target()

    try:
        stack.enter_context(instance_lock(root / "batch"))
        if setup:
            setup()
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread
    except InstanceBusy as exc:
        stack.close()
        raise ValueError("本机已有批次或节点在运行") from exc
    except BaseException:
        stack.close()
        raise


def update_allowed(config, when):
    start,end = config["update_window_start"],config["update_window_end"]
    if not start:
        return True
    clock = when.strftime("%H:%M")
    if start<end:
        return start<=clock<end
    return clock>=start or clock<end


class Panel(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, root, port, test_http):
        super().__init__(("127.0.0.1", port), Handler)
        self.root = root
        self.config = root / "config.json"
        self.scheduler = None
        self.runner = None
        self.batch = LocalBatch(root)
        self.lock = threading.Lock()
        self.csrf = secrets.token_urlsafe()
        self.instance = secrets.token_hex(16)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.test_http = test_http
        self.start_error = None
        self.updater = Releases(root)
        self.update_lock = threading.Lock()
        self.update_display = "待检查"
        self.update_halt = threading.Event()
        self.managed = bool(os.getenv("FILM_WORKER_LAUNCH"))
        self.restart = False

    def start(self):
        if self.runner and self.runner.is_alive():
            return
        if self.batch.running:
            raise ValueError("本地批次尚未结束")
        token = read_token(self.root)
        if not token:
            raise ValueError("请先保存建模 Token")
        config = model.production_profile(load(self.config), "白模制作员")

        def setup():
            self.scheduler = Scheduler(config, self.root, token, test_http=self.test_http)

        self.runner = start_locked(self.root, lambda: self.scheduler.run(), setup=setup)

    def start_batch(self, payload):
        if self.update_lock.locked() or self.update_halt.is_set():
            raise ValueError("工作台正在更新或退出")
        if self.runner and self.runner.is_alive():
            raise ValueError("请先暂停领单并停止服务节点")
        if self.batch.running:
            raise ValueError("本地批次尚未结束")
        config = model.production_profile(load(self.config), "白模制作员")
        current = LocalBatch(self.root)
        current.start(config, payload)
        self.batch = current

    def summary(self):
        release = self.updater.state()
        node_running = bool(self.scheduler and self.runner and self.runner.is_alive())
        detail = dict(instance=self.instance, managed=self.managed, release=release["active"], update_status=release["error"] or self.update_display,
                      rollback_available=release["previous"] is not None, batch=self.batch.summary(node_running=node_running),
                      updating=self.update_lock.locked())
        if node_running:
            return {**self.scheduler.summary(), **detail}
        state = self.scheduler.state if self.scheduler else None
        if state is None and (self.root / "worker.sqlite3").is_file():
            state = State(self.root)
        history = attempt_history(self.root, state) if state else []
        return dict(connection="stopped", active=[], history=history, draining=False, detail=self.start_error,
                    free_gib=shutil.disk_usage(self.root).free // hardware.GIB, **detail)

    def update(self, *, rollback=False):
        if not self.managed:
            raise ValueError("请通过启动器打开面板以启用升级")
        if self.batch.running:
            raise ValueError("本地批次尚未结束，暂不更新")
        if not self.update_lock.acquire(blocking=False):
            raise ValueError("正在进行另一个更新操作")
        self.update_display = "准备回退" if rollback else "检查签名和依赖"
        threading.Thread(target=self.perform_update, kwargs={"rollback": rollback}, daemon=True).start()

    def perform_update(self, *, rollback):
        try:
            release = self.updater.state()
            candidate = release["previous"] if rollback else self.updater.stage(load(self.config))
            if candidate is None:
                self.update_display = "没有可用的更新"
                return
            with self.lock:
                runner = self.runner
                if runner and runner.is_alive():
                    self.scheduler.drain.set()
                    self.scheduler.stop_after_drain.set()
            self.update_display = "正在等待当前工单提交"
            if runner:
                runner.join()
            if self.update_halt.is_set():
                return
            self.updater.queue(candidate, rollback=rollback)
            self.restart = True
            self.shutdown()
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.update_display = str(exc)
        finally:
            self.update_lock.release()

    def poll_updates(self):
        last_interval = 0
        next_check = 0
        while not self.update_halt.wait(1):
            try:
                config = load(self.config)
                interval = config["update_interval_minutes"] * 60
                if interval != last_interval:
                    next_check = time.monotonic() + interval
                    last_interval = interval
                if (config["auto_update"] and config["update_remote"] and
                        time.monotonic() >= next_check and not self.update_lock.locked() and
                        update_allowed(config,datetime.now())):
                    with self.lock:
                        self.update()
                    next_check = time.monotonic() + interval
            except (ValueError, OSError):
                next_check = time.monotonic() + 60


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, body, mime="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def permitted(self):
        return self.headers.get("Host") == self.server.origin.removeprefix("http://")

    def do_GET(self):
        if not self.permitted():
            return self.reply(403, {"error": "请求来源无效"})
        path = urlsplit(self.path).path
        if path == "/api/instance":
            return self.reply(200, {"instance":self.server.instance})
        if path == "/api/login":
            try:
                return self.reply(200, {"enabled":startup.login_enabled(self.server.root)})
            except (ValueError,OSError) as exc:
                return self.reply(400, {"error":str(exc)})
        if path == "/api/status":
            try:
                return self.reply(200, self.server.summary())
            except StateBusy as exc:
                return self.reply(503, {"error": str(exc)})
        if path == "/api/config":
            try:
                oss_configured = bool(read_oss_keys(self.server.root))
            except (ValueError, OSError):
                oss_configured = False
            return self.reply(200, {"config": load(self.server.config), "csrf": self.server.csrf, "instance": self.server.instance,
                                    "windows": os.name == "nt", "production_roles": model.ROLES["production"],
                                    "production_model": model.ROLES["model"],
                                    "motion_default": os.getenv("FILM_WORKER_MOTION_MODELS", ""),
                                    "oss_configured": oss_configured})
        assets = {"/": ("index.html", "text/html"), "/panel.css": ("panel.css", "text/css"),
                  "/panel.js": ("panel.js", "text/javascript")}
        if path not in assets:
            return self.reply(404, {"error": "页面不存在"})
        file, mime = assets[path]
        self.reply(200, (WEB / file).read_bytes(), mime+"; charset=utf-8")

    def do_POST(self):
        if (not self.permitted() or self.headers.get("Origin") != self.server.origin or
                self.headers.get("X-Panel-Key") != self.server.csrf):
            return self.reply(403, {"error": "请求来源无效"})
        node = self.server
        try:
            count = int(self.headers.get("Content-Length", "0"))
            if not 0 < count <= 1024 * 1024:
                raise ValueError("配置数据过大")
            payload = json.loads(self.rfile.read(count))
            if not isinstance(payload, dict):
                raise ValueError("请求格式错误")
            if self.path == "/api/choose-paths":
                return self.reply(200, {"paths": choose_paths(payload.get("kind"))})
            if self.path == "/api/batch/open":
                node.batch.open_delivery(payload.get("output"))
                return self.reply(200, {"opened": True})
            if self.path == "/api/login":
                if not node.managed:
                    raise ValueError("请通过启动器运行后设置登录启动")
                with node.lock:
                    startup.configure_login(node.root,payload.get("enabled"))
                    return self.reply(200, {"enabled":startup.login_enabled(node.root)})
            if self.path == "/api/codex-reconnect":
                scheduler = node.scheduler
                if not scheduler or not node.runner or not node.runner.is_alive():
                    raise ValueError("节点未运行")
                if not isinstance(payload.get("work_id"), str) or type(payload.get("attempt")) is not int:
                    raise ValueError("工单身份无效")
                with scheduler.lock:
                    active = scheduler.active.get((payload["work_id"], payload["attempt"]))
                    if not active or active["stop"].is_set():
                        raise ValueError("工单已停止或租约已失效")
                    directory = active["directory"]
                    progress = scheduler.current(directory, active["progress"])
                    recovery = panel_details(directory, progress, active["kind"]).get("recovery", {})
                    wait_id = recovery.get("wait_id")
                    if not wait_id or wait_id != payload.get("wait_id"):
                        raise ValueError("当前恢复状态已变化")
                    write_recovery_state(recovery_location(directory) / "retry.json", {"wait_id": wait_id})
                return self.reply(200, {"saved": True})
            with node.lock:
                if self.path == "/api/config":
                    config = model.production_profile(validate_config(payload["config"]), "白模制作员")
                    oss_keys = payload.get("oss_keys")
                    if node.runner and node.runner.is_alive():
                        prior = model.production_profile(load(node.config), "白模制作员")
                        changing_other = any(config[key] != prior[key] for key in config if key not in REVIEW_FIELDS)
                        if changing_other or payload.get("token") or oss_keys:
                            raise ValueError("运行中可以保存审片设置。其他设置需等待在途工单完成并停止节点")
                        with node.scheduler.lock:
                            atomic_json(node.config, config)
                            node.scheduler.cfg.update({key: config[key] for key in REVIEW_FIELDS})
                        return self.reply(200, {"saved": True})
                    if payload.get("token"):
                        store_token(node.root, payload["token"])
                    if oss_keys:
                        store_oss_keys(node.root, oss_keys["id"], oss_keys["secret"])
                    atomic_json(node.config, config)
                    return self.reply(200, {"saved": True})
                if self.path in ("/api/probe", "/api/model-test"):
                    if node.batch.running or (node.runner and node.runner.is_alive()):
                        raise ValueError("请等待本地批次结束或停止节点后再检测")
                    config = load(node.config)
                    tools = resolve_tools(config)
                    if self.path == "/api/model-test":
                        return self.reply(200, model.test(tools["codex"], config))
                    versions = inspect_tools(tools)
                    _, plan = hardware.configure(config, tools, node.root)
                    return self.reply(200, {"versions": versions, "hardware": plan})
                if self.path == "/api/batch/start":
                    node.start_batch(payload)
                elif self.path == "/api/batch/cancel":
                    if not node.batch.running:
                        raise ValueError("没有运行中的本地批次")
                    node.batch.cancelled.set()
                elif self.path in ("/api/update", "/api/rollback"):
                    node.update(rollback=self.path == "/api/rollback")
                elif self.path == "/api/start":
                    if node.update_lock.locked():
                        raise ValueError("更新正在进行，请稍候")
                    node.start()
                    node.start_error = None
                elif self.path in ("/api/drain", "/api/resume", "/api/stop"):
                    if node.scheduler and node.runner and node.runner.is_alive():
                        if self.path == "/api/drain":
                            node.scheduler.state.set("claims_paused", True)
                            node.scheduler.drain.set()
                        elif self.path == "/api/resume":
                            if node.scheduler.stop_after_drain.is_set():
                                raise ValueError("节点正在停止，请在停止后重新启动")
                            node.scheduler.state.set("claims_paused", False)
                            node.scheduler.drain.clear()
                        else:
                            if node.scheduler.summary()["active"] or not node.scheduler.drain.is_set():
                                raise ValueError("请先暂停领单并等待在途工单完成")
                            node.scheduler.stop_after_drain.set()
                    elif self.path != "/api/stop":
                        raise ValueError("请先启动节点")
                else:
                    return self.reply(404, {"error": "未知操作"})
            self.reply(200, node.summary())
        except StateBusy as exc:
            self.reply(503, {"error": str(exc)})
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.reply(400, {"error": str(exc)})


def serve(root, port, browser, *, test_http=False):
    with Panel(root, port, test_http) as server:
        if server.managed:
            # Confirm runtime, data format and panel bind before the launcher activates this release.
            from .selftest import check
            check(root)
            session = Path(os.environ["FILM_WORKER_LAUNCH"])
            atomic_json(session / "ready.json", {"port": server.server_port})
            deadline = time.monotonic() + 45
            while not (session / "activate.json").exists():
                if time.monotonic() >= deadline:
                    raise ValueError("启动器确认超时")
                time.sleep(0.1)
        if server.config.is_file():
            try:
                if load(server.config)["server"]:
                    server.start()
            except (ValueError, OSError, StateBusy) as exc:
                server.start_error = str(exc)
        threading.Thread(target=server.poll_updates, daemon=True).start()
        marker = startup.endpoint_file(root)
        atomic_json(marker,{"port":server.server_port,"instance":server.instance})
        print(server.origin, flush=True)
        if browser:
            webbrowser.open(server.origin)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.update_halt.set()
            marker.unlink(missing_ok=True)
            with server.lock:
                server.batch.cancelled.set()
            if server.batch.runner:
                server.batch.runner.join()
            if server.runner:
                server.scheduler.stop.set()
                server.runner.join()
        return RESTART_FOR_UPDATE if server.restart else 0
