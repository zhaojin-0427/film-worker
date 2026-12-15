const form = document.querySelector("#form");
const notice = document.querySelector("#notice");
let csrf = "";
let panelInstance = "";
const nodeButtons = document.querySelectorAll("[data-node-control]");
const nodeFeedback = document.querySelector("#node-feedback");
const nodeLabels = {
  start: {label: "启动节点", busy: "启动中…"},
  stop: {label: "停止节点", busy: "停止中…"},
  drain: {label: "暂停领单", busy: "暂停中…"},
  resume: {label: "恢复领单", busy: "恢复中…"},
};
let nodeState = null;
let nodeRequest = "";
let nodeGeneration = 0;
let pendingStop = false;
let diagnostic = null;
let testing = false;
let batchRequest = false;
let firstLoad = true;
let savedConfig = {};
const batchInputs = document.querySelector("#batch-inputs");
const batchOutput = document.querySelector("#batch-output");
const models = document.querySelector("#motion-models");
const preset = form.elements.namedItem("performance_preset");
const presetNames = {balanced: "均衡", performance: "高性能", batch: "批量吞吐", manual: "手动上限"};

function showNodeFeedback(text, state) {
  nodeFeedback.textContent = text;
  nodeFeedback.dataset.state = state;
}

function showNodeControls() {
  const stopped = !nodeState?.slots;
  const draining = nodeState?.draining;
  const stopping = !stopped && (pendingStop || nodeState.stopping);
  const powerAction = stopped ? "start" : "stop";
  const claimsAction = draining ? "resume" : "drain";
  const capacity = document.querySelector("#capacity");
  if (nodeState) {
    capacity.textContent = stopping ? "节点正在停止" : stopped ? "节点已停止"
      : draining ? "节点已暂停领单" : nodeState.connection === "connected" ? "节点正在接收工单"
      : stateNames[nodeState.connection] ?? nodeState.connection;
    capacity.title = nodeState.detail ?? "";
  }
  for (const button of nodeButtons) {
    const power = button.dataset.nodeControl === "power";
    const request = power ? ["start", "stop"].includes(nodeRequest) : ["drain", "resume"].includes(nodeRequest);
    const action = request ? nodeRequest : (power ? powerAction : claimsAction);
    const busy = request || (power && stopping);
    button.dataset.action = action;
    button.textContent = nodeLabels[action][busy ? "busy" : "label"];
    button.classList.toggle("primary", action === "start" || action === "resume");
    if (busy) button.setAttribute("aria-busy", "true");
    else button.removeAttribute("aria-busy");
    button.disabled = !csrf || !nodeState || Boolean(nodeRequest) || stopping || (!power && stopped)
      || batchRequest || nodeState?.batch?.running || testing || (stopped && nodeState?.updating);
  }
}

function updateNodeState(state) {
  nodeState = state;
  if (pendingStop && state.connection === "stopped") {
    pendingStop = false;
    showNodeFeedback("节点已停止", "success");
  }
  showNodeControls();
}

let noticeTimer;
function message(text, error = false) {
  notice.textContent = text;
  notice.dataset.error = error;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { notice.textContent = ""; }, error ? 10000 : 5000);
}

async function api(path, body) {
  const init = body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Panel-Key": csrf},
    body: JSON.stringify(body)
  };
  const res = await fetch("/api/" + path, init);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error ?? ("HTTP " + res.status));
  return data;
}

const stateNames = {connected: "服务已连接", stopped: "未运行", connecting: "正在连接", network_unavailable: "网络不可用", configuration_error: "配置需处理", state_busy: "本机数据库暂忙"};
const jobKinds = {prepare: "首制", revise: "返修", finalize: "出片"};
const jobStates = {
  queued: "排队中", running: "运行中", review: "待审核", done: "已交付",
  succeeded: "已提交", active: "运行中", paused: "已暂停", failed: "失败",
  interrupted: "已中断", stopped: "已停止", deleted: "已删除",
  awaiting_manual: "待手动交付", verifying: "云端校验中",
};
const phaseNames = {
  input: "准备素材", author: "白模制作", revise: "白模返修", draft: "逐镜自检",
  verify: "校验审核版", render: "审核渲染", finalRender: "成片渲染", package: "对比与打包",
  delivery: "编码与打包", review: "自动核验", upload: "上传提交",
};
const workflows = {
  prepare: ["input", "author", "draft", "render", "package", "review", "upload"],
  revise: ["input", "revise", "render", "package", "review", "upload"],
  finalize: ["input", "verify", "finalRender", "delivery", "review", "upload"],
};
const steps = {
  received: ["input", "确认工单"], recover: ["input", "恢复工单"],
  download: ["input", "下载输入文件"], prepare_source: ["input", "抽取编号源帧"],
  prepare_draft: ["input", "生成镜头参考"], waiting_for_codex: ["author", "等待制作槽位"],
  motion_analysis: ["input", "逐帧分析动作与镜头"],
  codex_author: ["author", "白模制作员分析原片与制作 Blender 工程"],
  codex_resume: ["author", "接续原 Codex 会话"],
  repair_engineering: ["author", "修复 Blender 工程"], codex_repair: ["author", "修复 Blender 工程"],
  waiting_for_draft_blender: ["draft", "等待 Blender 槽位"],
  draft_compile: ["draft", "编译自检工程"], draft_review: ["draft", "准备全片自检渲染"],
  encode_draft: ["draft", "编码首版自检视频"], verify_draft: ["draft", "核验自检视频时序"],
  codex_self_review: ["draft", "白模制作员逐镜核对"],
  preview_visual_review: ["draft", "试渲并送审低清关键帧"],
  preview_auditor: ["draft", "独立审核员检查低清关键帧"],
  codex_auditor: ["review", "独立审核员核对送审画面"],
  codex_visual_repair: ["author", "白模制作员按独立审核意见返修"],
  validate_scene: ["render", "核验 Blender 工程"], waiting_for_blender: ["render", "等待 Blender 槽位"],
  compare_review: ["package", "生成逐帧对比图"], package_review: ["package", "打包审核产物"],
  verify_review: ["verify", "核对审核帧签名"], encode_white: ["delivery", "编码白模成片"],
  encode_comparison: ["delivery", "编码对比成片"], verify_technical: ["delivery", "核验成片规格"],
  package_delivery: ["delivery", "打包交付产物"], reuse_outputs: ["review", "复用已核验的本地产物"],
  bind_rig: ["delivery", "绑定骨骼并核验动画"], encode_pair: ["delivery", "编码白模与对比成片"],
  waiting_for_upload: ["upload", "等待上传槽位"], commit_result: ["upload", "提交结果并等待回执"],
  package_oss: ["upload", "生成 OSS 交付包"], oss_upload: ["upload", "上传 OSS 交付包"],
};
const artifacts = {
  source_timeline: "源片时间线", scene_bundle: "Blender 工程包", shot_metadata: "镜头信息",
  review_bundle: "审核对比包", version_manifest: "版本清单", production_report: "制作记录",
  white_video: "白模成片", comparison_video: "对比成片", delivery_bundle: "交付包",
};
const activities = {
  reconnecting: "模型服务重连", tool: "Codex 调用本机工具",
  tool_result: "最近一次工具调用已返回", model_output: "Codex 已输出日志",
};
const milestoneNames = {
  shot_plan: "已保存镜头表", compiled: "已保存编译结果",
  draft_saved: "已生成自检视频文件", draft_checked: "已写入自检视频验证记录",
};
const recoveryLabels = {
  reconnecting: "模型服务重连", backoff: "等待自动接回", resuming: "正在接回原会话",
  checking_lease: "正在确认工单租约", restored: "已恢复制作", waiting: "等待处理",
  timed_out: "会话接回超时",
};
const recoveryReasons = {
  connection: "模型连接中断", timeout: "模型请求超时", rate_limit: "模型服务限流",
  auth: "模型鉴权失败", missing_session: "找不到可接回的原会话",
};
const requestedReconnects = new Set();
const progressSamples = new Map();
const timeFormat = new Intl.DateTimeFormat("zh-CN", {hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false});

function element(tag, css, value) {
  const node = document.createElement(tag);
  if (css) node.className = css;
  if (value != null) node.textContent = value;
  return node;
}

function elapsed(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  if (whole >= 3600) return `${Math.floor(whole / 3600)} 小时 ${Math.floor(whole / 60) % 60} 分`;
  if (whole >= 60) return `${Math.floor(whole / 60)} 分 ${whole % 60} 秒`;
  return `${whole} 秒`;
}

function describeStage(stage, kind) {
  const render = /^render_(draft|review|final)_([a-z0-9]+)$/.exec(stage);
  if (render) {
    const [, purpose, backend] = render;
    const phase = {draft: "draft", review: "render", final: "finalRender"}[purpose];
    return {phase, name: "Blender 逐帧渲染", backend};
  }
  if (stage.startsWith("upload_")) {
    const role = stage.slice("upload_".length);
    return {phase: "upload", name: `上传${artifacts[role] ?? "产物"}`};
  }
  let [phase, name] = steps[stage] ?? ["", stage];
  if (phase === "author" && kind === "revise") phase = "revise";
  if (phase === "draft" && kind === "revise") phase = "revise";
  if (phase === "render" && kind === "finalize") phase = "finalRender";
  if (stage === "codex_author" && kind === "revise") name = "按反馈调整 Blender 工程";
  return {phase, name};
}

function showPhases(kind, step) {
  const flow = element("ol", "job-flow");
  flow.setAttribute("aria-label", "工单阶段");
  const phases = workflows[kind] ?? workflows.prepare;
  const current = phases.indexOf(step.phase);
  phases.forEach((phase, index) => {
    const node = element("li", "job-step");
    const status = index === current ? "active" : index < current ? "done" : "pending";
    node.dataset.state = status;
    const dot = element("span", "job-node", {active: "●", done: "✓", pending: ""}[status]);
    dot.setAttribute("aria-hidden", "true");
    if (status === "active") node.setAttribute("aria-current", "step");
    const name = phase === step.phase && step.backend && phase === "render"
      ? `${step.backend === "cpu" ? "CPU" : "GPU"} 审核渲染` : phaseNames[phase];
    const label = current < 0 ? "待确认" : {active: "进行中", done: "已完成", pending: "待开始"}[status];
    node.append(dot, element("span", "job-step-name", name), element("span", "job-step-status", label));
    flow.append(node);
  });
  return flow;
}

function showMilestones(detail, extra, now) {
  if (extra.milestones?.length) {
    const list = element("ul", "job-milestones");
    for (const milestone of extra.milestones) {
      const entry = element("li", "job-milestone");
      const time = element("time", "", timeFormat.format(new Date(milestone.at)));
      time.dateTime = milestone.at;
      entry.append(time, element("span", "", milestoneNames[milestone.step] ?? milestone.step));
      list.append(entry);
    }
    detail.append(list);
  }
  if (extra.log_updated_at) {
    const last = Date.parse(extra.log_updated_at);
    const seconds = Math.max(0, (now - last) / 1000);
    const label = seconds >= 120
      ? `已 ${elapsed(seconds)} 没有新日志`
      : `最近日志 ${timeFormat.format(new Date(last))}`;
    const status = activities[extra.activity];
    const message = element("p", "job-log-status", status ? `${label} · ${status}` : label);
    message.dataset.quiet = seconds >= 120;
    detail.append(message);
  }
}

function showCounts(detail, job, step, extra, sample, now) {
  const total = Number(job.total);
  if (!(total > 0)) return;
  const done = Math.max(0, Math.min(total, Number(job.completed) || 0));
  const percent = done === total ? 100 : Math.floor(done * 100 / total);
  const transfer = job.stage.startsWith("upload_") || ["package_oss", "oss_upload"].includes(job.stage);
  const amount = transfer
    ? `${(done / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MiB`
    : `${done.toLocaleString("zh-CN")} / ${total.toLocaleString("zh-CN")} 帧`;
  const header = element("div", "job-counts");
  header.append(element("strong", "", amount), element("span", "", `${percent}%`));
  const progress = element("progress", "job-meter");
  progress.setAttribute("aria-label", step.name);
  progress.max = total;
  progress.value = done;
  detail.append(header, progress);
  if (!step.backend) return;

  const stats = element("dl", "job-stats");
  const fields = [["渲染设备", step.backend === "cpu" ? "CPU" : `GPU · ${step.backend === "optix" ? "OptiX" : step.backend.toUpperCase()}`]];
  if (extra.render_size) fields.push(["输出尺寸", extra.render_size.join(" × ")]);
  const seconds = (now - sample?.since) / 1000;
  const frames = done - sample?.done;
  if (sample && done < total && frames >= 10 && seconds >= 15 && now - sample.lastAdvance < 30000) {
    fields.push(["本阶段预计剩余", `约 ${elapsed((total - done) * seconds / frames)}`]);
  }
  fields.forEach(([name, value]) => {
    const group = element("div");
    group.append(element("dt", "", name), element("dd", "", value));
    stats.append(group);
  });
  detail.append(stats);
}

function showRecovery(detail, job, extra) {
  const recovery = extra.recovery;
  if (!recovery || !recoveryLabels[recovery.state]) return;
  const row = element("div", "job-recovery");
  row.dataset.state = recovery.state;
  const status = element("div");
  status.append(element("strong", "", recoveryLabels[recovery.state]));
  const facts = [recoveryReasons[recovery.reason], `自动接回 ${recovery.used} / ${recovery.limit}`];
  if (recovery.last_activity) facts.push(`最近有效活动 ${timeFormat.format(new Date(recovery.last_activity))}`);
  if (recovery.next_retry_at) facts.push(`下次接回 ${timeFormat.format(new Date(recovery.next_retry_at))}`);
  if (recovery.manual_deadline) facts.push(`处理截止 ${timeFormat.format(new Date(recovery.manual_deadline))}`);
  status.append(element("p", "", facts.filter(Boolean).join(" · ")));
  row.append(status);
  if (job.work_id && recovery.wait_id) {
    const button = element("button", "", "接回原会话");
    button.type = "button";
    button.disabled = !csrf || requestedReconnects.has(recovery.wait_id);
    button.onclick = async () => {
      requestedReconnects.add(recovery.wait_id);
      button.disabled = true;
      try {
        await api("codex-reconnect", {work_id: job.work_id, attempt: job.attempt, wait_id: recovery.wait_id});
        message("已请求接回原 Codex 会话");
      } catch (error) {
        requestedReconnects.delete(recovery.wait_id);
        button.disabled = false;
        message(error.message, true);
      }
    };
    row.append(button);
  }
  detail.append(row);
}

function showJobs(state) {
  const list = document.querySelector("#jobs");
  const now = Date.now();
  const visible = new Set();
  const rows = state.active.map(job => {
    const key = `${job.work_id}/${job.attempt}`;
    visible.add(key);
    const recent = (state.history ?? []).find(item => item.work_id === job.work_id && item.attempt === job.attempt);
    const kind = job.kind ?? recent?.kind ?? "prepare";
    const step = describeStage(job.stage, kind);
    const extra = job.details ?? {};
    const started = Date.parse(extra.started_at);
    let sample = progressSamples.get(key);
    if (!sample || sample.stage !== job.stage || sample.started !== extra.started_at || job.completed < sample.lastDone) {
      sample = {stage: job.stage, started: extra.started_at, since: now, done: job.completed,
                lastDone: job.completed, lastAdvance: now};
      progressSamples.set(key, sample);
    }
    if (job.completed > sample.lastDone) sample.lastAdvance = now;
    sample.lastDone = job.completed;

    const row = element("li", "job-card");
    const heading = element("div", "job-header");
    const identity = element("div", "job-identity");
    const jobId = job.job_id ?? recent?.job_id;
    const title = element("strong", "", jobId ? `工单 ${jobId}` : job.work_id);
    title.title = job.work_id;
    identity.append(title, element("span", "job-muted", `${jobKinds[kind] ?? kind} · 第 ${job.attempt} 次尝试`));
    heading.append(identity, element("span", "job-phase", phaseNames[step.phase] ?? "当前进度"));
    const detail = element("div", "job-detail");
    const detailHead = element("div", "job-detail-head");
    const names = element("div");
    names.append(element("h3", "", step.name));
    detailHead.append(names, element("span", "job-muted", Number.isFinite(started)
      ? `本步骤已用 ${elapsed((now - started) / 1000)}`
      : `页面已跟踪 ${elapsed((now - sample.since) / 1000)}`));
    detail.append(detailHead);
    if (extra.visual_review) {
      const {ready, total} = extra.visual_review;
      detail.append(element("p", "job-log-status", `已交给独立审核员 ${ready} / ${total} 张重点对比帧`));
    }
    showRecovery(detail, job, extra);
    showMilestones(detail, extra, now);
    showCounts(detail, job, step, extra, sample, now);
    row.append(heading, showPhases(kind, step), detail);
    return row;
  });
  for (const key of progressSamples.keys()) {
    if (!visible.has(key)) progressSamples.delete(key);
  }
  const waitingIds = new Set(state.active.map(job => job.details?.recovery?.wait_id));
  for (const id of requestedReconnects) {
    if (!waitingIds.has(id)) requestedReconnects.delete(id);
  }
  list.replaceChildren(...(rows.length ? rows : [element("li", "job-empty", "当前没有运行中的工单")]));
}

const batchStates = {queued: "排队中", running: "制作中", retry: "自动重试中", done: "已交付",
  reused: "已复用缓存", failed: "失败", cancelled: "已取消", interrupted: "已中断"};
const unfinished = row => ["failed", "cancelled", "interrupted"].includes(row.state);

function batchStats(row) {
  const stats = row.stats;
  if (stats?.schema !== 1) return [];
  const facts = [], review = [], frames = [];
  const positive = value => Number.isInteger(value) && value > 0;
  if (row.state !== "reused" && Number.isFinite(row.seconds)) facts.push(`本次用时 ${elapsed(row.seconds)}`);
  if (stats.motion_reused) facts.push("已复用动作分析");
  if (positive(stats.repairs)) facts.push(`返修 ${stats.repairs} 次`);
  if (positive(stats.calls)) facts.push(`视觉请求共 ${stats.calls} 次`);
  if (positive(stats.known_tokens)) facts.push(`已记录 ${stats.known_tokens.toLocaleString("zh-CN")} Token`);
  if (positive(stats.calls_without_usage)) facts.push(`${stats.calls_without_usage} 次未返回用量`);

  if (positive(stats.self_review_rounds)) review.push(`只读自检 ${stats.self_review_rounds} 轮`);
  if (positive(stats.self_review_calls)) review.push(`自检分段请求 ${stats.self_review_calls} 次`);
  if (positive(stats.self_review_format_retries)) {
    const prefix = positive(stats.self_review_calls) ? "其中" : "自检";
    review.push(`${prefix}格式补发 ${stats.self_review_format_retries} 次`);
  }
  const checked = stats.self_review_checked_frames, total = stats.self_review_total_frames;
  const coverage = positive(total) && Number.isInteger(checked) && checked >= 0 && checked <= total;
  const partial = coverage && checked < total;
  if (coverage) review.push(`已核对 ${checked}/${total} 帧${partial ? "（未覆盖全片）" : ""}`);
  const contacts = stats.contact_frames;
  if (positive(contacts?.risk)) {
    const unknown = positive(contacts.unknown) ? `（其中 ${contacts.unknown} 帧无法判断是否入画）` : "";
    review.push(`${partial ? "全片共识别" : "重点核对"} ${contacts.risk} 帧接触风险${unknown}`);
  }
  if (positive(contacts?.offscreen)) review.push(`画外风险 ${contacts.offscreen} 帧（仅记录）`);

  // A missing render counter leaves the default zeros in older job ledgers.
  if (positive(stats.previews)) frames.push(`预览 ${stats.previews} 次`);
  for (const [field, label] of [
    ["rendered_previews", "预览实渲"], ["reused_previews", "预览复用"], ["unknown_previews", "缺少预览统计"],
    ["rendered_final", "正式实渲"], ["reused_final", "静帧复用"], ["existing_final", "续渲沿用"],
    ["unknown_final", "缺少正式渲染统计"],
  ]) {
    if (positive(stats[field])) frames.push(`${label} ${stats[field]} 帧`);
  }
  const phases = {motion: "动作分析", author: "制作", engineering_repair: "工程返修", visual_repair: "画面返修",
    compile: "编译与接触修正", preview: "预览", self_review: "自检",
    render: "正式渲染", bind: "绑定", encode: "编码", verify: "验收"};
  const times = Object.entries(stats.seconds ?? {}).filter(([, value]) => Number.isFinite(value))
    .map(([phase, value]) => `${phases[phase] || phase} ${elapsed(value)}`);
  if (row.state === "reused") {
    const hasStats = facts.length || review.length || frames.length || times.length;
    facts.unshift(hasStats ? "沿用完整交付，以下为原制作记录" : "沿用完整交付，未取得原制作统计");
  }
  return [facts, review, frames, times].filter(line => line.length).map(line => line.join(" · "));
}

function showBatchItem(row) {
  const item = element("li", "batch-row");
  const heading = element("div", "job-header");
  const title = element("strong", "", row.source.split(/[\\/]/).pop() || row.source);
  title.title = row.source;
  const status = element("span", "history-status", batchStates[row.state] ?? row.state);
  status.dataset.state = row.state;
  const actions = element("div", "actions");
  actions.append(status);
  if (row.output) {
    const open = element("button", "open-delivery", "打开交付目录");
    open.type = "button";
    open.title = row.output;
    open.onclick = async () => {
      try {
        await api("batch/open", {output: row.output});
      } catch (error) {
        message(error.message, true);
      }
    };
    actions.append(open);
  }
  heading.append(title, actions);
  item.append(heading);
  if (row.output) item.append(element("p", "submission-path", row.output));
  for (const line of batchStats(row)) item.append(element("p", "batch-detail", line));
  const problem = row.error || (row.state === "retry" && row.last_error);
  if (problem) item.append(element("p", "attention", problem));
  if (row.progress) {
    const step = describeStage(row.progress.stage, "prepare");
    const extra = row.details ?? {};
    const now = Date.now();
    const started = Date.parse(extra.started_at);
    const since = Number.isFinite(started) ? ` · 已用 ${elapsed((now - started) / 1000)}` : "";
    const detail = element("div", "batch-detail");
    detail.append(element("p", "", `${step.name} · 第 ${row.attempt} 次尝试${since}`));
    showRecovery(detail, row, extra);
    showMilestones(detail, extra, now);
    showCounts(detail, row.progress, step, extra, null, now);
    item.append(detail);
  }
  return item;
}

function showControls() {
  showNodeControls();
  const local = nodeState?.batch;
  const busy = !csrf || !nodeState || batchRequest || nodeRequest || nodeState?.updating || testing;
  const running = Boolean(local?.running);
  const blocked = Boolean(busy || nodeState?.slots || running);
  const start = document.querySelector("#batch-start");
  const retry = document.querySelector("#batch-retry");
  const cancel = document.querySelector("#batch-cancel");
  start.hidden = running;
  start.disabled = blocked;
  retry.hidden = running || !local?.items.some(unfinished);
  retry.disabled = blocked;
  cancel.hidden = !running || local.external;
  cancel.disabled = batchRequest || local?.cancelling || local?.external;
  cancel.textContent = local?.cancelling ? "正在取消…" : "取消批次";
  document.querySelector("#batch-fields").disabled = blocked;
  document.querySelector('[data-control="probe"]').disabled = blocked;
  document.querySelector("#test-model").disabled = blocked;
  document.querySelector('[data-control="update"]').disabled = busy || running || !nodeState?.managed;
  document.querySelector('[data-control="rollback"]').disabled = busy || running || !nodeState?.managed || !nodeState?.rollback_available;
}

let lastRows = "";
function showBatch(state) {
  const local = state.batch;
  const items = local.items;
  if (firstLoad || local.external) {
    batchOutput.value = local.output;
    batchInputs.value = (local.inputs?.length ? local.inputs : items.map(row => row.source)).join("\n");
    if (local.motion_models && !models.value) models.value = local.motion_models;
    if (!location.hash && state.slots) location.hash = "#service-panel";
    firstLoad = false;
  }
  const review = local.running ? local.dual_role_review : savedConfig.dual_role_review;
  const roles = review ? "白模制作员只读自检 · 独立审核员" : "白模制作员只读自检";
  document.querySelector("#batch-mode").textContent = `${roles} · 自动交付`;
  document.querySelector("#batch-feedback").textContent = state.slots ? "服务节点运行中，请先暂停领单并停止节点。"
    : local.external ? "命令行批次正在运行，进度仅供查看。" : state.updating ? "工作台正在更新" : local.error || "";
  document.querySelector("#service-feedback").textContent = local.running ? "本地批次正在运行，结束后可启动服务节点。" : state.detail || "";
  document.querySelector("#local-status").textContent = local.running ? "本地制作中" : "";
  const count = name => items.filter(row => row.state === name).length;
  const done = count("done") + count("reused");
  const processed = done + items.filter(unfinished).length;
  const summary = document.querySelector("#batch-count");
  const labels = [`已交付 ${done} / ${items.length}`];
  for (const key of ["running", "queued", "retry", "reused", "failed", "cancelled", "interrupted"]) {
    if (count(key)) labels.push(`${batchStates[key]} ${count(key)}`);
  }
  summary.textContent = labels.join(" · ");
  summary.dataset.active = local.running;
  const meter = document.querySelector("#batch-meter");
  meter.hidden = !local.running;
  meter.max = items.length || 1;
  if (items.length) meter.value = processed;
  else meter.removeAttribute("value");
  const empty = local.running ? "正在检查素材、工具和渲染设备…" : "暂无本地制作任务";
  const key = local.running ? "" : JSON.stringify([items, empty]);
  if (key !== lastRows || local.running) {
    const list = document.querySelector("#batch-jobs");
    const focus = document.activeElement?.closest(".open-delivery")?.title;
    list.replaceChildren(...(items.length ? items.map(showBatchItem) : [element("li", "job-empty", empty)]));
    if (focus) Array.from(list.querySelectorAll(".open-delivery")).find(button => button.title === focus)?.focus({preventScroll: true});
    lastRows = key;
  }
}

function showResources(state) {
  const local = state.batch;
  const active = state.slots ? state : local.running ? local : null;
  const source = active || diagnostic || local;
  const plan = source.hardware;
  const title = active ? "运行中" : diagnostic ? "本机检测" : "上次批次";
  const used = state.slots ? state.active.length : local.items.filter(row => row.state === "running").length;
  const slots = state.slots ?? plan?.limits?.slots;
  document.querySelector("#slot-status").textContent = slots ? `${used} / ${slots}` : "空闲";
  document.querySelector("#disk-status").textContent = state.free_gib == null ? "—" : `${state.free_gib} GiB`;
  document.querySelector("#backend-status").textContent = plan?.backend?.toUpperCase() ?? "—";
  document.querySelector("#blender-status").textContent = source.versions?.blender || "—";
  const details = [];
  if (plan?.limits) {
    const limits = plan.limits;
    details.push(title, presetNames[plan.preset], plan.gpu, `${plan.logical_cpus} 逻辑核`,
      plan.ram_mib && `内存 ${(plan.ram_mib / 1024).toFixed(1)} GiB`,
      `模型并发 ${limits.model_slots}`, `渲染并发 ${limits.render_slots}`, `传输并发 ${limits.transfer_slots}`,
      `每次渲染 ${limits.cpu_threads} 线程`, plan.scene_threads && `工程处理另用 ${plan.scene_threads} 线程`,
      Number.isFinite(plan.disk_estimate_gib) && `单片空间参考 ${plan.disk_estimate_gib} GiB`);
  }
  document.querySelector("#hardware-detail").textContent = details.filter(Boolean).join(" · ");
  document.querySelector("#hardware-notes").textContent = plan?.notes?.join(" · ") ?? "";
}

function showPreset() {
  const manual = preset.value === "manual";
  const limits = document.querySelector("#manual-limits");
  limits.hidden = !manual;
  limits.disabled = !manual;
  const hints = {balanced: "保留前台处理能力，最多同时制作 2 条。", performance: "优先制作速度，最多同时制作 4 条。",
    batch: "优先多条视频并行，最多同时制作 8 条。", manual: "实际并发受 CPU、可用内存和渲染设备数量限制。"};
  document.querySelector("#preset-info").textContent = hints[preset.value];
}
preset.addEventListener("change", showPreset);

let refreshId = 0;
async function refresh() {
  const id = ++refreshId;
  const generation = nodeGeneration;
  try {
    const state = await api("status");
    if (id !== refreshId || generation !== nodeGeneration) return;
    if (panelInstance && state.instance !== panelInstance) {
      window.location.reload();
      return;
    }
    const badge = document.querySelector("#connection");
    badge.textContent = state.connection === "stopped" ? "服务节点未运行" : stateNames[state.connection] ?? state.connection;
    badge.title = state.detail ?? "";
    badge.dataset.online = state.connection === "connected";
    const release = state.release;
    document.querySelector("#update-status").textContent = release ?
      `${release.version} · ${release.commit.slice(0, 12) || "安装包"} · ${state.update_status}` : "";
    if (!nodeRequest) updateNodeState(state);
    showControls();
    showBatch(state);
    showResources(state);
    const queue = document.querySelector("#queue-status");
    queue.textContent = `${state.active.length} 条工单`;
    queue.dataset.active = state.active.length > 0;
    showJobs(state);
    const recent = (state.history ?? []).map(item => {
      const line = element("li", "history-row");
      const identity = element("div", "history-identity");
      identity.append(element("strong", "", `工单 ${item.job_id}`),
                      element("span", "", `${jobKinds[item.kind] ?? item.kind} · 第 ${item.attempt} 次尝试`));
      const status = item.oss_delivery || ["failed", "interrupted"].includes(item.status)
        ? item.status : item.job_state ?? item.status;
      const label = element("span", "history-status", item.oss_delivery && status === "succeeded"
        ? (item.kind === "finalize" ? "已交付" : "已送审") : jobStates[status] ?? status);
      label.dataset.state = status;
      if (item.message) identity.append(element("span", "submission-path", item.message));
      const delivery = (item.delivery_versions ?? []).join("、");
      if (delivery) identity.append(element("span", "", `交付版 ${delivery}`));
      if (item.submission_path) identity.append(element("code", "submission-path", item.submission_path));
      line.append(identity, label);
      return line;
    });
    document.querySelector("#history").replaceChildren(...(recent.length ? recent : [element("li", "job-empty", "暂无记录")]));
  } catch (error) {
    const badge = document.querySelector("#connection");
    badge.textContent = "工作台暂不可用";
    badge.dataset.online = false;
    badge.title = error.message;
  }
}

async function openPanel() {
  try {
    const data = await api("config");
    panelInstance = data.instance;
    csrf = data.csrf;
    savedConfig = data.config;
    if (typeof data.oss_configured === "boolean") {
      document.querySelector("#oss-settings").hidden = false;
      showOssKeyStatus(data.oss_configured);
    }
    for (const [key, value] of Object.entries(data.config)) {
      const field = form.elements.namedItem(key);
      if (field?.type === "checkbox") field.checked = value;
      else if (field) field.value = value;
    }
    showPreset();
    if (data.motion_default) models.placeholder = data.motion_default;
    if (data.windows) {
      for (const button of document.querySelectorAll("[data-choose]")) button.hidden = false;
      const effort = form.elements.namedItem("reasoning_effort");
      effort.value = data.production_roles["白模制作员"];
      effort.readOnly = true;
      const model = form.elements.namedItem("codex_model");
      model.value ||= data.production_model;
      document.querySelector("#production-roles").textContent = `${data.production_model} · ` +
        Object.entries(data.production_roles).map(([role, value]) => `${role} ${value}`).join(" · ");
    }
    document.querySelector("#address").textContent = data.config.server || "本机控制面板";
  } catch (error) {
    message(error.message, true);
  }
  await refresh();
  window.setInterval(refresh, 2500);
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  try {
    const config = Object.fromEntries(new FormData(form));
    const token = config.token;
    delete config.token;
    const id = config.oss_key_id.trim();
    const secret = config.oss_key_secret.trim();
    delete config.oss_key_id;
    delete config.oss_key_secret;
    if (Boolean(id) !== Boolean(secret)) throw new Error("请同时填写 OSS AccessKey ID 和 Secret");
    const oss_keys = id ? {id, secret} : undefined;
    config.auto_update = form.elements.namedItem("auto_update").checked;
    config.dual_role_review = form.elements.namedItem("dual_role_review").checked;
    config.motion_models = models.value.trim();
    for (const field of form.querySelectorAll("input[type=number]")) {
      config[field.name] = field.matches(":disabled") ? savedConfig[field.name] : Number(field.value);
    }
    await api("config", {config, token, oss_keys});
    savedConfig = config;
    diagnostic = null;
    form.elements.namedItem("token").value = "";
    form.elements.namedItem("oss_key_id").value = "";
    form.elements.namedItem("oss_key_secret").value = "";
    if (oss_keys) showOssKeyStatus(true);
    document.querySelector("#address").textContent = config.server || "本机控制面板";
    message("配置已保存");
    await refresh();
  } catch (error) {
    message(error.message, true);
  }
});

async function controlBatch(action, inputs) {
  if (batchRequest) return;
  batchRequest = true;
  ++nodeGeneration;
  showControls();
  try {
    const payload = inputs ? {inputs, output: batchOutput.value.trim(), motion_models: models.value.trim()} : {};
    const state = await api(`batch/${action}`, payload);
    updateNodeState(state);
    if (inputs) {
      diagnostic = null;
      batchInputs.value = inputs.join("\n");
      batchOutput.value = state.batch.output;
    }
    showBatch(state);
  } catch (error) {
    message(error.message, true);
  } finally {
    batchRequest = false;
    ++nodeGeneration;
    showControls();
    await refresh();
  }
}

document.querySelector("#batch-form").addEventListener("submit", event => {
  event.preventDefault();
  const inputs = batchInputs.value.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  controlBatch("start", inputs);
});
document.querySelector("#batch-retry").onclick = () => controlBatch("start", nodeState.batch.items.filter(unfinished).map(row => row.source));
document.querySelector("#batch-cancel").onclick = () => controlBatch("cancel");

for (const button of document.querySelectorAll("[data-choose]")) {
  button.onclick = async () => {
    const target = document.getElementById(button.dataset.target);
    button.disabled = true;
    try {
      const {paths} = await api("choose-paths", {kind: button.dataset.choose});
      if (!paths.length) return;
      target.value = target === batchInputs ? [target.value.trim(), ...paths].filter(Boolean).join("\n") : paths[0];
    } catch (error) {
      message(error.message, true);
    } finally {
      button.disabled = false;
    }
  };
}

function showOssKeyStatus(configured) {
  document.querySelector("#oss-key-status").textContent = configured ?
    "已保存在系统凭据库，留空沿用。" : "自动交付需要配置。手动交付由服务端为设备指定。";
}

const navigation = document.querySelectorAll(".sidebar nav a");
function showLocation() {
  const hash = location.hash || "#workbench";
  const service = document.querySelector("#service-panel");
  if (["#service-panel", "#history-panel", "#workbench"].includes(hash)) {
    service.hidden = hash === "#workbench";
    document.querySelector("#workbench").hidden = !service.hidden;
    window.scrollTo(0, 0);
  }
  for (const link of navigation) {
    if (link.hash === hash) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("hashchange", showLocation);
showLocation();

for (const button of nodeButtons) {
  button.addEventListener("click", async () => {
    const action = button.dataset.action;
    const {label} = nodeLabels[action];
    nodeRequest = action;
    ++nodeGeneration;
    showNodeFeedback(`正在${label}…`, "pending");
    showControls();
    try {
      const state = await api(action, {});
      if (action === "stop") {
        pendingStop = true;
        showNodeFeedback("停止请求已收到，正在等待节点退出。", "pending");
      } else {
        const active = state.active.length;
        const result = {
          start: state.draining ? "节点已启动，领单仍处于暂停状态。" : "节点已启动。",
          drain: active ? `已暂停领单，${active} 条在途工单继续执行。` : "已暂停领单。",
          resume: "已恢复领单。",
        };
        showNodeFeedback(result[action], "success");
      }
      updateNodeState(state);
    } catch (error) {
      showNodeFeedback(`${label}失败。 ${error.message}`, "error");
    } finally {
      nodeRequest = "";
      ++nodeGeneration;
      showControls();
    }
    await refresh();
  });
}
showControls();

document.querySelectorAll("[data-control]").forEach(button => {
  button.addEventListener("click", async () => {
    const probe = button.dataset.control === "probe";
    testing = true;
    showControls();
    if (probe) button.textContent = "检测与试渲中…";
    try {
      const state = await api(button.dataset.control, {});
      if (probe) diagnostic = state;
      message(probe ? `Blender ${state.versions.blender} · FFmpeg ${state.versions.ffmpeg} · Codex ${state.versions.codex_cli}` : "操作已提交");
      await refresh();
    } catch (error) {
      message(error.message, true);
    } finally {
      if (probe) button.textContent = "检测本机工具";
      testing = false;
      showControls();
    }
  });
});
document.querySelector("#test-model").addEventListener("click", async event => {
  const button = event.currentTarget;
  testing = true;
  showControls();
  button.textContent = "正在测试模型…";
  try {
    const response = await api("model-test", {});
    const fields = Object.values(response.observed).filter(Boolean).join(" · ");
    message(fields ? "模型测试通过 · " + fields : "调用已通过，CLI 未提供实际模型标识");
  } catch (error) {
    message(error.message, true);
  } finally {
    button.textContent = "测试已保存模型";
    testing = false;
    showControls();
  }
});

const loginStatus = document.querySelector("#login-status");
const loginToggle = document.querySelector("#login-toggle");
let loginEnabled = false;

function showLogin(data) {
  loginEnabled = data.enabled;
  loginStatus.textContent = loginEnabled ? "已启用 · 下次登录后后台运行" : "未启用";
  loginToggle.textContent = loginEnabled ? "关闭登录启动" : "启用登录启动";
}

async function loadLogin() {
  try {
    const status = await api("status");
    const data = await api("login");
    showLogin(data);
    loginToggle.disabled = !status.managed || !csrf;
  } catch (error) {
    loginStatus.textContent = error.message;
  }
}

loginToggle.addEventListener("click", async () => {
  loginToggle.disabled = true;
  try {
    showLogin(await api("login", {enabled: !loginEnabled}));
  } catch (error) {
    loginStatus.textContent = error.message;
  } finally {
    loginToggle.disabled = false;
  }
});

openPanel().then(loadLogin);
