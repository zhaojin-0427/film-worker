"""Build Codex CLI options and read the selected-model evidence."""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


ROLES = json.loads(Path(__file__).with_name("roles.json").read_text(encoding="utf-8"))


def production_profile(profile, role):
    """Keep the configured gateway routing prefix, pin Windows production to the agreed model."""
    result = dict(profile)
    if os.name == "nt":
        selected = result.get("codex_model") or ROLES["model"]
        if selected.split("/")[-1] != ROLES["model"]:
            raise ValueError(f"{role}要求 {ROLES['model']}，当前配置为 {selected}")
        result.update(codex_model=selected, reasoning_effort=ROLES["production"][role])
    return result


def verify_profile(profile, observed):
    for field in ("codex_model", "codex_provider", "reasoning_effort"):
        if profile.get(field) and observed.get(field) != profile[field]:
            raise ValueError(f"实际模型配置未核实：{field} 与要求不符")

def command_environment(environment):
    env = dict(environment)
    env.pop("FILM_WORKER_TOKEN", None)
    if os.name == "nt":
        for name in ("CODEX_APP_RUNTIME_CLI_PATH", "CODEX_APP_TOOLS_PIPE_PATH",
                     "CODEX_WINDOWS_REGISTERED_CORE", "CODEX_WINDOWS_SANDBOX_PACKAGE_FAMILY"):
            env.pop(name, None)
    return env


def options(binary, config, directory, *, sandbox, job_root=None, blender_config=None):
    command = [binary, "exec", "--skip-git-repo-check",
               "-c", 'approval_policy="never"', "-c", "project_doc_max_bytes=0",
               "-c", 'web_search="disabled"',
               "--disable", "hooks", "--disable", "memories", "--disable", "plugins",
               "-c", "agents.max_depth=0"]
    command += ["--sandbox", sandbox, "-c", "sandbox_workspace_write.network_access=false"]
    if job_root is not None:
        command += ["--add-dir", str(job_root)]
    command += ["--color", "never", "-C", str(directory)]
    if config.get("codex_model"):
        command += ["-m", config["codex_model"]]
    for field, key in (("reasoning_effort", "model_reasoning_effort"), ("codex_provider", "model_provider")):
        if config.get(field):
            command += ["-c", key+"="+json.dumps(config[field])]
    if blender_config:
        command += ["-c", "shell_environment_policy.set.BLENDER_USER_CONFIG="+json.dumps(blender_config)]
    return command


def evidence(header):
    result = {}
    fields = dict(codex_model="model", codex_provider="provider", reasoning_effort="reasoning effort")
    for field, name in fields.items():
        value = re.search(r"^" + name + r":\s*([^\r\n]+)", header, re.M)
        result[field] = value.group(1).strip() if value else None
    return result


def test(binary, profile):
    profile = production_profile(profile, "白模制作员")
    with tempfile.TemporaryDirectory(prefix="film-model-test-") as directory:
        command = [*options(binary, profile, directory, sandbox="read-only"), "只回答 FILM_WORKER_OK"]
        env = command_environment(os.environ)
        try:
            output = subprocess.run(command, cwd=directory, check=True, timeout=100, capture_output=True,
                                    encoding="utf-8", errors="replace", env=env)
        except subprocess.SubprocessError as exc:
            raise ValueError("Codex 模型调用失败，请核对本机登录和模型服务配置") from exc
        observed = evidence(output.stderr[:32768])
        if "FILM_WORKER_OK" not in output.stdout:
            raise ValueError("Codex 未返回预期验证结果")
        verify_profile(profile, observed)
        return {"reply":"FILM_WORKER_OK", "observed":observed}
