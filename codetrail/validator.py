"""CodeTrail 的配置校验逻辑。"""

from __future__ import annotations

VALID_PROTOCOLS = {"anthropic", "openai", "openai-compat"}

VALID_PERMISSION_MODES = {
    "default",
    "acceptEdits",
    "plan",
    "bypassPermissions",
}

VALID_TEAMMATE_MODES = {"", "in-process"}

_TOP_LEVEL_FIELDS = {
    "providers",
    "permission_mode",
    "mcp_servers",
    "hooks",
    "enable_fork",
    "enable_verification_agent",
    "worktree",
    "teammate_mode",
    "enable_coordinator_mode",
    "sandbox",
    "run_logging",
    "model_retry",
    "agent_loop",
    "tool_contract_hardening",
    "secrets",
}
_PROVIDER_FIELDS = {
    "name",
    "protocol",
    "base_url",
    "model",
    "api_key",
    "thinking",
    "context_window",
    "max_output_tokens",
}
_MCP_FIELDS = {"name", "command", "args", "url", "transport", "headers", "env", "timeout"}
# 单次 MCP 工具调用的默认超时（秒）。卡死的服务器不能把整个 Agent 回合挂住。
DEFAULT_MCP_TOOL_TIMEOUT = 60.0
_WORKTREE_FIELDS = {
    "symlink_directories",
    "stale_cleanup_interval",
    "stale_cutoff_hours",
}
_SANDBOX_FIELDS = {"enabled", "auto_allow", "network_enabled"}
_SECRETS_FIELDS = {
    "scrub_bash_env",
    "env_allowlist",
    "redact_tool_output",
    "ask_for_secret_files",
}
SECRETS_DEFAULTS = {
    "scrub_bash_env": True,
    "env_allowlist": [],
    "redact_tool_output": True,
    "ask_for_secret_files": True,
}
_RUN_LOGGING_FIELDS = {"enabled", "directory", "retain_days"}
_AGENT_LOOP_FIELDS = {
    "max_turns",
    "loop_detection",
    "loop_window",
    "loop_warn_after",
    "loop_fail_warn_after",
    "loop_stop_after",
    "max_parallel_tools",
    "max_background_agents",
}
AGENT_LOOP_DEFAULTS = {
    "max_turns": 100,
    "loop_detection": True,
    "loop_window": 20,
    "loop_warn_after": 3,
    "loop_fail_warn_after": 2,
    "loop_stop_after": 5,
    # 一轮内同时执行的并发安全工具数上限，0 = 不限
    "max_parallel_tools": 8,
    # 同时存活的后台子 Agent / 进程内队友数上限，0 = 不限
    "max_background_agents": 4,
}
_MODEL_RETRY_FIELDS = {"max_retries", "base_delay", "max_delay", "max_retry_after"}
MODEL_RETRY_DEFAULTS = {
    "max_retries": 3,
    "base_delay": 1.0,
    "max_delay": 30.0,
    "max_retry_after": 60.0,
}

DEFAULT_CONTEXT_WINDOW = 200_000

# 内置的"模型名子串 -> context window（最大输入 token 数）"映射表，
# 是 context window 回退链的第 3 层（见 ProviderConfig.get_context_window）。
# 按从最具体到最通用排序，第一个子串命中即生效。值仅为合理起始点，
# 模型更新/重命名后可能过时。如果值不准确，在配置中设置 context_window 覆盖（最高优先级）。
MODEL_CONTEXT_WINDOWS: list[tuple[str, int]] = [
    ("1m", 1_000_000),       # 也覆盖 "-1m" 后缀（如 claude-...-1m）
    ("gpt-4.1", 1_000_000),  # GPT-4.1 系列的 window 为 1M
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("o1", 200_000),         # OpenAI 推理模型 o1 / o3 / o4
    ("o3", 200_000),
    ("o4", 200_000),
    ("gpt-3.5", 16_385),
    ("claude", 200_000),
]


def lookup_model_context_window(model: str) -> int:
    """通过子串匹配（第 3 层），返回内置映射表中该模型对应的
    context window；没有匹配则返回 0。"""
    m = model.lower()
    for substr, window in MODEL_CONTEXT_WINDOWS:
        if substr in m:
            return window
    return 0


class ConfigError(Exception):
    pass


def _reject_unknown_fields(raw: dict, allowed: set[str], context: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(
            f"Unknown {context} field(s): {', '.join(unknown)}"
        )


def validate_providers(raw_providers: list) -> list[dict]:
    """校验 providers 列表，返回清洗后的 provider 字典列表。"""
    if not isinstance(raw_providers, list) or len(raw_providers) == 0:
        raise ConfigError("At least one provider must be configured")

    providers: list[dict] = []
    for i, entry in enumerate(raw_providers):
        if not isinstance(entry, dict):
            raise ConfigError(f"Provider #{i + 1}: must be a mapping")
        _reject_unknown_fields(entry, _PROVIDER_FIELDS, f"provider #{i + 1}")

        missing = [f for f in ("name", "protocol", "base_url", "model") if f not in entry]
        if missing:
            raise ConfigError(f"Provider #{i + 1}: missing fields: {', '.join(missing)}")

        protocol = entry["protocol"]
        if protocol not in VALID_PROTOCOLS:
            raise ConfigError(
                f"Provider #{i + 1}: invalid protocol '{protocol}', "
                f"must be one of: {', '.join(sorted(VALID_PROTOCOLS))}"
            )
        for field_name in ("name", "base_url", "model"):
            value = entry[field_name]
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(
                    f"Provider #{i + 1}: {field_name} must be a non-empty string"
                )
        api_key = entry.get("api_key", "")
        if not isinstance(api_key, str):
            raise ConfigError(f"Provider #{i + 1}: api_key must be a string")

        # 默认为 0（"未设置"）而非硬编码的 window 值：0 会让
        # ProviderConfig.get_context_window() 走四层回退链解析
        #（自动拉取 / 映射表 / 默认值）。配置中显式指定的值仍须为正整数，
        # 且作为最高优先级覆盖。
        context_window = entry.get("context_window", 0)
        if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window < 0:
            raise ConfigError(
                f"Provider #{i + 1}: context_window must be a positive integer"
            )

        thinking = entry.get("thinking", False)
        if not isinstance(thinking, bool):
            raise ConfigError(f"Provider #{i + 1}: thinking must be a boolean")

        max_output_tokens = entry.get("max_output_tokens", 0)
        if (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or max_output_tokens < 0
        ):
            raise ConfigError(
                f"Provider #{i + 1}: max_output_tokens must be a non-negative integer"
            )

        providers.append(
            {
                "name": entry["name"],
                "protocol": protocol,
                "base_url": entry["base_url"],
                "model": entry["model"],
                "api_key": api_key,
                "thinking": thinking,
                "context_window": context_window,
                "max_output_tokens": max_output_tokens,
            }
        )

    return providers


def validate_permission_mode(mode: str) -> str:
    """校验 permission_mode 取值。"""
    if mode not in VALID_PERMISSION_MODES:
        raise ConfigError(
            f"Invalid permission_mode '{mode}', "
            f"must be one of: {', '.join(sorted(VALID_PERMISSION_MODES))}"
        )
    return mode


def validate_mcp_servers(raw_mcp: list | None) -> list[dict]:
    """校验 mcp_servers 配置段，返回清洗后的 server 配置字典列表。"""
    if raw_mcp is None:
        return []

    if not isinstance(raw_mcp, list):
        raise ConfigError("'mcp_servers' must be a list of server configs")

    servers: list[dict] = []
    for i, entry in enumerate(raw_mcp):
        if not isinstance(entry, dict):
            raise ConfigError(f"MCP server #{i + 1}: must be a mapping")
        _reject_unknown_fields(entry, _MCP_FIELDS, f"MCP server #{i + 1}")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"MCP server #{i + 1}: missing 'name'")
        has_command = "command" in entry
        has_url = "url" in entry
        if has_command and has_url:
            raise ConfigError(
                f"MCP server '{name}': cannot have both 'command' and 'url'"
            )
        if not has_command and not has_url:
            raise ConfigError(
                f"MCP server '{name}': must have either 'command' or 'url'"
            )
        transport = entry.get("transport", "http")
        if transport not in ("http", "sse"):
            raise ConfigError(
                f"MCP server '{name}': transport must be 'http' or 'sse'"
            )
        if has_command and "transport" in entry:
            raise ConfigError(
                f"MCP server '{name}': transport is only valid with 'url'"
            )
        command = entry.get("command")
        url = entry.get("url")
        if command is not None and (
            not isinstance(command, str) or not command.strip()
        ):
            raise ConfigError(f"MCP server '{name}': command must be a non-empty string")
        if url is not None and (not isinstance(url, str) or not url.strip()):
            raise ConfigError(f"MCP server '{name}': url must be a non-empty string")
        args = entry.get("args", [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ConfigError(f"MCP server '{name}': args must be a list of strings")
        headers = entry.get("headers", {})
        env = entry.get("env", {})
        for field_name, value in (("headers", headers), ("env", env)):
            if not isinstance(value, dict) or not all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in value.items()
            ):
                raise ConfigError(
                    f"MCP server '{name}': {field_name} must be a string mapping"
                )
        timeout = entry.get("timeout", DEFAULT_MCP_TOOL_TIMEOUT)
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout < 0
        ):
            raise ConfigError(
                f"MCP server '{name}': timeout must be a non-negative number of seconds"
            )
        servers.append(
            {
                "name": name,
                "command": command,
                "args": args,
                "url": url,
                "transport": transport,
                "headers": headers,
                "env": env,
                "timeout": float(timeout),
            }
        )

    return servers


def validate_hooks(raw_hooks: list | None) -> list:
    """校验 hooks 配置段。"""
    if raw_hooks is None:
        return []
    if not isinstance(raw_hooks, list):
        raise ConfigError("'hooks' must be a list of hook definitions")
    return raw_hooks


def validate_bool_field(value: object, field_name: str) -> bool:
    """校验一个布尔类型的配置字段。"""
    if not isinstance(value, bool):
        raise ConfigError(f"'{field_name}' must be a boolean")
    return value


def validate_worktree(raw_wt: dict | None) -> dict:
    """校验 worktree 配置段，返回清洗后的配置字典。"""
    defaults = {
        "symlink_directories": ["node_modules", ".venv", "vendor"],
        "stale_cleanup_interval": 3600,
        "stale_cutoff_hours": 24,
    }

    if raw_wt is None:
        return defaults

    if not isinstance(raw_wt, dict):
        raise ConfigError("'worktree' must be a mapping")
    _reject_unknown_fields(raw_wt, _WORKTREE_FIELDS, "worktree")

    sym = raw_wt.get("symlink_directories", defaults["symlink_directories"])
    if not isinstance(sym, list) or not all(isinstance(s, str) for s in sym):
        raise ConfigError("'worktree.symlink_directories' must be a list of strings")

    interval = raw_wt.get("stale_cleanup_interval", defaults["stale_cleanup_interval"])
    if not isinstance(interval, int) or interval <= 0:
        raise ConfigError("'worktree.stale_cleanup_interval' must be a positive integer")

    cutoff = raw_wt.get("stale_cutoff_hours", defaults["stale_cutoff_hours"])
    if not isinstance(cutoff, int) or cutoff <= 0:
        raise ConfigError("'worktree.stale_cutoff_hours' must be a positive integer")

    return {
        "symlink_directories": sym,
        "stale_cleanup_interval": interval,
        "stale_cutoff_hours": cutoff,
    }


def validate_teammate_mode(mode: object) -> str:
    """校验 teammate_mode 取值。"""
    if not isinstance(mode, str) or mode not in VALID_TEAMMATE_MODES:
        raise ConfigError(
            f"Invalid teammate_mode '{mode}', "
            f"must be one of: {', '.join(repr(m) for m in sorted(VALID_TEAMMATE_MODES))}"
        )
    return mode


def validate_sandbox(raw_sb: dict | None) -> dict:
    """校验 sandbox 配置段，返回清洗后的配置字典。"""
    defaults = {
        "enabled": False,
        "auto_allow": False,
        "network_enabled": False,
    }

    if raw_sb is None:
        return defaults

    if not isinstance(raw_sb, dict):
        raise ConfigError("'sandbox' must be a mapping")
    _reject_unknown_fields(raw_sb, _SANDBOX_FIELDS, "sandbox")

    result = dict(defaults)
    for key in ("enabled", "auto_allow", "network_enabled"):
        if key in raw_sb:
            val = raw_sb[key]
            if not isinstance(val, bool):
                raise ConfigError(f"'sandbox.{key}' must be a boolean")
            result[key] = val

    return result


def validate_run_logging(raw_logging: dict | None) -> dict:
    defaults = {
        "enabled": True,
        "directory": ".codetrail/runs",
        "retain_days": 30,
    }
    if raw_logging is None:
        return defaults
    if not isinstance(raw_logging, dict):
        raise ConfigError("'run_logging' must be a mapping")
    _reject_unknown_fields(raw_logging, _RUN_LOGGING_FIELDS, "run_logging")
    result = dict(defaults)
    if "enabled" in raw_logging:
        result["enabled"] = validate_bool_field(
            raw_logging["enabled"], "run_logging.enabled"
        )
    if "directory" in raw_logging:
        directory = raw_logging["directory"]
        if not isinstance(directory, str) or not directory.strip():
            raise ConfigError("'run_logging.directory' must be a non-empty string")
        result["directory"] = directory
    if "retain_days" in raw_logging:
        retain_days = raw_logging["retain_days"]
        if (
            not isinstance(retain_days, int)
            or isinstance(retain_days, bool)
            or retain_days <= 0
        ):
            raise ConfigError("'run_logging.retain_days' must be a positive integer")
        result["retain_days"] = retain_days
    return result


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_model_retry(raw: dict | None) -> dict:
    """校验 model_retry 段：模型调用失败（连接/超时/429/5xx）的重试策略。"""
    result = dict(MODEL_RETRY_DEFAULTS)
    if raw is None:
        return result
    if not isinstance(raw, dict):
        raise ConfigError("'model_retry' must be a mapping")
    _reject_unknown_fields(raw, _MODEL_RETRY_FIELDS, "model_retry")
    if "max_retries" in raw:
        value = raw["max_retries"]
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 10:
            raise ConfigError("'model_retry.max_retries' must be an integer in [0, 10]")
        result["max_retries"] = value
    for key in ("base_delay", "max_delay", "max_retry_after"):
        if key in raw:
            value = raw[key]
            if not _is_number(value) or value < 0:
                raise ConfigError(f"'model_retry.{key}' must be a non-negative number")
            result[key] = float(value)
    if result["max_delay"] < result["base_delay"]:
        raise ConfigError("'model_retry.max_delay' must be >= base_delay")
    return result


def validate_secrets(raw: dict | None) -> dict:
    """校验 secrets 段：Bash 环境变量清洗、输出脱敏、密钥文件读取确认。"""
    result = {k: (list(v) if isinstance(v, list) else v) for k, v in SECRETS_DEFAULTS.items()}
    if raw is None:
        return result
    if not isinstance(raw, dict):
        raise ConfigError("'secrets' must be a mapping")
    _reject_unknown_fields(raw, _SECRETS_FIELDS, "secrets")
    for key in ("scrub_bash_env", "redact_tool_output", "ask_for_secret_files"):
        if key in raw:
            result[key] = validate_bool_field(raw[key], f"secrets.{key}")
    if "env_allowlist" in raw:
        names = raw["env_allowlist"]
        if not isinstance(names, list) or not all(
            isinstance(n, str) and n.strip() for n in names
        ):
            raise ConfigError("'secrets.env_allowlist' must be a list of variable names")
        result["env_allowlist"] = [n.strip() for n in names]
    return result


def validate_agent_loop(raw: dict | None) -> dict:
    """校验 agent_loop 段：主 Agent 的轮数上限与重复调用检测。"""
    result = dict(AGENT_LOOP_DEFAULTS)
    if raw is None:
        return result
    if not isinstance(raw, dict):
        raise ConfigError("'agent_loop' must be a mapping")
    _reject_unknown_fields(raw, _AGENT_LOOP_FIELDS, "agent_loop")
    if "loop_detection" in raw:
        result["loop_detection"] = validate_bool_field(
            raw["loop_detection"], "agent_loop.loop_detection"
        )
    minimums = {
        "max_turns": 0,
        "loop_window": 1,
        "loop_warn_after": 2,
        "loop_fail_warn_after": 0,
        "loop_stop_after": 0,
        "max_parallel_tools": 0,
        "max_background_agents": 0,
    }
    for key, minimum in minimums.items():
        if key in raw:
            value = raw[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ConfigError(
                    f"'agent_loop.{key}' must be an integer >= {minimum}"
                )
            result[key] = value
    stop = result["loop_stop_after"]
    if stop and stop <= result["loop_warn_after"]:
        raise ConfigError(
            "'agent_loop.loop_stop_after' must be 0 (never stop) or greater than loop_warn_after"
        )
    if stop and stop > result["loop_window"]:
        raise ConfigError("'agent_loop.loop_stop_after' must not exceed loop_window")
    return result


def validate_config_structure(
    raw: object, *, require_providers: bool = True
) -> dict:
    """校验的主入口。校验解析后的原始配置，返回清洗后的字典。

    返回的字典包含以下键：
        providers、permission_mode、mcp_servers、hooks、
        enable_fork、enable_verification_agent、worktree、
        teammate_mode、enable_coordinator_mode、sandbox
    """
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a mapping")
    _reject_unknown_fields(raw, _TOP_LEVEL_FIELDS, "top-level config")
    if require_providers and "providers" not in raw:
        raise ConfigError("Config must contain a 'providers' list")

    return {
        "providers": (
            validate_providers(raw["providers"])
            if "providers" in raw
            else []
        ),
        "permission_mode": validate_permission_mode(raw.get("permission_mode", "default")),
        "mcp_servers": validate_mcp_servers(raw.get("mcp_servers")),
        "hooks": validate_hooks(raw.get("hooks")),
        "enable_fork": validate_bool_field(raw.get("enable_fork", True), "enable_fork"),
        "enable_verification_agent": validate_bool_field(
            raw.get("enable_verification_agent", False), "enable_verification_agent"
        ),
        "worktree": validate_worktree(raw.get("worktree")),
        "teammate_mode": validate_teammate_mode(raw.get("teammate_mode", "")),
        "enable_coordinator_mode": validate_bool_field(
            raw.get("enable_coordinator_mode", False), "enable_coordinator_mode"
        ),
        "sandbox": validate_sandbox(raw.get("sandbox")),
        "run_logging": validate_run_logging(raw.get("run_logging")),
        "model_retry": validate_model_retry(raw.get("model_retry")),
        "agent_loop": validate_agent_loop(raw.get("agent_loop")),
        "secrets": validate_secrets(raw.get("secrets")),
        "tool_contract_hardening": validate_bool_field(
            raw.get("tool_contract_hardening", False), "tool_contract_hardening"
        ),
    }
