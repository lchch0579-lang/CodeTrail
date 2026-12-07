from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .validator import (
    AGENT_LOOP_DEFAULTS,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_MCP_TOOL_TIMEOUT,
    MODEL_RETRY_DEFAULTS,
    ConfigError,
    lookup_model_context_window,
    validate_config_structure,
)

_ENV_KEY_MAP = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-compat": "OPENAI_API_KEY",
}

_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")

# Child MCP processes need a small set of operating-system variables to start
# reliably (notably npx on Windows), but inheriting the full parent environment
# would also leak unrelated API keys and credentials.
_SAFE_CHILD_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
)


@dataclass
class ProviderConfig:
    name: str
    protocol: str
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    thinking: bool = False
    # 0 表示"未设置" — get_context_window() 通过四层 fallback 解析真实窗口大小。
    # 正数表示配置文件里显式指定的覆盖值。
    context_window: int = 0
    max_output_tokens: int = 0
    # 运行时 cache，存放从 provider 的 /v1/models 端点自动拉取的 context window
    # （get_context_window 的第 2 层）。通过 set_fetched_context_window() 写入一次；
    # 0 表示"尚未拉取"。不会持久化。
    _fetched_context_window: int = field(default=0, repr=False)

    def resolve_api_key(self) -> str:
        if self.api_key:
            resolved = resolve_env_vars(self.api_key)
            return "" if _ENV_VAR_RE.search(resolved) else resolved
        env_var = _ENV_KEY_MAP.get(self.protocol, "")
        return os.environ.get(env_var, "")

    def set_fetched_context_window(self, window: int) -> None:
        """记录从 provider 自动拉取到的 context window（第 2 层）。

        非正数会被忽略，这样一次失败的拉取就不会污染 cache。在解析
        context window 时，每个 provider 只会调用一次。
        """
        if window > 0:
            self._fetched_context_window = window

    def get_context_window(self) -> int:
        """通过四层 fallback 解析模型的 context window，按优先级从高到低：

          1. 配置文件提供的 context_window（> 0）——显式覆盖，永远优先。
          2. 从 provider 的 /v1/models 端点自动拉取并通过 set_fetched_context_window
             缓存的值（只有 anthropic 协议的 provider 才会设置它；拉取失败或缺失时
             保持为 0 并跳过）。
          3. 内置的「模型名 -> window」映射表（按子串匹配）。
          4. 保守的默认值（claude -> 200000，其他 -> 128000）。
        """
        if self.context_window > 0:
            return self.context_window
        if self._fetched_context_window > 0:
            return self._fetched_context_window
        window = lookup_model_context_window(self.model)
        if window > 0:
            return window
        if "claude" in self.model.lower():
            return DEFAULT_CONTEXT_WINDOW
        return 128_000

    def get_max_output_tokens(self) -> int:
        if self.max_output_tokens > 0:
            return self.max_output_tokens
        if self.thinking:
            return 64000
        return 8192


def resolve_env_vars(value: str) -> str:
    return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


def build_child_env(declared_env: dict[str, str] | None) -> dict[str, str]:
    env = {
        key: value
        for key in _SAFE_CHILD_ENV_KEYS
        if (value := os.environ.get(key))
    }
    for key, value in (declared_env or {}).items():
        env[key] = resolve_env_vars(value)
    return env


@dataclass
class MCPServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    url: str | None = None
    transport: str = "http"
    headers: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    # 单次 tools/call 的超时（秒）；0 表示不限时
    timeout: float = DEFAULT_MCP_TOOL_TIMEOUT


    @property
    def is_stdio(self) -> bool:
        return self.command is not None


@dataclass
class WorktreeConfig:
    symlink_directories: list[str] = field(default_factory=lambda: ["node_modules", ".venv", "vendor"])
    stale_cleanup_interval: int = 3600
    stale_cutoff_hours: int = 24
    _provided_fields: set[str] = field(default_factory=set, repr=False)


@dataclass
class SandboxAppConfig:
    """沙箱相关的配置项。"""
    enabled: bool = False         # 是否启用 OS 级沙箱
    auto_allow: bool = False      # 是否自动放行命令（沙箱兜底）
    network_enabled: bool = False  # 沙箱内是否允许网络访问
    _provided_fields: set[str] = field(default_factory=set, repr=False)


@dataclass
class RunLoggingConfig:
    enabled: bool = True
    directory: str = ".codetrail/runs"
    retain_days: int = 30
    _provided_fields: set[str] = field(default_factory=set, repr=False)


@dataclass
class AgentLoopConfig:
    """主 Agent 的轮数上限与重复工具调用检测。

    max_turns 按每条用户消息计（一次 Agent.run），0 表示不限。
    max_parallel_tools：一轮内并发执行的只读工具上限；max_background_agents：
    同时存活的后台子 Agent / 进程内队友上限。两者 0 都表示不限。
    """
    max_turns: int = int(AGENT_LOOP_DEFAULTS["max_turns"])
    loop_detection: bool = bool(AGENT_LOOP_DEFAULTS["loop_detection"])
    loop_window: int = int(AGENT_LOOP_DEFAULTS["loop_window"])
    loop_warn_after: int = int(AGENT_LOOP_DEFAULTS["loop_warn_after"])
    loop_fail_warn_after: int = int(AGENT_LOOP_DEFAULTS["loop_fail_warn_after"])
    loop_stop_after: int = int(AGENT_LOOP_DEFAULTS["loop_stop_after"])
    max_parallel_tools: int = int(AGENT_LOOP_DEFAULTS["max_parallel_tools"])
    max_background_agents: int = int(AGENT_LOOP_DEFAULTS["max_background_agents"])
    _provided_fields: set[str] = field(default_factory=set, repr=False)

    def to_loop_guard(self):
        from codetrail.loop_guard import LoopGuardConfig

        return LoopGuardConfig(
            enabled=self.loop_detection,
            window=self.loop_window,
            warn_after=self.loop_warn_after,
            fail_warn_after=self.loop_fail_warn_after,
            stop_after=self.loop_stop_after,
        )


@dataclass
class SecretsConfig:
    """密钥防护（见 codetrail.secret_guard），默认全开。

    env_allowlist 里的变量照常传给 Bash（命令能用），但其值仍会在工具输出里脱敏。
    """
    scrub_bash_env: bool = True
    env_allowlist: list[str] = field(default_factory=list)
    redact_tool_output: bool = True
    ask_for_secret_files: bool = True
    _provided_fields: set[str] = field(default_factory=set, repr=False)


@dataclass
class ModelRetryConfig:
    """模型调用重试（连接错误、超时、429、5xx），只在流开始前重试。"""
    max_retries: int = int(MODEL_RETRY_DEFAULTS["max_retries"])
    base_delay: float = MODEL_RETRY_DEFAULTS["base_delay"]
    max_delay: float = MODEL_RETRY_DEFAULTS["max_delay"]
    max_retry_after: float = MODEL_RETRY_DEFAULTS["max_retry_after"]
    _provided_fields: set[str] = field(default_factory=set, repr=False)

    def to_policy(self):
        from codetrail.retry import RetryPolicy

        return RetryPolicy(
            max_retries=self.max_retries,
            base_delay=self.base_delay,
            max_delay=self.max_delay,
            max_retry_after=self.max_retry_after,
        )


@dataclass
class AppConfig:
    providers: list[ProviderConfig]
    permission_mode: str = "default"
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    raw_hooks: list[dict] = field(default_factory=list)
    enable_fork: bool = True
    enable_verification_agent: bool = False
    worktree: WorktreeConfig = field(default_factory=WorktreeConfig)
    teammate_mode: str = ""
    enable_coordinator_mode: bool = False
    sandbox: SandboxAppConfig = field(default_factory=SandboxAppConfig)
    run_logging: RunLoggingConfig = field(default_factory=RunLoggingConfig)
    model_retry: ModelRetryConfig = field(default_factory=ModelRetryConfig)
    agent_loop: AgentLoopConfig = field(default_factory=AgentLoopConfig)
    secrets: SecretsConfig = field(default_factory=SecretsConfig)
    # Opt-in tool/environment contract fixes (codetrail.tool_contract). Default off.
    tool_contract_hardening: bool = False
    _provided_fields: set[str] = field(default_factory=set, repr=False)


def _load_single_file(
    path: Path, *, require_providers: bool = True
) -> AppConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"Failed to parse config {path}: {e}") from e

    validated = validate_config_structure(
        raw, require_providers=require_providers
    )

    providers = [
        ProviderConfig(
            name=p["name"],
            protocol=p["protocol"],
            base_url=p["base_url"],
            model=p["model"],
            api_key=p["api_key"],
            thinking=p["thinking"],
            context_window=p["context_window"],
            max_output_tokens=p["max_output_tokens"],
        )
        for p in validated["providers"]
    ]

    mcp_servers = [
        MCPServerConfig(
            name=s["name"],
            command=s["command"],
            args=s["args"],
            url=s["url"],
            transport=s["transport"],
            headers=s["headers"],
            env=s["env"],
            timeout=s["timeout"],
        )
        for s in validated["mcp_servers"]
    ]

    wt = validated["worktree"]
    worktree_cfg = WorktreeConfig(
        symlink_directories=wt["symlink_directories"],
        stale_cleanup_interval=wt["stale_cleanup_interval"],
        stale_cutoff_hours=wt["stale_cutoff_hours"],
        _provided_fields=set((raw.get("worktree") or {}).keys()),
    )

    sb = validated["sandbox"]
    sandbox_cfg = SandboxAppConfig(
        enabled=sb["enabled"],
        auto_allow=sb["auto_allow"],
        network_enabled=sb["network_enabled"],
        _provided_fields=set((raw.get("sandbox") or {}).keys()),
    )

    logging_values = validated["run_logging"]
    run_logging_cfg = RunLoggingConfig(
        enabled=logging_values["enabled"],
        directory=logging_values["directory"],
        retain_days=logging_values["retain_days"],
        _provided_fields=set((raw.get("run_logging") or {}).keys()),
    )

    retry_values = validated["model_retry"]
    model_retry_cfg = ModelRetryConfig(
        **retry_values,
        _provided_fields=set((raw.get("model_retry") or {}).keys()),
    )

    agent_loop_cfg = AgentLoopConfig(
        **validated["agent_loop"],
        _provided_fields=set((raw.get("agent_loop") or {}).keys()),
    )

    secrets_cfg = SecretsConfig(
        **validated["secrets"],
        _provided_fields=set((raw.get("secrets") or {}).keys()),
    )

    return AppConfig(
        providers=providers,
        permission_mode=validated["permission_mode"],
        mcp_servers=mcp_servers,
        raw_hooks=validated["hooks"],
        enable_fork=validated["enable_fork"],
        enable_verification_agent=validated["enable_verification_agent"],
        worktree=worktree_cfg,
        teammate_mode=validated["teammate_mode"],
        enable_coordinator_mode=validated["enable_coordinator_mode"],
        sandbox=sandbox_cfg,
        run_logging=run_logging_cfg,
        model_retry=model_retry_cfg,
        agent_loop=agent_loop_cfg,
        secrets=secrets_cfg,
        tool_contract_hardening=validated["tool_contract_hardening"],
        _provided_fields=set(raw.keys()),
    )


def _merge_config(base: AppConfig, override: AppConfig) -> AppConfig:
    provided = override._provided_fields

    if "tool_contract_hardening" in provided:
        base.tool_contract_hardening = override.tool_contract_hardening
    if "providers" in provided:
        base.providers = override.providers
    if "permission_mode" in provided:
        base.permission_mode = override.permission_mode

    if "mcp_servers" in provided:
        if not override.mcp_servers:
            # An explicit empty list means "disable inherited MCP servers".
            base.mcp_servers = []
        else:
            by_name = {s.name: i for i, s in enumerate(base.mcp_servers)}
            for s in override.mcp_servers:
                if s.name in by_name:
                    base.mcp_servers[by_name[s.name]] = s
                else:
                    base.mcp_servers.append(s)
                    by_name[s.name] = len(base.mcp_servers) - 1

    if "hooks" in provided:
        base.raw_hooks.extend(override.raw_hooks)
    if "enable_fork" in provided:
        base.enable_fork = override.enable_fork
    if "enable_verification_agent" in provided:
        base.enable_verification_agent = override.enable_verification_agent
    if "teammate_mode" in provided:
        base.teammate_mode = override.teammate_mode
    if "enable_coordinator_mode" in provided:
        base.enable_coordinator_mode = override.enable_coordinator_mode

    if "worktree" in provided:
        worktree_fields = override.worktree._provided_fields
        if "symlink_directories" in worktree_fields:
            base.worktree.symlink_directories = override.worktree.symlink_directories
        if "stale_cleanup_interval" in worktree_fields:
            base.worktree.stale_cleanup_interval = override.worktree.stale_cleanup_interval
        if "stale_cutoff_hours" in worktree_fields:
            base.worktree.stale_cutoff_hours = override.worktree.stale_cutoff_hours
        base.worktree._provided_fields.update(worktree_fields)

    if "sandbox" in provided:
        sandbox_fields = override.sandbox._provided_fields
        if "enabled" in sandbox_fields:
            base.sandbox.enabled = override.sandbox.enabled
        if "auto_allow" in sandbox_fields:
            base.sandbox.auto_allow = override.sandbox.auto_allow
        if "network_enabled" in sandbox_fields:
            base.sandbox.network_enabled = override.sandbox.network_enabled
        base.sandbox._provided_fields.update(sandbox_fields)

    if "run_logging" in provided:
        logging_fields = override.run_logging._provided_fields
        if "enabled" in logging_fields:
            base.run_logging.enabled = override.run_logging.enabled
        if "directory" in logging_fields:
            base.run_logging.directory = override.run_logging.directory
        if "retain_days" in logging_fields:
            base.run_logging.retain_days = override.run_logging.retain_days
        base.run_logging._provided_fields.update(logging_fields)

    if "model_retry" in provided:
        retry_fields = override.model_retry._provided_fields
        for name in retry_fields:
            setattr(base.model_retry, name, getattr(override.model_retry, name))
        base.model_retry._provided_fields.update(retry_fields)

    if "agent_loop" in provided:
        loop_fields = override.agent_loop._provided_fields
        for name in loop_fields:
            setattr(base.agent_loop, name, getattr(override.agent_loop, name))
        base.agent_loop._provided_fields.update(loop_fields)

    if "secrets" in provided:
        secret_fields = override.secrets._provided_fields
        for name in secret_fields:
            setattr(base.secrets, name, getattr(override.secrets, name))
        base.secrets._provided_fields.update(secret_fields)

    base._provided_fields.update(provided)
    return base


def load_config(path: Path | None = None) -> AppConfig:
    if path is not None:
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        return _load_single_file(path)

    cwd = Path.cwd()
    home = Path.home()
    candidates = [
        home / ".codetrail" / "config.yaml",
        cwd / ".codetrail" / "config.yaml",
        cwd / ".codetrail" / "config.local.yaml",
    ]

    merged: AppConfig | None = None
    for p in candidates:
        if not p.exists():
            continue
        layer = _load_single_file(
            p, require_providers=merged is None
        )
        if merged is None:
            merged = layer
        else:
            merged = _merge_config(merged, layer)

    if merged is None:
        raise ConfigError(
            "No config file found. Expected .codetrail/config.yaml "
            "in project or ~/.codetrail/config.yaml"
        )
    return merged
