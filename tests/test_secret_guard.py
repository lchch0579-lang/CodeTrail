"""密钥防护：Bash 环境变量清洗、密钥文件读取需确认、工具输出脱敏。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel
from test_agent import MockLLMClient

from codetrail import secret_guard
from codetrail.agent import (
    Agent,
    PermissionRequest,
    PermissionResponse,
    ToolResultEvent,
)
from codetrail.config import ProviderConfig
from codetrail.conversation import ConversationManager
from codetrail.conversation_pairing import REJECTED_TOOL_RESULT
from codetrail.memory.session import SessionJournal, SessionManager
from codetrail.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from codetrail.secret_guard import build_policy, is_secret_env_name, is_secret_path
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolResult,
)
from codetrail.tools.bash import Bash
from codetrail.tools.bash import Params as BashParams
from codetrail.tools.grep import Grep
from codetrail.tools.grep import Params as GrepParams
from codetrail.tools.read_file import ReadFile

SECRET_VALUE = "sk-test-0123456789abcdef"
ALLOWED_VALUE = "ghp_allowlisted_987654321"


@pytest.fixture(autouse=True)
def _fresh_policy():
    secret_guard.reset()
    yield
    secret_guard.reset()


def _install(monkeypatch, **kwargs) -> None:
    monkeypatch.setenv("CODETRAIL_TEST_API_KEY", SECRET_VALUE)
    monkeypatch.setenv("CODETRAIL_TEST_TOKEN", ALLOWED_VALUE)
    monkeypatch.setenv("CODETRAIL_TEST_PLAIN", "plain-value-visible")
    secret_guard.install(build_policy(**kwargs))


# ---------------------------------------------------------------------------
# 名字启发式
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", [
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN",
    "AWS_SECRET_ACCESS_KEY", "AWS_ACCESS_KEY_ID", "AWS_SESSION_TOKEN", "DB_PASSWORD",
    "MYSQLPASSWORD", "STRIPE_KEY", "DEEPSEEK_APIKEY", "JWT_SECRET", "npm_config__authToken",
    "GOOGLE_APPLICATION_CREDENTIALS",
])
def test_secret_env_names(name: str) -> None:
    assert is_secret_env_name(name)


@pytest.mark.parametrize("name", [
    "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "COMSPEC", "TEMP", "LANG",
    "VIRTUAL_ENV", "JAVA_HOME", "TOKENIZERS_PARALLELISM", "KEYBOARD_LAYOUT",
    "SSH_AUTH_SOCK", "PYTHONHASHSEED", "KEY", "SSH_KEY_PATH", "PWD",
])
def test_non_secret_env_names(name: str) -> None:
    assert not is_secret_env_name(name)


@pytest.mark.parametrize("path", [
    ".env", ".env.local", "config/.env", "C:\\proj\\.env.production", "prod.env",
    "server.pem", "tls.key", "id_rsa", "id_ed25519", "credentials.json",
    "gcp-credentials.json", ".netrc", ".git-credentials", ".npmrc",
])
def test_secret_paths(path: str) -> None:
    assert is_secret_path(path)


@pytest.mark.parametrize("path", [
    ".env.example", ".env.sample", "id_rsa.pub", "environment.py", "env.py",
    "keys.py", "README.md", "src/config.yaml", "",
])
def test_non_secret_paths(path: str) -> None:
    assert not is_secret_path(path)


# ---------------------------------------------------------------------------
# Bash 环境
# ---------------------------------------------------------------------------

_PRINT_ENV = (
    f'"{sys.executable}" -c "import os;'
    "print('API=' + os.environ.get('CODETRAIL_TEST_API_KEY', '<unset>'));"
    "print('TOK=' + os.environ.get('CODETRAIL_TEST_TOKEN', '<unset>'));"
    "print('PLAIN=' + os.environ.get('CODETRAIL_TEST_PLAIN', '<unset>'));"
    "print('PATH_SET=' + str(bool(os.environ.get('PATH'))));"
    "print('SYSROOT_OK=' + str(os.name != 'nt' or bool(os.environ.get('SYSTEMROOT'))))\""
)


@pytest.mark.asyncio
async def test_bash_does_not_see_secret_env_but_sees_allowlisted(monkeypatch) -> None:
    _install(monkeypatch, env_allowlist=["CODETRAIL_TEST_TOKEN"])
    result = await Bash().execute(BashParams(command=_PRINT_ENV))
    assert not result.is_error, result.output
    out = result.output
    assert "API=<unset>" in out
    # 允许名单里的变量命令能用……
    assert "PLAIN=plain-value-visible" in out
    assert "PATH_SET=True" in out and "SYSROOT_OK=True" in out
    # ……但它的值在交给模型的文本里仍被脱敏（脱敏在 Agent 层做，这里直接调用 redact）
    assert f"TOK={ALLOWED_VALUE}" in out
    assert secret_guard.redact(out).count("[REDACTED:CODETRAIL_TEST_TOKEN]") == 1


@pytest.mark.asyncio
async def test_bash_scrubbing_can_be_disabled(monkeypatch) -> None:
    _install(monkeypatch, scrub_bash_env=False)
    result = await Bash().execute(BashParams(command=_PRINT_ENV))
    assert f"API={SECRET_VALUE}" in result.output


def test_provider_keys_are_scrubbed_and_redacted(monkeypatch) -> None:
    monkeypatch.setenv("MY_LLM", "provider-key-abcdefgh")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key-12345678")
    providers = [
        ProviderConfig(name="ds", protocol="openai-compat", base_url="", model="m",
                       api_key="${MY_LLM}"),
        ProviderConfig(name="lit", protocol="openai", base_url="", model="m",
                       api_key="literal-key-in-config-0000"),
        ProviderConfig(name="an", protocol="anthropic", base_url="", model="m"),
    ]
    policy = build_policy(providers=providers)
    # ${MY_LLM} 的名字本身不像密钥，但被 provider 引用，所以照样清洗
    env = policy.child_env()
    assert env is not None and "MY_LLM" not in env and "ANTHROPIC_API_KEY" not in env
    text = "a provider-key-abcdefgh b literal-key-in-config-0000 c anthropic-key-12345678"
    assert policy.redact(text) == (
        "a [REDACTED:MY_LLM] b [REDACTED:lit.api_key] c [REDACTED:ANTHROPIC_API_KEY]"
    )


def test_short_values_are_not_redacted(monkeypatch) -> None:
    monkeypatch.setenv("SHORT_TOKEN", "abc")
    policy = build_policy()
    assert policy.redact("abc abc") == "abc abc"


# ---------------------------------------------------------------------------
# 密钥文件读取走权限检查
# ---------------------------------------------------------------------------

def _checker(tmp_path: Path, mode=PermissionMode.DEFAULT, rules: list[dict] | None = None):
    rules_path = None
    if rules:
        rules_path = tmp_path / "rules.yaml"
        import yaml

        rules_path.write_text(yaml.safe_dump(rules), encoding="utf-8")
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(project_rules_path=rules_path),
        mode=mode,
    )


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_reading_env_file_is_a_hard_ask_in_every_mode(tmp_path: Path, mode) -> None:
    checker = _checker(tmp_path, mode)
    d = checker.check(ReadFile(), {"file_path": str(tmp_path / ".env")})
    assert d.effect == "ask" and d.hard
    # 普通文件和模板照旧自动放行（读类工具在所有模式下都是 allow）
    assert checker.check(ReadFile(), {"file_path": str(tmp_path / "app.py")}).effect == "allow"
    assert checker.check(ReadFile(), {"file_path": str(tmp_path / ".env.example")}).effect == "allow"


def test_grep_and_bash_on_secret_file_ask(tmp_path: Path) -> None:
    checker = _checker(tmp_path)
    d = checker.check(Grep(), {"pattern": "KEY", "path": str(tmp_path / ".env")})
    assert d.effect == "ask" and d.hard
    # bypass 模式本来放行一切非危险命令；读密钥文件的命令仍要人确认
    bypass = _checker(tmp_path, PermissionMode.BYPASS)
    assert bypass.check(Bash(), {"command": "cat README.md"}).effect == "allow"
    d = bypass.check(Bash(), {"command": "cat .env"})
    assert d.effect == "ask" and d.hard
    d = bypass.check(Bash(), {"command": "source ./config/.env && run"})
    assert d.effect == "ask" and d.hard
    # 危险命令照样硬拒，不被降级成 ask
    assert checker.check(Bash(), {"command": "rm -rf / ; cat .env"}).effect == "deny"


def test_deny_rule_wins_and_allow_rule_does_not_bypass(tmp_path: Path) -> None:
    # 规则文件里越靠后的规则越先匹配
    checker = _checker(tmp_path, rules=[
        {"rule": "ReadFile(*)", "effect": "allow"},
        {"rule": "ReadFile(*.pem)", "effect": "deny"},
    ])
    assert checker.check(ReadFile(), {"file_path": "server.pem"}).effect == "deny"
    # 宽泛的 allow 规则（ReadFile(*)）不放行密钥文件
    d = checker.check(ReadFile(), {"file_path": ".env"})
    assert d.effect == "ask" and d.hard
    # 用户在确认框里对这一条选了“总是允许”（会话级精确放行）
    checker.add_session_allow("ReadFile", ".env")
    assert checker.check(ReadFile(), {"file_path": ".env"}).effect == "allow"


def test_secret_file_guard_can_be_disabled(tmp_path: Path) -> None:
    secret_guard.install(build_policy(ask_for_secret_files=False))
    checker = _checker(tmp_path)
    assert checker.check(ReadFile(), {"file_path": ".env"}).effect == "allow"


@pytest.mark.asyncio
async def test_non_interactive_read_of_env_is_denied(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"API_KEY={SECRET_VALUE}\n", encoding="utf-8")
    client = MockLLMClient([
        [ToolCallComplete("r1", "ReadFile", {"file_path": str(tmp_path / ".env")}),
         StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    registry = ToolRegistry()
    registry.register(ReadFile())
    # bypass 模式也拦得住：硬询问在非交互循环里只能拒绝
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path),
                  permission_checker=_checker(tmp_path, PermissionMode.BYPASS))
    conv = ConversationManager()
    await agent.run_to_completion("read it", conv)
    blocks = [b for m in conv.history for b in (m.tool_results or [])]
    assert blocks[0].content == REJECTED_TOOL_RESULT
    assert SECRET_VALUE not in json.dumps([m.content for m in conv.history])


@pytest.mark.asyncio
async def test_grep_directory_skips_secret_files(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("API_KEY=xyz\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("API_KEY = os.environ['API_KEY']\n", encoding="utf-8")
    out = (await Grep().execute(GrepParams(pattern="API_KEY", path=str(tmp_path)))).output
    assert "app.py:1:" in out
    assert "xyz" not in out
    assert "1 secret-looking file" in out


# ---------------------------------------------------------------------------
# 脱敏：历史、事件、会话 JSONL
# ---------------------------------------------------------------------------

class _P(BaseModel):
    pass


class _LeakyTool(Tool):
    name = "Leaky"
    description = "prints a secret"
    category = "read"
    params_model = _P
    is_concurrency_safe = True

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output=f"config loaded, key={SECRET_VALUE}, token={ALLOWED_VALUE}")


class _LeakySequential(_LeakyTool):
    name = "LeakySeq"
    is_concurrency_safe = False


@pytest.mark.asyncio
async def test_tool_output_redacted_in_history_events_and_jsonl(tmp_path: Path, monkeypatch) -> None:
    _install(monkeypatch, env_allowlist=["CODETRAIL_TEST_TOKEN"])
    monkeypatch.chdir(tmp_path)
    client = MockLLMClient([
        [ToolCallComplete("t1", "Leaky", {}), ToolCallComplete("t2", "LeakySeq", {}),
         StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    registry = ToolRegistry()
    registry.register(_LeakyTool())
    registry.register(_LeakySequential())
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path))

    session = SessionManager(str(tmp_path)).create()
    conv = ConversationManager()
    conv.add_user_message("go")
    journal = SessionJournal(session, conv)
    events = []
    async for e in agent.run(conv):
        if isinstance(e, PermissionRequest):
            e.future.set_result(PermissionResponse.ALLOW)
        events.append(e)
    journal.sync(conv)
    session.close()

    outputs = [e.output for e in events if isinstance(e, ToolResultEvent)]
    assert len(outputs) == 2
    for out in outputs:
        assert SECRET_VALUE not in out and ALLOWED_VALUE not in out
        assert "[REDACTED:CODETRAIL_TEST_API_KEY]" in out
        assert "[REDACTED:CODETRAIL_TEST_TOKEN]" in out

    history_text = json.dumps(
        [[m.content] + [b.content for b in (m.tool_results or [])] for m in conv.history]
    )
    assert SECRET_VALUE not in history_text and "[REDACTED:CODETRAIL_TEST_API_KEY]" in history_text

    jsonl = (tmp_path / ".codetrail" / "sessions" / f"{session.session_id}.jsonl").read_text(
        encoding="utf-8"
    )
    assert SECRET_VALUE not in jsonl and ALLOWED_VALUE not in jsonl
    assert "[REDACTED:CODETRAIL_TEST_API_KEY]" in jsonl


@pytest.mark.asyncio
async def test_redaction_can_be_disabled(monkeypatch) -> None:
    _install(monkeypatch, redact_tool_output=False)
    assert secret_guard.redact(f"x {SECRET_VALUE}") == f"x {SECRET_VALUE}"
