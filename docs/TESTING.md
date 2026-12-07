# 测试、评测与质量门禁

## 本地完整验证

```bash
uv sync --locked --all-groups
uv run ruff check codetrail tests
uv run ty check codetrail
uv run bandit -q -r codetrail -ll
uv run pip-audit --progress-spinner off
uv run pytest --cov=codetrail --cov-report=term-missing --cov-report=xml
uv run codetrail eval
uv build
```

CI 在 Windows/Ubuntu、Python 3.11/3.12 上执行同一组核心步骤。`uv sync --locked` 保证 CI 不暗中求解一套新依赖。

`ruff` 负责未定义名称、错误导入等确定性问题；`ty` 负责跨函数参数、可空状态、异步迭代器和框架接口的类型一致性。类型门禁只检查 `codetrail/`，测试代码继续由 pytest 的真实执行结果约束。

## 测试分层

### 单元/组件测试

`tests/` 覆盖 Agent loop、协议 serialization、context、permissions、hooks、MCP、memory/session、skills/sub-agent、teams、worktree、Remote 和工具。大部分使用 fake client、临时目录和 mock，不访问真实 Provider。

本轮 Remote/Windows 故障回归可单独运行：

```bash
uv run pytest tests/test_remote.py tests/test_commands.py tests/test_cli.py tests/test_prompts.py tests/test_openai_compat_usage.py -q
```

它覆盖 OpenAI-compatible usage 两种布局、Remote 新会话切换后的可写性、后台异常解除 UI、数字序号恢复、浏览器取消、动态版本号、Windows command shell 检测和 TUI 原生驱动默认值。

### 离线 Agent eval

```bash
uv run codetrail eval
uv run codetrail eval --json
```

四条 case：

- `text_completion`：文本、usage、LoopComplete。
- `tool_round_trip`：tool call 执行一次、结果配对、第二轮结束。
- `permission_denial`：出现 PermissionRequest、拒绝后零副作用。
- `max_token_recovery`：提高输出上限并续写一次。

Eval 中的断言失败会被汇总成 FAIL，命令返回非零。它是状态机 contract test，不是模型能力 benchmark。

### 真实 Provider E2E

记忆 consolidation 测试仅在显式提供变量时运行：

```powershell
$env:CODETRAIL_TEST_API_KEY = "..."
$env:CODETRAIL_TEST_BASE_URL = "https://provider.example/v1"
$env:CODETRAIL_TEST_MODEL = "model-id"
uv run pytest tests/test_consolidation.py -k e2e -v -s
```

它会联网、产生费用且受模型随机性影响，所以默认跳过，不作为每次提交硬门禁。增加真实 E2E 时要设置预算、超时和最小可接受断言，不能只检查“没有抛异常”。

### OpenAI-compatible 流式 usage 回归

`tests/test_openai_compat_usage.py` 覆盖 Chat Completions 的两种常见返回形态：

- 最后另发一个 `choices=[]` 的 usage-only chunk。
- usage 直接附在含 `choices` 的最终 chunk。

适配器必须在整条流中持续缓存 usage，并在流结束时只产生一次
`StreamEnd`。这样 Remote `/status`、Session token 总量和 JSONL 运行审计都来自
同一个 `UsageEvent`，不会因 Provider 的 chunk 布局不同而默认为 `0/0`。

本地回归：

```bash
uv run pytest tests/test_openai_compat_usage.py -q
uv run pytest tests/test_agent.py tests/test_remote.py tests/test_runlog.py -q
uv run codetrail eval
```

真实 DeepSeek 验收需重启 Remote 进程，发送至少一条模型请求后同时检查：

1. 网页 `/status` 的 Token 不再为 0。
2. `codetrail runs` 和 `codetrail run RUN_ID` 显示非零 input/output token。
3. 对应 JSONL 中的 `UsageEvent` 与上述数据一致。

## 覆盖率解释

`pyproject.toml` 的整体门槛为 50%。本轮本地完整统计达到 53% 以上；核心 `agent.py` 约 78%，config/session/evals 等更高。低覆盖主要集中在 Textual 交互 UI、Remote 完整网络路径、macOS/Linux sandbox、tmux/iTerm2 spawn 和部分命令 handler。

提高顺序：

1. Remote server/client 本地 WebSocket 集成测试。
2. Textual `run_test()` pilot 测试权限、取消、session 切换。
3. Linux/macOS CI 上实际 sandbox/spawn 行为。
4. CLI main 的 subprocess smoke test。
5. 再提高总门槛，而不是用 omit 隐藏难测模块。

## 安全门禁

Bandit 只把 medium/high 作为失败，低等级输出中的 subprocess、assert、随机 UI 文案等需要人工复核。少量 `nosec` 必须在前一行解释为什么是误报，不能为了绿灯整文件 skip。

pip-audit 扫描当前锁定环境。项目自身未发布到 PyPI 会显示 skip reason；这不代表依赖跳过。发现漏洞时：

1. 查修复版本和上游约束。
2. 避免无评估跨 major。
3. 更新直接下限/上界和 lock。
4. 全量测试、eval、build。
5. 再次 audit 确认为零。

## 发布物 smoke test

构建后检查 wheel 至少包含：

```text
codetrail/styles.tcss
codetrail/agents/builtins/*.md
codetrail/templates/config.example.yaml
```

推荐在临时虚拟环境安装 wheel，再执行：

```bash
codetrail --version
codetrail init
codetrail doctor --json
codetrail eval --json
```

Doctor 在没有密钥时应以非零退出并明确指出 key，不应该 ImportError 或模板缺失；eval 应完全离线通过。

## 新功能的完成定义

- 有明确 failure mode 和设计不变量。
- 正常、错误、取消/超时至少各一条测试。
- 若跨组件，补一条离线 eval 或 integration test。
- 配置字段严格校验，未知字段不静默。
- 日志不泄漏输入内容或密钥。
- README/架构/项目文档中对应行为同步更新。
- lint、安全扫描、测试、eval、build 全通过。
