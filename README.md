# CodeTrail Agent Runtime / Harness

CodeTrail 是一个 Python 编写、可交互运行的 Coding Agent Runtime / Harness。它支持 Anthropic、OpenAI Responses、OpenAI-compatible 三种协议，重点验证工具调用、权限、取消、会话、上下文恢复和运行审计在不同入口与异常路径下是否保持一致。

这个仓库聚焦于构建可安装、可诊断、可审计、可评测、故障可恢复的完整 Coding Agent Runtime。

它不以替代 Claude Code、Codex 或厂商级 Coding Agent 为目标，也不宣称在代码生成质量、生态或通用生产力上与这些产品竞争。它的价值是一个规模可控、可以读完和改动的实验载体：能够复现 Provider 流式协议差异、`tool_use/tool_result` 不变量、fail-closed 权限、进程取消、上下文截断及会话崩溃恢复，并用确定性测试证明修复没有破坏其他入口。

## 核心工程能力

- 可靠 Agent 状态机：流式输出、工具调用配对、`max_tokens` 续写、限流重试、工具结果溢写、自动压缩与熔断恢复。
- 分层安全模型：精确只读命令白名单、灾难命令黑名单、路径沙箱、三级权限规则和可选 OS 沙箱；非交互模式默认拒绝待确认操作。
- 一致的会话恢复：TUI、`-p`、Remote 三种入口都持久化用户、助手和工具消息，压缩边界可重放，临时环境提示不会污染磁盘会话。
- 可取消的完整进程树：取消 Agent 时同步取消活跃任务；Bash 超时或取消会终止子进程树，避免孤儿进程。
- 隐私优先运行审计：本地 JSONL 只记录事件结构、耗时、大小和 token，不记录 prompt、模型正文、命令值或工具输出。
- 离线确定性评测：`codetrail eval` 不连接模型，检查文本结束、工具闭环、权限拒绝和输出上限恢复四条核心不变量。
- 离线诊断：`codetrail doctor` 检查 Python、Git、配置、密钥存在性、MCP 启动条件、运行日志目录和沙箱，不发送模型请求。
- 工程交付：`codetrail init`、严格配置校验、原子状态写入、锁定依赖、跨平台 CI、覆盖率门禁、依赖漏洞审计和 wheel/sdist 构建。

## 快速开始

要求 Python 3.11+、Git。推荐使用 [uv](https://docs.astral.sh/uv/) 管理环境。

```bash
uv sync --locked --all-groups
uv run codetrail init
```

设置密钥。PowerShell：

```powershell
$env:ANTHROPIC_API_KEY = "你的密钥"
uv run codetrail doctor
uv run codetrail
```

Bash/zsh：

```bash
export ANTHROPIC_API_KEY="你的密钥"
uv run codetrail doctor
uv run codetrail
```

配置文件由 `codetrail init` 写入 `.codetrail/config.yaml`。也可以从 [config.example.yaml](config.example.yaml) 手工复制，然后修改 provider、model 和协议。真实密钥应放环境变量，不要提交到 Git。

常用运行方式：

```bash
# 交互式 TUI
uv run codetrail

# 仅在确实需要主屏 scrollback 时启用兼容驱动
uv run codetrail --no-alt-screen

# 非交互；遇到需要确认的写入或普通命令时默认拒绝
uv run codetrail -p "解释这个仓库的入口和核心调用链"

# 仅对可信仓库和可信 prompt 使用
uv run codetrail -p "修复测试" --yes

# 远程 UI，默认只监听 127.0.0.1 并生成访问 token
uv run codetrail --remote

# 维护与可观测性
uv run codetrail eval
uv run codetrail runs
uv run codetrail run RUN_ID
```

完整安装、Provider、MCP、Remote 与排障说明见 [安装与配置](docs/INSTALL.md)。

## 架构概览

```mermaid
flowchart LR
    U["TUI / CLI -p / Remote"] --> C["Conversation + Session Journal"]
    C --> A["Agent event loop"]
    A --> P["Provider adapters"]
    P --> A
    A --> R["Tool registry"]
    R --> L["Local tools"]
    R --> M["MCP tools"]
    A --> G["Permission checker"]
    G --> R
    A --> X["Context / compaction / recovery"]
    A --> H["Hooks / Skills / Sub-agents"]
    A --> O["Privacy-safe run log"]
```

最重要的设计不变量：

1. 每个 `tool_use` 必须有同 ID 的 `tool_result`，中断恢复也不能破坏配对。
2. 未经权限决策的副作用工具不能提前执行；只有声明并发安全的只读工具可在流式阶段并行。
3. 进入历史的工具结果已经完成截断或溢写，后续不再修改，保证上下文和 prompt cache 前缀稳定。
4. 非交互入口不能替用户暗中批准 `ASK`；子 Agent 也不能比父 Agent 权限更高。
5. 日志、诊断和离线评测不能成为第二份秘密数据仓库，也不能依赖外部模型才能工作。

详细模块职责和调用时序见 [架构与源码导读](docs/ARCHITECTURE.md)。

## 验证项目

```bash
uv run ruff check codetrail tests
uv run ty check codetrail
uv run bandit -q -r codetrail -ll
uv run pip-audit --progress-spinner off
uv run pytest --cov=codetrail --cov-report=term-missing
uv run codetrail eval
uv build
```

当前质量门禁覆盖 970+ 自动化测试，项目整体行覆盖率门槛为 50%（核心 `agent.py` 约 78%）。

## 文档

- [安装与配置](docs/INSTALL.md)
- [架构与源码导读](docs/ARCHITECTURE.md)
- [测试、评测与质量门禁](docs/TESTING.md)
- [安全边界与威胁模型](SECURITY.md)

## 项目边界

- Agent 不是安全边界。`bypassPermissions`、`--yes`、command Hook 和来自不可信仓库的 prompt 都可能执行有副作用的操作。
- OS 沙箱只在受支持且可用时提供额外隔离，不能替代权限确认和最小权限配置。
- `codetrail eval` 验证执行状态机，不评价真实模型的代码质量；真实 Provider E2E 需要单独密钥并会产生费用。
- 本地运行日志刻意不保存正文；需要复盘内容时使用会话 JSONL，并按敏感数据管理。
- CodeTrail 的核心交付物是 Runtime/Harness 的正确性与可解释性，不是与成熟商业 Coding Agent 比拼模型能力或插件生态。
