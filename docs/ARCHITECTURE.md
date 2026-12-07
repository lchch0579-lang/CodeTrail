# 架构与源码导读

## 1. 一句话架构

CodeTrail 用一个 Provider 无关的异步事件循环维护对话状态，把模型流解析为文本、思考、工具调用和用量事件；工具调用经过权限与 Hook 后执行，再把结果以严格配对的内部消息写回对话，直到模型自然结束或触发恢复、取消、压缩和错误终止。

## 2. 请求主链路

```mermaid
sequenceDiagram
    actor User
    participant Entry as TUI / CLI / Remote
    participant Session as Conversation + SessionJournal
    participant Agent
    participant Provider as LLMClient
    participant Guard as Permission + Hooks
    participant Tool as Local/MCP Tool

    User->>Entry: prompt
    Entry->>Session: append user message
    Entry->>Agent: run(conversation)
    Agent->>Agent: inject environment/memory, check compact
    Agent->>Provider: stream(system, messages, schemas)
    Provider-->>Agent: TextDelta / ToolCall / StreamEnd
    alt no tool calls
        Agent->>Session: append assistant message
        Agent-->>Entry: LoopComplete
    else tool calls
        Agent->>Session: append assistant + tool_use
        Agent->>Guard: check each call
        Guard->>Tool: execute allowed call
        Tool-->>Agent: ToolResult
        Agent->>Agent: spill/truncate and pair results
        Agent->>Session: append tool_results
        Agent->>Provider: next turn
    end
    Entry->>Session: journal persistent messages/tokens
```

入口代码：

- `codetrail/__main__.py`：命令行参数、`-p`、Remote 和 TUI 组装。
- `codetrail/app.py`：Textual TUI、交互权限弹窗、命令、会话呈现。
- `codetrail/remote.py`：带 token 的 WebSocket 服务、远端权限回应和取消。
- `codetrail/cli_tools.py`：`init/doctor/eval/runs/run` 维护命令，启动时不要求 Provider 配置。

## 3. 核心状态机

`codetrail/agent.py` 是第一优先级源码。`Agent.run()` 包一层运行审计，真正循环在 `_run_events()`。

一轮关键步骤：

1. 写入 `_current_conversation`，注入环境和长期记忆；这些消息标为 transient，不落盘。
2. 执行生命周期 Hook，构造 system prompt 和当前可见工具 schema。
3. 调用 `auto_compact`；接近上下文窗口时摘要旧前缀并保留近期原文。
4. `LLMClient.stream()` 输出统一 `StreamEvent`；`StreamCollector` 组装完整响应。
5. 只有 `is_concurrency_safe=True` 且无需确认的工具，才允许在模型仍流式输出时提前执行；副作用工具等待响应完整后顺序执行。
6. 如果 `stop_reason=max_tokens`，先提高输出上限，再用续写提示恢复；未完成响应不会带着提前工具任务逃逸。
7. 助手的 `tool_use` 先进入历史；工具结果经过单条和整批预算处理后，作为同一条 user/tool-result 消息进入历史。
8. 无工具调用时结束循环，生成 `LoopComplete`；Hook、记忆提取和快照在明确边界运行。

主要公开事件包括 `StreamText`、`ThinkingText`、`ToolUseEvent`、`ToolResultEvent`、`PermissionRequest`、`UsageEvent`、`RetryEvent`、`CompactNotification`、`TurnComplete`、`LoopComplete` 和 `ErrorEvent`。入口消费事件而不是复制 Agent 循环，因此 TUI、CLI 和 Remote 共享同一语义。

## 4. Provider 适配层

`codetrail/client.py` 定义抽象 `LLMClient` 和三种实现：

- Anthropic Messages：原生 thinking/tool use，支持 prompt cache 标记和模型上下文查询。
- OpenAI Responses：function call、reasoning item。
- OpenAI-compatible Chat Completions：兼容第三方 `reasoning_content` 和常见 function calling。

`codetrail/serialization.py` 把内部 `Message` 映射成三种协议格式。协议差异必须停在这里和 client 内，`Agent` 不应该出现某家 SDK 的消息字典。

`codetrail/conversation_pairing.py` 在请求前修复中断产生的悬空工具调用，保证 pairing 协议不变量始终成立。

## 5. 工具系统和 MCP

`codetrail/tools/base.py` 定义 Tool、Pydantic 参数模型和统一 ToolResult。`ToolRegistry` 管理启停、schema 和 deferred discovery。

默认本地工具：ReadFile、WriteFile、EditFile、Bash、Glob、Grep。扩展工具包括 Skill、Agent、团队通信、worktree 和任务管理。

MCP 链路：

```text
config.MCPServerConfig
  -> mcp.client.MCPClient (stdio/http/sse 生命周期)
  -> mcp.manager.MCPManager (部分失败隔离)
  -> mcp.tool_wrapper.MCPToolWrapper (schema/Pydantic/结果文本)
  -> ToolRegistry (deferred)
```

Deferred 的意义是避免每轮把大量 MCP schema 全塞给模型。ToolSearch 命中后标记 discovered，下一轮重新生成工具表；不能只改注册表却继续使用上一轮缓存的 schema。

## 6. 权限与安全

`PermissionChecker.check()` 的顺序是：

1. Plan 模式例外。
2. 精确只读命令白名单。
3. 灾难 Bash 黑名单，优先级高于 bypass。
4. 可选 OS 沙箱自动放行逻辑。
5. 文件路径沙箱。
6. user/project/local 规则，层内后写优先。
7. 会话 allow-always。
8. permission mode 的 allow/deny/ask 兜底。

为什么不能把 `npx`、`find`、`awk`、`git show` 前缀当只读：它们能下载执行、删除、启动子进程或用参数写文件。白名单匹配完整命令，并拒绝管道、重定向、命令替换和换行。

局限也要能说清：字符串规则不是 Shell 解释器，也不能证明任意命令安全；`--yes` 和 bypass 是显式信任边界；OS 沙箱是否真实可用取决于系统后端。

## 7. 上下文、溢写和恢复

`codetrail/context/manager.py` 分三层控制上下文：

- Layer 1：超大单条工具输出写到 `.codetrail/sessions/<id>/tool-results/`，历史只放路径和 2KB 预览。
- 聚合预算：同一轮多个结果总量超限时，从最大的非豁免结果开始溢写。
- Layer 2：窗口接近阈值时，摘要早期前缀，近期消息原样保留。
- RecoveryState：压缩后重新附加最近文件读取和 Skill 调用，减少“摘要后忘记正在改什么”。

`CompactCircuitBreaker` 防止模型摘要失败后每轮反复压缩。`max_tokens` 恢复与上下文压缩是两件事：前者处理输出被截断，后者处理输入历史过长。

## 8. 会话、记忆与原子持久化

`codetrail/memory/session.py` 使用 JSONL 记录消息，旁边的 metadata JSON 保存标题、计数、token 和时间。`SessionJournal` 按内存对象身份同步新增持久消息，避免在历史头部插入环境/摘要后用整数 cursor 重复落盘。

压缩边界把 summary 和保留尾部内联在一条记录里；resume 找到最后边界后重建压缩后的逻辑历史。解析损坏的单行会跳过，不让整个会话无法恢复。

`codetrail/io_utils.py` 对元数据、权限规则、文件编辑、团队状态和 worktree session 使用同目录临时文件 + flush/fsync + `os.replace`，防止中断留下半份 JSON/YAML。

长期记忆分为 user/project memory，支持召回、提取和后台 consolidation。后台整理使用排他锁，只暴露类型化文件工具并彻底禁用 Bash，且只能访问记忆和 transcript 路径。

## 9. Skill、子 Agent、团队和 Worktree

- Skill：Markdown frontmatter + SOP body；inline 注入主 Agent，fork 使用独立 Conversation。
- recent/full Skill context 从 Agent 当前活跃对话构建；full 只生成有界摘要，避免复制无限历史。
- 子 Agent definition 位于 `codetrail/agents/builtins/`；默认继承父权限，防止 fork 成为提权通道。
- 后台 task 有完成/失败/取消状态和通知。
- Team 通过配置、单文件 mailbox、shared task、transcript 和 progress 协调；写入用锁与原子替换。
- Worktree 把修改任务隔离在 Git 工作树，结束时检测变更并决定清理或保留。

“并发越多越好”不是设计目标。必须先证明工具并发安全、权限无需交互、结果顺序不破坏协议，再并行。

## 10. Hook

Hook 支持 command、prompt、HTTP、agent 四种 action。加载器严格拒绝未知字段和错误类型：

- command 是显式用户配置的 Shell 动作，属于信任边界。
- prompt 把动态信息加入下一轮 system prompt。
- HTTP 只允许 `http/https`，拒绝 `file:` 等 scheme。
- agent 创建无 Hook 的有界子 Agent，避免递归；agent action 不允许 async，避免与主轮共享工具并发产生副作用。
- `pre_tool_use + reject` 可以实现自定义策略门禁。

## 11. 可观测性和评测

`runlog.py` 的 JSONL 不记录敏感正文，只记录事件名、字符数、参数 key、工具名、错误、耗时、token 和最终状态。`runs/run` 聚合读取，损坏尾行不会破坏整份报告。

`diagnostics.py` 是完全离线的启动前检查。`evals.py` 用 scripted client 和 probe tool 验证状态机不变量。单元测试回答“某个函数是否正确”，离线 eval 回答“跨组件行为是否仍然成立”，真实 Provider E2E 则回答“SDK、网络、模型和协议是否兼容”。三者不能互相替代。

## 12. 建议源码阅读顺序

1. `conversation.py`、`tools/base.py`：先懂内部数据模型。
2. `agent.py`：画出无工具、单工具、权限拒绝、max_tokens 四条路径。
3. `client.py`、`serialization.py`：比较三种 Provider 协议。
4. `permissions/`、`tools/bash.py`：从真实攻击面理解安全分层。
5. `context/manager.py`、`memory/session.py`：理解 token、压缩、恢复和持久化。
6. `mcp/`、`skills/`、`agents/`：理解扩展机制。
7. `remote.py`、`app.py`：最后看入口和 UI；不要一开始陷进 2000 行 TUI。
8. `evals.py`、`tests/test_agent.py`：通过可执行回归用例验证核心状态机不变量。
