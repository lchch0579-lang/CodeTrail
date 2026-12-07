# 安装、配置与运行

## 1. 环境要求

- Python 3.11 或 3.12
- Git
- 推荐 uv；也可以从构建出的 wheel 安装
- MCP 的 stdio 服务若使用 `npx`，还需要 Node.js/npm

先检查：

```bash
python --version
git --version
uv --version
```

## 2. 源码开发安装

```bash
git clone <你的仓库地址>
cd <仓库目录>
uv sync --locked --all-groups
uv run codetrail --version
```

`uv sync --locked` 严格使用 `uv.lock`，CI 也采用同一方式。不要在没有验证的情况下随意删除锁文件再安装最新版依赖。

构建和安装发行包：

```bash
uv build
python -m pip install dist/codetrail-0.3.0-py3-none-any.whl
codetrail --version
```

## 3. 初始化配置

```bash
uv run codetrail init
```

命令会创建 `.codetrail/config.yaml`，已有文件时拒绝覆盖；确实要恢复模板时使用 `codetrail init --force`。项目根目录的 [config.example.yaml](../config.example.yaml) 是同类示例。

默认 Anthropic 配置使用环境变量：

```powershell
# PowerShell，仅当前终端有效
$env:ANTHROPIC_API_KEY = "sk-..."
```

```bash
# Bash/zsh，仅当前终端有效
export ANTHROPIC_API_KEY="sk-..."
```

OpenAI 协议读取 `OPENAI_API_KEY`。环境变量只要存在即可通过离线诊断；`doctor` 不会拿它请求 Provider。

### Provider 示例

Anthropic Messages：

```yaml
providers:
  - name: anthropic
    protocol: anthropic
    base_url: https://api.anthropic.com
    model: claude-sonnet-4-20250514
    api_key: ""
    thinking: false
```

OpenAI Responses：

```yaml
providers:
  - name: openai
    protocol: openai
    base_url: https://api.openai.com/v1
    model: gpt-4.1
    api_key: ""
```

兼容 Chat Completions 的第三方服务：

```yaml
providers:
  - name: compatible
    protocol: openai-compat
    base_url: https://provider.example/v1
    model: provider-model-id
    api_key: "在私有配置中填写，或设置 OPENAI_API_KEY"
    context_window: 128000
    max_output_tokens: 8192
```

DeepSeek 当前配置示例（密钥只放环境变量）：

```yaml
providers:
  - name: deepseek
    protocol: openai-compat
    base_url: https://api.deepseek.com
    model: deepseek-v4-flash
    api_key: ${DEEPSEEK_API_KEY}
    thinking: false
    context_window: 1000000
    max_output_tokens: 32768
```

PowerShell：`$env:DEEPSEEK_API_KEY = "新创建的密钥"`。不要把真实密钥写进 YAML 或提交 Git。

模型 ID 和可用能力会随 Provider 更新，示例不是永久有效的模型清单。遇到 404 或模型不存在，先查看对应 Provider 控制台，再修改 `model`；不要通过改 Agent 主循环绕过配置问题。

### 配置分层

未显式传配置路径时，按下面顺序加载，后者覆盖前者：

1. `~/.codetrail/config.yaml`
2. `<项目>/.codetrail/config.yaml`
3. `<项目>/.codetrail/config.local.yaml`

Provider 列表可覆盖；MCP 按 `name` 合并；显式 `mcp_servers: []` 会禁用继承的 MCP；Hook 会追加；worktree、sandbox、run logging 按实际出现的字段覆盖。未知字段直接报错，防止拼写错误被静默忽略。

## 4. 运行前诊断

```bash
uv run codetrail doctor
uv run codetrail doctor --json
uv run codetrail doctor --config path/to/config.yaml
```

诊断检查 Python、工作目录、Git、配置语法、Provider 密钥是否存在、MCP 命令或 URL、运行日志可写性和 OS 沙箱状态。它不会调用模型，所以可以安全地放在安装脚本和 CI smoke test 中。

## 5. 运行模式

交互 TUI：

```bash
uv run codetrail
```

默认使用 Textual 原生终端驱动，兼容 Windows Terminal、PowerShell 等常见终端。只有在明确需要把 TUI 内容保留到主屏 scrollback 时才使用自定义兼容模式：

```powershell
uv run codetrail --no-alt-screen
```

若出现输入框闪烁、焦点丢失或无法输入，先退出并用默认命令重新启动，不要启用 `--no-alt-screen`。

非交互文本：

```bash
uv run codetrail -p "定位项目入口并解释调用链"
```

流式 NDJSON，适合脚本消费：

```bash
uv run codetrail -p "检查测试失败" --output-format stream-json
```

非交互模式遇到 `ASK` 会拒绝，不会挂起等一个不存在的确认框。只有确认 prompt、仓库内容和将执行的工具都可信时，才使用：

```bash
uv run codetrail -p "修复并运行测试" --yes
```

Remote UI：

```bash
uv run codetrail --remote
uv run codetrail --remote --remote-port 19000
```

默认监听 `127.0.0.1`，启动时生成随机 token。跨机器监听应显式设置强 token，并放在 TLS 反向代理或受控隧道后面：

```powershell
$env:CODETRAIL_REMOTE_TOKEN = "至少 32 字节的随机值"
uv run codetrail --remote --remote-host 0.0.0.0
```

## 6. MCP

Stdio：

```yaml
mcp_servers:
  - name: context7
    command: npx
    args: ["-y", "@upstash/context7-mcp"]
    env:
      OPTIONAL_TOKEN: "${OPTIONAL_TOKEN}"
```

Streamable HTTP：

```yaml
mcp_servers:
  - name: remote-tools
    url: https://example.com/mcp
    transport: http
    headers:
      Authorization: "Bearer ${MCP_ACCESS_TOKEN}"
```

遗留 SSE 服务把 `transport` 改为 `sse`。URL 配置默认是 `http`；stdio 配置不能写 `transport`。

安全注意：

- MCP 子进程不会继承父进程全部环境，只带启动所需的少量 OS 变量和配置中显式声明的 `env`。
- `npx` 可能下载并执行包，不在只读命令白名单里。普通 Bash 调用会请求确认；MCP 启动则应只配置可信包和版本。
- HTTP Header 支持 `${ENV_VAR}` 替换，不要把 bearer token 提交到 Git。
- 工具列表部分失败不会阻塞其他 MCP server 注册，错误可通过 `/mcp` 和日志查看。

## 7. 权限模式

| 模式 | 读取 | 写文件 | 普通命令 |
|---|---:|---:|---:|
| `default` | 自动 | 询问 | 询问 |
| `acceptEdits` | 自动 | 自动 | 询问 |
| `plan` | 自动 | 仅计划文件例外 | 询问/拒绝 |
| `bypassPermissions` | 自动 | 自动 | 自动，但灾难命令黑名单仍先检查 |

命令行可用 `--mode` 临时覆盖配置。子 Agent 默认继承父 Agent 权限，不能借由 fork 静默升级权限。

## 8. 常见问题

“No config file found”：先执行 `codetrail init`，不要只把示例留在根目录。

“API key not found”：检查协议对应环境变量是否在启动 CodeTrail 的同一个终端里。`api_key: ""` 才会走默认环境变量。

模型 404：Provider 可用模型发生了变化，修改 `model`。如果是第三方兼容服务，还要确认使用 `openai-compat` 而不是 `openai`。

MCP 的 `npx` 找不到：安装 Node.js，并用 `doctor` 检查 command；Windows 子进程会保留 `PATH`、`SYSTEMROOT`、`COMSPEC`、`PATHEXT` 等启动变量。

非交互修改没有执行：这是 fail-closed 设计。检查输出中的 permission denied，可信场景才加 `--yes`。

Remote 能启动但浏览器连接失败：确认 URL 中包含启动时输出的 token、端口未占用；运行中 Send 按钮会切换为 Cancel，取消后服务会终止活跃 Agent task，而不是等当前模型轮次自然结束。

Remote 会话切换：`/session new` 创建并切换到新会话；`/session list` 查看 ID；`/session resume 1` 可直接恢复当前列表中的第一个会话，无需先打开候选菜单。切换采用新句柄生效后再关闭旧句柄，失败不应让后续消息写入已关闭文件。

日志在哪里：内容会话位于 `.codetrail/sessions/`；隐私运行审计位于 `.codetrail/runs/`；调试日志为 `.codetrail/debug.log`。三者用途不同。
