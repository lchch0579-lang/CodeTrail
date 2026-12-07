# Security Policy

## 威胁模型

CodeTrail 会读取仓库内容、把上下文发送给配置的模型 Provider，并在用户授权后写文件或执行命令。仓库文本、模型输出、MCP server、Skill、Hook 和第三方 Provider 都可能是不可信输入。

默认目标是减少误操作和明显灾难行为，不承诺对抗拥有本机账户权限的攻击者，也不把字符串规则描述为完整 Shell 安全边界。

## 安全默认值

- `permission_mode: default`：读取自动，写入/普通命令询问。
- 非交互 `-p` 对 ASK fail closed；只有显式 `--yes` 才扩大授权。
- Remote 默认 `127.0.0.1` + 随机 token。
- 灾难命令检查先于 bypass。
- MCP 子进程只继承最小 OS 环境和显式 env。
- HTTP Hook 只允许 http/https。
- 子 Agent 默认继承父权限。
- Run telemetry 不保存 prompt、参数值、工具输出或模型正文。

## 高风险开关

以下操作只用于可信 prompt 和可信仓库：

- `bypassPermissions`
- `--yes`
- command Hook
- 外网 Remote bind
- 安装或启动未经审计的 MCP/Skill
- 允许 OS sandbox 网络访问

即使使用 OS 沙箱，也要保留最小权限、工作树隔离和版本控制。沙箱不可用时不能假装已经隔离；`doctor` 会报告状态。

## 敏感数据

- API key 放环境变量或未提交的 local config。
- `.codetrail/` 默认 Git ignored，但 session transcript 可能含源码和 prompt，应按敏感数据管理。
- Run log 是隐私最小化而不是匿名化：工具名、时间、token 和文件结构仍可能泄露少量元数据。
- 第三方 Provider 会接收构造后的对话；使用前确认其数据政策和公司规范。

## 报告问题

请勿在公开 Issue 中粘贴 API key、真实 session、漏洞利用中的敏感源码或访问 token。

安全报告应包含受影响版本、入口、最小复现、影响、是否需要用户确认、建议修复；优先私下修复和发布，再公开细节。

## 已知边界

- 命令检测不是完整 Shell parser，混淆或间接执行仍可能绕过正则。
- `bypassPermissions` 按定义跳过大部分交互权限。
- Remote 是单 token/单进程设计，不具备多租户隔离。
- Hook command 是显式受信配置，使用系统 shell。
- 真实模型可能被 prompt injection 影响；最终执行层权限才是主要控制点。
- 依赖审计只覆盖已公开且工具数据库已收录的漏洞。
