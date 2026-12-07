# CodeTrail 项目约定

## 技术栈和入口

- Python 3.11+、asyncio、Textual、Pydantic、Anthropic/OpenAI SDK、MCP。
- CLI 入口：`codetrail/__main__.py`；核心状态机：`codetrail/agent.py`。
- Provider 差异限制在 `client.py` 和 `serialization.py`，不要泄漏到 Agent loop。

## 代码规范

- commit message 用英文，变量使用 snake_case。
- 所有模型输出、配置和外部工具结果都按不可信输入处理。
- 副作用工具默认不得声明并发安全；新权限不能绕过灾难命令检查。
- 内容会话与隐私运行审计分离，run log 不保存 prompt、参数值或工具正文。
- 状态文件使用 `atomic_write_text`；多写者场景还必须加锁。
- 配置字段严格校验，拼写错误不能静默忽略。

## 完成前验证

```bash
uv run ruff check codetrail tests
uv run bandit -q -r codetrail -ll
uv run pip-audit --progress-spinner off
uv run pytest --cov=codetrail --cov-report=term-missing
uv run codetrail eval
uv build
```

真实 Provider E2E 只有在明确提供测试密钥时运行；不要把密钥写进仓库。
