
from __future__ import annotations

from codetrail.commands.registry import Command, CommandContext, CommandType
from codetrail.conversation import ConversationManager


async def handle_session(ctx: CommandContext) -> None:
    sm = ctx.session_manager
    if sm is None:
        ctx.ui.add_system_message("会话管理器未初始化")
        return

    parts = ctx.args.split(None, 1)
    sub = parts[0] if parts else ""

    if sub == "":
        if ctx.session:
            m = ctx.session.meta
            ts = m.last_active.strftime("%Y-%m-%d %H:%M")
            ctx.ui.add_system_message(
                f"当前会话: {m.id}\n"
                f"  标题: {m.title or '(未命名)'}\n"
                f"  消息: {m.message_count} 条\n"
                f"  Token: {m.total_tokens:,}\n"
                f"  最后活跃: {ts}"
            )
        else:
            ctx.ui.add_system_message("当前没有活跃会话")
        return

    if sub == "list":
        metas = sm.list()
        if not metas:
            ctx.ui.add_system_message("没有已保存的会话。")
            return
        lines: list[str] = ["会话列表："]
        for m in metas[:10]:
            ts = m.last_active.strftime("%Y-%m-%d %H:%M")
            title = m.title or "(未命名)"
            lines.append(f"  {m.id}  {title}  [{m.message_count} msgs, {ts}]")
        ctx.ui.add_system_message("\n".join(lines))

    elif sub == "resume":
        session_id = parts[1].strip() if len(parts) > 1 else ""
        if not session_id:
            metas = sm.list()
            if not metas:
                ctx.ui.add_system_message("没有已保存的会话。")
                return
            lines: list[str] = ["可恢复的会话（使用 /session resume <id> 或 /session resume <序号>）："]
            for i, m in enumerate(metas[:15], 1):
                ts = m.last_active.strftime("%Y-%m-%d %H:%M")
                title = m.title or "(未命名)"
                lines.append(f"  {i}. [{m.id[:8]}]  {title}  ({m.message_count} msgs, {ts})")
            ctx.ui.add_system_message("\n".join(lines))
            ctx.config["_resume_candidates"] = [m.id for m in metas[:15]]
            return
        candidates = [m.id for m in sm.list()[:15]]
        if session_id.isdigit():
            idx = int(session_id) - 1
            if 0 <= idx < len(candidates):
                session_id = candidates[idx]
        result = sm.resume(session_id)
        if result is None:
            ctx.ui.add_system_message(f"会话未找到: {session_id}")
            return
        callbacks = _session_callbacks(ctx)
        if callbacks is None:
            result.session.close()
            return
        set_session, set_conversation, _, render_restored = callbacks
        conv = ConversationManager()
        for msg in result.messages:
            conv.history.append(msg)
        old_session = ctx.session
        set_session(result.session)
        set_conversation(conv)
        if old_session and old_session is not result.session:
            old_session.close()
        if ctx.agent:
            ctx.agent._loop_count = 0
        await render_restored(result.messages)
        ctx.ui.add_system_message(
            f"会话已恢复: {session_id} ({result.session.meta.message_count} msgs)"
        )


    elif sub == "new":
        callbacks = _session_callbacks(ctx)
        if callbacks is None:
            return
        set_session, set_conversation, clear_chat, _ = callbacks
        new_session = sm.create()
        old_session = ctx.session
        set_session(new_session)
        set_conversation(ConversationManager())
        if old_session and old_session is not new_session:
            old_session.close()
        if ctx.agent:
            ctx.agent._loop_count = 0
        clear_chat()
        ctx.ui.add_system_message(f"新会话已创建: {new_session.session_id}")

    elif sub == "delete":
        session_id = parts[1].strip() if len(parts) > 1 else ""
        if not session_id:
            ctx.ui.add_system_message("用法: /session delete <id>")
            return
        if ctx.session and ctx.session.session_id == session_id:
            ctx.ui.add_system_message("不能删除当前活跃的会话。")
            return
        if sm.delete(session_id):
            ctx.ui.add_system_message(f"会话已删除: {session_id}")
        else:
            ctx.ui.add_system_message(f"会话未找到: {session_id}")


    else:
        ctx.ui.add_system_message(
            "用法: /session [list | resume <id> | new | delete <id>]"
        )


def _session_callbacks(ctx: CommandContext):
    names = ("set_session", "set_conversation", "clear_chat", "render_restored")
    callbacks = tuple(ctx.config.get(name) for name in names)
    if not all(callable(callback) for callback in callbacks):
        ctx.ui.add_system_message("当前界面不支持会话切换，请重启后重试。")
        return None
    return callbacks


SESSION_COMMAND = Command(
    name="session",
    description="会话管理",
    usage="/session [list | resume <id> | new | delete <id>]",
    type=CommandType.LOCAL,
    handler=handle_session,
)
