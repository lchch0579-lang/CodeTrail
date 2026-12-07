from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

from codetrail.permissions import PermissionMode
from codetrail.remote import RemoteServer
from codetrail.web_content import INDEX_HTML


def test_remote_server_is_loopback_only_and_token_protected_by_default(
    monkeypatch,
) -> None:
    monkeypatch.delenv("CODETRAIL_REMOTE_TOKEN", raising=False)

    server = RemoteServer(providers=[])

    assert server.addr == "127.0.0.1"
    assert len(server.access_token) >= 32
    assert server._is_authorized_path("/?token=") is False
    assert server._is_authorized_path("/ws?token=wrong") is False
    assert server._is_authorized_path(f"/ws?token={server.access_token}") is True


def test_remote_server_uses_explicit_security_configuration() -> None:
    server = RemoteServer(
        providers=[],
        addr="0.0.0.0",
        access_token="a token with spaces",
        permission_mode=PermissionMode.ACCEPT_EDITS,
    )

    assert server.addr == "0.0.0.0"
    assert server.permission_mode is PermissionMode.ACCEPT_EDITS
    assert server._is_authorized_path("/ws?token=a%20token%20with%20spaces") is True


def test_remote_frontend_forwards_page_token_to_websocket() -> None:
    assert "new URLSearchParams(location.search).get('token')" in INDEX_HTML
    assert "encodeURIComponent(token)" in INDEX_HTML


def test_remote_frontend_can_cancel_an_active_run() -> None:
    assert "type: 'cancel'" in INDEX_HTML
    assert "streaming ? 'Cancel' : 'Send'" in INDEX_HTML
    assert "sendBtn.addEventListener('click', sendOrCancel)" in INDEX_HTML


async def _wait_until(predicate, attempts: int = 20) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0)


def test_remote_run_can_be_cancelled_immediately() -> None:
    async def scenario() -> None:
        server = RemoteServer(providers=[], access_token="test")
        started = asyncio.Event()

        async def slow_run(content: str) -> None:
            started.set()
            await asyncio.Future()

        server._handle_user_message = slow_run  # type: ignore[method-assign]
        assert server._start_user_message("hello") is True
        assert server._start_user_message("second") is False
        await started.wait()
        assert server._cancel_active_run() is True
        await _wait_until(lambda: server._active_run_task is None)
        assert server._active_run_task is None

    asyncio.run(scenario())


def test_remote_message_setup_error_is_reported_and_unlocks_ui() -> None:
    async def scenario() -> None:
        server = RemoteServer(providers=[], access_token="test")
        server._broadcast = AsyncMock()  # type: ignore[method-assign]

        assert server._start_user_message("hello") is True
        await _wait_until(lambda: server._active_run_task is None)

        assert server._streaming is False
        payloads = [call.args[0] for call in server._broadcast.await_args_list]
        assert any(item["type"] == "error" for item in payloads)

    asyncio.run(scenario())


def test_remote_session_new_switches_to_writable_session(tmp_path) -> None:
    async def scenario() -> None:
        from codetrail.commands.handlers.session import handle_session
        from codetrail.conversation import ConversationManager, Message
        from codetrail.memory.session import SessionJournal, SessionManager

        server = RemoteServer(providers=[], access_token="test")
        server._broadcast = AsyncMock()  # type: ignore[method-assign]
        server.session_manager = SessionManager(str(tmp_path))
        old_session = server.session_manager.create()
        server.session = old_session
        server.session_id = old_session.session_id
        server.conversation = ConversationManager()
        server._session_journal = SessionJournal(old_session, server.conversation)

        ctx = server._build_command_context("new")
        await handle_session(ctx)
        await asyncio.sleep(0)

        assert server.session is not old_session
        assert old_session._file.closed is True
        assert server.session_id == server.session.session_id
        assert server.session.append(Message(role="user", content="still writable"))
        server.session.close()

    asyncio.run(scenario())
