"""Seeded random-interruption fuzz for the ReAct loop and JSONL session persistence.

This module is shared by ``tests/test_reliability_fuzz.py`` (small, CI-sized
runs) and ``scripts/reliability_bench.py`` (the large runs whose numbers are
reported).  Nothing here talks to a real LLM: a scripted client replays a
random but seeded plan of tool calls through the *real* ``Agent`` loop, the
real ``SessionJournal`` / ``SessionManager`` and the real
``ensure_tool_pairing`` repair layer.

One trial:

1. Build a random plan: 1-3 user prompts, each with 0-3 tool turns.  A tool
   turn mixes parallel read tools (``is_concurrency_safe=True``, started while
   the model is still streaming) and sequential side-effect tools (run after
   the stream ends, write a marker file).
2. Dry-run the plan once to record its checkpoints, then re-run it and cancel
   the frontend task at a random checkpoint (phase chosen uniformly among the
   phases the plan reaches, then a uniform checkpoint within that phase).  Checkpoints sit before the
   first token of every request (between turns), between stream events
   (mid-stream), at the end of the stream, inside parallel read tools and
   before/after the side effect of sequential tools.
3. The prompts that follow the cancelled one keep running (user pressed Esc
   then typed again).
4. Checks
   (a) every request the model saw, plus the request that would be sent
       next, passes the strict pairing validator in all three wire formats;
   (b) ``SessionManager.resume`` reloads the JSONL and the reloaded history
       passes the validator; ``b_fidelity`` additionally asks whether the
       reloaded history equals the in-memory persistent history;
   (c) a further scripted turn (parallel read + sequential write + final
       text) on the reloaded session completes, every request is valid, and
       the result reloads valid again;
   (d) crash simulation: the last JSONL line is truncated at a random byte;
       reload must succeed and validate; ``d_append`` additionally appends
       one message through the resumed session and checks that it survives
       the next reload.

The frontend that owns the journal is either a mirror of the TUI
``CodeTrailApp._send_message`` persistence protocol (``frontend="tui"``) or the
real ``RemoteServer._handle_user_message`` (``frontend="remote"``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from unittest.mock import AsyncMock, patch

from pydantic import BaseModel

from codetrail.agent import Agent, LoopComplete, TurnComplete
from codetrail.client import LLMClient
from codetrail.conversation import ConversationManager, Message
from codetrail.conversation_pairing import ensure_tool_pairing
from codetrail.memory.session import SessionJournal, SessionManager
from codetrail.serialization import (
    build_anthropic_messages,
    build_chat_completion_messages,
    build_openai_input,
)
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolCallStart,
    ToolResult,
)

# ---------------------------------------------------------------------------
# Strict pairing validator
# ---------------------------------------------------------------------------


def _validate_anthropic(wire: list[dict[str, Any]]) -> list[str]:
    """Every assistant tool_use must be answered exactly once by the run of
    tool_result-only user messages that immediately follows it; a tool_result
    anywhere else is an orphan."""
    errors: list[str] = []
    seen_use_ids: set[str] = set()
    i, n = 0, len(wire)
    while i < n:
        msg = wire[i]
        blocks = msg["content"] if isinstance(msg["content"], list) else []
        if msg["role"] != "assistant":
            for b in blocks:
                if b.get("type") == "tool_result":
                    errors.append(f"anthropic: orphan tool_result {b.get('tool_use_id')!r} at #{i}")
            i += 1
            continue
        use_ids = [b["id"] for b in blocks if b.get("type") == "tool_use"]
        for b in blocks:
            if b.get("type") == "tool_result":
                errors.append(f"anthropic: tool_result inside assistant message #{i}")
        for uid in use_ids:
            if uid in seen_use_ids:
                errors.append(f"anthropic: duplicate tool_use id {uid!r}")
            seen_use_ids.add(uid)
        if not use_ids:
            i += 1
            continue
        j = i + 1
        got: list[str] = []
        while j < n and wire[j]["role"] == "user" and isinstance(wire[j]["content"], list):
            rblocks = wire[j]["content"]
            if not rblocks or not all(b.get("type") == "tool_result" for b in rblocks):
                break
            got.extend(b["tool_use_id"] for b in rblocks)
            j += 1
        counts = Counter(got)
        for uid in use_ids:
            if counts[uid] == 0:
                errors.append(f"anthropic: tool_use {uid!r} (#{i}) has no tool_result in the next message")
            elif counts[uid] > 1:
                errors.append(f"anthropic: tool_use {uid!r} answered {counts[uid]} times")
        for rid in counts:
            if rid not in use_ids:
                errors.append(f"anthropic: tool_result {rid!r} does not answer the preceding tool_use")
        i = j
    return errors


def _validate_chat_completions(wire: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    i, n = 0, len(wire)
    while i < n:
        msg = wire[i]
        if msg.get("role") == "tool":
            errors.append(f"chat: orphan tool message {msg.get('tool_call_id')!r} at #{i}")
            i += 1
            continue
        calls = [c["id"] for c in msg.get("tool_calls") or []]
        if not calls:
            i += 1
            continue
        j = i + 1
        got: list[str] = []
        while j < n and wire[j].get("role") == "tool":
            got.append(wire[j]["tool_call_id"])
            j += 1
        if Counter(got) != Counter(calls):
            errors.append(f"chat: tool_calls {calls} answered by {got}")
        i = j
    return errors


def _validate_openai_responses(wire: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    issued: set[str] = set()
    answered: Counter[str] = Counter()
    for item in wire:
        if item.get("type") == "function_call":
            if item["call_id"] in issued:
                errors.append(f"responses: duplicate call_id {item['call_id']!r}")
            issued.add(item["call_id"])
        elif item.get("type") == "function_call_output":
            cid = item["call_id"]
            if cid not in issued:
                errors.append(f"responses: output {cid!r} precedes/lacks its function_call")
            answered[cid] += 1
    for cid in issued:
        if answered[cid] != 1:
            errors.append(f"responses: call {cid!r} answered {answered[cid]} times")
    return errors


def validate_request(messages: list[Message]) -> list[str]:
    """Validate a message list exactly as the clients send it."""
    return validate_wire(ensure_tool_pairing(messages))


def validate_wire(messages: list[Message]) -> list[str]:
    """Validate an already-repaired (or raw) message list in all wire formats."""
    return (
        _validate_anthropic(build_anthropic_messages(messages))
        + _validate_chat_completions(build_chat_completion_messages(messages))
        + _validate_openai_responses(build_openai_input(messages))
    )


def fingerprint(messages: list[Message]) -> list[tuple]:
    """Persistent view of a history: what the JSONL is supposed to hold."""
    out = []
    for m in messages:
        if m.transient:
            continue
        out.append((
            m.role,
            m.content,
            tuple((u.tool_use_id, u.tool_name, json.dumps(u.arguments, sort_keys=True)) for u in m.tool_uses),
            tuple((r.tool_use_id, r.content, bool(r.is_error)) for r in m.tool_results),
        ))
    return out


# ---------------------------------------------------------------------------
# Chaos: random cancellation point
# ---------------------------------------------------------------------------


class Chaos:
    def __init__(self, target: int | None) -> None:
        self.target = target
        self.count = 0
        self.fired_phase: str | None = None
        self.cancel: Callable[[], Any] | None = None
        self.trace: list[str] = []

    async def checkpoint(self, phase: str) -> None:
        self.count += 1
        self.trace.append(phase)
        if self.target is not None and self.count == self.target and self.fired_phase is None:
            self.fired_phase = phase
            assert self.cancel is not None
            self.cancel()
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Tools and scripted model
# ---------------------------------------------------------------------------


class _ReadParams(BaseModel):
    key: str = ""


class _WriteParams(BaseModel):
    key: str = ""


class FuzzRead(Tool):
    name = "FuzzRead"
    description = "concurrency-safe read probe"
    params_model = _ReadParams
    category = "read"
    is_concurrency_safe = True

    def __init__(self, chaos: Chaos, steps: int = 2) -> None:
        self.chaos = chaos
        self.steps = steps

    async def execute(self, params: _ReadParams) -> ToolResult:
        for _ in range(self.steps):
            await self.chaos.checkpoint("parallel_read_tool")
        return ToolResult(output=f"read:{params.key}")


class FuzzWrite(Tool):
    name = "FuzzWrite"
    description = "sequential side-effect probe"
    params_model = _WriteParams
    category = "write"
    is_concurrency_safe = False

    def __init__(self, chaos: Chaos, out_dir: Path) -> None:
        self.chaos = chaos
        self.out_dir = out_dir

    async def execute(self, params: _WriteParams) -> ToolResult:
        await self.chaos.checkpoint("sequential_tool_before_effect")
        (self.out_dir / f"{params.key}.done").write_text("x", encoding="utf-8")
        await self.chaos.checkpoint("sequential_tool_after_effect")
        return ToolResult(output=f"wrote:{params.key}")


@dataclass
class TurnScript:
    text_chunks: list[str]
    calls: list[tuple[str, str]]  # (tool_name, tool_id); key == tool_id
    stop_reason: str


class ScriptedClient(LLMClient):
    """Replays TurnScripts; validates every request it receives."""

    def __init__(self, turns: list[TurnScript], chaos: Chaos) -> None:
        self.turns = list(turns)
        self.chaos = chaos
        self.request_errors: list[str] = []
        self.requests = 0

    async def stream(self, conversation, system="", tools=None):
        # Same repair the real clients apply right before building the payload.
        self.requests += 1
        self.request_errors.extend(validate_request(conversation.get_messages()))
        await self.chaos.checkpoint("between_turns")
        if not self.turns:
            yield TextDelta("fallback")
            yield StreamEnd("end_turn", input_tokens=1, output_tokens=1)
            return
        turn = self.turns.pop(0)
        for chunk in turn.text_chunks:
            yield TextDelta(chunk)
            await self.chaos.checkpoint("mid_stream")
        for name, tid in turn.calls:
            yield ToolCallStart(name, tid)
            await self.chaos.checkpoint("mid_stream")
            yield ToolCallComplete(tid, name, {"key": tid})
            await self.chaos.checkpoint("mid_stream")
        await self.chaos.checkpoint("stream_end")
        yield StreamEnd(turn.stop_reason, input_tokens=10, output_tokens=5)


def _random_prompt_script(rng: random.Random, prefix: str) -> list[TurnScript]:
    turns: list[TurnScript] = []
    for t in range(rng.randint(0, 3)):
        calls: list[tuple[str, str]] = []
        n_read, n_write = rng.randint(0, 3), rng.randint(0, 2)
        if n_read + n_write == 0:
            n_read = 1
        kinds = ["FuzzRead"] * n_read + ["FuzzWrite"] * n_write
        rng.shuffle(kinds)
        for k, kind in enumerate(kinds):
            calls.append((kind, f"{prefix}t{t}c{k}"))
        chunks = [f"thinking {prefix}{t}."] * rng.randint(0, 2)
        stop = "tool_use"
        if rng.random() < 0.1:
            # max_tokens with tool calls: the response is discarded and the
            # early-started read tasks must be cancelled, not leaked.
            stop = "max_tokens"
        turns.append(TurnScript(chunks, calls, stop))
    turns.append(TurnScript([f"done {prefix}"] * rng.randint(1, 3), [], "end_turn"))
    # A max_tokens turn is followed by one more request; give it the final text.
    if any(t.stop_reason == "max_tokens" for t in turns):
        turns.append(TurnScript([f"done-after-retry {prefix}"], [], "end_turn"))
    return turns


# ---------------------------------------------------------------------------
# Frontends (own the SessionJournal, exactly like the UIs)
# ---------------------------------------------------------------------------


class TuiFrontend:
    """Mirror of ``CodeTrailApp._send_message`` persistence protocol.

    ``sync_on_exit=False`` reproduces app.py before the fix (no journal sync
    when the run is cancelled); ``True`` reproduces the fixed behaviour.
    """

    def __init__(self, session, conversation: ConversationManager, agent: Agent,
                 sync_on_exit: bool) -> None:
        self.session = session
        self.conversation = conversation
        self.agent = agent
        self.sync_on_exit = sync_on_exit
        self.task: asyncio.Task | None = None

    async def _send(self, text: str) -> None:
        self.conversation.add_user_message(text)
        self.session.append(Message(role="user", content=text))
        journal = SessionJournal(self.session, self.conversation)
        try:
            async for event in self.agent.run(self.conversation):
                if isinstance(event, (TurnComplete, LoopComplete)):
                    journal.sync(self.conversation)
        except asyncio.CancelledError:
            pass  # the app swallows the cancellation and shows "Operation cancelled"
        finally:
            if self.sync_on_exit:
                journal.sync(self.conversation)

    def cancel(self) -> None:
        # CodeTrailApp.action_cancel
        if self.task and not self.task.done():
            self.task.cancel()

    async def send(self, text: str) -> None:
        self.task = asyncio.create_task(self._send(text))
        try:
            await self.task
        except asyncio.CancelledError:
            pass


class RemoteFrontend:
    """Drives the real ``RemoteServer._handle_user_message``."""

    def __init__(self, session, conversation: ConversationManager, agent: Agent) -> None:
        from codetrail.remote import RemoteServer

        server = RemoteServer(providers=[], access_token="fuzz")
        server._broadcast = AsyncMock()  # type: ignore[method-assign]
        server.agent = agent
        server.conversation = conversation
        server.session = session
        server.session_id = session.session_id
        server._session_journal = SessionJournal(session, conversation)
        self.server = server

    @property
    def conversation(self) -> ConversationManager:
        return self.server.conversation

    def cancel(self) -> None:
        self.server._cancel_active_run()

    async def send(self, text: str) -> None:
        assert self.server._start_user_message(text)
        task = self.server._active_run_task
        assert task is not None
        try:
            await task
        except asyncio.CancelledError:
            pass
        # let done-callbacks (broadcast "Operation cancelled") run
        await asyncio.sleep(0)


def _make_frontend(kind: str, session, conversation, agent, sync_on_exit: bool):
    if kind == "remote":
        return RemoteFrontend(session, conversation, agent)
    return TuiFrontend(session, conversation, agent, sync_on_exit)


# ---------------------------------------------------------------------------
# Trial
# ---------------------------------------------------------------------------

CHECKS = ("a", "b", "b_fidelity", "c", "d", "d_append")


@dataclass
class TrialResult:
    seed: int
    phase: str | None
    checks: dict[str, bool] = field(default_factory=dict)
    raw_history_needed_repair: bool = False
    errors: list[str] = field(default_factory=list)


async def _run_plan(work_dir: Path, plan: list[list[TurnScript]], target: int | None,
                    frontend_kind: str, sync_on_exit: bool):
    chaos = Chaos(target)
    registry = ToolRegistry()
    registry.register(FuzzRead(chaos))
    effects = work_dir / "effects"
    effects.mkdir(parents=True, exist_ok=True)
    registry.register(FuzzWrite(chaos, effects))
    turns = [turn for prompt in plan for turn in prompt]
    client = ScriptedClient(turns, chaos)
    agent = Agent(client, registry, "anthropic", work_dir=str(work_dir))
    manager = SessionManager(str(work_dir))
    session = manager.create()
    agent.session_id = session.session_id
    conversation = ConversationManager()
    frontend = _make_frontend(frontend_kind, session, conversation, agent, sync_on_exit)
    chaos.cancel = frontend.cancel
    for p, prompt in enumerate(plan):
        # Each prompt's turns are already queued in order; a cancelled prompt
        # leaves its unconsumed turns, which must not leak into the next one.
        remaining_before = len(client.turns)
        await frontend.send(f"prompt {p}")
        consumed = remaining_before - len(client.turns)
        leftover = len(prompt) - consumed
        if leftover > 0:
            del client.turns[:leftover]
    return chaos, client, agent, manager, session, frontend.conversation


def _check_reload(manager: SessionManager, session_id: str, expected: list[tuple] | None,
                  res: TrialResult, tag: str):
    loaded = manager.resume(session_id)
    if loaded is None:
        res.errors.append(f"{tag}: resume returned None")
        return None, False, False
    errs = validate_request(loaded.messages)
    res.errors.extend(f"{tag}: {e}" for e in errs)
    fidelity = expected is None or fingerprint(loaded.messages) == expected
    if not fidelity:
        res.errors.append(f"{tag}: reloaded history differs from in-memory persistent history")
    return loaded, not errs, fidelity


async def run_trial(seed: int, frontend_kind: str = "tui", sync_on_exit: bool = True,
                    base_dir: Path | None = None) -> TrialResult:
    rng = random.Random(seed)
    plan = [_random_prompt_script(rng, f"s{seed}p{p}") for p in range(rng.randint(1, 3))]
    tmp = Path(tempfile.mkdtemp(prefix=f"fuzz{seed}-", dir=base_dir))
    try:
        # Dry run: count checkpoints of the uninterrupted plan.
        dry, *_rest = await _run_plan(tmp / "dry", plan, None, frontend_kind, sync_on_exit)
        _rest[3].close()
        # Stratified target: pick a phase uniformly among the phases this
        # plan actually reaches, then a uniformly random checkpoint of it, so
        # rare phases (tools in flight) are not drowned out by stream events.
        phase = rng.choice(sorted(set(dry.trace)))
        target = 1 + rng.choice([i for i, ph in enumerate(dry.trace) if ph == phase])

        chaos, client, agent, manager, session, conv = await _run_plan(
            tmp / "run", plan, target, frontend_kind, sync_on_exit
        )
        res = TrialResult(seed=seed, phase=chaos.fired_phase)

        # (a) request validity: every request seen + the next one.
        nxt = conv.get_messages() + [Message(role="user", content="next")]
        a_errs = client.request_errors + validate_request(nxt)
        res.errors.extend(f"a: {e}" for e in a_errs)
        res.checks["a"] = not a_errs
        res.raw_history_needed_repair = bool(validate_wire(conv.get_messages()))

        # (b) reload from JSONL.
        session.close()
        expected = fingerprint(conv.history)
        loaded, ok_b, fid_b = _check_reload(manager, session.session_id, expected, res, "b")
        res.checks["b"] = ok_b
        res.checks["b_fidelity"] = fid_b

        # (c) resume and run a further scripted turn.
        ok_c = False
        if loaded is not None:
            jsonl = manager._sessions_dir / f"{session.session_id}.jsonl"
            crash_copy = jsonl.read_bytes()  # snapshot for (d) before (c) appends
            rchaos = Chaos(None)
            rreg = ToolRegistry()
            rreg.register(FuzzRead(rchaos))
            (tmp / "run" / "effects").mkdir(parents=True, exist_ok=True)
            rreg.register(FuzzWrite(rchaos, tmp / "run" / "effects"))
            rclient = ScriptedClient([
                TurnScript(["resuming"], [("FuzzRead", f"s{seed}rr"), ("FuzzWrite", f"s{seed}rw")], "tool_use"),
                TurnScript(["resumed ok"], [], "end_turn"),
            ], rchaos)
            ragent = Agent(rclient, rreg, "anthropic", work_dir=str(tmp / "run"))
            ragent.session_id = session.session_id
            rconv = ConversationManager()
            rconv.history.extend(loaded.messages)  # /session resume does exactly this
            rfront = _make_frontend(frontend_kind, loaded.session, rconv, ragent, sync_on_exit)
            rchaos.cancel = rfront.cancel
            await rfront.send("continue after restart")
            finished = rfront.conversation.history[-1].content == "resumed ok"
            res.errors.extend(f"c: {e}" for e in rclient.request_errors)
            if not finished:
                res.errors.append("c: resumed turn did not complete")
            loaded.session.close()
            c_loaded, ok_c2, _fid = _check_reload(manager, session.session_id,
                                                  fingerprint(rfront.conversation.history), res, "c-reload")
            if c_loaded is not None:
                c_loaded.session.close()
            ok_c = finished and not rclient.request_errors and ok_c2
        res.checks["c"] = ok_c

        # (d) crash: truncate the last JSONL line at a random byte.
        ok_d = ok_d_append = False
        if loaded is not None:
            jsonl.write_bytes(crash_copy)
            data = crash_copy
            body = data[:-1] if data.endswith(b"\n") else data
            last_start = body.rfind(b"\n") + 1
            cut = rng.randint(last_start + 1, len(data) - 1)
            jsonl.write_bytes(data[:cut])
            d_loaded, ok_d, _fid = _check_reload(manager, session.session_id, None, res, "d")
            if d_loaded is not None:
                marker = Message(role="user", content=f"after-crash-{seed}")
                d_loaded.session.append(marker)
                d_loaded.session.close()
                again = manager.resume(session.session_id)
                if again is not None:
                    again.session.close()
                    ok_d_append = (
                        any(m.content == marker.content for m in again.messages)
                        and not validate_request(again.messages)
                    )
                if not ok_d_append:
                    res.errors.append("d_append: message appended after crash-resume was lost on next reload")
        res.checks["d"] = ok_d
        res.checks["d_append"] = ok_d_append
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@dataclass
class FuzzSummary:
    trials: int
    frontend: str
    sync_on_exit: bool
    passed: dict[str, int]
    phases: dict[str, int]
    fidelity_fail_by_phase: dict[str, int]
    raw_history_needed_repair: int
    failures: list[TrialResult]
    torn_tail_fix: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "frontend": self.frontend,
            "sync_on_exit": self.sync_on_exit,
            "torn_tail_fix": self.torn_tail_fix,
            "passed": self.passed,
            "phases": self.phases,
            "fidelity_fail_by_phase": self.fidelity_fail_by_phase,
            "raw_history_needed_repair": self.raw_history_needed_repair,
            "failed_seeds": {c: [r.seed for r in self.failures if not r.checks.get(c)] for c in CHECKS},
            "sample_errors": [
                {"seed": r.seed, "phase": r.phase, "errors": r.errors[:4]} for r in self.failures[:5]
            ],
        }


async def run_fuzz(trials: int, seed0: int = 0, frontend: str = "tui",
                   sync_on_exit: bool = True, torn_tail_fix: bool = True) -> FuzzSummary:
    """``sync_on_exit=False`` / ``torn_tail_fix=False`` re-create the pre-fix
    behaviour (TUI mirror only / SessionManager.resume) for before-after numbers."""
    passed = {c: 0 for c in CHECKS}
    phases: Counter[str] = Counter()
    fid_fail: Counter[str] = Counter()
    failures: list[TrialResult] = []
    repair = 0
    for k in range(trials):
        # build_system_prompt shells out to git twice per request (blocking);
        # the system prompt is irrelevant to pairing/persistence, so stub it
        # to keep 200+ trials fast.
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("codetrail.agent.build_system_prompt", lambda **_kw: "fuzz"))
            if not torn_tail_fix:
                stack.enter_context(patch("codetrail.memory.session._close_torn_tail", lambda _p: None))
            r = await run_trial(seed0 + k, frontend, sync_on_exit)
        phases[r.phase or "none"] += 1
        repair += r.raw_history_needed_repair
        for c in CHECKS:
            passed[c] += bool(r.checks.get(c))
        if not r.checks.get("b_fidelity"):
            fid_fail[r.phase or "none"] += 1
        if not all(r.checks.get(c) for c in CHECKS):
            failures.append(r)
    return FuzzSummary(trials, frontend, sync_on_exit, passed, dict(phases), dict(fid_fail),
                       repair, failures, torn_tail_fix)
