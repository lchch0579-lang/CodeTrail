"""Privacy-preserving JSONL run telemetry stored only in the project.

The recorder intentionally stores sizes and structural metadata, not prompts,
model output, tool arguments, or tool output. This makes traces useful for
debugging latency and failures without turning the run directory into a second
secret-bearing conversation transcript.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import IO, Any

RUN_LOG_SCHEMA_VERSION = 1


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _event_payload(event: object) -> dict[str, Any]:
    event_name = type(event).__name__
    payload: dict[str, Any] = {"event": event_name}

    if event_name in {"StreamText", "ThinkingText"}:
        payload["chars"] = len(str(getattr(event, "text", "")))
    elif event_name == "ContractEvent":
        # Safe contract telemetry only: no command text or tool output.
        for name in (
            "event_type", "turn", "tool_name", "tool_use_id",
            "metadata", "original_category", "action_taken",
        ):
            payload[name] = getattr(event, name)
    elif event_name == "ToolUseEvent":
        arguments = getattr(event, "arguments", {})
        payload.update(
            tool_id=str(getattr(event, "tool_id", "")),
            tool_name=str(getattr(event, "tool_name", "")),
            argument_keys=sorted(arguments) if isinstance(arguments, dict) else [],
        )
    elif event_name == "ToolResultEvent":
        payload.update(
            tool_id=str(getattr(event, "tool_id", "")),
            tool_name=str(getattr(event, "tool_name", "")),
            is_error=bool(getattr(event, "is_error", False)),
            elapsed_ms=round(float(getattr(event, "elapsed", 0.0)) * 1000, 3),
            output_chars=len(str(getattr(event, "output", ""))),
        )
    elif event_name == "PermissionRequest":
        payload.update(
            tool_name=str(getattr(event, "tool_name", "")),
            description_chars=len(str(getattr(event, "description", ""))),
        )
    elif event_name == "UsageEvent":
        payload.update(
            input_tokens=int(getattr(event, "input_tokens", 0)),
            output_tokens=int(getattr(event, "output_tokens", 0)),
        )
    elif event_name == "TurnComplete":
        payload["turn"] = int(getattr(event, "turn", 0))
    elif event_name == "LoopComplete":
        payload["total_turns"] = int(getattr(event, "total_turns", 0))
    elif event_name == "CompactNotification":
        payload["before_tokens"] = int(getattr(event, "before_tokens", 0))
    elif event_name == "RetryEvent":
        payload.update(
            reason_chars=len(str(getattr(event, "reason", ""))),
            wait_ms=round(float(getattr(event, "wait", 0.0)) * 1000, 3),
        )
    elif event_name == "ErrorEvent":
        payload["message_chars"] = len(str(getattr(event, "message", "")))
    elif event_name == "HookEvent":
        payload.update(
            hook_id=str(getattr(event, "hook_id", "")),
            hook_event=str(getattr(event, "event", "")),
            success=bool(getattr(event, "success", False)),
            output_chars=len(str(getattr(event, "output", ""))),
        )
    return payload


class RunTrace:
    def __init__(self, path: Path, file: IO[str], run_id: str) -> None:
        self.path = path
        self._file = file
        self.run_id = run_id
        self._started = time.monotonic()
        self._closed = False

    def _write(self, record: dict[str, Any]) -> None:
        if self._closed:
            return
        record["ts"] = _utc_now().isoformat()
        try:
            self._file.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
            self._file.flush()
        except OSError:
            self._closed = True
            try:
                self._file.close()
            except OSError:
                pass

    def record(self, event: object) -> None:
        self._write({"type": "agent_event", **_event_payload(event)})

    def close(self, status: str) -> None:
        if self._closed:
            return
        self._write(
            {
                "type": "run_finished",
                "status": status,
                "duration_ms": round((time.monotonic() - self._started) * 1000, 3),
            }
        )
        if not self._closed:
            self._closed = True
            try:
                self._file.close()
            except OSError:
                pass


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    path: Path
    started_at: str
    status: str
    duration_ms: float
    turns: int
    tool_calls: int
    tool_errors: int
    input_tokens: int
    output_tokens: int


class RunRecorder:
    def __init__(
        self,
        work_dir: str,
        directory: str = ".codetrail/runs",
        retain_days: int = 30,
    ) -> None:
        configured = Path(directory).expanduser()
        self.directory = (
            configured if configured.is_absolute() else Path(work_dir) / configured
        ).resolve()
        self.retain_days = retain_days

    def start(
        self,
        *,
        agent_id: str,
        session_id: str,
        protocol: str,
        parent_id: str | None,
    ) -> RunTrace | None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.cleanup()
            now = _utc_now()
            run_id = f"run_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
            path = self.directory / f"{run_id}.jsonl"
            file = open(path, "x", encoding="utf-8")  # noqa: SIM115
            trace = RunTrace(path, file, run_id)
            trace._write(
                {
                    "type": "run_started",
                    "schema_version": RUN_LOG_SCHEMA_VERSION,
                    "run_id": run_id,
                    "agent_id": agent_id,
                    "session_id": session_id,
                    "parent_id": parent_id,
                    "protocol": protocol,
                }
            )
            return trace
        except OSError:
            return None

    def cleanup(self) -> int:
        if not self.directory.exists():
            return 0
        cutoff = _utc_now() - timedelta(days=self.retain_days)
        removed = 0
        for path in self.directory.glob("run_*.jsonl"):
            try:
                modified = datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                )
                if modified < cutoff:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        return removed

    def list_runs(self, limit: int = 20) -> list[RunSummary]:
        paths = sorted(
            self.directory.glob("run_*.jsonl") if self.directory.exists() else [],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        summaries: list[RunSummary] = []
        for path in paths[: max(1, limit)]:
            summary = summarize_run(path)
            if summary is not None:
                summaries.append(summary)
        return summaries

    def find(self, run_id: str) -> Path | None:
        if not run_id.startswith("run_") or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
            for char in run_id
        ):
            return None
        path = self.directory / f"{run_id}.jsonl"
        return path if path.is_file() else None


def summarize_run(path: Path) -> RunSummary | None:
    started: dict[str, Any] | None = None
    finished: dict[str, Any] | None = None
    turns = tool_calls = tool_errors = input_tokens = output_tokens = 0
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("type") == "run_started":
                started = record
            elif record.get("type") == "run_finished":
                finished = record
            elif record.get("type") == "agent_event":
                event = record.get("event")
                if event == "TurnComplete":
                    turns = max(turns, int(record.get("turn", 0)))
                elif event == "ToolUseEvent":
                    tool_calls += 1
                elif event == "ToolResultEvent" and record.get("is_error"):
                    tool_errors += 1
                elif event == "UsageEvent":
                    input_tokens = int(record.get("input_tokens", input_tokens))
                    output_tokens = int(record.get("output_tokens", output_tokens))
    except OSError:
        return None
    if started is None:
        return None
    return RunSummary(
        run_id=str(started.get("run_id", path.stem)),
        path=path,
        started_at=str(started.get("ts", "")),
        status=str((finished or {}).get("status", "incomplete")),
        duration_ms=float((finished or {}).get("duration_ms", 0.0)),
        turns=turns,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
