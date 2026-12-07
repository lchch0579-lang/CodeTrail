
from __future__ import annotations

from codetrail.hooks.conditions import ConditionParseError, parse_condition
from codetrail.hooks.events import LifecycleEvent
from codetrail.hooks.models import Action, Hook

_VALID_EVENTS = {e.value for e in LifecycleEvent}
_VALID_ACTION_TYPES = {"command", "prompt", "http", "agent"}
_HOOK_FIELDS = {"id", "event", "if", "action", "reject", "once", "async"}
_ACTION_FIELDS = {
    "type", "command", "message", "url", "method", "body", "headers",
    "prompt", "timeout",
}

_REQUIRED_FIELDS: dict[str, list[str]] = {
    "command": ["command"],
    "prompt": ["message"],
    "http": ["url"],
    "agent": ["prompt"],
}


class HookConfigError(Exception):
    pass


def _identify(entry: object, index: int) -> str:
    hook_id = entry.get("id", "") if isinstance(entry, dict) else ""
    return f"hook '{hook_id}'" if hook_id else f"hook #{index + 1}"


def load_hooks(raw_hooks: list[dict] | None) -> list[Hook]:
    if not raw_hooks:
        return []

    hooks: list[Hook] = []
    for i, entry in enumerate(raw_hooks):
        label = _identify(entry, i)

        if not isinstance(entry, dict):
            raise HookConfigError(f"{label}: must be a mapping")
        unknown = sorted(set(entry) - _HOOK_FIELDS)
        if unknown:
            raise HookConfigError(
                f"{label}: unknown field(s): {', '.join(unknown)}"
            )

        event = entry.get("event")
        if not isinstance(event, str) or not event:
            raise HookConfigError(f"{label}: missing 'event' field")
        if event not in _VALID_EVENTS:
            raise HookConfigError(
                f"{label}: invalid event '{event}', "
                f"must be one of: {', '.join(sorted(_VALID_EVENTS))}"
            )

        raw_action = entry.get("action")
        if not isinstance(raw_action, dict):
            raise HookConfigError(f"{label}: missing or invalid 'action' field")
        unknown_action = sorted(set(raw_action) - _ACTION_FIELDS)
        if unknown_action:
            raise HookConfigError(
                f"{label}: unknown action field(s): {', '.join(unknown_action)}"
            )

        action_type = raw_action.get("type")
        if action_type not in _VALID_ACTION_TYPES:
            raise HookConfigError(
                f"{label}: invalid action type '{action_type}', "
                f"must be one of: {', '.join(sorted(_VALID_ACTION_TYPES))}"
            )

        required = _REQUIRED_FIELDS[action_type]
        for field_name in required:
            value = raw_action.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise HookConfigError(
                    f"{label}: action type '{action_type}' requires "
                    f"'{field_name}' field"
                )

        for bool_field in ("reject", "once", "async"):
            if bool_field in entry and not isinstance(entry[bool_field], bool):
                raise HookConfigError(f"{label}: '{bool_field}' must be a boolean")

        reject = entry.get("reject", False)
        if reject and event != "pre_tool_use":
            raise HookConfigError(
                f"{label}: 'reject' can only be used with 'pre_tool_use' event"
            )

        async_exec = entry.get("async", False)
        if async_exec and event == "pre_tool_use":
            raise HookConfigError(
                f"{label}: 'async' cannot be used with 'pre_tool_use' event"
            )
        if async_exec and action_type == "agent":
            raise HookConfigError(
                f"{label}: 'async' is not supported for agent actions"
            )

        condition = None
        raw_if = entry.get("if")
        if raw_if:
            try:
                condition = parse_condition(str(raw_if))
            except ConditionParseError as e:
                raise HookConfigError(f"{label}: condition error: {e}") from e

        hook_id = entry.get("id", f"{event}_{i}")
        if not isinstance(hook_id, str) or not hook_id.strip():
            raise HookConfigError(f"{label}: 'id' must be a non-empty string")

        timeout = raw_action.get("timeout", 30)
        if not isinstance(timeout, int) or timeout <= 0:
            raise HookConfigError(f"{label}: timeout must be a positive integer")

        headers = raw_action.get("headers", {})
        if not isinstance(headers, dict) or not all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in headers.items()
        ):
            raise HookConfigError(f"{label}: headers must be a string mapping")

        method = raw_action.get("method", "POST")
        if not isinstance(method, str) or not method.strip():
            raise HookConfigError(f"{label}: method must be a non-empty string")

        for text_field in ("command", "message", "url", "body", "prompt"):
            if text_field in raw_action and not isinstance(raw_action[text_field], str):
                raise HookConfigError(f"{label}: {text_field} must be a string")

        action = Action(
            type=action_type,
            command=raw_action.get("command", ""),
            message=raw_action.get("message", ""),
            url=raw_action.get("url", ""),
            method=method.upper(),
            body=raw_action.get("body", ""),
            headers=headers,
            prompt=raw_action.get("prompt", ""),
            timeout=timeout,
        )

        hooks.append(
            Hook(
                id=hook_id,
                event=event,
                action=action,
                condition=condition,
                reject=reject,
                once=entry.get("once", False),
                async_exec=async_exec,
            )
        )

    return hooks
