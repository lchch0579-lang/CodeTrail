"""Keep credentials out of what the agent runs and what the model sees.

Three cheap layers, each independent of the others:

1. Bash environment scrubbing -- the shell no longer inherits variables whose
   names look like credentials (``*_API_KEY``, ``*_TOKEN``, ``*PASSWORD*``,
   ``*_KEY`` ...) or the provider key variables codetrail itself uses.
   Everything else (PATH, HOME, SYSTEMROOT, JAVA_HOME, VIRTUAL_ENV, ...) is
   kept, so ordinary dev commands behave as before.
2. Secret-file reads -- :func:`is_secret_path` names ``.env``-style files;
   the permission checker turns reads of them into a hard ask.
3. Output redaction -- the exact values of secrets codetrail knows (provider API
   keys, scrubbed environment values of at least 8 characters) are replaced
   with ``[REDACTED:<NAME>]`` before a tool result enters history, the session
   JSONL, spill files or UI events.

The policy is process-wide: one config, many agents (main, sub-agents, forks,
in-process teammates) and several entry points share it.  ``install`` is
called once at startup; without it a default policy is built from
``os.environ`` on first use.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any, Iterable, Mapping

# Redact only values at least this long: short values ("1", "true", "dev")
# would turn ordinary output into a mess of false positives.
MIN_REDACT_LEN = 8

# Never scrubbed, whatever the heuristics say.  Windows tools break without
# SYSTEMROOT/COMSPEC; most toolchains need the rest.
ESSENTIAL_ENV = frozenset({
    "PATH", "PATHEXT", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR",
    "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TERM", "SHELL", "USER",
    "USERNAME", "LOGNAME", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "VIRTUAL_ENV", "CONDA_PREFIX",
    "PYTHONPATH", "SSH_AUTH_SOCK", "PWD",
})

# Provider key variables read by ProviderConfig.resolve_api_key.
PROVIDER_KEY_ENV = frozenset({"ANTHROPIC_API_KEY", "OPENAI_API_KEY"})

_SECRET_SEGMENTS = frozenset({
    "TOKEN", "TOKENS", "SECRET", "SECRETS", "PASSWORD", "PASSWD", "PASSPHRASE",
    "CREDENTIAL", "CREDENTIALS", "APIKEY", "AUTHTOKEN",
})
_SECRET_PAIRS = ("API_KEY", "ACCESS_KEY", "PRIVATE_KEY", "SECRET_KEY")
_SPLIT_RE = re.compile(r"[_\-.]+")
_ENV_REF_RE = re.compile(r"\$\{([^}]+)\}")


def is_secret_env_name(name: str) -> bool:
    """Heuristic: does this environment variable name look like a credential?"""
    upper = name.upper()
    if upper in ESSENTIAL_ENV:
        return False
    if upper in PROVIDER_KEY_ENV or "PASSWORD" in upper:
        return True
    segments = [s for s in _SPLIT_RE.split(upper) if s]
    if not segments:
        return False
    if segments[-1] == "KEY" and len(segments) > 1:
        return True
    if any(s in _SECRET_SEGMENTS for s in segments):
        return True
    return any(pair in upper for pair in _SECRET_PAIRS)


# ---------------------------------------------------------------------------
# Secret files
# ---------------------------------------------------------------------------

_SECRET_FILE_GLOBS = (
    ".env", ".env.*", "*.env",
    "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    "credentials", "credentials*.json", "*credentials.json",
    "service-account*.json", "secrets.json", "secrets.yaml", "secrets.yml",
    ".netrc", "_netrc", ".pgpass", ".npmrc", ".pypirc", ".git-credentials",
    ".htpasswd",
)
# Templates and public halves are meant to be read and committed.
_SAFE_FILE_SUFFIXES = (".example", ".sample", ".template", ".dist", ".pub", ".tpl")


def is_secret_path(path: str) -> bool:
    """True if the file name looks like it holds credentials (.env, keys, ...)."""
    if not path:
        return False
    base = re.split(r"[\\/]", path.strip().strip("\"'"))[-1].lower()
    if not base or base.endswith(_SAFE_FILE_SUFFIXES):
        return False
    return any(fnmatch(base, pattern) for pattern in _SECRET_FILE_GLOBS)


def secret_paths_in_command(command: str) -> list[str]:
    """Secret-looking file names mentioned in a shell command.

    Heuristic only (``cat .e*`` or a variable slips through); it stops the
    read-only fast path from silently auto-allowing ``cat .env``.
    """
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    hits: list[str] = []
    for token in tokens:
        for part in re.split(r"[=<>|;&()]", token):
            if part and is_secret_path(part):
                hits.append(part)
    return hits


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

@dataclass
class SecretPolicy:
    scrub_bash_env: bool = True
    env_allowlist: frozenset[str] = frozenset()
    redact_tool_output: bool = True
    ask_for_secret_files: bool = True
    # Extra variable names treated as secret (e.g. ${DEEPSEEK} in api_key).
    extra_secret_env: frozenset[str] = frozenset()
    # (value, label) sorted longest first so overlapping secrets mask fully.
    redactions: list[tuple[str, str]] = field(default_factory=list)

    def is_scrubbed(self, name: str) -> bool:
        upper = name.upper()
        if upper in self.env_allowlist:
            return False
        return upper in self.extra_secret_env or is_secret_env_name(upper)

    def child_env(self, environ: Mapping[str, str] | None = None) -> dict[str, str] | None:
        """Environment for a Bash subprocess; None means "inherit unchanged"."""
        if not self.scrub_bash_env:
            return None
        source = os.environ if environ is None else environ
        return {k: v for k, v in source.items() if not self.is_scrubbed(k)}

    def redact(self, text: str) -> str:
        if not self.redact_tool_output or not text or not self.redactions:
            return text
        for value, label in self.redactions:
            if value in text:
                text = text.replace(value, label)
        return text


def build_policy(
    *,
    scrub_bash_env: bool = True,
    env_allowlist: Iterable[str] = (),
    redact_tool_output: bool = True,
    ask_for_secret_files: bool = True,
    providers: Iterable[Any] = (),
    environ: Mapping[str, str] | None = None,
) -> SecretPolicy:
    source = os.environ if environ is None else environ
    extra: set[str] = set()
    known: dict[str, str] = {}  # value -> label

    for p in providers:
        raw = str(getattr(p, "api_key", "") or "")
        refs = _ENV_REF_RE.findall(raw)
        extra.update(r.upper() for r in refs)
        try:
            value = p.resolve_api_key()
        except Exception:
            value = ""
        if value and len(value) >= MIN_REDACT_LEN:
            fallback = f"{getattr(p, 'name', 'provider')}.api_key"
            if refs:
                label = refs[0].upper()
            elif raw:  # literal key written in config.yaml
                label = fallback
            else:  # read from the protocol's default variable
                label = _provider_env_name(p) or fallback
            known.setdefault(value, label)

    policy = SecretPolicy(
        scrub_bash_env=scrub_bash_env,
        env_allowlist=frozenset(n.upper() for n in env_allowlist),
        redact_tool_output=redact_tool_output,
        ask_for_secret_files=ask_for_secret_files,
        extra_secret_env=frozenset(extra),
    )
    # Every value whose name looks secret is masked, allowlisted ones included:
    # the allowlist lets a command *use* a token, not show it to the model.
    for name, value in source.items():
        upper = name.upper()
        if not value or len(value) < MIN_REDACT_LEN:
            continue
        if upper in policy.extra_secret_env or is_secret_env_name(upper):
            known.setdefault(value, upper)
    policy.redactions = sorted(
        ((v, f"[REDACTED:{label}]") for v, label in known.items()),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    return policy


def _provider_env_name(provider: Any) -> str:
    from codetrail.config import _ENV_KEY_MAP

    return _ENV_KEY_MAP.get(getattr(provider, "protocol", ""), "")


def policy_from_config(config: Any) -> SecretPolicy:
    section = getattr(config, "secrets", None)
    return build_policy(
        scrub_bash_env=getattr(section, "scrub_bash_env", True),
        env_allowlist=getattr(section, "env_allowlist", ()) or (),
        redact_tool_output=getattr(section, "redact_tool_output", True),
        ask_for_secret_files=getattr(section, "ask_for_secret_files", True),
        providers=getattr(config, "providers", ()) or (),
    )


_policy: SecretPolicy | None = None


def install(policy: SecretPolicy) -> None:
    global _policy
    _policy = policy


def install_from_config(config: Any) -> SecretPolicy:
    policy = policy_from_config(config)
    install(policy)
    return policy


def get_policy() -> SecretPolicy:
    global _policy
    if _policy is None:
        _policy = build_policy()
    return _policy


def reset() -> None:
    """Forget the installed policy (tests)."""
    global _policy
    _policy = None


def redact(text: str) -> str:
    return get_policy().redact(text)
