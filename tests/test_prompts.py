from __future__ import annotations

from codetrail.prompts import detect_environment


def test_detect_environment_uses_windows_command_shell(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("codetrail.prompts.platform.system", lambda: "Windows")
    monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
    monkeypatch.delenv("SHELL", raising=False)

    environment = detect_environment(str(tmp_path))

    assert environment.os_name == "Windows"
    assert environment.shell == r"C:\Windows\System32\cmd.exe"
