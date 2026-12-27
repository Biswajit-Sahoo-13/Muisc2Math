"""The engine in the background: how it starts, what may start or stop it, and that it ends by itself."""
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src import engine, res_server

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Registry:
    """As much of winreg as the engine uses."""
    HKEY_CURRENT_USER, REG_SZ = "HKCU", 1

    def __init__(self):
        self.keys = {}

    def CreateKey(self, root, path):
        assert root == self.HKEY_CURRENT_USER
        self.keys.setdefault(path, {})
        reg = self

        class Key:
            def __enter__(self):
                return path

            def __exit__(self, *_):
                reg.last = path
        return Key()

    def SetValueEx(self, key, name, _, kind, value):
        self.keys[key][name] = value

    def OpenKey(self, root, path):
        if path not in self.keys:
            raise OSError(path)
        return self.CreateKey(root, path)

    def QueryValueEx(self, key, name):
        return self.keys[key][name], self.REG_SZ

    def DeleteKey(self, root, path):
        if path not in self.keys or any(k.startswith(path + "\\") for k in self.keys):
            raise OSError(path)
        del self.keys[path]


def test_a_link_can_only_start_the_engine(monkeypatch):
    reg = Registry()
    monkeypatch.setitem(sys.modules, "winreg", reg)
    assert engine.register() and engine.register()                          # twice is fine
    base = "Software\\Classes\\music2math"
    assert reg.keys[base] == {"": "URL:Music2Math engine", "URL Protocol": ""}
    line = reg.keys[base + "\\shell\\open\\command"][""]
    assert line == subprocess.list2cmdline(engine.command()) and line.endswith(" run") and "%" not in line
    assert engine.unregister() and not engine.unregister()
    assert not any(k.startswith(base) and k != base + "\\shell\\open" and k != base + "\\shell" for k in reg.keys)


@pytest.mark.parametrize("answer, allowed", [("y", True), (" YES ", True), ("n", False), ("", False), ("maybe", False)])
def test_nothing_is_registered_without_a_yes(monkeypatch, capsys, answer, allowed):
    reg, asked = Registry(), []
    monkeypatch.setitem(sys.modules, "winreg", reg)
    monkeypatch.setattr(engine.sys, "platform", "win32")
    monkeypatch.setattr(engine.sys, "stdin", type("Keys", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or answer)
    assert engine.offer() is allowed and engine.registered() is allowed and bool(reg.keys) is allowed
    assert "forget" in capsys.readouterr().out and len(asked) == 1
    engine.offer()                                                          # asked again only after a no
    assert len(asked) == (1 if allowed else 2)
    monkeypatch.setattr(engine.sys, "stdin", None)                          # nobody there to ask
    reg.keys.clear()
    assert engine.offer() is False and not reg.keys


def test_it_starts_without_the_heavy_parts_and_stops_when_told():
    """Loading everything took nine seconds, longer than the web page waited."""
    port = free_port()
    assert not engine.answers(port) and not engine.stop(port)
    try:
        assert engine.start(port), engine.LOG.read_text(encoding="utf-8")
        assert engine.start(port)                                           # already there: nothing new
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5).read())
        assert health["ok"] and isinstance(health["links"], bool)
    finally:
        assert engine.stop(port)
    end = time.monotonic() + 10
    while engine.answers(port) and time.monotonic() < end:
        time.sleep(0.05)
    assert not engine.answers(port)


def test_the_light_start_stays_light():
    code = "import sys; import src.res_server; print([m for m in ('numpy', 'scipy', 'librosa', 'matplotlib', 'streamlit', 'numba') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_no_page_can_stop_it():
    port = free_port()
    server = threading.Thread(target=res_server.serve, kwargs={"port": port}, daemon=True)
    server.start()
    for _ in range(100):
        if engine.answers(port):
            break
        time.sleep(0.05)
    with pytest.raises(urllib.error.HTTPError) as no:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/stop", b"{}", {"Origin": "https://example.com"}), timeout=5)
    assert no.value.code == 403 and engine.answers(port)
    allowed = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/stop", method="OPTIONS"), timeout=5).headers["Access-Control-Allow-Headers"]
    assert "x-m2m" not in allowed.lower()
    assert engine.stop(port)
    server.join(10)
    assert not server.is_alive()


def test_an_engine_nobody_uses_ends_but_not_in_the_middle_of_a_job():
    port = free_port()
    res_server._Handler.asked = time.monotonic()
    server = threading.Thread(target=res_server.serve, kwargs={"port": port, "idle": 1.0 / 60}, daemon=True)
    with res_server.LINK_LOCK:
        server.start()
        time.sleep(1.8)
        assert server.is_alive()
    server.join(10)
    assert not server.is_alive()
