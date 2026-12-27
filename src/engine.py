"""The engine in the background, without a window; the radio's web page can start it if you allow that.

    python src/engine.py start      # starts it, opens the radio, and asks whether the page may start it from now on
    python src/engine.py stop       # stops it
    python src/engine.py forget     # stops it, and the page can no longer start it

A page may not start a program. It may open a link of a kind that a program has
registered, and the browser asks its user first. Registering ``music2math:`` links
is a lasting change to a Windows account, so it is never done without a yes to the
question. Such a link only means "start": nothing the page sends reaches the command
line. An engine nobody uses for three hours ends by itself.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):                                               # run as a file: `src` must be a package, not a folder of modules
    sys.path[0] = str(ROOT)

PORT = 8765
PAGE = "http://127.0.0.1:%d/site/home/index.html"
SCHEME = "music2math"
_KEY = rf"Software\Classes\{SCHEME}"
IDLE_MINUTES = 180.0
LOG = Path(tempfile.gettempdir()) / "music2math-engine.log"


def command() -> List[str]:
    """What runs the engine without a window. There is no place in it for anything from outside."""
    quiet = Path(sys.executable).with_name("pythonw.exe")
    return [str(quiet if quiet.is_file() else sys.executable), str(ROOT / "src" / "engine.py"), "run"]


def register() -> bool:
    """Lets the web page start the engine, for this Windows user only. ``False`` elsewhere."""
    try:
        import winreg
    except ImportError:
        return False
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _KEY) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, "URL:Music2Math engine")
        winreg.SetValueEx(key, "URL Protocol", 0, winreg.REG_SZ, "")
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _KEY + r"\shell\open\command") as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, subprocess.list2cmdline(command()))
    return True


def registered() -> bool:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _KEY + r"\shell\open\command") as key:
            return winreg.QueryValueEx(key, "")[0] == subprocess.list2cmdline(command())
    except (ImportError, OSError):
        return False


def offer() -> bool:
    """Asks the person at the keyboard; anything but a yes changes nothing."""
    if sys.platform != "win32" or registered() or not sys.stdin or not sys.stdin.isatty():
        return False
    print("\nThe radio's web page can start the engine by itself when a YouTube link needs it.")
    print("Then you never have to open this file again. For that, Windows has to know one kind of")
    print("link (music2math:) on your account. Your browser still asks you before it uses it.")
    print("To take it back later:  python src\\engine.py forget\n")
    if input("Allow the web page to start the engine? [y/n] ").strip().lower() not in ("y", "yes"):
        print("All right, nothing was changed. Open this file whenever you want YouTube links.")
        return False
    return register()


def unregister() -> bool:
    try:
        import winreg
    except ImportError:
        return False
    gone = False
    for part in (r"\shell\open\command", r"\shell\open", r"\shell", ""):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, _KEY + part)
            gone = True
        except OSError:
            pass
    return gone


def answers(port: int = PORT) -> bool:
    """Is the engine running? (Windows lets two programs share a port, so ask it.)"""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.3).close()             # a closed port takes Windows two seconds otherwise
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3.0) as r:
            return json.loads(r.read()).get("engine") == "m2m-res"
    except (OSError, ValueError):
        return False


def start(port: int = PORT, wait: float = 40.0) -> bool:
    """Starts the engine unless it runs already, and waits until it answers."""
    if answers(port):
        return True
    line = command() + ([str(port)] if port != PORT else [])
    how = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    with LOG.open("w", encoding="utf-8") as log:
        run = subprocess.Popen(line, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, close_fds=True, **how)
    end = time.monotonic() + wait
    while time.monotonic() < end and run.poll() is None:
        if answers(port):
            return True
        time.sleep(0.1)
    return answers(port)


def stop(port: int = PORT) -> bool:
    if not answers(port):
        return False
    try:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/stop", b"{}", {"X-M2M": "stop"}), timeout=5).close()
    except (OSError, urllib.error.URLError):
        return False
    return True


def main(args: List[str]) -> int:
    what, port = args[0] if args else "start", int(args[1]) if len(args) > 1 else PORT
    if what == "run":
        if answers(port):
            return 0
        if sys.stdout is None:                                              # pythonw has none
            sys.stdout = sys.stderr = LOG.open("w", encoding="utf-8", buffering=1)
        from src.res_server import serve
        serve(port=port, idle=IDLE_MINUTES)
        return 0
    if what == "start":
        print("Starting the engine...", flush=True)
        if not start(port):
            print(f"It did not start. The reason should be in {LOG}")
            return 1
        print("It runs in the background, without a window, and ends by itself when nobody uses it for three hours.")
        webbrowser.open(PAGE % port)
        if offer():
            print("Done. From now on the web page is enough.")
        return 0
    if what in ("stop", "forget"):
        print("The engine has stopped." if stop(port) else "The engine was not running.")
        if what == "forget":
            print("The web page can no longer start it." if unregister() else "The web page could not start it anyway.")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
