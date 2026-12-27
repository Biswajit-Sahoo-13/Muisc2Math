"""Builds the small Windows engine, ``site/home/Music2Math-engine.exe``, from ``engine/windows/``.

    python tools/build_windows_engine.py            # needs Windows, and nothing to install
    python tools/build_windows_engine.py out.exe    # somewhere else

The compiler is the one that comes with Windows (.NET Framework 4). The program carries the
fingerprint of its source, so that a test can tell when the shipped file is out of date.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "engine" / "windows"
OUT = ROOT / "site" / "home" / "Music2Math-engine.exe"
PARTS = ("System", "System.Core", "System.Drawing", "System.Windows.Forms", "System.Web.Extensions")


def fingerprint() -> str:
    """The same on every system: line ends do not count."""
    h = hashlib.sha256()
    for name in ("Engine.cs", "app.manifest", "engine.ico"):
        h.update((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def compiler() -> Path:
    windows = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Microsoft.NET"
    for kind in ("Framework64", "Framework"):
        found = windows / kind / "v4.0.30319" / "csc.exe"
        if found.is_file():
            return found
    raise SystemExit("There is no C# compiler here. This program can only be built on Windows.")


def build(out: Path = OUT) -> Path:
    with tempfile.TemporaryDirectory() as folder:
        version = Path(folder) / "Version.cs"
        version.write_text(f'[assembly: System.Reflection.AssemblyInformationalVersion("1.0+{fingerprint()}")]\n', encoding="utf-8")
        line = [str(compiler()), "/nologo", "/target:winexe", "/platform:anycpu", "/optimize+", "/warnaserror+", f"/out:{out}",
                f"/win32icon:{HERE / 'engine.ico'}", f"/win32manifest:{HERE / 'app.manifest'}", f"/resource:{HERE / 'engine.ico'},engine.ico",
                *(f"/reference:{p}.dll" for p in PARTS), str(HERE / "Engine.cs"), str(version)]
        run = subprocess.run(line, capture_output=True, text=True, errors="replace")
        if run.returncode:
            raise SystemExit(run.stdout + run.stderr)
    return out


if __name__ == "__main__":
    made = build(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT)
    print(f"{made}: {made.stat().st_size / 1000:.0f} KB, source {fingerprint()}")
