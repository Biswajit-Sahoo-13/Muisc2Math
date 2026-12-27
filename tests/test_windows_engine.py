"""The small Windows engine (``engine/windows/Engine.cs``) says the same as the Python one. Nothing here touches
the network, the registry or the user's folders: it runs as ``serve`` on another port, with a stand-in for yt-dlp."""
import hashlib
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pytest

from src import link_song, res_server

ROOT = Path(__file__).resolve().parents[1]
ID = "aqz-KE-bpKQ"
RADIO = {"Origin": res_server.RADIO}
TITLE = "Über 노래: a–b \"c\""
FAKE = f'''import json, sys
from pathlib import Path
here, args = Path(__file__).parent, sys.argv[1:]
with (here / "asked.txt").open("a", encoding="utf-8") as f: f.write(json.dumps(args) + "\\n")
plan = here / "plan.json"
todo = json.loads(plan.read_text(encoding="utf-8")) if plan.exists() else []
plan.write_text(json.dumps(todo[1:]), encoding="utf-8")
if todo and todo[0]: sys.exit("ERROR: [youtube] {ID}: " + todo[0])
Path(args[args.index("--print-to-file") + 2]).write_text({TITLE!r} + "\\n", encoding="utf-8")
Path(args[args.index("-o") + 1].replace("%(ext)s", "webm")).write_bytes(bytes(range(256)) * 900)
'''


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shipped_program_is_made_from_this_source():
    build = tool("build_windows_engine")
    assert f"1.0+{build.fingerprint()}".encode() in build.OUT.read_bytes(), "run: python tools/build_windows_engine.py"


def test_the_page_offers_the_program():
    page = (ROOT / "site" / "home" / "index.html").read_text(encoding="utf-8")
    assert page.count('href="Music2Math-engine.exe" download') == 2          # beside the link, and at the end of the page
    assert (ROOT / "site" / "home" / "Music2Math-engine.exe").read_bytes()[:2] == b"MZ"


needs_windows = pytest.mark.skipif(sys.platform != "win32", reason="a Windows program")


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    """``(port, folder)`` of a running program; the folder holds what yt-dlp's stand-in was asked."""
    folder = tmp_path_factory.mktemp("engine")
    exe = tool("build_windows_engine").build(folder / "engine.exe")
    (folder / "fake.py").write_text(FAKE, encoding="utf-8")
    (folder / "yt-dlp.cmd").write_text(f'@"{sys.executable}" "{folder / "fake.py"}" %*\n', encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = subprocess.Popen([str(exe), "serve", str(port), str(folder / "yt-dlp.cmd")])
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    yield port, folder
    if run.poll() is None:
        run.kill()


@pytest.fixture(scope="module")
def python_engine():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(link_song, "fetch", lambda url: pytest.fail("a page got through that should not"))
        yield from _python_engine()


def _python_engine():
    server = ThreadingHTTPServer(("127.0.0.1", 0), res_server._Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def ask(port, method, path, body=None, headers=None):
    c = HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path, body, headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, dict((k.lower(), v) for k, v in r.getheaders()), data


def link(port, url, headers=None):
    return ask(port, "POST", "/api/link", json.dumps({"url": url}), {"Content-Type": "application/json", **(RADIO if headers is None else headers)})


@needs_windows
@pytest.mark.parametrize("what", [
    ("OPTIONS", "/api/link", None, {}), ("GET", "/nothing", None, {}), ("POST", "/api/stop", "", {}),
    ("POST", "/api/link", json.dumps({"url": f"https://youtu.be/{ID}"}), {"Origin": "https://example.com"}),
    ("POST", "/api/link", json.dumps({"url": f"https://youtu.be/{ID}"}), {"Origin": "http://evil.example:8765", "Host": "evil.example:8765"}),
    ("POST", "/api/link", json.dumps({"url": "https://example.com/watch?v=" + ID}), RADIO), ("POST", "/api/link", "not json", RADIO), ("POST", "/api/link", "[1]", RADIO),
    ("POST", "/api/link", "", RADIO), ("POST", "/api/link", json.dumps({"url": f"https://www.youtube.com/watch?v={ID}" + " " * 5000}), RADIO),
], ids=lambda w: f"{w[0]} {w[1]} {w[3]} {str(w[2])[:40]}")
def test_both_engines_give_the_same_answer(engine, python_engine, what):
    (code, head, data), (code2, head2, data2) = ask(engine[0], *what), ask(python_engine, *what)
    assert (code, data) == (code2, data2) or (code == code2 and json.loads(data) == json.loads(data2))
    for key in ("access-control-allow-origin", "access-control-allow-methods", "access-control-allow-headers", "access-control-allow-private-network", "content-type"):
        assert head.get(key) == head2.get(key), key


@needs_windows
def test_it_answers_that_it_is_there(engine):
    code, _, data = ask(engine[0], "GET", "/api/health")
    assert code == 200 and json.loads(data) == {"ok": True, "engine": "m2m-res", "links": True, "program": "windows"}
    code, head, _ = ask(engine[0], "GET", "/")
    assert code == 302 and head["location"] == "https://biswajit-sahoo-13.github.io/Muisc2Math/"


@needs_windows
@pytest.mark.parametrize("url", [f"https://www.youtube.com/watch?v={ID}", f"youtube.com/watch?list=RDx&v={ID}&index=3", f"https://youtu.be/{ID}?t=70", f"https://m.youtube.com/shorts/{ID}?feature=share"])
def test_a_link_becomes_the_sound_and_its_name(engine, url):
    port, folder = engine
    code, head, data = link(port, url)
    assert code == 200 and data == bytes(range(256)) * 900 and head["content-type"] == "audio/webm"
    assert unquote(head["x-song-name"]) == TITLE and head["access-control-expose-headers"] == "X-Song-Name"
    asked = json.loads((folder / "asked.txt").read_text(encoding="utf-8").splitlines()[-1])
    assert asked[-2:] == ["--", f"https://www.youtube.com/watch?v={ID}"] and asked[0] == "--ignore-config"      # of what the page sent, only the name of the video


@needs_windows
@pytest.mark.parametrize("url", ["https://www.youtube.com/watch?v=--exec=calc", f"https://www.youtube.com/watch?v={ID}\n", f"file:///{ID}", f"https://youtu.be/{ID}/x", "https://youtu.be/", "", None, 7])
def test_nothing_else_is_let_through(engine, url):
    try:
        link_song.video_id(url)
        lets = 200
    except (ValueError, AttributeError):
        lets = 400
    assert link(engine[0], url)[0] == lets


@needs_windows
def test_it_asks_a_second_time_only_when_that_can_help(engine):
    port, folder = engine

    def tries(plan):
        (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        before = len((folder / "asked.txt").read_text(encoding="utf-8").splitlines()) if (folder / "asked.txt").exists() else 0
        code, _, data = link(port, f"https://youtu.be/{ID}")
        return code, data if code == 200 else json.loads(data)["error"], len((folder / "asked.txt").read_text(encoding="utf-8").splitlines()) - before

    assert tries(["unable to download video data: HTTP Error 403: Forbidden"])[::2] == (200, 2)
    assert tries(["Video unavailable. This video is private"]) == (502, "YouTube said: Video unavailable.", 1)
    assert tries(["HTTP Error 403: Forbidden", "HTTP Error 429: Too Many Requests"]) == (502, "YouTube said: HTTP Error 429: Too Many Requests.", 2)


OLD = r"""param($exe, $folder)
$asm = [Reflection.Assembly]::LoadFile($exe); $any = [Reflection.BindingFlags]"Instance,Public,NonPublic"; $type = $asm.GetType("Music2Math.Reader")
$two = New-Object "object[]" 2; $two[0] = "$folder\nowhere"; $reader = $type.GetConstructors($any)[0].Invoke($two); $env:PATH = $folder
"$($type.GetProperty('Program').GetValue($reader, $null)) $($type.GetMethod('Stale').Invoke($reader, @()))"
"""


@needs_windows
@pytest.mark.parametrize("made, stale", [("2020.01.01", True), (time.strftime("%Y.%m.%d"), False), ("what?", True)])
def test_a_yt_dlp_that_is_months_old_is_not_good_enough(engine, tmp_path, made, stale):
    """yt-dlp's version is the day it was made. The stand-in is the C# compiler's own kind of program: it prints a version."""
    source, script = tmp_path / "v.cs", tmp_path / "old.ps1"
    source.write_text('class V { static void Main() { System.Console.WriteLine("' + made + '"); } }', encoding="utf-8")
    subprocess.run([str(tool("build_windows_engine").compiler()), "/nologo", f"/out:{tmp_path / 'yt-dlp.exe'}", str(source)], check=True, capture_output=True)
    script.write_text(OLD, encoding="utf-8")
    run = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), str(engine[1] / "engine.exe"), str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert run.stdout.strip() == f"{tmp_path / 'yt-dlp.exe'} {stale}", run.stdout + run.stderr


GET = """param($exe, $folder, $from)
$asm = [Reflection.Assembly]::LoadFile($exe); $any = [Reflection.BindingFlags]"Instance,Public,NonPublic"; $type = $asm.GetType("Music2Math.Reader")
$two = New-Object "object[]" 2; $two[0] = $folder; $reader = $type.GetConstructors($any)[0].Invoke($two)
$said = New-Object "object[]" 2; $said[0] = [Func[long, long, bool]] { param($now, $all) $true }; $said[1] = $from
try { [void]$type.GetMethod("Get", $any).Invoke($reader, $said); "kept" } catch { $e = $_.Exception; while ($e.InnerException) { $e = $e.InnerException }; $e.Message }
"""


@needs_windows
@pytest.mark.parametrize("honest", [True, False])
def test_it_keeps_only_the_published_yt_dlp(engine, tmp_path, honest):
    """The set-up gets yt-dlp from its own page and compares the fingerprint; here that page is a server of the test."""
    file, seen = b"MZ not really a program" * 5000, []

    class Releases(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append(self.path)
            if self.path == "/releases/latest":
                self.send_response(302)
                self.send_header("Location", "/releases/tag/2026.10.21")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            sums = f"{'0' * 64}  yt-dlp\n{hashlib.sha256(file).hexdigest()}  yt-dlp.exe\n{'1' * 64}  yt-dlp_x86.exe\n".encode()
            body = sums if self.path.endswith("/SHA2-256SUMS") else file if honest else file[:-1] + b"!"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Releases)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    script = tmp_path / "get.ps1"
    script.write_text(GET, encoding="utf-8")
    run = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), str(engine[1] / "engine.exe"), str(tmp_path / "home"), f"http://127.0.0.1:{server.server_address[1]}/releases"],
                         capture_output=True, text=True, timeout=60)
    server.shutdown()
    assert seen == ["/releases/latest", "/releases/download/2026.10.21/SHA2-256SUMS", "/releases/download/2026.10.21/yt-dlp.exe"]
    kept = {p.name: p.read_bytes() for p in (tmp_path / "home").iterdir()}
    if honest:
        assert run.stdout.strip() == "kept" and kept["yt-dlp.exe"] == file and "yt-dlp.exe.new" not in kept
    else:
        assert "not the published one" in run.stdout and not kept


HOME = r"""param($exe, $folder, $corner)
$asm = [Reflection.Assembly]::LoadFile($exe); $any = [Reflection.BindingFlags]"Static,Public,NonPublic"; $type = $asm.GetType("Music2Math.Home")
$type.GetField("folder", $any).SetValue($null, $folder); $type.GetField("scheme", $any).SetValue($null, "$corner\link"); $type.GetField("listed", $any).SetValue($null, "$corner\app")
function Test-Ready { $type.GetProperty("Ready", $any).GetValue($null, $null) }
function Read-Corner { if (Test-Path "HKCU:\$corner") { Get-ChildItem "HKCU:\$corner" -Recurse | ForEach-Object { $k = $_; foreach ($n in $k.GetValueNames()) { "$($k.PSChildName)|$n|$($k.GetValue($n))" } } } }
"ready before: $(Test-Ready)"
[void]$type.GetMethod("Move", $any).Invoke($null, @()); "ready after: $(Test-Ready)"; Read-Corner
Set-Content -LiteralPath (Join-Path $folder "yt-dlp.exe") -Value "x"
[void]$type.GetMethod("Leave", $any).Invoke($null, @()); "ready at the end: $(Test-Ready)"; "left: $(@(Read-Corner).Count) values, folder $(Test-Path -LiteralPath $folder)"
"""


@needs_windows
def test_set_it_up_and_remove_leave_nothing_behind(engine, tmp_path):
    """In a folder and a corner of the registry of its own: no link and no app of this computer is touched."""
    import winreg
    corner, folder, script = rf"Software\m2m-test-{time.time_ns()}", tmp_path / "home", tmp_path / "home.ps1"
    script.write_text(HOME, encoding="utf-8")
    try:
        run = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), str(engine[1] / "engine.exe"), str(folder), corner], capture_output=True, text=True, timeout=60)
    finally:
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, corner)
        except OSError:
            pass
    said, program = run.stdout.splitlines(), folder / "Music2Math-engine.exe"
    assert not run.stderr and said[0] == "ready before: False" and "ready after: True" in said, run.stdout + run.stderr
    assert f'command||"{program}" start' in said                            # there is no place in it for anything from a page
    assert "link||URL:Music2Math engine" in said and "link|URL Protocol|" in said
    assert f'app|UninstallString|"{program}" remove' in said and "app|DisplayName|Music2Math engine" in said
    assert said[-2:] == ["ready at the end: False", "left: 0 values, folder False"]


@needs_windows
def test_zz_it_stops_when_told(engine):
    port, _ = engine
    assert ask(port, "POST", "/api/stop", "", {"X-M2M": "stop"})[0] == 200
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            time.sleep(0.1)
        except OSError:
            return
    raise AssertionError("it still listens")
