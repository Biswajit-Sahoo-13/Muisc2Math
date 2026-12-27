"""YouTube links: what may reach yt-dlp, and who may ask. Nothing here touches the network."""
import json
import subprocess
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from src import link_song, res_server

ID = "aqz-KE-bpKQ"


@pytest.mark.parametrize("link", [
    f"https://www.youtube.com/watch?v={ID}", f"youtube.com/watch?v={ID}&list=RDx&index=3", f"https://youtu.be/{ID}?si=abc&t=70", f"https://m.youtube.com/shorts/{ID}?feature=share",
    f"https://music.youtube.com/watch?v={ID}", f"https://www.youtube.com/live/{ID}", f"https://www.youtube-nocookie.com/embed/{ID}", f"  http://youtube.com/watch?v={ID}  "])
def test_every_way_to_write_a_video_is_one_video(link):
    assert link_song.video_id(link) == ID


@pytest.mark.parametrize("link", [
    "", "hello", f"https://example.com/watch?v={ID}", f"https://youtube.com.evil.org/watch?v={ID}", "https://www.youtube.com/watch?v=short", f"https://youtu.be/{ID}x", "https://www.youtube.com/playlist?list=PL1",
    f"file:///watch?v={ID}", f"https://youtu.be/{ID[:-1]};", "https://youtu.be/--exec=calc", f"https://www.youtube.com/watch?v={ID}%0A--exec"])
def test_nothing_else_is_let_through(link):
    with pytest.raises(ValueError):
        link_song.video_id(link)


def test_the_command_ends_with_the_clean_address(monkeypatch, tmp_path):
    monkeypatch.setattr(link_song, "_help", lambda program: "")
    line = link_song.command("yt-dlp", ID, tmp_path)
    assert line[-2:] == ["--", f"https://www.youtube.com/watch?v={ID}"] and "--ignore-config" in line and "--no-playlist" in line


def a_reader(monkeypatch, *errors):
    """A yt-dlp that fails with each of ``errors`` in turn, and then delivers."""
    asked = []

    def run(line, **_):
        asked.append(line)
        if len(asked) <= len(errors):
            return subprocess.CompletedProcess(line, 1, "", f"ERROR: [youtube] aqz-KE-bpKQ: {errors[len(asked) - 1]}\n")
        Path(line[line.index("-o") + 1].replace("%(ext)s", "webm")).write_bytes(b"sound")
        Path(line[line.index("--print-to-file") + 2]).write_text("노래 – A title\n", encoding="utf-8")
        return subprocess.CompletedProcess(line, 0, "", "")

    monkeypatch.setattr(link_song, "reader", lambda: "yt-dlp")
    monkeypatch.setattr(link_song, "_HELP", {"yt-dlp": ""})
    monkeypatch.setattr(link_song.subprocess, "run", run)
    return asked


def test_youtube_is_asked_a_second_time_when_it_stumbles(monkeypatch):
    asked = a_reader(monkeypatch, "unable to download video data: HTTP Error 403: Forbidden")
    assert link_song.fetch("https://youtu.be/aqz-KE-bpKQ") == (b"sound", "audio/webm", "노래 – A title") and len(asked) == 2


def test_a_video_that_is_gone_is_asked_for_once(monkeypatch):
    asked = a_reader(monkeypatch, "Video unavailable. This video is private")
    with pytest.raises(RuntimeError, match="YouTube said: Video unavailable"):
        link_song.fetch("https://youtu.be/aqz-KE-bpKQ")
    assert len(asked) == 1


def test_without_yt_dlp_it_says_so(monkeypatch):
    monkeypatch.setattr(link_song.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        link_song.fetch(f"https://youtu.be/{ID}")


@pytest.fixture
def port():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), res_server._Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def ask(port, body, origin=None):
    c = HTTPConnection("127.0.0.1", port, timeout=20)
    c.request("POST", "/api/link", body, {"Content-Type": "application/json", **({"Origin": origin} if origin else {})})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data


def test_the_route_returns_the_sound_and_its_name(port, monkeypatch):
    asked = []
    monkeypatch.setattr(link_song, "fetch", lambda url: asked.append(url) or (b"sound", "audio/webm", "Caf\u00e9 \u2013 live"))
    body = json.dumps({"url": f"https://youtu.be/{ID}"})
    for origin in (None, f"http://127.0.0.1:{port}", res_server.RADIO, "chrome-extension://abc"):
        r, data = ask(port, body, origin)
        assert r.status == 200 and data == b"sound" and r.getheader("X-Song-Name") == "Caf%C3%A9%20%E2%80%93%20live" and r.getheader("Content-Type") == "audio/webm"
    assert len(asked) == 4


def test_other_websites_may_not_use_the_engine(port, monkeypatch):
    monkeypatch.setattr(link_song, "fetch", lambda url: pytest.fail("fetched for a stranger"))
    for origin in ("https://example.com", "null", "http://127.0.0.1:1", res_server.RADIO + ".evil.org"):
        assert ask(port, json.dumps({"url": f"https://youtu.be/{ID}"}), origin)[0].status == 403


def test_bad_requests_and_failures_are_answered_in_words(port, monkeypatch):
    for body in ("", "{}", "[]", "not json", json.dumps({"url": "https://example.com"}), json.dumps({"url": 5}), "x" * 5000):
        assert ask(port, body)[0].status == 400

    def fail(url):
        raise RuntimeError("YouTube said: Video unavailable")
    monkeypatch.setattr(link_song, "fetch", fail)
    r, data = ask(port, json.dumps({"url": f"https://youtu.be/{ID}"}))
    assert r.status == 502 and json.loads(data)["error"] == "YouTube said: Video unavailable."


def test_the_public_page_is_the_one_the_engine_trusts():
    page = (Path(__file__).resolve().parents[1] / "site" / "home" / "index.html").read_text(encoding="utf-8")
    assert f'content="{res_server.RADIO}/' in page
