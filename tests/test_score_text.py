"""Songs as text, the website's own pen and its live tape: what the page writes, Python reads."""
import importlib.util
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src import m2m_file, score_text

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "site" / "home"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
TEXT = """# Music2Math score
# length 1.50
# name Test tone
0.4*exp(-6*(t-0.1))*cos(2*pi*220*(t-0.1)+0.5)*(0.1<t<1.2) # pan 0.3
0.2*exp(-9*(t-0.25))*noise(5200,9500)*(0.25<t<0.6)
re(0.3*exp((-2.5+4146.9i)*(t-0.4)+1.2i))*(0.4<t<1.1)
"""


def in_the_page(tmp_path: Path, code: str, *args: str) -> np.ndarray:
    """Runs ``code`` with the website's CORE, PEN and DSP; it writes ``args[0]`` and returns ``{L, R}``."""
    run = tmp_path / "run.cjs"
    run.write_text("const fs=require('fs'),[,,home,out,...args]=process.argv,"
                   "{CORE,PEN,DSP}=new Function(['core','pen','band','dsp'].map((f)=>fs.readFileSync(home+'/'+f+'.js','utf8')).join('\\n')+'return {CORE,PEN,DSP}')();"
                   "(async()=>{const {L,R}=await (async()=>{" + code + "})();const y=new Float32Array(2*L.length);"
                   "L.forEach((v,i)=>{y[2*i]=v;y[2*i+1]=R[i]});fs.writeFileSync(out,Buffer.from(y.buffer))})()", encoding="utf-8")
    subprocess.run([NODE, str(run), str(HOME), str(tmp_path / "page.f32"), *args], check=True, timeout=60)
    return np.fromfile(tmp_path / "page.f32", np.float32).reshape(-1, 2)


def test_a_line_is_its_formula():
    y, sr = score_text.render("0.4*exp(-6*(t-0.1))*cos(2*pi*220*(t-0.1)+0.5)*(0.1<t<1.2)")
    t = np.arange(int(0.2 * sr), int(1.1 * sr)) / sr
    assert np.allclose(y[int(0.2 * sr):int(1.1 * sr), 0], 0.4 * np.exp(-6 * (t - 0.1)) * np.cos(2 * math.pi * 220 * (t - 0.1) + 0.5), atol=1e-6)


def test_file_round_trip():
    data = m2m_file.pack({"format": "m2m-score", "text": TEXT})
    assert data[:4] == b"M2MT"
    assert m2m_file.unpack(data)["text"] == TEXT
    y, sr = m2m_file.render_file(data)
    assert sr == 44100 and y.shape == (66150, 2) and 0.1 < np.abs(y).max() < 1


def test_free_formulas_are_refused_in_words():
    with pytest.raises(ValueError, match="free formula"):
        score_text.render("sin(2*pi*440*t)")


@needs_node
def test_the_page_and_python_play_the_same_text(tmp_path):
    song = tmp_path / "text.m2m"
    page = in_the_page(tmp_path, "const t=JSON.parse(args[1]);fs.writeFileSync(args[0],await PEN.seal(t));return PEN.sheet(t)", str(song), json.dumps(TEXT))
    mine, _ = m2m_file.render_file(song.read_bytes())
    assert page.shape == mine.shape and np.abs(page - mine).max() < 2e-5


@needs_node
def test_a_song_saved_in_the_page_plays_in_python(tmp_path):
    """The page writes wave files with its own coder; the bits must be those of ``src/wave_equation.py``."""
    t = np.arange(66150) / 44100
    tone = 0.3 * np.sin(2 * math.pi * 220 * t) + 0.2 * np.exp(-4 * t) * np.sin(2 * math.pi * 660 * t)
    hits = 0.2 * np.random.default_rng(1).normal(size=t.size) * np.exp(-60 * (t % 0.5)) * (t > 0.5)
    song = np.stack([tone + hits, 0.6 * tone - hits], 1).astype(np.float32)
    song.tofile(tmp_path / "song.f32")
    page = in_the_page(tmp_path, "const b=fs.readFileSync(args[1]),x=new Float32Array(b.buffer,b.byteOffset,b.length/4),L=x.filter((_,i)=>i%2===0),R=x.filter((_,i)=>i%2===1);"
                       "const f=PEN.waves(L,R,{name:'Test'},-6);fs.writeFileSync(args[0],f);return CORE.work(await CORE.unpack(f))", str(tmp_path / "wave.m2m"), str(tmp_path / "song.f32"))
    data = (tmp_path / "wave.m2m").read_bytes()
    mine, sr = m2m_file.render_file(data)
    assert data[:4] == b"M2MW" and sr == 44100 and mine.shape == page.shape == song.shape
    assert np.abs(page - mine).max() < 1e-5
    assert np.sum(mine * song) ** 2 / (np.sum(mine ** 2) * np.sum(song ** 2, dtype=float)) > 0.97


@needs_node
def test_a_tape_that_is_still_recording_holds_the_finished_waves(tmp_path):
    """The radio plays another tab while it records it; block by block must give the waves of the whole file."""
    off = in_the_page(tmp_path, "const N=DSP.N,n=24*N,L=Float32Array.from({length:n},(_,i)=>i<N||i>=n-N?0:.4*Math.sin(i*.05)+.2*Math.sin(i*i*1e-7)),R=L.map((v,i)=>.6*v+.1*L[n-1-i]),t=DSP.blank(2),whole=DSP.sound(L,R);"
                      "for(let b=0;b<24;b++)DSP.grow(t,L.subarray(b*N,b*N+N),R.subarray(b*N,b*N+N));const off=(c)=>Float32Array.from({length:t.ready*N},(_,i)=>t.C[c][i]-whole.C[c][i]);return {L:off(0),R:off(1)}")
    assert off.shape == (23 * 2048, 2) and np.abs(off).max() < 1e-6


def test_the_website_carries_the_current_decoder():
    """``site/home/core.js`` is a generated copy; a change to ``site/beat.html`` has to reach it."""
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "tools" / "build_site.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    assert build.OUT.read_text(encoding="utf-8") == build.core_js(), "run: python tools/build_site.py"
