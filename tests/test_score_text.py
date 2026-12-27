"""Songs as text, the website's own pen and its live tape: what the page writes, Python reads."""
import base64
import importlib.util
import json
import math
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from src import m2m_file, score_text, wave_equation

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


def test_a_moment_is_its_formula():
    """``mid`` and ``side`` are written out in the text itself; anyone can add the lines up with these formulas."""
    def hill(u):
        return np.where((u > -0.0232) & (u < 0.0697), 0.001 * np.sin(math.pi / 2 * np.sin(math.pi * (10.7666015625 * u + 0.25)) ** 2), 0)

    # 440 Hz and a start at 0.3 s lie between the usual pitches and starts, so they are played to the letter
    y, sr = score_text.render("# mid(u) = 0.001*sin(...)\n# length 0.6\nmid(t-0.3)*(250cos440-120cos1000)\nside(t-0.3)*(90cos440)")
    t = (np.arange(len(y)) + 0.5) / sr
    u = t - 0.3
    mid = hill(u) * (250 * np.cos(2 * math.pi * 440 * u) - 120 * np.cos(2 * math.pi * 1000 * u))
    side = hill(u) * 90 * np.cos(2 * math.pi * 440 * u)
    assert len(y) == 26460 and np.allclose(y, np.stack([mid + side, mid - side], 1), atol=2e-5)
    # the 45th wave is 479.11 Hz, written as 479; the text's own number is close enough for anybody else's reader
    y, _ = score_text.render("# mid(u) = 0.001*sin(...)\n# length 0.6\nmid(t-0.278639)*(300cos479)")
    u = t - 0.278639
    formula = hill(u) * 300 * np.cos(2 * math.pi * 479 * u)
    assert np.sum((y[:, 0] - formula) ** 2) < 0.002 * np.sum(formula ** 2)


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


def a_song() -> np.ndarray:
    t = np.arange(66150) / 44100
    tone = 0.3 * np.sin(2 * math.pi * 220 * t) + 0.2 * np.exp(-4 * t) * np.sin(2 * math.pi * 660 * t)
    hits = 0.2 * np.random.default_rng(1).normal(size=t.size) * np.exp(-60 * (t % 0.5)) * (t > 0.5)
    return np.stack([tone + hits, 0.6 * tone - hits], 1).astype(np.float32)


def match(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b, dtype=float) ** 2 / (np.sum(a ** 2, dtype=float) * np.sum(b ** 2, dtype=float)))


SIDES = "const b=fs.readFileSync(args[1]),x=new Float32Array(b.buffer,b.byteOffset,b.length/4),L=x.filter((_,i)=>i%2===0),R=x.filter((_,i)=>i%2===1);"


@needs_node
def test_the_whole_song_as_text(tmp_path):
    """Defect: the text was a sketch that gave back 72% of a song. Now it holds the song, and both readers agree on it."""
    song = a_song()
    song.tofile(tmp_path / "song.f32")
    page = in_the_page(tmp_path, SIDES + "const m=PEN.moments(L,R,'Test tone');fs.writeFileSync(args[0],JSON.stringify({...m,arrows:PEN.toComplex(m.text),back:PEN.toPlain(PEN.toComplex(m.text))}));"
                       "return PEN.sheet(m.text)", str(tmp_path / "told.json"), str(tmp_path / "song.f32"))
    told = json.loads((tmp_path / "told.json").read_text(encoding="utf-8"))
    mine, _ = score_text.render(told["text"])
    assert page.shape == mine.shape == song.shape and np.abs(page - mine).max() < 2e-6
    assert match(mine, song) > 0.997 and -0.003 < told["match"] / 100 - match(mine, song) < 1e-3   # never told better than it is
    lines = [q for q in told["text"].splitlines() if not q.startswith("#")]
    assert told["count"] == len(lines) and told["waves"] == told["text"].count("cos") - told["text"].split("\nmid")[0].count("cos")
    # with e to the power of i it is the same sound, and it turns back into the same text
    arrows, _ = score_text.render(told["arrows"])
    assert np.array_equal(arrows, mine) and "re(mid(t-" in told["arrows"]
    assert [q for q in told["back"].splitlines() if not q.startswith("#")] == lines


# What dollchan.net/bytebeat does in its Funcbeat mode: it runs the code once, with the names of Math at hand, and asks the function that comes back for every sample.
DOLLCHAN = ("const play=(code,from,n)=>{const f=new Function(`var { ${Object.getOwnPropertyNames(Math).join(', ')} } = Math; return (function() {\\n${code}\\n}).call(globalThis);`)(),"
            "L=new Float32Array(n),R=new Float32Array(n);for(let i=0;i<n;i++)[L[i],R[i]]=f((from+i)/44100,44100);return {L,R}};")


@needs_node
def test_somebody_elses_player_plays_the_saved_text(tmp_path):
    """A saved .txt is a program for dollchan.net/bytebeat. That player knows only the equations, and it plays the song."""
    song, told = a_song(), tmp_path / "told.json"
    song.tofile(tmp_path / "song.f32")
    page = in_the_page(tmp_path, SIDES + DOLLCHAN + "const text=PEN.moments(L,R,'Test tone').text,all=PEN.program(text),arrows=PEN.program(PEN.toComplex(text)),part=PEN.program(text,0.5,250000);"
                       "fs.writeFileSync(args[0],JSON.stringify({text,all,part,url:await PEN.link(part.code)}));const y=play(all.code,0,L.length),z=play(arrows.code,0,4410);"
                       "if(z.L.some((v,i)=>v!==y.L[i]))throw new Error('with e to the power of i it sounds different');"
                       "const o=Math.round(part.start*44100),n=Math.round(part.secs*44100),p=play(part.code,0,n);for(let i=2048;i<n-2048;i++)if(Math.abs(p.L[i]-y.L[o+i])>1e-6)throw new Error('the part sounds different');return y", str(told), str(tmp_path / "song.f32"))
    told = json.loads(told.read_text(encoding="utf-8"))
    mine, _ = score_text.render(told["text"])
    assert page.shape == mine.shape and np.abs(page - mine).max() < 2e-6 and match(page, song) > 0.997
    # Python and the page read the saved program as the same text
    assert score_text.inside(told["all"]["code"]) == told["text"] and np.array_equal(score_text.render(told["all"]["code"])[0], mine)
    # a link holds a part, with the mode (3: Funcbeat) and the rate already set
    head, _, packed = told["url"].partition("#4")
    raw = base64.b64decode(packed)
    assert head == "https://dollchan.net/bytebeat/" and raw[0] == 3 and struct.unpack("<f", raw[1:5]) == (44100,)
    assert zlib.decompress(raw[5:], -15).decode() == told["part"]["code"]
    assert not told["part"]["all"] and 0.49 < told["part"]["start"] < 0.55 and 0.1 < told["part"]["secs"] < 0.9


@needs_node
def test_the_short_lines_play_there_too(tmp_path):
    calm = "\n".join(q for q in TEXT.splitlines() if "noise" not in q)
    page = in_the_page(tmp_path, DOLLCHAN + "const [calm,all]=JSON.parse(args[0]),n=66150,a=play(PEN.program(calm).code,0,n),b=play(PEN.program(all).code,0,n);let e=0;for(let i=11025;i<26460;i++)e+=(b.L[i]-a.L[i])**2;"
                       "if(!(e>0))throw new Error('the noise is missing');return a", json.dumps([calm, TEXT]))
    mine, _ = score_text.render(calm)
    assert page.shape == mine.shape and np.abs(page - mine).max() < 2e-3


@needs_node
def test_a_text_brings_no_code_along(tmp_path):
    """Only equations of the page's own kinds go into a program: a text may come from anybody."""
    bad = ["# length 2\nmid(t-0)*(5cos48)`;fetch('//x');`", "# length 2\nmid(t-0)*(5cos48)\nfetch(1)", "# length 2\nmid(t-0)*(${alert(1)}cos48)", "0.5*sin(2*pi*440*t)", "# name `x`\n"]
    in_the_page(tmp_path, "const out=JSON.parse(args[1]).map((t)=>{try{return PEN.program(t).code}catch(e){return e.message}});fs.writeFileSync(args[0],JSON.stringify(out));return {L:[0],R:[0]}",
                str(tmp_path / "out.json"), json.dumps(bad))
    assert set(json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))) == {"Dollchan can take the text of a song. Put in a song first."}


@needs_node
def test_waves_between_the_usual_pitches_sound_alike(tmp_path):
    text = TEXT + "# mid(u) = 0.002*\nmid(t-0.3)*(90cos440-40.5cos1000)\nside(t-0.278639)*(33cos479)\nre(mid(t-0)*(50e^(5i)+20e^(12000i)))\n"
    page = in_the_page(tmp_path, "return PEN.sheet(JSON.parse(args[1]))", "", json.dumps(text))
    mine, _ = score_text.render(text)
    assert page.shape == mine.shape and np.abs(page - mine).max() < 2e-5


@pytest.mark.parametrize("line", ["mid(t-1)*(3cos)", "mid(t-1)*(3e^(48i))", "re(mid(t-1)*(3cos48))", "side(t-1)*(3cos48 what)"])
def test_a_broken_moment_is_refused_in_words(line):
    with pytest.raises(ValueError, match="cannot be read"):
        score_text.render(line)


@needs_node
@pytest.mark.parametrize("quality, least", [(-26, 0.999), (-4, 0.99), (-1, 0.98), (4, 0.95), (9, 0.85)])
def test_a_song_saved_in_the_page_plays_in_python(tmp_path, quality, least):
    """The page writes wave files with its own coder; the bits must be those of ``src/wave_equation.py``."""
    song = a_song()
    song.tofile(tmp_path / "song.f32")
    page = in_the_page(tmp_path, SIDES + "const f=PEN.waves(L,R,{name:'Test'},+args[2]);fs.writeFileSync(args[0],f);return CORE.work(await CORE.unpack(f))",
                       str(tmp_path / "wave.m2m"), str(tmp_path / "song.f32"), str(quality))
    data = (tmp_path / "wave.m2m").read_bytes()
    mine, sr = m2m_file.render_file(data)
    assert data[:4] == b"M2MW" and sr == 44100 and mine.shape == page.shape == song.shape
    assert np.abs(page - mine).max() < 1e-5
    assert match(mine, song) > least


@needs_node
def test_the_page_hears_like_the_engine(tmp_path):
    """``ear`` in the page is ``hearing`` in ``src/wave_equation.py``: the same noise is allowed, band by band."""
    song = np.concatenate([a_song(), np.zeros((4096 * 17 - 66150, 2), np.float32)])
    song.tofile(tmp_path / "song.f32")
    allowed = in_the_page(tmp_path, SIDES + "const h=PEN.ear([L,R]),a=[],t=[];CORE.kit.W_SIZES.forEach((N,si)=>{for(let i=0;i<L.length;i+=8192){const q=h(i,si);a.push(...q.allowed);t.push(...q.ton)}});"
                          "return {L:Float32Array.from(a,(v)=>10*Math.log10(v)),R:Float32Array.from(t)}", "", str(tmp_path / "song.f32"))
    ear = wave_equation._Ear(song)
    mine = [ear.block(np.arange(0, len(song), 8192), si) for si in range(6)]
    level, tone = (np.concatenate([m[i].ravel() for m in mine]) for i in (0, 1))
    assert len(allowed) == len(level)
    assert np.abs(allowed[:, 0] - 10 * np.log10(level)).max() < 0.5 and np.abs(allowed[:, 1] - tone).max() < 0.05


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
