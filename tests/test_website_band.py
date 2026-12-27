"""The website's engine in Node: clear files, the band's ear for a song, and the score."""
import json
import math

import numpy as np
import pytest

from src import m2m_file, wave_equation
from tests.test_score_text import HOME, NODE, needs_node

SR = 44100


def run(tmp_path, code, *args):
    """``code`` with the website's CORE, PEN, BAND and DSP; returns what it returns, as JSON."""
    import subprocess
    names = json.dumps(["core", "pen", "band", "dsp"])
    js = tmp_path / "run.cjs"
    js.write_text("const fs=require('fs'),[,,home,...args]=process.argv,read=(f)=>{const b=fs.readFileSync(f),x=new Float32Array(b.buffer,b.byteOffset,b.length/4);return [x.filter((_,i)=>i%2===0),x.filter((_,i)=>i%2===1)]};"
                  f"const {{CORE,PEN,BAND,DSP}}=new Function({names}.map((f)=>fs.readFileSync(home+'/'+f+'.js','utf8')).join('\\n')+'return {{CORE,PEN,BAND,DSP}}')();"
                  "(async()=>{console.log(JSON.stringify(await (async()=>{" + code + "})()))})()", encoding="utf-8")
    done = subprocess.run([NODE, str(js), str(HOME), *args], capture_output=True, text=True, check=True, timeout=110)
    return json.loads(done.stdout)


def song(tmp_path, seconds=3.0):
    """A chord in the middle, a side voice, hits, and a tone at 18 kHz that only a wide file keeps."""
    t = np.arange(int(seconds * SR)) / SR
    hits = np.random.default_rng(1).normal(size=t.size) * np.exp(-60 * (t % 0.5)) * 0.15
    tone, side, air = 0.25 * np.sin(2 * math.pi * 220 * t) + 0.1 * np.sin(2 * math.pi * 3300 * t), 0.1 * np.sin(2 * math.pi * 550 * t), 0.02 * np.sin(2 * math.pi * 18000 * t)
    y = np.stack([tone + side + hits + air, tone - side + hits + air], 1).astype(np.float32)
    y.tofile(tmp_path / "song.f32")
    return y


def alike(a, b):
    return 100 * np.sum(a * b, dtype=float) ** 2 / (np.sum(a * a, dtype=float) * np.sum(b * b, dtype=float))


@needs_node
@pytest.mark.parametrize("db, least", [(-26, 99.9), (-38, 99.99)])
def test_clear_files_from_the_page_reach_22_khz_and_play_in_python(tmp_path, db, least):
    y, f = song(tmp_path), tmp_path / "clear.m2m"
    told = run(tmp_path, "const [L,R]=read(args[0]),f=PEN.waves(L,R,{name:'Clear'},+args[2]);fs.writeFileSync(args[1],f);return await DSP.check(f,L,R)", str(tmp_path / "song.f32"), str(f), str(db))
    mine, sr = m2m_file.render_file(f.read_bytes())
    assert f.read_bytes()[8] == wave_equation.FULL and sr == SR and mine.shape == y.shape
    assert alike(y, mine) > least and abs(told["match"] - alike(y, mine)) < 1e-3
    top = lambda x: abs(np.fft.rfft(x[:, 0] * np.hanning(len(x))))[int(18000 * len(x) / SR)]
    assert 0.9 < top(mine) / top(y) < 1.1


@needs_node
def test_clear_files_from_python_play_in_the_page(tmp_path):
    y = song(tmp_path)
    payload, heard, _ = wave_equation.encode(y, "clear", {"name": "Clear"})
    f = tmp_path / "clear.m2m"
    f.write_bytes(m2m_file.pack({"format": wave_equation.FORMAT, "payload": payload}))
    heard.astype(np.float32).tofile(tmp_path / "heard.f32")
    off = run(tmp_path, "const a=CORE.work(await CORE.unpack(new Uint8Array(fs.readFileSync(args[0])))),[l,r]=read(args[1]);let d=0;for(let i=0;i<l.length;i++)d=Math.max(d,Math.abs(a.L[i]-l[i]),Math.abs(a.R[i]-r[i]));return d", str(f), str(tmp_path / "heard.f32"))
    assert off < 5e-6 and alike(y, heard) > 99.9


@needs_node
def test_the_band_finds_the_beat_and_every_share_adds_up(tmp_path):
    """Drums at known times: the band's own drums have to fall on them."""
    found = run(tmp_path, """const SR=44100,out=[],K=DSP.shots().P;
      for(const [bpm,start] of [[92,.31],[128,.05],[138.2,.4]]){const n=40*SR,x=new Float32Array(n),T=60/bpm,put=(s,t,g)=>{const o=Math.round(t*SR);for(let i=0;i<s.length&&o+i<n;i++)x[o+i]+=g*s[i]};
        for(let i=0,t=start;t<40;t+=T,i++){if(i%2===0)put(K[0],t,.9);else put(K[1],t,.8);put(K[2],t,.4);put(K[2],t+T/2,.5)}
        const g=BAND.beats(x,x);let worst=0,off=0;for(let i=4;start+i*T<38;i++){let m=9;for(const b of g.beats)if(Math.abs(b-start-i*T)<Math.abs(m))m=b-start-i*T;worst=Math.max(worst,Math.abs(m))}
        const one=[...g.beats].findIndex((b)=>Math.abs(b-start-4*T)<.05);out.push({bpm:g.bpm,worst,back:((one-g.one)%2+2)%2})}
      const s=DSP.sound(...read(args[0])),z=BAND.ZONES;let sum=0;for(const q of z)sum=Math.max(sum,Math.abs(q.kick+q.clap+q.hats-1));return {out,sum,cells:s.parts.hit.length===s.P[0].length/2048*BAND.B}""", str((song(tmp_path), tmp_path / "song.f32")[1]))
    for want, got in zip((92, 128, 138.2), found["out"]):
        assert abs(got["bpm"] - want) < 0.1 and got["worst"] < 0.015 and got["back"] == 0
    assert found["sum"] < 1e-9 and found["cells"]


@needs_node
def test_a_song_writes_itself_down_and_python_plays_the_lines(tmp_path):
    y = song(tmp_path, 8.0)
    s = run(tmp_path, "const [L,R]=read(args[0]),parts=[],s=PEN.lines(L,R,'Mine',110,null,(t)=>parts.push(t));return {text:s.text,count:s.count,same:parts.join('')===s.text,parts:parts.length}", str(tmp_path / "song.f32"))
    assert s["same"] and s["parts"] == 3 and s["count"] > 50 and "# name Mine" in s["text"]
    from src import score_text
    mine, _ = score_text.render(s["text"])
    n = min(len(mine), len(y))
    assert alike(y[:n], mine[:n]) > 70
