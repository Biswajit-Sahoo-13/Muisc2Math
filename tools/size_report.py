"""How big is it, and how good? Every format on the same audio.

Takes the ledgers of a scoreboard label and weighs, for each fixture:

- the RES equations as a playable ``.m2m`` file (not the readable sheet);
- the same with the exact residual, checked sample by sample;
- plain FLAC of the original, which is what the exact mode has to beat;
- the fixture as beat equations;
- Opus at a few bit rates, when ffmpeg is installed.

All lossy formats are graded by the same ``compute_fidelity``. The result is
written next to the ledgers it was measured from, so the numbers in the docs
can be traced and repeated:

    python tools/size_report.py            # label "after", writes size_report.json
    python tools/size_report.py --check    # measure again and compare
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BOARD = ROOT / "data" / "output" / "_scoreboard"
OPUS_KBPS = (6, 12, 16)


def _source(ledger: dict, fixture: str) -> Path | None:
    name = Path(str(ledger["source"]).replace("\\", "/")).name
    for p in (ROOT / "data" / "output" / "_fixtures" / name, ROOT / name):
        if p.is_file():
            return p
    return None


def _opus(y, sr: int, kbps: int):
    """``(bytes, decoded)`` through ffmpeg, realigned to the original."""
    import numpy as np
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = (str(Path(tmp) / n) for n in ("a.wav", "b.opus", "c.wav"))
        sf.write(a, y, sr, subtype="PCM_16")
        for cmd in (["-i", a, "-c:a", "libopus", "-b:a", f"{kbps}k", b], ["-i", b, "-ar", str(sr), "-ac", "1", c]):
            subprocess.run(["ffmpeg", "-v", "error", "-y", *cmd], check=True)
        size, z = Path(b).stat().st_size, sf.read(c)[0]
    n = 1 << 18
    k = int(np.argmax(np.fft.irfft(np.fft.rfft(z, n) * np.conj(np.fft.rfft(y, n)))[:4000]))
    z = z[k:][: y.size]
    return size, np.pad(z, (0, y.size - z.size))


def measure(job: tuple) -> dict | None:
    import librosa
    import numpy as np
    import soundfile as sf

    from src import beat_equation as beat
    from src.analysis import load_audio
    from src.fidelity import compute_fidelity
    from src.m2m_file import pack, render_file

    label, fixture = job
    ledger = json.loads((BOARD / label / fixture / "res_ledger.json").read_text(encoding="utf-8"))
    src = _source(ledger, fixture)
    if src is None:
        return None
    sr, n = int(ledger["sample_rate"]), int(ledger["n_samples"])
    y, _ = load_audio(str(src), target_sr=sr)
    y = np.round(np.clip(y[:n], -1, 1) * 32767.0) / 32768.0        # 16-bit PCM, like a file

    def grade(x) -> float:
        return compute_fidelity(y, np.asarray(x, dtype=np.float64)[: y.size], sr)["fidelity_pct"]

    def flac(x) -> int:
        buf = io.BytesIO()
        sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
        return len(buf.getvalue())

    data = pack(ledger)
    exact = pack(ledger, exact=y)
    full = librosa.resample(y, orig_sr=sr, target_sr=beat.SR)
    song = pack(beat.analyze(full, beat.SR, fixture))
    heard = librosa.resample(render_file(song)[0], orig_sr=beat.SR, target_sr=sr)
    row = {
        "fixture": fixture, "seconds": round(y.size / sr, 2),
        "equations": sum(len(s["partials"]) for s in ledger["sections"]),
        "res": {"bytes": len(data), "fidelity": grade(render_file(data)[0])},
        "beat": {"bytes": len(song), "fidelity": grade(np.pad(heard, (0, max(0, y.size - heard.size))))},
        "flac": {"bytes": flac(y)},
        "res_exact": {"bytes": len(exact), "identical": bool(np.array_equal(render_file(exact)[0][: y.size], y))},
        "opus": {},
    }
    if shutil.which("ffmpeg"):
        for kbps in OPUS_KBPS:
            size, z = _opus(y, sr, kbps)
            row["opus"][str(kbps)] = {"bytes": size, "fidelity": grade(z)}
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", default="after")
    ap.add_argument("--check", action="store_true", help="measure again and compare with the saved report")
    args = ap.parse_args()
    fixtures = sorted(p.parent.name for p in (BOARD / args.label).glob("*/res_ledger.json"))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for r in pool.map(measure, [(args.label, f) for f in fixtures]) if r]
    print(f"{'fixture':<12} {'s':>5}  {'RES equations':>18}  {'beat equations':>18}  {'Opus 12k':>16}  {'exact':>9}  {'FLAC':>9}")
    for r in rows:
        o = r["opus"].get("12")
        cell = lambda q: f"{q['bytes']:>9,} ({q['fidelity']:.0f})"  # noqa: E731
        print(f"{r['fixture']:<12} {r['seconds']:>5}  {cell(r['res']):>18}  {cell(r['beat']):>18}  "
              f"{(cell(o) if o else '-'):>16}  {r['res_exact']['bytes']:>9,}  {r['flac']['bytes']:>9,}")
    print("bytes, with the fidelity benchmark in brackets; exact and FLAC are the original itself")
    out = BOARD / args.label / "size_report.json"
    if args.check:
        saved = {r["fixture"]: r for r in json.loads(out.read_text(encoding="utf-8"))["rows"]}
        bad = [r["fixture"] for r in rows for k in ("res", "beat")
               if abs(r[k]["fidelity"] - saved[r["fixture"]][k]["fidelity"]) > 1.0
               or abs(r[k]["bytes"] / saved[r["fixture"]][k]["bytes"] - 1) > 0.05
               or not r["res_exact"]["identical"]]
        print("CHECK:", "OK" if not bad else f"DIFFERS on {sorted(set(bad))}")
        return 1 if bad else 0
    out.write_text(json.dumps({"label": args.label, "rows": rows}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
