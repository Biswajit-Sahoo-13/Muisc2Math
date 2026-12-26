"""Copy the player's decoder into the website.

``site/beat.html`` is the one home of the browser code that reads ``.m2m``
files and evaluates equations. The website in ``site/home`` uses the same code
as a plain script; this writes it to ``site/home/core.js``.

    python tools/build_site.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "home" / "core.js"


def core_js() -> str:
    html = (ROOT / "site" / "beat.html").read_text(encoding="utf-8")
    code = html[html.index("/* CORE"):html.index("/* END CORE */")]
    return ("/* Generated from site/beat.html by tools/build_site.py. Do not edit. */\n"
            "const CORE = (() => {\n" + code + "return { unpack, work, compile, kit: { W_SIZES, W_FILL, W_LAND, W_LIFT, W_EDGE, "
            "W_SLOT, W_SLOT0, W_SLOT1, W_SLOTS, W_TABLES, cosineSum, crc32 } };\n})();\n")


if __name__ == "__main__":
    OUT.write_text(core_js(), encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size:,} bytes")
