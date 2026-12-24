"""The .m2m container and its integer bit coder."""
from __future__ import annotations

import numpy as np
import pytest

from src.m2m_codec import Decoder, Encoder, code_int
from src.m2m_file import M2MFormatError, pack, render_file, unpack
from src.math_track_engine import demo_sinc_drop, render
from src.viral_math_reels import build_math_remix_project


def test_integers_survive_the_coder() -> None:
    rng = np.random.default_rng(0)
    values = [0, 1, -1, 6, 7, -7, 8, 120, -4096, 99999] + [int(v) for v in rng.laplace(0, 4, 800)]
    enc = Encoder()
    last = 0
    for v in values:
        code_int(enc, 1, [(), (max(-9, min(9, last)),)], v)
        last = v
    data = enc.finish()
    dec, last, got = Decoder(data), 0, []
    for _ in values:
        last = code_int(dec, 1, [(), (max(-9, min(9, last)),)])
        got.append(last)
    assert got == values


def test_repetition_is_almost_free() -> None:
    """What makes songs small: the second hundred bars cost next to nothing."""
    bar = [5, 0, 0, -3, 5, 0, 2, 0]

    def size(bars: int) -> int:
        enc, past = Encoder(), []
        for i in range(bars * len(bar)):
            ago = past[i - 8] if i >= 8 else 99
            past.append(code_int(enc, 1, [(ago,), (i % 8,)], bar[i % 8]))
        return len(enc.finish())

    assert size(200) - size(100) < 20


@pytest.mark.parametrize("build", [demo_sinc_drop, build_math_remix_project])
def test_a_written_song_is_a_few_hundred_bytes(build) -> None:
    p = build()
    p.duration = min(p.duration, 3.0)
    data = pack(p.to_dict())
    assert len(data) < 700
    assert unpack(data) == p.to_dict()
    audio, sr = render_file(data)
    assert sr == p.sr
    assert np.array_equal(audio, render(p)[0])


def test_unknown_models_and_files_are_refused() -> None:
    with pytest.raises(ValueError, match="knows how to pack"):
        pack({"format": "something else"})
    for junk in (b"", b"M2M", b"not a song at all", b"M2MZ" + b"\0" * 8):
        with pytest.raises(M2MFormatError):
            unpack(junk)
