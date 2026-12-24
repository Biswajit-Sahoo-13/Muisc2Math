"""Unit tests for song recreation and multi-track project building."""

import unittest
import numpy as np
from src.song_recreation import (
    build_recreated_project_for_metre_lost,
    extract_song_graphs,
)
from src.math_track_engine import Project, render


class TestSongRecreation(unittest.TestCase):
    """Test suite for song recreation engine."""

    def test_build_recreated_project(self):
        """Recreated project for Metre - Lost must have 5 tracks and render without errors."""
        project = build_recreated_project_for_metre_lost(bpm=120.0, duration=2.0, sr=22050)
        self.assertEqual(len(project.tracks), 5)
        self.assertEqual(project.bpm, 120.0)

        # Render project
        master, tracks = render(project)
        self.assertEqual(len(tracks), 5)
        self.assertEqual(len(master), int(2.0 * 22050))
        self.assertFalse(np.all(master == 0.0), "Master output is all silence")
        self.assertLessEqual(np.max(np.abs(master)), 1.0)

    def test_extract_song_graphs_retro_funk_edm(self):
        """Multi-part beat-graph extractor handles retro/funk/EDM without HPSS collapse."""
        sr = 22050
        p = Project(bpm=124.0, duration=4.0, sr=sr, seed=7)
        p.add("kick", "0.8*exp(-12*u)*sin(2*pi*(50+110*exp(-28*u))*t)", [36, 36, 36, 36])
        p.add("funk_bass", "0.6*exp(-4.5*u)*tanh(2.5*(sin(ph)+0.5*sin(2*ph)))", [36, None, 39, 41, 43, None, 41, 39])
        p.add("retro_arp", "0.35*exp(-7*u)*tanh(4.0*sin(ph))", [60, 64, 67, 72])
        p.add("hats", "0.18*rnd*exp(-26*u)", [None, 72, None, 72])
        y, _ = render(p)

        out = extract_song_graphs(y, sr=sr, max_duration=4.0, genre="retro", name="retro_test")
        self.assertTrue(out["ok"])
        self.assertAlmostEqual(out["bpm"], 124.0, delta=6.0)
        self.assertEqual(out["genre"], "retro")
        ids = [g["id"] for g in out["graphs"]]
        self.assertEqual(ids, ["kick", "bass", "lead", "perc"])
        self.assertTrue(any(len(g["parts"]) >= 1 for g in out["graphs"]))
        self.assertIn("y_kick(x)", out["equations_text"])
        self.assertTrue(out["master_wav_b64"])


if __name__ == "__main__":
    unittest.main()
