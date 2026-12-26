# Contributing

```bash
git clone https://github.com/Biswajit-Sahoo-13/Muisc2Math.git
cd Muisc2Math
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest tests/ -q
```

Node.js is needed for the tests that compare the browser player with Python;
without it they are skipped.

Before you open a pull request:

- Run the tests and `uvx ruff@latest check .`.
- Fixing a bug? Add a test that fails without the fix.
- Changing a formula, a constant or the bit coder? Change it in `src/` **and** in
  `site/beat.html`, then run `python tools/build_site.py` for the website's copy.
- Quoting a measurement? Commit the evidence under `data/output/_scoreboard/`.
- Do not commit music you have no rights to, not even as an `.m2m` file: the
  equations still reproduce the song.

[AGENTS.md](AGENTS.md) has the full conventions and a map of the code.
