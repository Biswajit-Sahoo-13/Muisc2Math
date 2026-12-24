"""Pytest configuration, parallel-track gating, and shared HTTP/audio fixtures for E2E tests."""

from __future__ import annotations

import ast
import http.client
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

E2E_DIR = Path(__file__).resolve().parent
REPO_ROOT = E2E_DIR.parents[1]
HOST = "127.0.0.1"
SR = 22050

_E2E_MARKERS = frozenset({"e2e", "tier1", "tier2", "tier3", "tier4"})
_VALUE_FLAGS = frozenset({
    "-m", "-k", "-o", "-c", "-p", "-W", "-n",
    "--rootdir", "--basetemp", "--tb", "--maxfail", "--junitxml",
    "--ignore", "--deselect", "--confcutdir",
})


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E markers locally without modifying pyproject.toml."""
    config.addinivalue_line("markers", "e2e: End-to-end opaque-box test suite")
    config.addinivalue_line("markers", "tier1: Tier 1 isolated happy-path feature tests")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary, edge, and negative tests")
    config.addinivalue_line("markers", "tier3: Tier 3 pairwise cross-feature combination tests")
    config.addinivalue_line("markers", "tier4: Tier 4 real-world workload and provenance tests")
    config.addinivalue_line("markers", "slow: Long-running real-audio E2E tests")


def _has_positive_e2e_marker(node: ast.AST, negated: bool = False) -> bool:
    if isinstance(node, ast.Expression):
        return _has_positive_e2e_marker(node.body, negated)
    if isinstance(node, ast.Name):
        return (not negated) and (node.id in _E2E_MARKERS)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return (not negated) and (node.func.id in _E2E_MARKERS)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _has_positive_e2e_marker(node.operand, not negated)
    if isinstance(node, ast.BoolOp):
        return any(_has_positive_e2e_marker(v, negated) for v in node.values)
    return False


def _markexpr_enables_e2e(markexpr: str) -> bool:
    expr = (markexpr or "").strip()
    if not expr:
        return False
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    return _has_positive_e2e_marker(tree)


def _e2e_enabled(config: pytest.Config) -> bool:
    env_flag = os.environ.get("M2M_RUN_E2E", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True

    markexpr = str(getattr(config.option, "markexpr", "") or "")
    if _markexpr_enables_e2e(markexpr):
        return True

    inv_dir = Path(str(config.invocation_params.dir)).resolve()
    if inv_dir == E2E_DIR or E2E_DIR in inv_dir.parents:
        return True

    skip_next = False
    for raw in config.invocation_params.args:
        if skip_next:
            skip_next = False
            continue
        if raw in _VALUE_FLAGS:
            skip_next = True
            continue
        if raw.startswith("-"):
            continue
        path_part = raw.split("::", 1)[0]
        if not path_part:
            continue
        norm = path_part.replace("\\", "/").rstrip("/")
        if norm == "tests/e2e" or norm.startswith("tests/e2e/"):
            return True
        try:
            cand = (inv_dir / path_part).resolve()
        except OSError:
            continue
        if cand == E2E_DIR or E2E_DIR in cand.parents:
            return True
    return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tag all tests under tests/e2e/ with @pytest.mark.e2e and gate plain `pytest tests/` runs."""
    enabled = _e2e_enabled(config)
    skip_mark = pytest.mark.skip(
        reason=(
            "E2E suite gated during parallel track runs; invoke via "
            "`pytest tests/e2e/`, `-m e2e`, `-m tier1..4`, or `M2M_RUN_E2E=1`."
        )
    )
    for item in items:
        item_path = Path(str(item.path)).resolve()
        if item_path == E2E_DIR or E2E_DIR in item_path.parents:
            item.add_marker(pytest.mark.e2e)
            if not enabled:
                item.add_marker(skip_mark)


def python_executable() -> str:
    """Return the workspace .venv python if present, else current interpreter."""
    venv_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def http_request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: Dict[str, str] | None = None,
    timeout: int = 240,
) -> Tuple[int, Dict[str, str], bytes]:
    """Perform one HTTP request against the local loopback server."""
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def http_json(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: Dict[str, str] | None = None,
    timeout: int = 240,
) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    """Perform an HTTP request and parse JSON response body."""
    status, resp_headers, raw = http_request(
        port, method, path, body=body, headers=headers, timeout=timeout
    )
    return status, resp_headers, json.loads(raw.decode("utf-8"))


@pytest.fixture(autouse=True)
def _ensure_job_lock_released():
    """Never leave src.res_server.JOB_LOCK held across tests."""
    from src.res_server import JOB_LOCK

    yield
    if JOB_LOCK.locked():
        try:
            JOB_LOCK.release()
        except RuntimeError:
            pass


@pytest.fixture
def live_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Spin up an isolated loopback ThreadingHTTPServer anchored to tmp_path."""
    import src.res_server as res_server

    orig_recreate = res_server.recreate

    def _isolated_recreate(body: bytes, query: Dict[str, list], root=None):
        return orig_recreate(body, query, root=root if root is not None else tmp_path)

    monkeypatch.setattr(res_server, "recreate", _isolated_recreate)
    monkeypatch.setitem(res_server._Handler.do_POST.__globals__, "recreate", _isolated_recreate)

    httpd = ThreadingHTTPServer((HOST, 0), res_server._Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield HOST, port
    finally:
        httpd.shutdown()
        httpd.server_close()
