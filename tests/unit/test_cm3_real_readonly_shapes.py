"""CM-3: Real-handler shape consistency (probe-5 vs max-batch) & consumer tolerance tests.

Verifies under ``ORCHESTRATOR_STRUCTURED_READ_ONLY=1``:
1. Every real read-only tool in ``ToolRegistry`` (production YAML + builtins + ``src.tools`` +
   REPL loaders) returns a ``ToolOutput`` envelope on success — ZERO bare strings.
2. Small (5-item/short) vs max-size/truncated inputs return the exact same shape
   (``check_shape_consistency`` passes with ``consistent=True`` and ``bare_string=False``).
3. ``structured_read_only=False`` default behavior is 100% unchanged.
4. REPL and chat consumers (``TOOL``, ``CALL``, ``bind_stub_tools``/``objectify``,
   ``_read_session_file``, ``_CombinedOpsMixin``, ``_tools_success``) tolerate both
   success and error ``ToolOutput`` envelopes cleanly without crashing.
"""

from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from src.features import Features, reset_features
from src.flag_env import reset_cache as reset_flag_cache
from src.registry.production import build_tool_registry
from src.registry.tool_registry import (
    SideEffect,
    Tool,
    ToolCategory,
    ToolOutput,
    ToolPermissions,
    ToolRegistry,
)
from src.repl_environment import codemode_tools as cm
from src.repl_environment.environment import REPLEnvironment
from src.repl_environment.types import REPLConfig
from src.tools import register_all_tools
from src.tools.canvas_tools import register_canvas_tools


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "no_runtime_flags.json"))
    monkeypatch.delenv("ORCHESTRATOR_STRUCTURED_READ_ONLY", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_STRUCTURED_TOOL_OUTPUT", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_CODEMODE_STUBS", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_REPLAY_RECORDING", "0")
    reset_features()
    reset_flag_cache()
    yield
    reset_features()
    reset_flag_cache()


def _grant_all(reg: ToolRegistry, role: str = "frontdoor") -> None:
    reg.set_role_permissions(
        role,
        ToolPermissions(web_access=True, allowed_tools=list(reg._tools.keys())),
    )


def _setup_knowledge_stubs(monkeypatch) -> None:
    """Install lightweight deterministic stubs for optional external knowledge SDKs."""
    # arxiv
    arxiv_mod = types.ModuleType("arxiv")

    class _Sort:
        Relevance = "rel"

    class _Client:
        def results(self, search):
            for i in range(search.max_results):
                yield SimpleNamespace(
                    title=f"Paper {i}",
                    authors=[SimpleNamespace(name="Ada")],
                    summary="Abstract text " * 5,
                    entry_id=f"https://arxiv.org/abs/2601.{i:05d}",
                    published=None,
                    updated=None,
                    pdf_url=f"https://arxiv.org/pdf/2601.{i:05d}",
                    categories=["cs.CL"],
                )

    class _Search:
        def __init__(self, query, max_results=10, sort_by=None):
            self.query = query
            self.max_results = max_results

    arxiv_mod.Client = _Client
    arxiv_mod.Search = _Search
    arxiv_mod.SortCriterion = _Sort
    monkeypatch.setitem(sys.modules, "arxiv", arxiv_mod)

    # semanticscholar
    ss_mod = types.ModuleType("semanticscholar")

    class _SemanticScholar:
        def search_paper(self, query, limit=10, **_kw):
            return [
                SimpleNamespace(
                    title=f"S2 Paper {i}",
                    authors=[SimpleNamespace(name="Grace")],
                    abstract="Summary",
                    citationCount=i,
                    year=2025,
                    externalIds={"DOI": f"10.1000/{i}"},
                    url=f"https://example.org/s2/{i}",
                    venue="ICML",
                    paperId=f"p{i}",
                )
                for i in range(limit)
            ]

    ss_mod.SemanticScholar = _SemanticScholar
    monkeypatch.setitem(sys.modules, "semanticscholar", ss_mod)

    # mwclient
    mw_mod = types.ModuleType("mwclient")

    class _Page:
        def __init__(self, title, count):
            self.name = title
            self.exists = True
            self._count = count

        def text(self, section=None):
            if section == 0:
                return "Intro text " * min(self._count, 80)
            return "\n".join(["== Section ==", "Body text"] * min(self._count, 30))

        def categories(self):
            return [SimpleNamespace(name=f"Category:Cat{i}") for i in range(self._count)]

    class _Pages:
        def __init__(self):
            self._count = 5

        def __getitem__(self, title):
            count = 40 if "large" in title.lower() else 5
            return _Page(title, count)

    class _Site:
        def __init__(self, _host):
            self.pages = _Pages()

        def search(self, query, namespace=0, limit=5):
            return [{"title": f"Wiki {i}", "pageid": i + 1} for i in range(limit)]

    mw_mod.Site = _Site
    monkeypatch.setitem(sys.modules, "mwclient", mw_mod)

    # googleapiclient.discovery
    gapi = types.ModuleType("googleapiclient")
    gdisc = types.ModuleType("googleapiclient.discovery")

    class _Exec:
        def __init__(self, n):
            self._n = n

        def execute(self):
            return {
                "items": [
                    {
                        "volumeInfo": {
                            "title": f"Book {i}",
                            "authors": ["Author"],
                            "publisher": "Pub",
                            "publishedDate": "2025",
                            "description": "Description " * 50,
                            "industryIdentifiers": [{"type": "ISBN_13", "identifier": f"978000{i:04d}"}],
                            "pageCount": 200,
                            "previewLink": "https://example.org/book",
                            "language": "en",
                        }
                    }
                    for i in range(self._n)
                ]
            }

    class _Volumes:
        def list(self, q="", maxResults=10, **_kw):
            return _Exec(maxResults)

    class _Service:
        def volumes(self):
            return _Volumes()

    gdisc.build = lambda *_a, **_kw: _Service()
    gapi.discovery = gdisc
    monkeypatch.setitem(sys.modules, "googleapiclient", gapi)
    monkeypatch.setitem(sys.modules, "googleapiclient.discovery", gdisc)


def _setup_sympy_stub(monkeypatch) -> None:
    sym_mod = types.ModuleType("sympy")
    sym_parse_pkg = types.ModuleType("sympy.parsing")
    sym_parser = types.ModuleType("sympy.parsing.sympy_parser")
    sym_mod.Symbol = lambda name: name
    sym_parser.parse_expr = lambda expr: expr
    sym_mod.solve = lambda expr, _var: [f"root_{i}" for i in range(50 if "large" in str(expr) else 5)]
    monkeypatch.setitem(sys.modules, "sympy", sym_mod)
    monkeypatch.setitem(sys.modules, "sympy.parsing", sym_parse_pkg)
    monkeypatch.setitem(sys.modules, "sympy.parsing.sympy_parser", sym_parser)


def _setup_vision_stubs(monkeypatch) -> None:
    vis_models = types.ModuleType("src.vision.models")
    vis_search = types.ModuleType("src.vision.search")

    class _AnalyzerType:
        FACE_DETECT = "face_detect"
        FACE_EMBED = "face_embed"

    class _Item:
        def __init__(self, idx):
            self._idx = idx

        def to_dict(self):
            return {"id": f"img-{self._idx}", "score": 0.9}

    class _VisionSearch:
        def search_by_text(self, query, limit=5):
            return [_Item(i) for i in range(limit)]

        def search_by_face(self, _emb, threshold=0.6, limit=3):
            return [SimpleNamespace(person_name="Alice", similarity=0.95) for _ in range(limit)]

    vis_models.AnalyzerType = _AnalyzerType
    vis_search.VisionSearch = _VisionSearch
    monkeypatch.setitem(sys.modules, "src.vision.models", vis_models)
    monkeypatch.setitem(sys.modules, "src.vision.search", vis_search)

    from src.tools.vision import analyze as vis_analyze

    class _Pipe:
        is_initialized = True

        def analyze(self, image, analyzers=None, vl_prompt=None):
            n = 50 if "large" in str(image) else 5
            faces = [
                SimpleNamespace(
                    embedding=[0.1, 0.2],
                    bbox=SimpleNamespace(to_dict=lambda: {"x": 0, "y": 0, "w": 10, "h": 10}),
                    confidence=0.99,
                )
                for _ in range(n)
            ]
            return SimpleNamespace(faces=faces)

    monkeypatch.setattr(vis_analyze, "_get_pipeline", lambda: _Pipe())


def _setup_web_transport_stubs(monkeypatch) -> None:
    import urllib.request

    class _Resp:
        def __init__(self, body: bytes, status: int = 200):
            self._bio = io.BytesIO(body)
            self.status = status
            self.headers = {"Content-Type": "text/html"}

        def read(self):
            return self._bio.read()

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "duckduckgo.com" in url:
            count = 100 if "large" in url else 5
            html = "".join(
                f'<a rel="nofollow" class="result__a" href="https://example.org/{i}">Title {i}</a>'
                f'<a class="result__snippet">Snippet {i}</a>'
                for i in range(count)
            )
            return _Resp(html.encode())
        if "wikipedia.org" in url:
            sentences = 100 if "large" in url else 5
            extract = " ".join(f"Sentence {i}." for i in range(sentences))
            payload = json.dumps({"query": {"pages": {"1": {"title": "Test", "extract": extract}}}})
            return _Resp(payload.encode())
        size = 200_000 if "large" in url else 5
        return _Resp(b"x" * size)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def _build_fixtures(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    """Create realistic small (5-item) and max-size/truncated fixtures inside tmp_path."""
    import orchestration.tools.system as sys_tools
    from orchestration.tools import task_management as tm
    from src.tools.file import list as pkg_list, read as pkg_read
    from src.user_modeling import profile_store as ps

    monkeypatch.setattr(sys_tools, "ALLOWED_PATHS", [str(tmp_path) + "/"])
    monkeypatch.setattr(pkg_read, "ALLOWED_PATHS", [str(tmp_path) + "/"])
    monkeypatch.setattr(pkg_list, "ALLOWED_PATHS", [str(tmp_path) + "/"])

    # Files for read_file / read_json / search_files / list_files / list_directory
    small_dir = tmp_path / "dir_small"
    large_dir = tmp_path / "dir_large"
    small_dir.mkdir()
    large_dir.mkdir()
    for i in range(5):
        (small_dir / f"f_{i:03d}.txt").write_text(f"needle line {i}\n")
    for i in range(150):
        (large_dir / f"f_{i:03d}.txt").write_text(f"needle line {i}\n")
    wide_dir = tmp_path / "dir_wide"
    wide_dir.mkdir()
    for i in range(1100):
        (wide_dir / f"w_{i:04d}.txt").write_text("x")

    small_txt = tmp_path / "small.txt"
    large_txt = tmp_path / "large.txt"
    small_txt.write_text("\n".join(f"line {i}" for i in range(5)))
    large_txt.write_text("\n".join(f"line {i} " + ("x" * 60) for i in range(1200)))

    big_bytes_txt = tmp_path / "big_bytes.txt"
    big_bytes_txt.write_text("a" * 1_100_000)

    small_json = tmp_path / "small.json"
    large_json = tmp_path / "large.json"
    small_json.write_text(json.dumps([{"id": i} for i in range(5)]))
    large_json.write_text(json.dumps([{"id": i} for i in range(1000)]))

    # Canvases
    canvas_small = tmp_path / "canvas_small"
    canvas_large = tmp_path / "canvas_large"
    canvas_small.mkdir()
    canvas_large.mkdir()
    (canvas_small / "c.canvas").write_text(json.dumps({"nodes": [{"id": str(i)} for i in range(5)], "edges": []}))
    (canvas_large / "c.canvas").write_text(json.dumps({"nodes": [{"id": str(i)} for i in range(200)], "edges": []}))
    for idx in range(5):
        (canvas_small / f"g{idx}.canvas").write_text(json.dumps({"nodes": [], "edges": []}))
    for idx in range(50):
        (canvas_large / f"g{idx}.canvas").write_text(json.dumps({"nodes": [], "edges": []}))
    monkeypatch.setitem(sys.modules, "src.canvas_import", types.SimpleNamespace(
        parse_canvas=lambda p: json.loads(Path(p).read_text()),
        compute_canvas_diff=lambda a, b: None,
        extract_constraints=lambda c, _d=None: SimpleNamespace(to_dict=lambda: {"node_count": len(c.get("nodes", []))}),
    ))

    # Vision image paths
    img_small = tmp_path / "small.png"
    img_large = tmp_path / "large.png"
    img_small.write_bytes(b"png")
    img_large.write_bytes(b"png")

    # TaskManager for task_list
    mgr = tm.TaskManager()
    for i in range(5):
        mgr.create(f"Task {i}", f"Desc {i}")
    tm.set_active_task_manager(mgr)

    # ProfileStore for user_profile / user_search / user_context
    store = ps.ProfileStore(db_path=tmp_path / "profiles.db")
    for i in range(5):
        store.add_fact("u_small", ps.UserFact(f"small fact {i} alpha", category="format"))
    for i in range(60):
        store.add_fact("u_large", ps.UserFact(f"large fact {i} alpha " + ("y" * 60), category="domain"))
    monkeypatch.setattr(ps, "_store", store)
    from src.user_modeling import tools as um_tools
    monkeypatch.setattr(um_tools, "get_profile_store", lambda: store)

    _setup_knowledge_stubs(monkeypatch)
    _setup_sympy_stub(monkeypatch)
    _setup_vision_stubs(monkeypatch)
    _setup_web_transport_stubs(monkeypatch)

    return {
        "small_dir": str(small_dir),
        "large_dir": str(large_dir),
        "wide_dir": str(wide_dir),
        "small_txt": str(small_txt),
        "large_txt": str(large_txt),
        "big_bytes_txt": str(big_bytes_txt),
        "small_json": str(small_json),
        "large_json": str(large_json),
        "canvas_small_dir": str(canvas_small),
        "canvas_large_dir": str(canvas_large),
        "canvas_small_file": str(canvas_small / "c.canvas"),
        "canvas_large_file": str(canvas_large / "c.canvas"),
        "img_small": str(img_small),
        "img_large": str(img_large),
        "task_mgr": mgr,
    }


def _prod_kwargs_makers(fx: dict[str, Any]) -> dict[str, tuple[Any, int, int]]:
    """Map every real-handler read-only tool in build_tool_registry to (make_kwargs, small, large)."""
    return {
        "csv_to_json": (lambda n: {"csv_content": "a,b\n" + "\n".join(f"{i},{i+1}" for i in range(n))}, 5, 1000),
        "deterministic_compute": (lambda n: {"expression": f"sum({', '.join(str(i) for i in range(1, n + 1))})"}, 5, 64),
        "fetch_stock_price": (lambda n: {"ticker": "S" * min(n, 20)}, 5, 20),
        "fetch_wikipedia": (lambda n: {"title": "large" if n > 10 else "small", "sentences": n}, 5, 100),
        "get_current_date": (lambda _n: {}, 5, 1000),
        "get_current_time": (lambda _n: {}, 5, 1000),
        "get_time": (lambda n: {"timezone": "UTC" if n < 10 else "America/New_York"}, 5, 100),
        "get_wikipedia_article": (lambda n: {"title": "large" if n > 10 else "small"}, 5, 100),
        "http_get": (lambda n: {"url": "https://example.org/" + ("large" if n > 10 else "small")}, 5, 100),
        "json_query": (lambda n: {"data": {"items": [{"name": f"n{i}"} for i in range(n)]}, "query": "items[*].name"}, 5, 1000),
        "json_to_csv": (lambda n: {"data": [{"a": i, "b": i * 2} for i in range(n)]}, 5, 1000),
        "list_directory": (lambda n: {"path": fx["wide_dir"] if n > 100 else fx["small_dir"]}, 5, 1100),
        "list_files": (lambda n: {"path": fx["large_dir"] if n > 10 else fx["small_dir"]}, 5, 150),
        "read_file": (lambda n: {"path": fx["large_txt"] if n > 10 else fx["small_txt"], "max_lines": n}, 5, 1000),
        "read_json": (lambda n: {"path": fx["large_json"] if n > 10 else fx["small_json"]}, 5, 1000),
        "search_arxiv": (lambda n: {"query": "attention", "max_results": n}, 5, 50),
        "search_books": (lambda n: {"query": "math", "max_results": n}, 5, 40),
        "search_files": (lambda n: {"directory": fx["large_dir"] if n > 10 else fx["small_dir"], "content": "needle", "max_results": n}, 5, 100),
        "search_papers": (lambda n: {"query": "speculative", "max_results": n}, 5, 50),
        "search_wikipedia": (lambda n: {"query": "epyc", "max_results": n}, 5, 50),
        "sql_query": (lambda n: {"query": "SELECT id FROM t", "tables": {"t": [{"id": i} for i in range(n)]}}, 5, 1000),
        "start_service": (lambda n: {"name": f"svc_{n}"}, 5, 100),
        "statistics": (lambda n: {"data": [float(i) for i in range(1, n + 1)]}, 5, 1000),
        "symbolic_solve": (lambda n: {"equation": "x - large" if n > 10 else "x - small"}, 5, 50),
        "task_list": (lambda _n: {}, 5, 1000),
        "translate_text": (lambda n: {"text": "hello " * n, "target_lang": "es"}, 5, 500),
        "user_context": (lambda n: {"question": "prefs", "user_id": "u_large" if n > 10 else "u_small"}, 5, 60),
        "user_profile": (lambda n: {"user_id": "u_large" if n > 10 else "u_small"}, 5, 60),
        "user_search": (lambda n: {"query": "alpha", "user_id": "u_large" if n > 10 else "u_small"}, 5, 60),
        "vision_face_identify": (lambda n: {"image_path": fx["img_large"] if n > 10 else fx["img_small"]}, 5, 50),
        "vision_search": (lambda n: {"query": "cat", "limit": n}, 5, 50),
        "web_search": (lambda n: {"query": "large" if n > 10 else "small", "max_results": n}, 5, 100),
    }


def test_builtin_read_tools_declare_read_only():
    prod = build_tool_registry(Features(tools=True))
    ro = prod.get_read_only_tools()
    for name in ("read_file", "list_files", "read_json", "search_files", "get_time", "deterministic_compute"):
        assert name in ro, f"{name} must be in get_read_only_tools()"


def test_all_prod_real_readonly_tools_pass_probe5_vs_max_batch(monkeypatch, tmp_path):
    fx = _build_fixtures(tmp_path, monkeypatch)
    reg = build_tool_registry(Features(tools=True))
    _grant_all(reg)

    ro_with_handler = sorted(
        name for name in reg.get_read_only_tools() if reg._tools[name].handler is not None
    )
    makers = _prod_kwargs_makers(fx)
    assert set(ro_with_handler) == set(makers), (
        f"Audit coverage mismatch: missing={set(ro_with_handler) - set(makers)}, extra={set(makers) - set(ro_with_handler)}"
    )

    monkeypatch.setenv("ORCHESTRATOR_STRUCTURED_READ_ONLY", "1")
    for name in ro_with_handler:
        mk, small, large = makers[name]
        rep = cm.check_shape_consistency(
            lambda **kw: reg.invoke(name, "frontdoor", **kw),
            mk,
            small=small,
            large=large,
        )
        assert not rep["bare_string"], f"{name} returned bare string: {rep}"
        assert rep["consistent"], f"{name} changed shape between {small} and {large}: {rep}"
        res_small = reg.invoke(name, "frontdoor", **mk(small))
        res_large = reg.invoke(name, "frontdoor", **mk(large))
        assert isinstance(res_small, ToolOutput) and res_small.ok
        assert isinstance(res_large, ToolOutput) and res_large.ok
        assert not isinstance(res_small, str) and not isinstance(res_large, str)


def test_yaml_system_read_file_and_src_tools_readonly_shapes(monkeypatch, tmp_path):
    fx = _build_fixtures(tmp_path, monkeypatch)
    monkeypatch.setenv("ORCHESTRATOR_STRUCTURED_READ_ONLY", "1")

    # 1. Standalone src.tools + canvas_tools registry
    pkg_reg = ToolRegistry()
    register_all_tools(pkg_reg)
    register_canvas_tools(pkg_reg)
    _grant_all(pkg_reg)

    import src.tools.web.fetch as wf
    import src.tools.web.search as ws

    monkeypatch.setattr(ws, "_SEARXNG_DEFAULT", False)
    monkeypatch.setattr(
        ws,
        "safe_execute",
        lambda _fn, q, max_results=5, **_kw: SimpleNamespace(
            success=True,
            elapsed_ms=1.0,
            data=[{"title": f"{q} {i}", "url": f"https://example.org/{i}", "snippet": "s"} for i in range(max_results)],
        ),
    )
    monkeypatch.setattr(ws, "_results_pass_relevance_guard", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        wf,
        "safe_execute",
        lambda _fn, url, max_length=8000, **_kw: SimpleNamespace(
            success=True,
            elapsed_ms=1.0,
            truncated=max_length < 10000 and "large" in url,
            data=("x" * max_length) if "large" in url else "hello",
        ),
    )

    pkg_cases = {
        "read_file": (lambda n: {"file_path": fx["large_txt"] if n > 10 else fx["small_txt"], "limit": n}, 5, 2000),
        "list_dir": (lambda n: {"directory": fx["large_dir"] if n > 10 else fx["small_dir"], "limit": n}, 5, 100),
        "json_parse": (lambda n: {"content": json.dumps({"a": list(range(n))})}, 5, 1000),
        "web_search": (lambda n: {"query": "epyc", "max_results": n}, 5, 50),
        "fetch_docs": (lambda n: {"url": "https://docs.python.org/" + ("large" if n > 10 else "small"), "max_length": 1000}, 5, 50),
        "list_canvases": (lambda n: {"directory": fx["canvas_large_dir"] if n > 10 else fx["canvas_small_dir"]}, 5, 50),
        "import_canvas_edits": (lambda n: {"canvas_path": fx["canvas_large_file"] if n > 10 else fx["canvas_small_file"]}, 5, 50),
    }
    for name, (mk, small, large) in pkg_cases.items():
        assert name in pkg_reg.get_read_only_tools(), f"{name} missing read_only side effect"
        rep = cm.check_shape_consistency(
            lambda **kw: pkg_reg.invoke(name, "frontdoor", **kw),
            mk,
            small=small,
            large=large,
        )
        assert rep["consistent"] and not rep["bare_string"], f"{name}: {rep}"

    # 2. orchestration.tools.system.read_file (YAML handler shadowed by builtin_tools)
    import orchestration.tools.system as sys_tools

    sys_reg = ToolRegistry()
    sys_reg.register_tool(
        Tool(
            name="read_file",
            description="YAML read_file",
            category=ToolCategory.SYSTEM,
            parameters={"path": {"type": "string", "required": True}, "max_bytes": {"type": "integer"}},
            handler=sys_tools.read_file,
            side_effects=[SideEffect.READ_ONLY.value],
        )
    )
    _grant_all(sys_reg)
    rep_sys = cm.check_shape_consistency(
        lambda **kw: sys_reg.invoke("read_file", "frontdoor", **kw),
        lambda n: {"path": fx["big_bytes_txt"] if n > 10 else fx["small_txt"], "max_bytes": 1_000_000},
        small=5,
        large=1_100_000,
    )
    assert rep_sys["consistent"] and not rep_sys["bare_string"]


def test_repl_readonly_loaders_shapes(monkeypatch, tmp_path):
    from src.repl_environment import history_search
    from src.trace import navigation, scoped
    from src.trace.store import Event, ensure_schema, upsert_events

    # Trace navigation (ms_search / ms_expand)
    db = tmp_path / "trace.sqlite"
    conn = ensure_schema(db)
    try:
        upsert_events(
            conn,
            [
                Event(
                    ts_utc=f"2026-10-07T00:{i // 60:02d}:{i % 60:02d}+00:00",
                    source="synthetic",
                    source_path="s.jsonl",
                    source_line=i + 1,
                    session_id="sess-cm3",
                    category="observe",
                    summary=f"needle item {i}",
                    detail_json=json.dumps({"i": i}),
                )
                for i in range(60)
            ],
        )
    finally:
        conn.close()
    nav = SimpleNamespace(
        search_records=lambda text, **f: navigation.search_records(text, db_path=db, **f),
        get_records=lambda ids: navigation.get_records(ids, db_path=db),
    )
    monkeypatch.setattr(scoped, "default_navigation", lambda: nav)
    monkeypatch.setenv("ORCHESTRATOR_TRACE_NAVIGATION_TOOLS", "1")
    monkeypatch.setenv("ORCHESTRATOR_STRUCTURED_READ_ONLY", "1")
    reset_features()

    reg = ToolRegistry()
    reg.set_role_permissions("worker_general", ToolPermissions(allowed_categories=[ToolCategory.DATA]))
    env = REPLEnvironment(
        context="alpha beta gamma",
        tool_registry=reg,
        role="worker_general",
        task_id="sess-cm3",
        config=REPLConfig(timeout_seconds=10),
    )
    assert {"ms_search", "ms_expand"} <= env.tool_registry.get_read_only_tools()
    rep_ms = cm.check_shape_consistency(
        lambda **kw: env._invoke_tool("ms_search", **kw),
        lambda n: {"text": "needle", "limit": n},
        small=5,
        large=50,
    )
    assert rep_ms["consistent"] and not rep_ms["bare_string"]
    all_ids = [r["id"] for r in env._ms_search("needle", limit=50)["records"]]
    rep_me = cm.check_shape_consistency(
        lambda **kw: env._invoke_tool("ms_expand", **kw),
        lambda n: {"event_ids": all_ids[:n]},
        small=5,
        large=50,
    )
    assert rep_me["consistent"] and not rep_me["bare_string"]

    # grep_history
    log_file = env._session_artifact_dir / "verbatim_history.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("Output:\n" + "\n".join(f"needle line {i} " + ("x" * 80) for i in range(80)) + "\n")
    history_search.install(env, SimpleNamespace(history_log_path=str(log_file), task_id="sess-cm3"))
    assert "grep_history" in env.tool_registry.get_read_only_tools()
    rep_gh = cm.check_shape_consistency(
        lambda **kw: env._invoke_tool("grep_history", **kw),
        lambda n: {"pattern": "needle", "page_size": n},
        small=5,
        large=30,
    )
    assert rep_gh["consistent"] and not rep_gh["bare_string"]

    # codemode_tools read-only REPL globals (CM-2 / CM-4 / CM-5)
    monkeypatch.setenv(cm.ENV_SEARCH, "1")
    monkeypatch.setenv(cm.ENV_CLASSIFY, "1")
    monkeypatch.setenv(cm.ENV_HANDLES, "1")
    fake_retr = SimpleNamespace(
        retrieve_for_routing=lambda _ir: [
            SimpleNamespace(memory=SimpleNamespace(context={"role": "frontdoor"}, action="frontdoor"), q_value=0.9),
            SimpleNamespace(memory=SimpleNamespace(context={"role": "worker_general"}, action="worker_general"), q_value=0.5),
        ]
    )
    cm_env = REPLEnvironment(
        context="ctx", tool_registry=reg, role="worker_general", retriever=fake_retr,
        config=REPLConfig(timeout_seconds=10),
    )
    g = cm_env._globals
    g["store"]("k_small", list(range(5)))
    g["store"]("k_large", list(range(1000)))
    assert cm.check_shape_consistency(g["search_tools"], lambda n: {"query": "read", "detail": "brief", "k": n}, 5, 50)["consistent"]
    assert cm.check_shape_consistency(lambda **_kw: g["describe_tool"]("ms_search"), lambda _n: {}, 5, 50)["consistent"]
    assert cm.check_shape_consistency(lambda **_kw: g["handles"](), lambda _n: {}, 5, 50)["consistent"]
    assert cm.check_shape_consistency(lambda k: g["load"](k), lambda n: {"k": "k_large" if n > 10 else "k_small"}, 5, 1000)["consistent"]
    assert cm.check_shape_consistency(g["route_classify"], lambda n: {"items": [f"implement function {i}" for i in range(n)]}, 5, 200)["consistent"]
    assert cm.check_shape_consistency(g["risk_bands"], lambda n: {"items": [f"check value {i}" for i in range(n)]}, 5, 200)["consistent"]
    assert cm.check_shape_consistency(g["q_scores"], lambda n: {"items": [f"route item {i}" for i in range(n)]}, 5, 200)["consistent"]


def test_flag_off_preserves_legacy_bare_returns_unchanged(monkeypatch, tmp_path):
    fx = _build_fixtures(tmp_path, monkeypatch)
    reg = build_tool_registry(Features(tools=True))
    _grant_all(reg)

    csv_str = reg.invoke("json_to_csv", "frontdoor", data=[{"a": 1}])
    assert isinstance(csv_str, str)
    prof = reg.invoke("user_profile", "frontdoor", user_id="u_small")
    assert isinstance(prof, str)
    rf = reg.invoke("read_file", "frontdoor", path=fx["small_txt"])
    assert isinstance(rf, dict) and rf["success"] is True


def test_consumer_tolerance_on_structured_success_and_error_envelopes(monkeypatch, tmp_path):
    """Verify REPL/chat callers tolerate structured success AND error ToolOutput envelopes."""
    from src.api.routes.chat_pipeline.repl_executor import _tools_success
    from src.repl_environment import task_root as tr

    fx = _build_fixtures(tmp_path, monkeypatch)
    reg = build_tool_registry(Features(tools=True))

    @reg.register_handler(
        name="boom_ro",
        description="Read-only tool that raises",
        category=ToolCategory.DATA,
        parameters={"x": {"type": "string", "required": True}},
        side_effects=[SideEffect.READ_ONLY.value],
    )
    def boom_ro(x: str) -> dict:
        raise RuntimeError(f"boom:{x}")

    _grant_all(reg)
    monkeypatch.setenv("ORCHESTRATOR_STRUCTURED_READ_ONLY", "1")

    # 1. Handler exception becomes structured error envelope without raising
    err_env = reg.invoke("boom_ro", "frontdoor", x="42")
    assert isinstance(err_env, ToolOutput)
    assert not err_env.ok and err_env.status == "error" and "boom:42" in err_env.output

    # 2. Absent C++ llama-math-tools handlers become structured error envelopes on invoke
    cpp_err = reg.invoke("matrix_solve", "frontdoor", A=[[1]], b=[1])
    assert isinstance(cpp_err, ToolOutput) and not cpp_err.ok and cpp_err.status == "error"

    # 3. task_root scope denial becomes structured error envelope without raising
    inside = tmp_path / "scoped_ok"
    outside = tmp_path / "scoped_denied"
    inside.mkdir()
    outside.mkdir()
    (inside / "a.txt").write_text("ok")
    (outside / "secret.txt").write_text("secret")
    tr.begin_request_scope(str(inside), "direct")
    try:
        denied_env = reg.invoke("read_file", "frontdoor", path=str(outside / "secret.txt"))
        assert isinstance(denied_env, ToolOutput) and not denied_env.ok and denied_env.status == "error"
    finally:
        tr.clear_request_scope()

    # 4. REPLEnvironment TOOL(), CALL(), and _read_session_file tolerate envelopes
    env = REPLEnvironment(context="ctx", tool_registry=reg, role="frontdoor", config=REPLConfig(timeout_seconds=10))
    res = env.execute(
        f"""
d_ok = json.loads(CALL("get_current_date"))
d_err = json.loads(CALL("boom_ro", x="q"))
t_ok = TOOL("read_file", path={fx["small_txt"]!r})
t_err = TOOL("boom_ro", x="r")
rf = read_file({fx["small_txt"]!r})
print(d_ok["date"], d_err["ok"], d_err["status"], t_ok.ok, t_err.ok, rf.ok)
"""
    )
    assert res.error is None, res.error
    assert "False error True False True" in res.output
    assert any(inv.tool_name == "boom_ro" and inv.success is False for inv in env._invoked_tools)
    assert _tools_success("answer", [], len(env._invoked_tools), env._invoked_tools) is True
    only_err = [inv for inv in env._invoked_tools if inv.tool_name == "boom_ro"]
    assert _tools_success("answer", [], len(only_err), only_err) is False

    # 5. Stub-bound tools (CODEMODE_STUBS=1) unwrap ok and raise ToolCallError cleanly on error envelope
    monkeypatch.setenv("ORCHESTRATOR_CODEMODE_STUBS", "1")
    env_stub = REPLEnvironment(context="ctx", tool_registry=reg, role="frontdoor", config=REPLConfig(timeout_seconds=10))
    ok_stub = env_stub.execute("dt = get_current_date()\nprint(type(dt).__name__, 'date' in dt)")
    assert ok_stub.error is None and "dict True" in ok_stub.output
    err_stub = env_stub.execute("boom_ro(x='fail')")
    assert err_stub.error is not None and "ToolCallError" in err_stub.error

    # 6. CombinedOpsMixin handles ToolOutput success and error envelopes cleanly
    monkeypatch.setenv("REPL_COMBINED_OPS", "1")
    with patch("orchestration.tools.web.web_search", return_value=[{"title": "T", "url": "U", "snippet": "S"}]):
        ws_ok = env._web_search("epyc")
        assert isinstance(json.loads(ws_ok), list)
    reg._tools["web_search"].handler = lambda **_kw: (_ for _ in ()).throw(RuntimeError("net_down"))
    ws_err = env._web_search("epyc")
    assert ws_err.startswith("[ERROR:") and "net_down" in ws_err
    bws_err = env._batch_web_search(["epyc"])
    assert "net_down" in bws_err and "ToolOutput(" not in bws_err
