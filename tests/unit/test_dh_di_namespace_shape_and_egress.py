"""Unit tests for D-h (namespace shape capture & bounded preview) and
D-i (canonical kernel-to-context egress channels & opt-in final-expr render).
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.features import Features, reset_features, set_features
from src.repl_environment import (
    KERNEL_EGRESS_CHANNELS,
    REPLConfig,
    REPLEnvironment,
    TOOL_OUTPUT_END,
    TOOL_OUTPUT_START,
    bound_egress_channel,
    capture_variable_shape,
    format_bounded_preview,
)
from src.repl_environment.egress import get_egress_channel_spec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BATCH50_PATH = _REPO_ROOT / "tests" / "fixtures" / "repl_preview" / "batch50.json"


@pytest.fixture(autouse=True)
def _clean_features():
    reset_features()
    yield
    reset_features()


# ---------------------------------------------------------------------------
# D-h: Shape capture across picklable, array-like, generator, un-picklable
# ---------------------------------------------------------------------------


class TestCaptureVariableShape:
    def test_containers_and_strings(self):
        s_list = capture_variable_shape([1, 2, 3, 4])
        assert s_list["type"] == "list"
        assert s_list["len"] == 4
        assert s_list["shape"] is None
        assert s_list["ndim"] is None
        assert s_list["dtype"] is None
        assert s_list["keys_count"] is None
        assert s_list["picklable"] is True
        assert "len=4" in s_list["size_summary"]

        s_dict = capture_variable_shape({"a": 1, "b": 2, "c": 3})
        assert s_dict["type"] == "dict"
        assert s_dict["len"] == 3
        assert s_dict["keys_count"] == 3
        assert s_dict["picklable"] is True
        assert "keys=3" in s_dict["size_summary"]

        s_set = capture_variable_shape({10, 20})
        assert s_set["type"] == "set"
        assert s_set["len"] == 2
        assert s_set["picklable"] is True

        s_str = capture_variable_shape("hello world")
        assert s_str["type"] == "str"
        assert s_str["len"] == 11
        assert s_str["picklable"] is True

    def test_numpy_and_array_like_shapes(self):
        arr = np.zeros((3, 4), dtype=np.float64)
        s_arr = capture_variable_shape(arr)
        assert s_arr["type"] == "ndarray"
        assert s_arr["len"] == 3
        assert s_arr["shape"] == [3, 4]
        assert s_arr["ndim"] == 2
        assert s_arr["dtype"] == "float64"
        assert s_arr["keys_count"] is None
        assert s_arr["picklable"] is True
        assert "shape=(3, 4)" in s_arr["size_summary"]

        # Array-like custom object with shape/ndim/dtype
        tensor_like = SimpleNamespace(shape=(2, 5, 8), ndim=3, dtype="bfloat16")
        s_like = capture_variable_shape(tensor_like)
        assert s_like["type"] == "SimpleNamespace"
        assert s_like["shape"] == [2, 5, 8]
        assert s_like["ndim"] == 3
        assert s_like["dtype"] == "bfloat16"
        assert "shape=(2, 5, 8)" in s_like["size_summary"]

    def test_generator_is_not_consumed_and_does_not_lie(self):
        gen = (i * 2 for i in range(5))
        s_gen = capture_variable_shape(gen)
        assert s_gen["type"] == "generator"
        assert s_gen["len"] is None
        assert s_gen["picklable"] is False
        assert "unknown" in s_gen["size_summary"].lower()
        # Crucial: inspecting shape must NOT drain the generator
        assert list(gen) == [0, 2, 4, 6, 8]

    def test_unpicklable_objects_locks_files_closures(self, tmp_path):
        lock = threading.Lock()
        s_lock = capture_variable_shape(lock)
        assert s_lock["picklable"] is False
        assert s_lock["len"] is None
        assert "len=" not in s_lock["size_summary"]

        sample_file = tmp_path / "open_handle.txt"
        sample_file.write_text("line1\nline2\n")
        with sample_file.open("r", encoding="utf-8") as fh:
            s_fh = capture_variable_shape(fh)
            assert s_fh["type"] == "TextIOWrapper"
            assert s_fh["picklable"] is False
            assert s_fh["len"] is None
            assert "unknown" in s_fh["size_summary"].lower()

        secret = 7
        closure = lambda x: x + secret  # noqa: E731
        s_fn = capture_variable_shape(closure)
        assert s_fn["type"] == "function"
        assert s_fn["picklable"] is False
        assert s_fn["len"] is None
        assert "callable" in s_fn["size_summary"].lower()

    def test_checkpoint_lineage_and_namespace_shapes_include_unpicklables(self, tmp_path):
        env = REPLEnvironment("ctx", config=REPLConfig())
        sample_file = tmp_path / "data.txt"
        sample_file.write_text("abc")
        fh = sample_file.open("r", encoding="utf-8")
        try:
            env._globals["items"] = [1, 2, 3, 4, 5]
            env._globals["my_lock"] = threading.Lock()
            env._globals["my_file"] = fh
            env._globals["my_gen"] = (x for x in range(4))
            env._globals["my_fn"] = lambda v: v + 1

            shapes = env.get_namespace_shapes()
            assert shapes["items"]["len"] == 5
            assert shapes["items"]["picklable"] is True
            assert shapes["my_lock"]["picklable"] is False
            assert shapes["my_file"]["picklable"] is False
            assert shapes["my_gen"]["picklable"] is False
            assert shapes["my_fn"]["picklable"] is False

            cp = env.checkpoint()
            # Must stay JSON-serializable despite un-picklable globals
            json.dumps(cp)

            lineage = cp["variable_lineage"]
            assert lineage["items"]["shape"]["len"] == 5
            for unpicklable_name in ("my_lock", "my_file", "my_gen", "my_fn"):
                assert unpicklable_name in cp["skipped_user_globals"]
                assert unpicklable_name in lineage
                assert lineage[unpicklable_name]["tier"] == "skipped"
                assert lineage[unpicklable_name]["shape"]["picklable"] is False
                assert "skip_reason" in lineage[unpicklable_name]
        finally:
            fh.close()


# ---------------------------------------------------------------------------
# D-h: Bounded-preview grammar & batch50.json verification
# ---------------------------------------------------------------------------


class TestBoundedPreviewGrammar:
    def test_batch50_fixture_matches_bounded_k3_and_surfaces_tail_returns(self):
        assert _BATCH50_PATH.is_file(), f"Missing fixture {_BATCH50_PATH}"
        fx = json.loads(_BATCH50_PATH.read_text(encoding="utf-8"))
        batch = fx["batch"]

        rendered = format_bounded_preview("batch", batch, k=3)
        assert "len=50" in rendered
        assert "first 3:" in rendered
        assert "last 3:" in rendered
        assert "ord-000" in rendered
        assert "ord-048" in rendered
        assert "'tag': 'R'" in rendered
        # Exact parity with D-RI-PREVIEW-1 fixture's bounded_k3 contract
        assert f"  {rendered}" == fx["renderings"]["bounded_k3"]

    def test_get_state_respects_repl_bounded_preview_flag(self):
        fx = json.loads(_BATCH50_PATH.read_text(encoding="utf-8"))
        batch = fx["batch"]

        env = REPLEnvironment("ctx", config=REPLConfig())
        env._globals["batch"] = batch
        env._globals["my_lock"] = threading.Lock()

        # Default flag OFF -> legacy rendering preserved (no len=50)
        legacy_state = env.get_state()
        assert "batch (list) =" in legacy_state
        assert "len=50" not in legacy_state

        # Flag ON -> bounded_k3 grammar + true length + tail tag 'R' + unpicklable lock
        set_features(Features(repl_bounded_preview=True))
        bounded_state = env.get_state()
        assert fx["renderings"]["bounded_k3"] in bounded_state
        assert "len=50" in bounded_state
        assert "ord-048" in bounded_state
        assert "my_lock = lock(" in bounded_state
        assert "picklable=False" in bounded_state

    def test_format_bounded_preview_variants(self):
        # Empty & short sequence
        assert "len=0" in format_bounded_preview("empty_l", [])
        assert "len=4" in format_bounded_preview("short_l", [1, 2, 3, 4])

        # Large dict, set, str, ndarray, and generator (non-consuming)
        big_dict = {f"k{i}": i for i in range(20)}
        d_prev = format_bounded_preview("d", big_dict, k=3)
        assert "len=20" in d_prev and "first 3:" in d_prev and "last 3:" in d_prev

        big_set = set(range(20))
        s_prev = format_bounded_preview("s", big_set, k=3)
        assert "len=20" in s_prev and "first 3:" in s_prev and "last 3:" in s_prev

        big_str = "a" * 60 + "z" * 60
        str_prev = format_bounded_preview("txt", big_str, k=3)
        assert "len=120" in str_prev and "aaaa" in str_prev and "zzzz" in str_prev

        arr = np.arange(30).reshape(10, 3)
        arr_prev = format_bounded_preview("arr", arr, k=3)
        assert "shape=(10, 3)" in arr_prev and "len=10" in arr_prev and "dtype=" in arr_prev

        gen = (i for i in range(5))
        g_prev = format_bounded_preview("g", gen, k=3)
        assert "len=unknown" in g_prev and "picklable=False" in g_prev
        assert list(gen) == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# D-i: Canonical KERNEL_EGRESS_CHANNELS & opt-in final-expression rendering
# ---------------------------------------------------------------------------


class TestKernelEgressChannelsAndOptInFinalExpr:
    def test_all_seven_channels_registered_and_bounded_under_overshoot(self):
        expected_channels = {
            "stdout",
            "stderr",
            "final_expr_repr",
            "traceback",
            "state_summary",
            "tool_output",
            "artifact_summary",
        }
        assert expected_channels <= set(KERNEL_EGRESS_CHANNELS)
        assert KERNEL_EGRESS_CHANNELS["final_expr_repr"].opt_in_required is True
        assert get_egress_channel_spec("exception").name == "traceback"

        for name, spec in KERNEL_EGRESS_CHANNELS.items():
            assert spec.max_chars > 0
            assert spec.max_bytes >= spec.max_chars
            # ASCII overshoot
            big_ascii = "X" * (spec.max_chars + 5000)
            out_ascii, truncated = bound_egress_channel(name, big_ascii)
            assert truncated is True
            assert len(out_ascii) <= spec.max_chars
            assert len(out_ascii.encode("utf-8")) <= spec.max_bytes
            assert name in out_ascii

            # Multi-byte UTF-8 overshoot (4 bytes/char)
            big_utf8 = "\U0001f680" * (spec.max_bytes // 2)
            out_utf8, truncated_u = bound_egress_channel(name, big_utf8)
            assert truncated_u is True
            assert len(out_utf8) <= spec.max_chars
            assert len(out_utf8.encode("utf-8")) <= spec.max_bytes

            # Small input passes untouched
            small, not_trunc = bound_egress_channel(name, "ok")
            assert small == "ok"
            assert not_trunc is False

    def test_final_expr_auto_render_is_opt_in(self):
        # Default (flags off): trailing expression is NOT auto-rendered
        env = REPLEnvironment("ctx", config=REPLConfig())
        res_default = env.execute("x = 40 + 2\nx")
        assert res_default.output == ""
        assert res_default.error is None

        # Explicit egress bounds ON without opt-in: still suppressed
        set_features(Features(repl_explicit_egress_bounds=True, opt_in_final_expr_render=False))
        res_bounded_no_opt = env.execute("y = 20 + 22\ny")
        assert res_bounded_no_opt.output == ""
        assert res_bounded_no_opt.error is None

        # Per-call opt-in: renders trailing expression and bounds overshoot
        res_opted_in = env.execute("z = 100 + 23\nz", render_final_expr=True)
        assert res_opted_in.output == "123"
        assert res_opted_in.error is None

        res_overshoot_expr = env.execute("'A' * 10000", render_final_expr=True)
        cap = KERNEL_EGRESS_CHANNELS["final_expr_repr"].max_chars
        assert len(res_overshoot_expr.output) <= cap
        assert "final_expr_repr" in res_overshoot_expr.output

        # Print returns None -> does not double-render "None"
        res_print_only = env.execute("print('hello')", render_final_expr=True)
        assert res_print_only.output == "hello\n"

        # Feature-flag opt-in: auto-renders unless explicitly suppressed per call
        set_features(Features(repl_explicit_egress_bounds=True, opt_in_final_expr_render=True))
        assert env.execute("7 * 6").output == "42"
        assert env.execute("7 * 6", render_final_expr=False).output == ""

    def test_repl_execution_channels_strictly_bounded_when_enabled(self):
        set_features(Features(repl_explicit_egress_bounds=True))
        # Use a large config.output_cap so we directly test channel caps (not spill)
        env = REPLEnvironment("ctx", config=REPLConfig(output_cap=100_000))

        # 1. stdout overshoot (normal, FinalSignal, Exception)
        res_out = env.execute("print('S' * 25000)")
        assert res_out.error is None
        assert len(res_out.output) <= KERNEL_EGRESS_CHANNELS["stdout"].max_chars
        assert "channel 'stdout'" in res_out.output

        res_final_stdout = env.execute("print('F' * 25000); FINAL('done')")
        assert res_final_stdout.is_final is True
        assert len(res_final_stdout.output) <= KERNEL_EGRESS_CHANNELS["stdout"].max_chars
        assert "channel 'stdout'" in res_final_stdout.output

        # 2. stderr overshoot
        env._globals["write_stderr"] = lambda s: sys.stderr.write(s)
        res_err_stream = env.execute("write_stderr('E' * 15000)")
        assert res_err_stream.error is None
        assert "[STDERR]\n" in res_err_stream.output
        stderr_body = res_err_stream.output.split("[STDERR]\n", 1)[1]
        assert len(stderr_body) <= KERNEL_EGRESS_CHANNELS["stderr"].max_chars
        assert "channel 'stderr'" in stderr_body

        # 3. traceback/exception overshoot (RuntimeError + SyntaxError + SecurityError)
        res_exc = env.execute("print('P' * 20000); raise RuntimeError('R' * 10000)")
        assert res_exc.error is not None
        assert len(res_exc.output) <= KERNEL_EGRESS_CHANNELS["stdout"].max_chars
        assert len(res_exc.error) <= KERNEL_EGRESS_CHANNELS["traceback"].max_chars
        assert "channel 'traceback'" in res_exc.error

        res_syn = env.execute("x = '" + "Q" * 10000)
        assert res_syn.error is not None
        assert len(res_syn.error) <= KERNEL_EGRESS_CHANNELS["traceback"].max_chars

        # 4. tool_output overshoot (wrapped delimiter preserved inside cap + deferred mode)
        wrapped = env._maybe_wrap_tool_output("T" * 20000)
        assert wrapped.startswith(TOOL_OUTPUT_START)
        assert wrapped.endswith(TOOL_OUTPUT_END)
        assert len(wrapped) <= KERNEL_EGRESS_CHANNELS["tool_output"].max_chars
        assert "channel 'tool_output'" in wrapped

        env._deferred_tool_results = True
        deferred_out = env._maybe_wrap_tool_output("D" * 20000)
        assert len(deferred_out) <= KERNEL_EGRESS_CHANNELS["tool_output"].max_chars
        assert "channel 'tool_output'" in deferred_out
        env._deferred_tool_results = False

        # 5. artifact_summary & state_summary overshoot in get_state()
        for i in range(60):
            env.artifacts[f"art_{i:02d}"] = "A" * 200
        for i in range(20):
            env._globals[f"var_{i:02d}"] = "V" * 1000
        state_str = env.get_state()
        assert len(state_str) <= KERNEL_EGRESS_CHANNELS["state_summary"].max_chars
        # Check artifact_summary cap specifically with huge artifacts and no user vars
        env_art = REPLEnvironment("ctx", config=REPLConfig())
        for i in range(60):
            env_art.artifacts[f"a{i:02d}"] = "Z" * 150
        art_state = env_art.get_state()
        assert "channel 'artifact_summary'" in art_state
        # Artifact section itself is bounded by artifact_summary.max_chars
        assert len(art_state) <= (
            len("context: str (3 chars)\nartifacts: ...\n")
            + len(repr(list(env_art.artifacts.keys())))
            + KERNEL_EGRESS_CHANNELS["artifact_summary"].max_chars
            + 32
        )

    def test_structured_mode_channels_bounded_when_enabled(self):
        set_features(Features(repl_explicit_egress_bounds=True))
        env = REPLEnvironment("ctx", config=REPLConfig(), structured_mode=True)

        res = env.execute("print('M' * 20000)")
        assert res.error is None
        assert len(res.output) <= KERNEL_EGRESS_CHANNELS["tool_output"].max_chars
        assert "channel 'tool_output'" in res.output
