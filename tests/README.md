# Test suite guide

## Run
- `make test` (= `python -m pytest tests/unit -q` then `tests/integration -q`).
- Parallel: `pytest tests -n 4` (never `-n auto`; max safe workers is 8, see `tests/conftest.py`).

## Hermetic harness
Root `tests/conftest.py` (and `tests/unit/conftest.py`) set session-scoped env/fixtures so tests
never write to production state: progress log dir, trace DB, runtime flags, KB-RAG telemetry,
serving-calls log, GPU window, context limits, long-prefill lease, inference tap, KV-slot IO and
inference lock. Each exists because of a past production leak; see the fixture docstring for the
incident. Opt-outs are the `real_*` fixtures.

## Markers
| Marker | Meaning |
|---|---|
| `integration` | integration test |
| `heavy` | loads models, needs memory |
| `real_mode` | needs real inference servers |
| `requires_server` | needs a live llama-server (`--run-server`) |
| `requires_live_models` | needs live orchestrator models |
| `requires_materialized_trace` | reads host trace data |
| `host_paths(path)` | needs specific host filesystem paths; skipped off-host |
| `perf_benchmark` | timing-sensitive benchmark |

## Rules
- Use `tmp_path`; no fixed directories under `/mnt/raid0/llm/tmp`.
- No `sys.path` edits in tests; import from `src.` / `scripts.`.
- No bare `MagicMock` for config/features; use real objects or `spec=`.
- No source-text assertions (`inspect.getsource`, `read_text` on production files); test behavior.
- Import private names only from the defining module, never via facade re-exports.
- Shared doubles live in `tests/support/` (`images`, `roles`) and `tests/unit/autopilot_factories.py`
  (`make_eval_result`, `make_journal_entry`, `FakeTower`, `FakeJournal`). Do not import from other `test_*` modules.

## CI
CI runs the same `make test` target in mock mode (`ORCHESTRATOR_MOCK_MODE=true`); the RAM guard is skipped there.
