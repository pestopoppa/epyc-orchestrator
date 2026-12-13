# epyc-orchestrator

## Related Repositories

This repo is part of a multi-repo project:
- **epyc-root** — governance, hooks, agents, handoffs ([pestopoppa/epyc-root](https://github.com/pestopoppa/epyc-root))
- **epyc-inference-research** — benchmarks, research, full model registry ([pestopoppa/epyc-inference-research](https://github.com/pestopoppa/epyc-inference-research))
- **epyc-llama** — custom llama.cpp fork ([pestopoppa/llama.cpp](https://github.com/pestopoppa/llama.cpp)). Its working tree (`/mnt/raid0/llm/llama.cpp`) is the **FROZEN production kernel** (live: `production-consolidated-v13@940a961bf`, b11517, promoted 2026-12-12; sealed & queued for cutover: `production-consolidated-v13.1@b50185a54`, b11518, `-DGGML_IQK_FLASH_ATTENTION=ON -DLLAMA_LLGUIDANCE=ON`; both pushed to pestopoppa/llama.cpp) and carries only upstream agent files — never build, edit, or commit there; all kernel work happens in `llama.cpp-experimental` (epyc-root CLAUDE.md § Experimental Kernel Workflow)

Benchmarks, research docs, agent files, and handoffs live in their respective repos — not here.

> **Path history note**: Documentation and handoffs dated before 2026-02-25 reference
> `/mnt/raid0/llm/claude` (the pre-split monorepo). Those paths are no longer valid.
> This repo's code was extracted from that monorepo.

## Architecture

```
Request:  FastAPI(:8000) → AppState → ChatPipeline → REPL executor (src/repl_environment/: Executor/RestrictedExecutor/StepExecutor) → run_task() → [graph nodes]
Graph:    src/graph/ (pydantic-graph) → 9 node classes (6 main + 3 MindDR) → LLMPrimitives → [model servers]
Memory:   episodic store (SQLite; EpisodicStoreProtocol) → FAISS index → embedder pool (BGE)
Skills:   SkillBank(skills.db+FAISS) → SkillRetriever → prompt injection
Tools:    REPL executor → tool registry (allowed_callers, chain telemetry) → plugin loader
Prompts:  resolve_prompt(name) → orchestration/prompts/{name}.md (hot-swap) → fallback constant
Sessions: /chat(session_id) → latest Checkpoint restore → cross-request variable continuity
```

## Code Style

- Python 3.11+, formatted with `ruff`
- All filesystem paths via `get_config()` from `src/config/` — never hardcode paths
- Lazy imports for heavy dependencies (faiss, sklearn, etc.)
- Configuration hierarchy: env vars → .env → pydantic-settings defaults
- Registry access via `src/registry/registry_loader.py` (back-compat shim at `src/registry_loader.py`) — typed helpers for roles, timeouts, escalation

## Key Patterns

- **TaskIR**: Intermediate representation emitted by front door, validated against `orchestration/task_ir.schema.json`
- **Escalation**: Graph nodes use EscalationPolicy rules. 1st fail → retry, 2nd → escalate tier, 3rd → architect
- **Mock mode**: `ORCHESTRATOR_MOCK_MODE=1` skips model init, returns synthetic responses. All tests use mock mode.
- **Registry modes**: `ORCHESTRATOR_REGISTRY_MODE=lean` for minimal config, `full` for complete model paths

## Testing

```bash
pytest tests/ -n 8    # Safe parallel default
pytest tests/ -v      # Verbose single-threaded
make gates            # Full verification pipeline
```

Do NOT use `pytest -n auto` — it spawns too many workers and exhausts memory.

## Verification

Run `make gates` after any changes. This runs:
1. Schema validation (`validate_ir.py`)
2. Shell lint (`shellcheck`)
3. Format check (`ruff format --check`)
4. Lint (`ruff check`)
5. NextPlaid reindex (`nextplaid-reindex`; plus conditional `integration-sanity`)

## Operator Decision Requests

Escalations are decision packages (options + tradeoffs + recommendation + default), never open-ended questions. Canonical contract: `/mnt/raid0/llm/epyc-root/agents/shared/OPERATING_CONSTRAINTS.md` → *Operator Decision Requests*.

## Directory Layout

| Directory | Purpose |
|-----------|---------|
| `src/` | Core application code |
| `src/api/` | FastAPI routes, pipeline stages |
| `src/config/` | pydantic-settings configuration |
| `src/graph/` | pydantic-graph node definitions |
| `src/repl_environment/` | REPL executor, tool plugins |
| `src/vision/` | Vision pipeline |
| `orchestration/` | Runtime config (registry, prompts, tools, schemas) |
| `tests/` | Test suite (mock mode) |
| `scripts/server/` | Server management |

<!-- gitnexus:start -->
<!-- gitnexus:keep -->
# GitNexus — Code Intelligence

Indexed as **epyc-orchestrator** (45416 symbols, 79641 relationships, 300 execution flows). Use the `gitnexus` CLI; `gitnexus-*` skills auto-surface in the Skill tool.

**Re-index when stale:** `scripts/gitnexus-analyze.sh` — NOT bare `gitnexus analyze` (re-installs skills into a nested subdir).

## Required before editing

- Run `gitnexus impact <symbol> --direction upstream`. Report blast radius + risk to the user. STOP and warn if HIGH or CRITICAL.
- Run `gitnexus status` once per session; re-analyze via wrapper if stale.

## Required for renames / refactors

- Run `gitnexus context <symbol>` to enumerate every caller/file BEFORE editing. Find-and-replace alone is unsafe.
- See the `gitnexus-refactoring` skill for the full workflow.

## Skills (invoke via Skill tool)

`gitnexus-exploring` · `gitnexus-impact-analysis` · `gitnexus-debugging` · `gitnexus-refactoring` · `gitnexus-guide` · `gitnexus-cli`

## Additional CLI

`gitnexus query <concept>` (execution flows) · `gitnexus cypher <query>` (graph) · `gitnexus wiki` (docs)
<!-- gitnexus:end -->
