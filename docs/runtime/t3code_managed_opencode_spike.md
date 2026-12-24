# UFH-T3CODE-MANAGED-OPENCODE-SPIKE-1

**Defer T3 adoption.** The direct OpenCode fake-upstream smoke passed on OpenCode v2.4.2. Neither `t3` nor `t3code` was found on PATH or in the OpenCode npm bin directory. The T3 CLI is a separate install, with npm package and command `t3`. The managed T3 session remains unverified. [T3 CLI installation](https://github.com/pingdotgg/t3code#command-line)

| Check | Observed result |
| --- | --- |
| EPYC request fields | Direct OpenCode and the reference client sent `x_tool_mode=client`, `x_memory=off`, and the same body `x_session_id` throughout each probe session. |
| Tool-call IDs and permission | Both paths returned `call_spike_read` and `call_spike_denied` unchanged in tool history. OpenCode returned `permission.rejected` for the denied fixture read and withheld its contents. The reference reviewer returned a denial on the wire and the forbidden marker was absent. |
| Error propagation | The reference client received the fake HTTP 503 and its JSON error. OpenCode surfaced the synthetic HTTP 400 error message in CLI output. |
| Cancellation | The reference client closed an unfinished SSE response after its first chunk. The fake upstream observed the peer close. OpenCode and T3 session cancellation remain unverified. |
| Compaction | The smoke explicitly supplied `compaction.auto=false` and `compaction.background=false` to OpenCode. A long-context compaction trigger and T3 Labs behavior remain unverified. [T3 OpenCode configuration](https://github.com/pingdotgg/t3code/blob/main/docs/user/providers-opencode.md) |
| Managed Codex | The harness rejects the path before provisioning because T3 managed Codex strips `OPENAI_BASE_URL`. [Stage 2 intake](https://github.com/pestopoppa/epyc-root/blob/75711f2fabb4778d5b300a9a774335924f162d2c/research/deep-dives/intake-20261223-dec23/w0j.md) |

The smoke ran against an in-process fake on an ephemeral loopback port and used a separate ephemeral OpenCode server. A temporary directory held the T3 state, OpenCode HOME and XDG directories, reviewer audit, and detached Git fixture worktree. The Git fixture uses its own object store and worktree metadata. On Linux, Landlock confines writes to the fixture and permits outbound TCP only to the OpenCode server port for the CLI and the fake upstream port for the OpenCode server. Ports 8000, 8070, and 8083 are excluded. The config supplies the EPYC fields through the native OpenCode V2 provider body, so this run validates their wire shape independently of the production session plugin.

Reproduce from the repository root:

```bash
nice -n 19 taskset -c 20-23 /mnt/raid0/llm/epyc-orchestrator/.venv/bin/python -B -m src.runtime.t3code_opencode_spike
```

The next adoption gate is a paired direct-versus-T3-managed OpenCode run using the same offline fixtures, including cancellation from T3 and a compaction-triggering history.
