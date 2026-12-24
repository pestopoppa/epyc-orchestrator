# Manifest-derived egress for air-gapped agent tasks

## Manifest contract

Pier (intake-4551, expanded from DeepSWE intake-4518) gives air-gapped agents
limited egress for installation and inference. For this runtime, the task
manifest is the sole source of egress grants. The trusted launcher loads the
selected manifest before it starts any task or agent code and can inspect the
validated origin plan with `parse_pier_allowlist`.

```toml
allow_internet = false

[pier_allowlist]
enabled = true
outbound_urls = ["http://llm-gateway.internal:8074/v1"]
```

- An absent table or disabled empty table returns an empty tuple. An enabled
  table requires the literal boolean `allow_internet = false` and at least one
  URL. A malformed table or endpoint raises `ValueError` before launch.
- Each entry grants one exact HTTP(S) scheme, host, and effective port. Paths
  in base URLs are accepted, and the grant covers the whole origin. The parser
  normalizes host casing, IP spelling and default ports and deduplicates entries.
  DNS lookup and network changes are outside the parser.
- Use ASCII DNS names, canonical IPv4, or bracketed IPv6. Wildcards, ambiguous
  numeric hosts, IPv6 zone IDs, userinfo, query strings, and fragments are
  rejected. The launcher may validate an agent's configured base URL against
  the resulting origin set. Agent configs, environment variables, task output,
  redirects, and install scripts confer no grants.

## Enforcement design

The current deliverable is an opt-in parser. Bubblewrap still uses its existing
network namespace and fail-closed policy. A future backend must refuse an
enabled plan if it cannot apply isolation and the full plan before execution.

Keep the sandbox in its own network namespace. A trusted host-side broker reachable
through a dedicated sandbox transport should enforce the manifest origin set.
Block direct network connections and DNS from the sandbox, and permit brokered
HTTP(S) requests only after validating their destination against the plan. For
HTTPS, enforce the destination and port at connection time and require TLS
certificate verification for the declared host. Block generic tunneling and
forwarding. A loopback service on the host needs an explicit broker route with
the same origin checks.

Resolve exact names through a trusted resolver outside the sandbox with search
domains disabled. Bind each connection to the validated address and port, with
explicit handling of local/private routes
for declared internal model endpoints. Apply validation again on reconnect or
redirect. The broker owns upstream credentials. Record the manifest identity,
canonical grants, backend, and denied decisions without recording secrets.
Prebake agent dependencies where practical. Any online install phase needs its
own explicit manifest grants and must close before a task starts.

Before enabling a backend, run a deterministic DeepSWE smoke with the local
model endpoint, then verify allowed traffic and denials for alternate hosts and
ports, direct sockets and DNS, and redirects. A broker setup failure must prevent
task launch.

[Pier agent runtime configuration](https://github.com/datacurve-ai/pier)
