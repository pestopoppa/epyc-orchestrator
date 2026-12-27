"""HS-19d: stage 2 "Scheduled" dispatch (gate -> plan -> size -> select -> aggregate).

Design: docs/design/hs19-stage2-dispatch-20260927.md. Every live entry point is behind a
default-off feature flag (``dispatch_scheduler``, ``dispatch_gate_shadow``, ``dispatch_plan``,
``dispatch_scout``); this package has no import-time side effects.
"""
