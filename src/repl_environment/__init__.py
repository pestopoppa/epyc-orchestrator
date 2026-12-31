"""Sandboxed Python REPL with context-as-variable pattern.

Package providing the REPLEnvironment class and supporting types.
Split into focused modules for maintainability:
- types: Data types, exceptions, constants
- security: AST-based code validation
- file_tools: File I/O, grep, shell, archive tools
- document_tools: OCR, figure analysis
- routing: Delegation, escalation, episodic memory
- procedure_tools: Self-management procedures, benchmarks, gates
- context: Context chunking, FINAL signals, LLM wrappers, tool dispatch
- state: State inspection, checkpoint/restore, exploration tracking
- environment: REPLEnvironment class, factory function
"""

from src.repl_environment.types import (
    TOOL_OUTPUT_START,
    TOOL_OUTPUT_END,
    wrap_tool_output,
    neutralise_tool_markers,
    REPLError,
    REPLTimeout,
    REPLSecurityError,
    FinalSignal,
    ExplorationEvent,
    ExplorationLog,
    REPLConfig,
    ExecutionResult,
    EgressChannelSpec,
    KERNEL_EGRESS_CHANNELS,
    bound_egress_channel,
    get_egress_channel_spec,
)
from src.repl_environment.state import (
    capture_variable_shape,
    format_bounded_preview,
)
from src.repl_environment.security import ASTSecurityVisitor
from src.repl_environment.environment import (
    REPLEnvironment,
    create_repl_environment,
    _RestrictedREPLEnvironment,  # noqa: F401 — internal, used by create_repl_environment
)

__all__ = [
    # Types and constants
    "TOOL_OUTPUT_START",
    "TOOL_OUTPUT_END",
    "wrap_tool_output",
    "neutralise_tool_markers",
    "REPLError",
    "REPLTimeout",
    "REPLSecurityError",
    "FinalSignal",
    "ExplorationEvent",
    "ExplorationLog",
    "REPLConfig",
    "ExecutionResult",
    "EgressChannelSpec",
    "KERNEL_EGRESS_CHANNELS",
    "bound_egress_channel",
    "get_egress_channel_spec",
    # Shape & bounded preview (D-h)
    "capture_variable_shape",
    "format_bounded_preview",
    # Security
    "ASTSecurityVisitor",
    # Core classes
    "REPLEnvironment",
    "create_repl_environment",
]

from src.repl_environment.conjugacy_boundary import (
    BranchPointReplayExecutor as BranchPointReplayExecutor,
    ConjugacyCheckpointEnvelope as ConjugacyCheckpointEnvelope,
    HostConsumption as HostConsumption,
    ImmutableHostControls as ImmutableHostControls,
    audit_sandbox_boundary as audit_sandbox_boundary,
)
