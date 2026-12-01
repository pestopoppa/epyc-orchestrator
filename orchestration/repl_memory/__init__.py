"""
REPL Memory: MemRL-inspired episodic memory for orchestration learning.

This module implements non-parametric reinforcement learning on episodic memory,
enabling the orchestration system to improve task routing, escalation decisions,
and exploration strategies through runtime learning without modifying model weights.

Architecture:
    - EpisodicStore: SQLite + FAISS embeddings for persistent memory
    - GraphEnhancedStore: Wrapper with failure/hypothesis graph integration
    - FailureGraph: Kuzu-backed graph for failure patterns and mitigations
    - HypothesisGraph: Kuzu-backed graph for action-task confidence tracking
    - TaskEmbedder: Embeds TaskIR for semantic retrieval
    - TwoPhaseRetriever: Semantic filtering + Q-value ranking
    - GraphEnhancedRetriever: Extended retriever with graph-based scoring
    - ProgressLogger: Lightweight structured logging for all tiers
    - QScorer: Async agent that updates Q-values from progress logs

Based on: MemRL (arXiv:2601.03192) - Zhang et al. 2025
Enhanced with: Graphiti-inspired failure anti-memory and hypothesis tracking
              SkillRL-inspired experience distillation (arXiv:2602.08234, Xia et al. 2026)
"""

from __future__ import annotations

from .episodic_store import EpisodicStore, MemoryEntry, GraphEnhancedStore, extract_symptoms
from .embedder import TaskEmbedder
from .retriever import TwoPhaseRetriever, GraphEnhancedRetriever, RetrievalConfig, RetrievalResult
from .progress_logger import ProgressLogger, ProgressEntry
from .q_scorer import QScorer
from .q_reward import (
    CONSULT_REWARD_ACTION_TYPE,
    compute_consult_reward,
    consult_reward_head_enabled,
)
from .progress_logger import ProgressReader

# Replay evaluation harness (optional — all deps are local)
try:
    from .replay import (
        Trajectory,
        TrajectoryExtractor,
        ReplayEngine,
        ReplayMetrics,
        DesignCandidate,
        DesignArchive,
        WarmStartProtocol,
        MetaAgentWorkflow,
    )
    _REPLAY_AVAILABLE = True
except ImportError:
    _REPLAY_AVAILABLE = False

# SkillBank: experience distillation layer (optional — separate from episodic store)
try:
    from .skill_bank import Skill, SkillBank
    from .skill_retriever import SkillRetriever, SkillRetrievalConfig, SkillRetrievalResult
    _SKILLBANK_AVAILABLE = True
except ImportError:
    _SKILLBANK_AVAILABLE = False
    Skill = None
    SkillBank = None
    SkillRetriever = None

# Strategy store: retrievable strategy memory for AutoPilot species
try:
    from .strategy_store import StrategyStore, StrategyEntry
    _STRATEGY_STORE_AVAILABLE = True
except ImportError:
    _STRATEGY_STORE_AVAILABLE = False
    StrategyStore = None
    StrategyEntry = None

# Routing classifier (offline-trained MLP for fast routing decisions)
try:
    from .routing_classifier import RoutingClassifier
    _ROUTING_CLASSIFIER_AVAILABLE = True
except ImportError:
    _ROUTING_CLASSIFIER_AVAILABLE = False
    RoutingClassifier = None

# Venn rank-16 BilinearHead (advisory-only offline outcome compiler; default-off flag)
try:
    from .venn_bilinear_head import (
        BilinearHead,
        CalibrationGateResult,
        CompiledVennOutcomeHead,
        SecurityCallerRefusedError,
        VennAdvisoryScore,
        compile_venn_bilinear_head,
        debiased_ece,
        debiased_ece_interval,
        score_with_venn_flag,
        validate_advisory_caller,
    )
    _VENN_BILINEAR_HEAD_AVAILABLE = True
except ImportError:
    _VENN_BILINEAR_HEAD_AVAILABLE = False
    BilinearHead = None
    CalibrationGateResult = None
    CompiledVennOutcomeHead = None
    SecurityCallerRefusedError = None
    VennAdvisoryScore = None
    compile_venn_bilinear_head = None
    debiased_ece = None
    debiased_ece_interval = None
    score_with_venn_flag = None
    validate_advisory_caller = None

# DAR-4 descriptor-conditioned bilinear predictor (default-off flag)
try:
    from .bilinear_predictor import (
        BilinearDescriptorPredictor,
        ModelDescriptorFeatures,
        build_model_descriptor_vector,
        build_prompt_vector,
        load_compiled_model_descriptors,
    )
    _DAR4_BILINEAR_AVAILABLE = True
except ImportError:
    _DAR4_BILINEAR_AVAILABLE = False
    BilinearDescriptorPredictor = None
    ModelDescriptorFeatures = None
    build_model_descriptor_vector = None
    build_prompt_vector = None
    load_compiled_model_descriptors = None

# Graph modules are optional (require kuzu)
try:
    from .failure_graph import FailureGraph, FailureMode, Symptom, Mitigation
    from .hypothesis_graph import HypothesisGraph, Hypothesis, Evidence
    _GRAPHS_AVAILABLE = True
except ImportError:
    _GRAPHS_AVAILABLE = False
    FailureGraph = None
    HypothesisGraph = None

__all__ = [
    # Core memory
    "EpisodicStore",
    "MemoryEntry",
    "GraphEnhancedStore",
    "extract_symptoms",
    # Embedding
    "TaskEmbedder",
    # Retrieval
    "TwoPhaseRetriever",
    "GraphEnhancedRetriever",
    "RetrievalConfig",
    "RetrievalResult",
    # Logging
    "ProgressLogger",
    "ProgressEntry",
    # Q-learning
    "QScorer",
    "CONSULT_REWARD_ACTION_TYPE",
    "compute_consult_reward",
    "consult_reward_head_enabled",
    "ProgressReader",
    # Replay harness
    "Trajectory",
    "TrajectoryExtractor",
    "ReplayEngine",
    "ReplayMetrics",
    "DesignCandidate",
    "DesignArchive",
    "WarmStartProtocol",
    "MetaAgentWorkflow",
    # SkillBank (optional)
    "Skill",
    "SkillBank",
    "SkillRetriever",
    "SkillRetrievalConfig",
    "SkillRetrievalResult",
    # Strategy store (optional)
    "StrategyStore",
    "StrategyEntry",
    # Routing classifier (optional)
    "RoutingClassifier",
    # Venn rank-16 BilinearHead (advisory-only, default-off flag)
    "BilinearHead",
    "CalibrationGateResult",
    "CompiledVennOutcomeHead",
    "SecurityCallerRefusedError",
    "VennAdvisoryScore",
    "compile_venn_bilinear_head",
    "debiased_ece",
    "debiased_ece_interval",
    "score_with_venn_flag",
    "validate_advisory_caller",
    # DAR-4 descriptor-conditioned bilinear predictor (optional, default-off flag)
    "BilinearDescriptorPredictor",
    "ModelDescriptorFeatures",
    "build_model_descriptor_vector",
    "build_prompt_vector",
    "load_compiled_model_descriptors",
    # Graphs (optional)
    "FailureGraph",
    "FailureMode",
    "Symptom",
    "Mitigation",
    "HypothesisGraph",
    "Hypothesis",
    "Evidence",
]
