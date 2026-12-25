"""Routing model bootstrap helpers for MemRL initialization."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RoutingModelBundle:
    """Optional routing models loaded at API startup or MemRL lazy init."""

    graph_router: Any | None = None
    routing_graph: Any | None = None
    routing_classifier: Any | None = None
    frontdoor_verifier: Any | None = None
    bilinear_predictor: Any | None = None
    venn_bilinear_head: Any | None = None
    moer_shadow_scorer: Any | None = None

    def hybrid_router_kwargs(self) -> dict[str, Any]:
        """Return kwargs accepted by HybridRouter for optional models."""
        kwargs: dict[str, Any] = {
            "graph_router": self.graph_router,
            "routing_classifier": self.routing_classifier,
            "frontdoor_verifier": self.frontdoor_verifier,
        }
        if self.bilinear_predictor is not None:
            kwargs["bilinear_predictor"] = self.bilinear_predictor
        if self.venn_bilinear_head is not None:
            kwargs["venn_bilinear_head"] = self.venn_bilinear_head
        if self.moer_shadow_scorer is not None:
            kwargs["moer_shadow_scorer"] = self.moer_shadow_scorer
        return kwargs


def project_root() -> Path:
    """Return configured project root, falling back to the current directory."""
    try:
        from src.config import get_config

        return get_config().paths.project_root
    except Exception:
        return Path.cwd()


def build_routing_model_bundle(
    feature_flags: Any,
    embedder: Any,
    logger: logging.Logger,
    environ: Mapping[str, str] | None = None,
) -> RoutingModelBundle:
    """Load optional routing models and return them as one explicit bundle."""
    env = environ if environ is not None else os.environ
    graph_router, routing_graph = load_graph_router(feature_flags, embedder, logger)
    return RoutingModelBundle(
        graph_router=graph_router,
        routing_graph=routing_graph,
        routing_classifier=load_routing_classifier(feature_flags, logger, env),
        frontdoor_verifier=load_frontdoor_verifier(logger, env),
        bilinear_predictor=load_bilinear_predictor(feature_flags, logger, env),
        venn_bilinear_head=load_venn_bilinear_head(feature_flags, logger, env),
        moer_shadow_scorer=load_moer_shadow_scorer(logger, env),
    )


def load_moer_shadow_scorer(logger: logging.Logger, environ: Mapping[str, str]) -> Any | None:
    """Fit the optional paired shadow scorer from a Batch 1A MoER capture."""
    path = environ.get("ORCHESTRATOR_MOER_SHADOW_CAPTURE_PATH")
    if not path:
        return None
    try:
        from src.routing.moer_features import MoERShadowScorer

        return MoERShadowScorer.from_capture(project_root() / path)
    except Exception as exc:
        logger.warning("MoER shadow scorer init failed: %s", exc)
        return None


DEFAULT_VENN_HEAD_RELPATH = "orchestration/repl_memory/sessions/venn_bilinear_head.npz"


def load_venn_bilinear_head(
    feature_flags: Any,
    logger: logging.Logger,
    environ: Mapping[str, str] | None = None,
) -> Any | None:
    """Load the advisory Venn BilinearHead checkpoint when its flag is on (fail-open)."""
    if not getattr(feature_flags, "venn_bilinear_head", False):
        return None

    env = environ if environ is not None else os.environ
    try:
        raw = env.get("ORCHESTRATOR_VENN_BILINEAR_HEAD_PATH")
        path = Path(raw) if raw else project_root() / DEFAULT_VENN_HEAD_RELPATH
        if not path.exists():
            logger.warning(
                "venn_bilinear_head flag is ON but checkpoint not found at %s - advisory disabled",
                path,
            )
            return None

        from orchestration.repl_memory.venn_bilinear_head import BilinearHead

        head, meta = BilinearHead.load(path)
        report = meta.get("report") if isinstance(meta, Mapping) else None
        if (
            isinstance(report, Mapping)
            and report.get("gate_pass") is False
            and env.get("ORCHESTRATOR_VENN_ALLOW_UNGATED", "0") != "1"
        ):
            logger.warning(
                "Venn BilinearHead %s failed its calibration gate (gate_pass=False) - "
                "refusing to load (set ORCHESTRATOR_VENN_ALLOW_UNGATED=1 to override)",
                path,
            )
            return None

        logger.info(
            "Venn BilinearHead loaded: sha256=%s input_dim=%d n_options=%d path=%s",
            head.digest(),
            head.state_dim,
            len(head.options),
            path,
        )
        return head
    except Exception as exc:
        logger.warning("Venn BilinearHead init failed: %s", exc, exc_info=True)
        return None


def load_graph_router(
    feature_flags: Any,
    embedder: Any,
    logger: logging.Logger,
) -> tuple[Any | None, Any | None]:
    """Load the GNN cold-start routing signal when enabled."""
    if not getattr(feature_flags, "graph_router", False):
        return None, None

    try:
        from orchestration.repl_memory.graph_router_predictor import GraphRouterPredictor
        from orchestration.repl_memory.lightweight_gat import LightweightGAT
        from orchestration.repl_memory.routing_graph import BipartiteRoutingGraph

        routing_graph = BipartiteRoutingGraph()
        gat = LightweightGAT()
        weights_path = project_root() / "orchestration/repl_memory/graph_router_weights.npz"
        if weights_path.exists():
            gat.load(weights_path)
        graph_router = GraphRouterPredictor(routing_graph, gat, embedder)
        logger.info("GraphRouter initialized (GNN cold-start routing signal)")
        return graph_router, routing_graph
    except Exception as exc:
        logger.warning("GraphRouter init failed: %s", exc)
        return None, None


def load_routing_classifier(
    feature_flags: Any,
    logger: logging.Logger,
    environ: Mapping[str, str] | None = None,
) -> Any | None:
    """Load the MLP routing classifier fast-path when enabled."""
    if not getattr(feature_flags, "routing_classifier", False):
        return None

    env = environ if environ is not None else os.environ
    try:
        from orchestration.repl_memory.routing_classifier import (
            DEFAULT_WEIGHTS_PATH,
            RoutingClassifier,
        )

        weights_path = Path(
            env.get("ROUTING_CLASSIFIER_WEIGHTS", str(DEFAULT_WEIGHTS_PATH))
        )
        if not weights_path.exists():
            logger.warning(
                "routing_classifier flag is ON but weights not found at %s - fast-path disabled",
                weights_path,
            )
            return None

        routing_classifier = RoutingClassifier.load(weights_path)
        if routing_classifier is None:
            logger.warning(
                "RoutingClassifier.load returned None for %s - fast-path disabled",
                weights_path,
            )
            return None

        logger.info(
            "Routing classifier loaded: %d params, %d actions, weights=%s",
            routing_classifier.param_count,
            routing_classifier.n_actions,
            weights_path,
        )
        return routing_classifier
    except Exception as exc:
        logger.warning("Routing classifier init failed: %s", exc, exc_info=True)
        return None


def load_frontdoor_verifier(
    logger: logging.Logger,
    environ: Mapping[str, str] | None = None,
) -> Any | None:
    """Load the frontdoor-specialist verifier head when explicitly gated on."""
    env = environ if environ is not None else os.environ
    if env.get("ORCHESTRATOR_FRONTDOOR_VERIFIER_GATE", "0") != "1":
        return None

    try:
        from orchestration.repl_memory.verifier_head import (
            DEFAULT_WEIGHTS_PATH,
            VerifierHead,
        )

        weights_path = Path(env.get("FRONTDOOR_VERIFIER_WEIGHTS", str(DEFAULT_WEIGHTS_PATH)))
        if not weights_path.exists():
            logger.warning(
                "ORCHESTRATOR_FRONTDOOR_VERIFIER_GATE=1 but verifier weights not found at %s",
                weights_path,
            )
            return None

        frontdoor_verifier = VerifierHead.load(weights_path)
        if frontdoor_verifier is not None:
            logger.info(
                "Frontdoor verifier loaded: %d params, weights=%s",
                frontdoor_verifier.param_count,
                weights_path,
            )
        return frontdoor_verifier
    except Exception as exc:
        logger.warning("Frontdoor verifier init failed: %s", exc, exc_info=True)
        return None


def load_bilinear_predictor(
    feature_flags: Any,
    logger: logging.Logger,
    environ: Mapping[str, str] | None = None,
) -> Any | None:
    """Load the DAR-4 descriptor-conditioned bilinear predictor when flagged on."""
    if not getattr(feature_flags, "dar4_bilinear_predictor", False):
        return None

    env = environ if environ is not None else os.environ
    try:
        from orchestration.repl_memory.bilinear_predictor import (
            DEFAULT_CHECKPOINT_PATH,
            BilinearDescriptorPredictor,
            load_compiled_model_descriptors,
        )

        weights_path = Path(
            env.get("DAR4_BILINEAR_PREDICTOR_WEIGHTS", str(DEFAULT_CHECKPOINT_PATH))
        )
        if not weights_path.exists():
            logger.warning(
                "dar4_bilinear_predictor flag is ON but checkpoint not found at %s - disabled",
                weights_path,
            )
            return None

        descriptors = load_compiled_model_descriptors(key_by="both")
        predictor = BilinearDescriptorPredictor(descriptors)
        if not predictor.load(weights_path):
            logger.warning(
                "BilinearDescriptorPredictor.load returned False for %s - disabled",
                weights_path,
            )
            return None

        logger.info(
            "DAR-4 bilinear predictor loaded: prompt_dim=%s, updates=%d, weights=%s",
            predictor.prompt_dim,
            predictor.updates,
            weights_path,
        )
        return predictor
    except Exception as exc:
        logger.warning("DAR-4 bilinear predictor init failed: %s", exc, exc_info=True)
        return None
