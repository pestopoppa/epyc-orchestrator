"""Context management, completion signals, and tool dispatch.

Provides mixin with: context_len, chunk_context, summarize_chunks,
FINAL/FINAL_VAR, mark_finding, list_findings, get/clear_findings,
tracked LLM calls, and tool/script invocation.
"""

from __future__ import annotations

import ast
import json
import logging
from typing import Any

from src.solo_isolation import get_strict_solo_role
from src.repl_environment.types import FinalSignal
from src.security.control_tokens import neutralise_control_tokens, neutralise_llm_args

log = logging.getLogger(__name__)

_MISSING = object()
MAX_PROVISIONAL_ANSWERS = 64


def _normalize_final_text(text: str) -> str:
    """Repair known literal escapes and remove a valid Python language tag."""
    text = text.replace("\x08oxed{", "\\boxed{").replace("\x0crac{", "\\frac{")
    if "\n" in text:
        first_line, rest = text.split("\n", 1)
        if first_line.strip().lower() == "python" and rest.lstrip().startswith(
            ("import ", "from ", "def ", "class ", "@", "#")
        ):
            try:
                ast.parse(rest)
            except (SyntaxError, ValueError, TypeError):
                pass
            else:
                return rest
    return text


class _ContextMixin:
    """Mixin providing context management and tool dispatch.

    Includes: _context_len, _chunk_context, _summarize_chunks, _final, _final_var,
    _mark_finding, _list_findings, get_findings, clear_findings, _tracked_llm_call,
    _tracked_llm_batch, _invoke_tool, _call_tool, _list_tools, _invoke_script, _find_scripts.

    Required attributes (provided by REPLEnvironment.__init__):
        config: REPLConfig — environment configuration
        context: str — full input context
        artifacts: dict — collected artifacts
        _exploration_calls: int — exploration call counter
        _exploration_log: ExplorationLog — exploration event history
        _execution_count: int — number of execute() calls
        _findings_buffer: list — key findings buffer for session persistence
        _tool_invocations: int — tool invocation counter
        llm_primitives: Any | None — LLM primitives for delegation
        tool_registry: Any | None — registry of available tools
        script_registry: Any | None — registry of prepared scripts
        role: str — current agent role
        _globals: dict — restricted globals for REPL execution
    """

    # ------------------------------------------------------------------
    # Long context exploration tools
    # ------------------------------------------------------------------

    def _context_len(self) -> int:
        """Return the character length of the context.

        Returns:
            Number of characters in the context string.
        """
        bundle = getattr(self, "_context_bundle", None)
        if bundle is not None:  # INF-78 OAB-7: the bundle's size (metadata, not a pull)
            return bundle.total_chars
        return len(self.context)

    def _chunk_context(self, n_chunks: int = 4, overlap: int = 200) -> list[dict]:
        """Split context into roughly equal chunks with metadata.

        Args:
            n_chunks: Number of chunks to split into (default 4).
            overlap: Characters of overlap between chunks (default 200).

        Returns:
            List of dicts with index, start, end, text, char_count.
        """
        self._exploration_calls += 1
        bundle = getattr(self, "_context_bundle", None)
        text = bundle.full_text() if bundle is not None else self.context
        total = len(text)
        if total == 0:
            return []

        n_chunks = max(1, min(n_chunks, 20))  # Cap at 20
        chunk_size = total // n_chunks
        chunks = []

        for i in range(n_chunks):
            start = max(0, i * chunk_size - (overlap if i > 0 else 0))
            end = min(total, (i + 1) * chunk_size + (overlap if i < n_chunks - 1 else 0))
            # Avoid splitting mid-word: extend to next whitespace
            if end < total:
                ws = text.find("\n", end)
                if ws != -1 and ws - end < 200:
                    end = ws

            chunk_text = text[start:end]
            chunks.append(
                {
                    "index": i,
                    "start": start,
                    "end": end,
                    "text": chunk_text,
                    "char_count": len(chunk_text),
                }
            )

        if bundle is not None:
            # INF-78 OAB-7: every chunk is a counted pull. OAB-17 F16: charged as one
            # all-or-nothing batch, so a refused chunk_context leaves the budget untouched.
            bundle.span_pulls([(c["start"], c["end"]) for c in chunks], op="chunk_context")

        self._exploration_log.add_event(
            "chunk_context",
            {"n_chunks": n_chunks, "overlap": overlap, "total_chars": total},
            f"{len(chunks)} chunks",
        )
        return chunks

    def _summarize_chunks(
        self,
        task: str = "Summarize the key content",
        n_chunks: int = 4,
        role: str = "worker_general",
    ) -> list[dict]:
        """Chunk context and summarize each chunk in parallel using workers.

        Args:
            task: The task/question to apply to each chunk.
            n_chunks: Number of chunks (default 4).
            role: Worker role to use (default "worker_general").

        Returns:
            List of dicts with index, chunk_start, chunk_end, chunk_chars, summary.
        """
        self._exploration_calls += 1

        if self.llm_primitives is None:
            return [{"error": "LLM primitives not available"}]

        chunks = self._chunk_context(n_chunks)
        if not chunks:
            return [{"error": "Empty context"}]

        # Build prompts for each chunk
        prompts = []
        for chunk in chunks:
            prompt = (
                f"You are analyzing section {chunk['index'] + 1} of {len(chunks)} "
                f"from a larger document (chars {chunk['start']}-{chunk['end']}).\n\n"
                f"## Task\n{task}\n\n"
                f"## Section Content\n{chunk['text'][:15000]}\n\n"  # Cap per-chunk
                f"## Instructions\nAnalyze this section for the task above. "
                f"Be specific about what you find. Note any references to other "
                f"sections or information that may require cross-referencing."
            )
            prompts.append(neutralise_control_tokens(prompt))  # CT-12.3c: chunk text + task

        # Dispatch to workers in batch
        try:
            helper = None
            role = get_strict_solo_role() or role
            if role in ("worker", "worker_general", "worker_summarize"):
                from src.api.routes import worker_fast_routing as routing

                helper = getattr(routing, "llm_batch_with_fast_worker_fallback", None)
            if helper is None:
                summaries = self.llm_primitives.llm_batch(prompts, role=role, n_tokens=512)
            else:
                summaries = helper(
                    self.llm_primitives, prompts, fallback_role=role,
                    feature_name="worker_fast_repl_batch", n_tokens=512,
                )
        except Exception as e:
            # This previously swallowed the exception with no logging at all
            # (not even a fallback to sequential calls, unlike
            # chat_summarization.py's analogous site) -- a real batch
            # failure was invisible outside the returned error dict.
            log.warning(
                "summarize_chunks: llm_batch failed for role=%s (%d chunks): %s",
                role,
                len(prompts),
                e,
            )
            return [{"error": f"Batch call failed: {e}"}]

        results = []
        for i, (chunk, summary) in enumerate(zip(chunks, summaries)):
            results.append(
                {
                    "index": i,
                    "chunk_start": chunk["start"],
                    "chunk_end": chunk["end"],
                    "chunk_chars": chunk["char_count"],
                    "summary": summary,
                }
            )

        self._exploration_log.add_event(
            "summarize_chunks",
            {"task": task[:100], "n_chunks": n_chunks, "role": role},
            f"{len(results)} summaries",
        )
        return results

    # ------------------------------------------------------------------
    # Completion signals
    # ------------------------------------------------------------------

    def _final(self, answer: Any = _MISSING, **kwargs: Any) -> None:
        """Signal completion with final answer.

        Args:
            answer: The final answer to return. Keyword aliases accepted for
                model compatibility: answer, result, secret, value, response.

        Raises:
            FinalSignal: Raised to terminate execution (after validation).
            ValueError: If exploration requirement not met.
        """
        if answer is _MISSING:
            for key in ("answer", "result", "secret", "value", "response"):
                if key in kwargs:
                    answer = kwargs.pop(key)
                    break
        if answer is _MISSING:
            raise ValueError(
                "FINAL() requires an answer. Use FINAL(answer) or FINAL(result=answer)."
            )
        if kwargs:
            keys = ", ".join(sorted(kwargs))
            raise ValueError(f"FINAL() got unsupported keyword argument(s): {keys}")

        # Check forced exploration validation
        if self.config.require_exploration_before_final:
            if self._exploration_calls < self.config.min_exploration_calls:
                raise ValueError(
                    f"Premature FINAL: Must call at least {self.config.min_exploration_calls} "
                    f"exploration function(s) (peek, grep, llm_call, llm_batch) before FINAL(). "
                    f"Current exploration calls: {self._exploration_calls}. "
                    "Use peek() or grep() to examine the context first."
                )
        # Guard: model passed a function/class object instead of source text.
        # str() on callables produces '<function foo at 0x...>' which is useless.
        answer = self._unwrap_tool_result(answer)
        if callable(answer):
            raise ValueError(
                f"FINAL() received a {type(answer).__name__} object, not a string. "
                "Pass the source code as a string: FINAL('''def foo(): ...''')"
            )
        answer = self._final_answer_text(answer)
        from src.features import features as _get_features

        if _get_features().empty_output_vacuity_guard and not str(answer).strip():
            self.artifacts["_empty_final_refused"] = True
            raise ValueError(
                "FINAL() was called with an empty answer, so it was not accepted. "
                "Call FINAL() again with the actual answer text."
            )
        if getattr(_get_features(), "ri25_delegation_record_capture", False):
            from src.orchestration.delegation_records import record_caller_followup

            record_caller_followup(
                repl=self,
                kind="caller_final_after_delegate",
                is_reask=False,
                detail_text=str(answer),
            )
        raise FinalSignal(str(answer))

    def _final_var(self, var_name: str) -> None:
        """Signal completion, returning contents of a variable.

        Args:
            var_name: Name of variable in artifacts dict to return.

        Raises:
            FinalSignal: Raised to terminate execution (after validation).
            KeyError: If variable not found in artifacts.
            ValueError: If exploration requirement not met.
        """
        # Check forced exploration validation
        if self.config.require_exploration_before_final:
            if self._exploration_calls < self.config.min_exploration_calls:
                raise ValueError(
                    f"Premature FINAL_VAR: Must call at least {self.config.min_exploration_calls} "
                    f"exploration function(s) (peek, grep, llm_call, llm_batch) before FINAL_VAR(). "
                    f"Current exploration calls: {self._exploration_calls}. "
                    "Use peek() or grep() to examine the context first."
                )
        if var_name not in self.artifacts:
            raise KeyError(f"Variable '{var_name}' not found in artifacts")
        answer = self._final_answer_text(self.artifacts[var_name])
        from src.features import features as _get_features

        if getattr(_get_features(), "ri25_delegation_record_capture", False):
            from src.orchestration.delegation_records import record_caller_followup

            record_caller_followup(
                repl=self,
                kind="caller_final_after_delegate",
                is_reask=False,
                detail_text=answer,
            )
        raise FinalSignal(answer)

    def _provisional(self, answer: Any = _MISSING, **kwargs: Any) -> str:
        """Record a non-terminal provisional candidate answer (UFH14-B1e).

        Unlike FINAL(), PROVISIONAL() does NOT terminate execution; subsequent
        code and turns continue normally, and a later FINAL() still wins.
        At max turns without FINAL(), the last schema-valid provisional answer
        is selected.
        """
        import json as _json

        from src.features import features as _get_features

        if getattr(_get_features(), "provisional_answer", False) is not True:
            raise PermissionError(
                "PROVISIONAL() is disabled (provisional_answer feature flag is off)."
            )

        if answer is _MISSING:
            for key in ("answer", "result", "value", "response"):
                if key in kwargs:
                    answer = kwargs.pop(key)
                    break
        if answer is _MISSING:
            raise ValueError(
                "PROVISIONAL() requires an answer. "
                "Use PROVISIONAL(answer) or PROVISIONAL(result=answer)."
            )
        if kwargs:
            keys = ", ".join(sorted(kwargs))
            raise ValueError(f"PROVISIONAL() got unsupported keyword argument(s): {keys}")
        if callable(answer):
            raise ValueError(
                f"PROVISIONAL() received a {type(answer).__name__} object, not an answer value."
            )

        raw_type = type(answer).__name__
        payload = answer
        if hasattr(payload, "model_dump") and callable(payload.model_dump):
            try:
                payload = payload.model_dump(mode="json")
            except Exception:
                pass

        if isinstance(payload, str):
            raw_text = payload
            try:
                _json.loads(raw_text)
                is_json = True
            except (_json.JSONDecodeError, TypeError, ValueError):
                is_json = False
        else:
            try:
                raw_text = _json.dumps(payload, allow_nan=False)
                is_json = True
            except (TypeError, ValueError):
                raw_text = str(payload)
                is_json = False

        from src.repl_environment.parallel_dispatch import locked_state

        turn = int(
            getattr(self, "_provisional_turn", 0) or getattr(self, "_execution_count", 0) or 0
        )
        with locked_state(self):
            seq = int(getattr(self, "_provisional_seq", 0)) + 1
            self._provisional_seq = seq
            buf = getattr(self, "_provisional_answers", None)
            if buf is None:
                buf = self._provisional_answers = []
            buf.append(
                {
                    "turn": turn,
                    "seq": seq,
                    "raw": raw_text,
                    "raw_type": raw_type,
                    "is_json": is_json,
                }
            )
            if len(buf) > MAX_PROVISIONAL_ANSWERS:
                del buf[: len(buf) - MAX_PROVISIONAL_ANSWERS]

        return (
            f"Recorded provisional answer #{seq} ({len(raw_text)} chars). "
            "Continue working or call FINAL() when ready."
        )

    # ------------------------------------------------------------------
    # Stuck signal (non-terminating recovery aid)
    # ------------------------------------------------------------------

    def _stuck(self, reason: str) -> str:
        """Signal that the REPL is stuck and request recovery guidance.

        Unlike FINAL() which terminates execution, STUCK() is a non-terminating
        signal that:
        1. Logs the stuck reason to the exploration log
        2. Queries episodic memory for similar stuck situations (if available)
        3. Suggests recovery actions based on tool co-occurrence patterns
        4. Partially resets the turn counter to allow more exploration

        Args:
            reason: Why the REPL is stuck (free-form description).

        Returns:
            Recovery guidance string with suggested next actions.
        """
        self._exploration_calls += 1

        # Build exploration summary for context
        strategy_summary = self._exploration_log.get_strategy_summary()
        last_tools = (
            [e.function for e in self._exploration_log.events[-5:]]
            if self._exploration_log.events
            else []
        )

        # Query episodic memory for similar stuck situations
        memory_guidance = ""
        if hasattr(self, "_recall") and callable(getattr(self, "_recall", None)):
            try:
                recall_result = self._recall(f"stuck: {reason}", limit=3)
                # Skip empty and "unavailable" (broken recall) payloads; they
                # are not "similar past situations".
                if (
                    recall_result
                    and "No memories" not in recall_result
                    and '"status": "unavailable"' not in recall_result
                    and '"results": []' not in recall_result
                ):
                    memory_guidance = f"\n## Similar past situations\n{recall_result}"
            except Exception:
                log.debug("context recall failed", exc_info=True)

        # Query tool co-occurrence for recovery suggestions
        tool_suggestions = ""
        if last_tools:
            last_tool = last_tools[-1]
            try:
                from src.repl_environment.suggestions import generate_suggestions

                suggestions = generate_suggestions(last_tool, max_suggestions=3)
                if suggestions:
                    tool_suggestions = f"\n## Suggested next tools\n{suggestions}"
            except Exception:
                log.debug("context suggestions failed", exc_info=True)

        # Build recovery guidance
        lines = [
            f"## Stuck: {reason}",
            f"Exploration so far: {strategy_summary.get('total_events', 0)} calls, "
            f"strategy: {strategy_summary.get('strategy_type', 'none')}",
        ]
        if last_tools:
            lines.append(f"Recent tools: {', '.join(last_tools)}")

        lines.append("\n## Recovery options")
        lines.append("1. Try a different search query or approach angle")
        lines.append("2. Use `recall('your question')` to check episodic memory")
        lines.append("3. Use `escalate('reason')` to hand off to a specialist model")
        lines.append("4. Use `FINAL('partial answer')` if you have a partial result")

        if memory_guidance:
            lines.append(memory_guidance)
        if tool_suggestions:
            lines.append(tool_suggestions)

        guidance = "\n".join(lines)

        # Log the stuck event
        self._exploration_log.add_event(
            "stuck",
            {
                "reason": reason,
                "exploration_calls": self._exploration_calls,
                "last_tools": last_tools,
                "strategy": strategy_summary.get("strategy_type", "none"),
            },
            {"guidance_length": len(guidance)},
        )

        return guidance

    # ------------------------------------------------------------------
    # Session persistence (findings)
    # ------------------------------------------------------------------

    def _mark_finding(
        self,
        content: str,
        tags: list[str] | None = None,
        source_file: str | None = None,
        source_page: int | None = None,
        source_section: str | None = None,
    ) -> dict[str, Any]:
        """Mark a key finding for session persistence.

        Args:
            content: The finding text (required).
            tags: Optional tags for categorization.
            source_file: Optional source file path.
            source_page: Optional page number (for PDFs).
            source_section: Optional section ID or title.

        Returns:
            Dict with finding info including ID.
        """
        import time
        import uuid

        finding = {
            "id": str(uuid.uuid4()),
            "content": content,
            "tags": tags or [],
            "source": {
                "file": source_file,
                "page": source_page,
                "section": source_section,
            },
            "turn": self._execution_count,
            "timestamp": time.time(),
        }

        self._findings_buffer.append(finding)

        return {
            "id": finding["id"],
            "content": content[:100] + "..." if len(content) > 100 else content,
            "tags": finding["tags"],
            "status": "marked",
        }

    def _list_findings(self) -> list[dict[str, Any]]:
        """List all findings marked in this session.

        Returns:
            List of finding summaries with id, content preview, tags, and turn.
        """
        return [
            {
                "id": f["id"],
                "content": f["content"][:80] + "..." if len(f["content"]) > 80 else f["content"],
                "tags": f["tags"],
                "turn": f["turn"],
            }
            for f in self._findings_buffer
        ]

    def get_findings(self) -> list[dict[str, Any]]:
        """Get all findings (full content) for external access.

        Returns:
            List of full finding dicts.
        """
        return self._findings_buffer.copy()

    def clear_findings(self) -> int:
        """Clear the findings buffer after syncing.

        Returns:
            Number of findings cleared.
        """
        count = len(self._findings_buffer)
        self._findings_buffer = []
        return count

    # ------------------------------------------------------------------
    # LLM call wrappers (exploration tracked)
    # ------------------------------------------------------------------

    def _tracked_llm_call(self, *args, **kwargs) -> str:
        """Wrapper for llm_call that tracks exploration.

        Returns:
            llm_call result.
        """
        self._exploration_calls += 1
        # CT-12.3c: REPL code builds sub-LM prompts from untrusted REPL data.
        args, kwargs = neutralise_llm_args(args, kwargs)
        if role := get_strict_solo_role():
            if len(args) > 2:
                args = (*args[:2], role, *args[3:])
            else:
                kwargs["role"] = role
        result = self.llm_primitives.llm_call(*args, **kwargs)
        self._exploration_log.add_event("llm_call", {"args": args, "kwargs": kwargs}, result)
        return result

    def _tracked_llm_batch(self, *args, **kwargs) -> list[str]:
        """Wrapper for llm_batch that tracks exploration.

        Returns:
            llm_batch result.
        """
        self._exploration_calls += 1
        args, kwargs = neutralise_llm_args(args, kwargs)  # CT-12.3c
        if role := get_strict_solo_role():
            if len(args) > 1:
                args = (args[0], role, *args[2:])
            else:
                kwargs["role"] = role
        result = self.llm_primitives.llm_batch(*args, **kwargs)
        self._exploration_log.add_event("llm_batch", {"args": args, "kwargs": kwargs}, result)
        return result

    # ------------------------------------------------------------------
    # Tool / script dispatch
    # ------------------------------------------------------------------

    @staticmethod
    def _unwrap_tool_result(result: Any) -> Any:
        """Expose successful payloads and preserve error/approval protocol fields."""
        from src.registry.tool_registry import ToolOutput

        if isinstance(result, ToolOutput):
            return (
                result.output if result.ok and result.status == "success" else result.to_machine()
            )
        return result

    def _tool_repl(self, tool_name: str, **kwargs: Any) -> Any:
        """REPL-facing TOOL adapter; dispatch and telemetry retain their raw contract."""
        return self._unwrap_tool_result(self._invoke_tool(tool_name, **kwargs))

    def _final_answer_text(self, answer: Any) -> str:
        """Remove our provenance framing only at the terminal answer boundary."""
        from src.security.tool_output_envelope import strip_tool_output_envelope

        answer = self._unwrap_tool_result(answer)
        if isinstance(answer, dict) and isinstance(answer.get("output"), str):
            # Clean status-bearing machine envelopes before serializing.
            output = strip_tool_output_envelope(answer["output"])
            if output != answer["output"]:
                answer = {**answer, "output": output}
        if isinstance(answer, (dict, list)):
            try:
                text = json.dumps(answer, ensure_ascii=False)
            except (TypeError, ValueError):
                text = str(answer)
        else:
            text = str(answer)
        if text.startswith('"') and text.endswith('"'):
            try:
                decoded = json.loads(text)
            except ValueError:
                pass
            else:
                stripped = strip_tool_output_envelope(decoded)
                if stripped != decoded:
                    return _normalize_final_text(stripped)
        return _normalize_final_text(strip_tool_output_envelope(text))

    def _invoke_tool(self, tool_name: str, **kwargs) -> Any:
        """Invoke a registered tool and capture request-local telemetry.

        Thin wrapper around _dispatch_tool that records ONE per-request
        invocation (name, elapsed_ms, success, chain_id, caller_type, result)
        into self._invoked_tools. repl_executor reads ONLY this list for
        per-request tool telemetry — NEVER ToolRegistry.get_invocation_log(),
        which is a process-global, bounded diagnostic ring: reading it leaks other
        concurrent requests' tools into this one (tools_called/tools_used).
        The records expose the same attribute interface as ToolInvocation so the
        downstream consumers are unchanged. Covers every dispatch path below.
        """
        if self.tool_registry is None:
            raise RuntimeError("No tool registry configured")

        import time as _time
        from types import SimpleNamespace as _NS

        _charge = getattr(self, "_charge_tool_call", None)
        if _charge is not None:
            _charge(tool_name)
        self._tool_invocations += 1
        _t0 = _time.perf_counter()
        _ok = True
        _result: Any = None
        _steps = getattr(self, "_step_events", None)
        _supersede_log = getattr(self, "_supersede_tool_log", None)
        _supersede_before = len(_supersede_log) if _supersede_log is not None else 0
        if _steps is not None:  # HIL-13a, default off
            _steps.enter()
        try:
            # Idempotent write tools: a regenerated snippet must not repeat a write-type
            # CALL that already succeeded in this request (see write_dedupe.py).
            _tool_obj = (
                getattr(self.tool_registry, "_tools", {}).get(tool_name)
                if isinstance(getattr(self.tool_registry, "_tools", None), dict)
                else None
            )
            if _tool_obj is not None and self._tool_budget_bucket(_tool_obj) == "write":
                _se_journal = getattr(self, "_side_effect_journal", None)
                if _se_journal is not None:
                    from src.features import features as _get_features

                    if _get_features().side_effect_journal:
                        from src.session.side_effect_journal import (
                            ReconciliationPolicy,
                            compute_idempotency_key,
                            hash_normalized_args,
                        )

                        _sess_id = str(
                            getattr(self, "session_id", None)
                            or getattr(self, "task_id", None)
                            or "default"
                        )
                        _scope = str(getattr(self, "_side_effect_scope_key", "") or "")
                        _args_hash = hash_normalized_args(kwargs)
                        _idemp = compute_idempotency_key(
                            _sess_id, tool_name, _args_hash, scope_key=_scope
                        )
                        _exec_res = _se_journal.execute_action(
                            session_id=_sess_id,
                            tool=tool_name,
                            args=kwargs,
                            fn=lambda: self._dispatch_tool(tool_name, **kwargs),
                            idempotency_key=_idemp,
                            reconciliation_policy=ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
                        )
                        if _exec_res.deduplicated:
                            from src.repl_environment.write_dedupe import MESSAGE as _DEDUPE_MSG

                            _result = _DEDUPE_MSG.format(name=tool_name)
                        else:
                            _result = _exec_res.result
                        return _result
                from src.repl_environment.write_dedupe import guarded_call, _sha

                _res = guarded_call(
                    self,
                    tool_name,
                    ("call", tool_name, _sha(kwargs)),
                    "same",
                    lambda: self._dispatch_tool(tool_name, **kwargs),
                )
                _result = _res
                return _result
            _result = self._dispatch_tool(tool_name, **kwargs)
            return _result
        except Exception:
            _ok = False
            raise
        finally:
            if _steps is not None:  # HIL-13a, default off
                self._observe_step(_steps, tool_name, kwargs, _result, _t0)
            _records = getattr(self, "_invoked_tools", None)
            if _records is not None:
                # Mirror the registry's ToolInvocation semantics regardless of the
                # structured-output flag. Under ORCHESTRATOR_STRUCTURED_TOOL_OUTPUT
                # ToolRegistry.invoke() RETURNS a ToolOutput envelope and converts
                # a handler failure to ToolOutput(ok=False) WITHOUT raising — so
                # "no exception" is NOT success, and the envelope is NOT the raw
                # result. Unwrap so success := ok and result := raw output, which
                # keeps consumers like web_research extraction (isinstance(result,
                # dict)) and tools_success correct.
                _succ, _res = _ok, _result
                try:
                    from src.registry.tool_registry import ToolOutput as _ToolOutput

                    _is_envelope = isinstance(_result, _ToolOutput)
                except Exception:  # pragma: no cover - import guard
                    _is_envelope = (
                        hasattr(_result, "ok")
                        and hasattr(_result, "output")
                        and hasattr(_result, "status")
                    )
                if _is_envelope:
                    _succ = bool(getattr(_result, "ok", _ok))
                    _res = getattr(_result, "output", _result)
                _chain_id = getattr(self, "_active_tool_chain_id", None)
                _records.append(
                    _NS(
                        tool_name=tool_name,
                        elapsed_ms=(_time.perf_counter() - _t0) * 1000.0,
                        success=_succ,
                        chain_id=_chain_id,
                        caller_type="chain" if _chain_id else "direct",
                        result=_res,
                    )
                )
            _dep = getattr(self, "_dependency_log", None)
            if _dep is not None:  # HIL-15, default off
                try:
                    _dep.observe(
                        tool_name,
                        kwargs,
                        getattr(_result, "output", _result),
                        ok=bool(getattr(_result, "ok", _ok)),
                    )
                except Exception:  # telemetry must never fail a tool call
                    pass
            if _supersede_log is not None and len(_supersede_log) == _supersede_before:
                # TOC-SUPERSEDE-REPL-LOG: capture registry/TOOL/CALL invocations that
                # did not already record through ExplorationLog.add_event().
                try:
                    from src.repl_environment.types import record_supersede_tool_call

                    _s_ok = _ok
                    _s_res = _result
                    if hasattr(_result, "ok") and hasattr(_result, "output"):
                        _s_ok = bool(getattr(_result, "ok", _ok))
                        _s_res = getattr(_result, "output", _result)
                    record_supersede_tool_call(
                        _supersede_log,
                        tool_name,
                        kwargs,
                        _s_res,
                        is_error=not _s_ok,
                    )
                except Exception:  # telemetry must never fail a tool call
                    pass

    def _observe_step(
        self, steps: Any, tool_name: str, kwargs: dict, result: Any, t0: float
    ) -> None:
        """HIL-13a: close one call's nesting scope and record it if outermost. Never raises."""
        from src.trace.step_events import exc_in_flight

        try:
            outermost = steps.exit() == 0
            if outermost:
                tools = getattr(getattr(self, "tool_registry", None), "_tools", None)
                tool = tools.get(tool_name) if isinstance(tools, dict) else None
                steps.observe_call(
                    tool_name,
                    kwargs,
                    result,
                    exc=exc_in_flight(),
                    t0=t0,
                    side_effects=list(getattr(tool, "side_effects", []) or []),
                )
        except Exception:  # telemetry must never fail a tool call
            pass

    def _registry_invoke_observed(self, tool_name: str, **kwargs) -> Any:
        """``tool_registry.invoke(name, role, caller_type="direct", **kwargs)`` for the combined ops.

        Identical to the bare call when step events are off. When on, the call is recorded as a
        step (these sites bypass ``_invoke_tool``).
        """
        steps = getattr(self, "_step_events", None)
        dep = getattr(self, "_dependency_log", None)
        if steps is None and dep is None:
            return self.tool_registry.invoke(tool_name, self.role, caller_type="direct", **kwargs)
        t0 = None
        if steps is not None:
            import time as _time

            t0 = _time.perf_counter()
            steps.enter()
        result: Any = None
        ok = True
        try:
            result = self.tool_registry.invoke(tool_name, self.role, caller_type="direct", **kwargs)
            return result
        except Exception:
            ok = False
            raise
        finally:
            if steps is not None:
                self._observe_step(steps, tool_name, kwargs, result, t0)
            # HIL-15: combined builtins call the registry here, bypassing _invoke_tool
            # and producing only an aggregate ExplorationLog event. Record the actual
            # native call args/result so retrieved ids retain their call provenance.
            if dep is not None:
                try:
                    dep.observe(
                        tool_name,
                        kwargs,
                        getattr(result, "output", result),
                        ok=bool(getattr(result, "ok", ok)),
                    )
                except Exception:  # telemetry must never fail a tool call
                    pass

    def _dispatch_tool(self, tool_name: str, **kwargs) -> Any:
        """Dispatch a tool call. Telemetry is captured by _invoke_tool."""
        import time

        # Task-manager-specialized tools (stateful, request-local).
        if tool_name in {"task_create", "task_update", "task_list", "budget_override"}:
            from orchestration.tools.task_management import set_active_task_manager
            from orchestration.tools.task_management import (
                tool_budget_override,
                tool_task_create,
                tool_task_list,
                tool_task_update,
            )

            manager = getattr(self, "_task_manager", None)
            if manager is None:
                raise RuntimeError("Task manager not attached")
            set_active_task_manager(manager)
            if tool_name == "task_create":
                return tool_task_create(**kwargs)
            if tool_name == "task_update":
                return tool_task_update(**kwargs)
            if tool_name == "task_list":
                return tool_task_list()
            return tool_budget_override(**kwargs)

        # Optional tool-call budget enforcement when task manager is attached.
        manager = getattr(self, "_task_manager", None)
        if manager is not None and hasattr(self.tool_registry, "_tools"):
            tool = self.tool_registry._tools.get(tool_name)  # noqa: SLF001
            if tool is not None:
                budget = manager.current_task_budget()
                if budget is not None:
                    bucket = self._tool_budget_bucket(tool)
                    if bucket and not budget.can_use(bucket):
                        raise RuntimeError(
                            f"Budget exhausted for {bucket}. Remaining: {budget.remaining_summary()}"
                        )
                    if bucket:
                        budget.consume(bucket)

        chain_id = getattr(self, "_active_tool_chain_id", None)
        chain_index = int(getattr(self, "_active_tool_chain_index", 0))
        caller_type = "chain" if chain_id else "direct"

        # TD-29 Q4: tool-argument selection is shadow-only until v11.  Capture
        # the original arguments before any observer work.  The foreground
        # invocation below always receives these model-provided arguments.
        from src.features import features

        prepared = None
        original_kwargs = None
        shadow_state = ""
        shadow_tool = None
        shadow_joint_tools = None
        typed_enabled = features().typed_decisions_tool_args
        if typed_enabled:
            from src.typed_decisions.prepared_action import prepare_action

            try:
                catalog, read_set, revision = self._tool_decision_snapshot()
                offered = self._eligible_tool_choices(catalog, caller_type)
                if offered:
                    import copy

                    original_kwargs = copy.deepcopy(kwargs)
                    shadow_state = str(getattr(self, "context", ""))
                    live_tool = getattr(getattr(self, "tool_registry", None), "_tools", {}).get(
                        tool_name
                    )
                    if live_tool is not None:
                        shadow_tool = copy.copy(live_tool)
                        shadow_tool.parameters = copy.deepcopy(getattr(live_tool, "parameters", {}))
                    try:
                        from src.typed_decisions.tool_args_integration import (
                            registry_parameters_to_full_schema,
                        )

                        _tools = getattr(getattr(self, "tool_registry", None), "_tools", {})
                        shadow_joint_tools = {
                            n: sch
                            for n in offered
                            if (
                                sch := registry_parameters_to_full_schema(
                                    getattr(_tools.get(n), "parameters", None)
                                )
                            )
                            is not None
                        } or None
                    except Exception:
                        shadow_joint_tools = None
                    requested_model = f"role:{self.role}"
                    resolved_model = None
                    if features().typed_decisions_cpu_sidecar:
                        from src.typed_decisions.sidecar_profiles import (
                            QuestionFamily,
                            resolve_sidecar_route,
                        )

                        pa_res = resolve_sidecar_route(
                            QuestionFamily.PREPARED_ACTION,
                            fallback_role=str(self.role),
                            enabled=True,
                        )
                        requested_model = f"role:{pa_res.role}"
                        resolved_model = pa_res.model_file
                    prepared = prepare_action(
                        task_revision=revision,
                        catalog=catalog,
                        read_set=read_set,
                        expires_at_ns=time.time_ns() + 60_000_000_000,
                        offered_choices=offered,
                        requested_model=requested_model,
                        resolved_model=resolved_model,
                        serving_identity=self._tool_serving_identity(tool_name),
                    )
            except Exception:
                log.exception("tool argument shadow preparation failed")
                prepared = None
        validation = None
        authorized = False
        if prepared is not None:
            from src.typed_decisions.prepared_action import validate_prepared_action

            catalog, read_set, revision = self._tool_decision_snapshot()
            current_offered = self._eligible_tool_choices(catalog, caller_type)
            authorized = tool_name in current_offered
            validation = validate_prepared_action(
                prepared,
                selected_id=tool_name,
                current_task_revision=revision,
                current_catalog=catalog,
                current_read_set=read_set,
                current_offered_choices=current_offered,
                current_serving_identity=self._tool_serving_identity(tool_name),
                authorized=authorized,
                model_available=self._selector_model_available(),
            )
            # A typed proposal is never assigned to kwargs on this path.

        # Fall back to REPL globals for tools like run_python_code that are
        # registered as direct REPL functions, not in the tool registry.
        outcome = {"status": "error", "detail": "not_dispatched"}
        try:
            invoke_ctx = getattr(self, "tool_context", None)
            _active_wal = getattr(self, "_effect_wal", None)
            if _active_wal is None and hasattr(self.tool_registry, "_resolve_effect_wal"):
                _active_wal = self.tool_registry._resolve_effect_wal()
            if _active_wal is not None:
                invoke_ctx = dict(invoke_ctx) if isinstance(invoke_ctx, dict) else {}
                invoke_ctx.setdefault(
                    "session_id",
                    str(getattr(self, "_session_id", None) or getattr(self, "task_id", "default")),
                )
                if getattr(self, "_active_effect_call_id", None):
                    invoke_ctx["effect_call_id"] = self._active_effect_call_id
            try:
                result = self.tool_registry.invoke(
                    tool_name,
                    self.role,
                    caller_type=caller_type,
                    chain_id=chain_id,
                    chain_index=chain_index,
                    context=invoke_ctx,
                    **kwargs,
                )
            except ValueError:
                repl_globals = getattr(self, "_globals", None)
                if repl_globals and tool_name in repl_globals and callable(repl_globals[tool_name]):
                    if _active_wal is not None:
                        import uuid as _uuid

                        from src.registry.effect_wal import EffectClass

                        _call_id = str(
                            (invoke_ctx or {}).get("effect_call_id") or f"call_{_uuid.uuid4().hex}"
                        )
                        _sess = str((invoke_ctx or {}).get("session_id") or "default")
                        _active_wal.begin_call(
                            call_id=_call_id,
                            tool_name=tool_name,
                            effect_class=EffectClass.EXTERNAL,  # undeclared global => fail closed
                            args=kwargs,
                            session_id=_sess,
                        )
                        try:
                            result = repl_globals[tool_name](**kwargs)
                        except Exception as _exc:
                            _active_wal.finalize_call(
                                _call_id,
                                status="failed",
                                outcome="failed",
                                error=str(_exc)[:500],
                            )
                            raise
                        _active_wal.finalize_call(_call_id, status="completed", outcome="completed")
                    else:
                        result = repl_globals[tool_name](**kwargs)
                else:
                    raise
            if prepared is not None:
                from src.registry.tool_registry import ToolOutput

                if isinstance(result, ToolOutput):
                    outcome = {"status": result.status, "detail": "ToolOutput"}
                else:
                    outcome = {"status": "returned", "detail": type(result).__name__}
        except Exception as exc:
            outcome = {"status": "error", "detail": type(exc).__name__}
            raise
        finally:
            if prepared is not None and validation is not None:
                from src.config import get_config
                from src.typed_decisions.tool_args_integration import submit_tool_argument_shadow

                try:
                    if shadow_tool is not None and original_kwargs is not None:
                        shadow_role = self.role
                        shadow_extra: dict[str, Any] = {}
                        if features().typed_decisions_cpu_sidecar:
                            from src.typed_decisions.sidecar_profiles import (
                                QuestionFamily,
                                resolve_sidecar_route,
                            )

                            ta_res = resolve_sidecar_route(
                                QuestionFamily.TOOL_ARGS,
                                fallback_role=str(self.role),
                                enabled=True,
                            )
                            shadow_role = ta_res.role
                            shadow_extra["question_family"] = ta_res.family.value
                        submit_tool_argument_shadow(
                            primitives=getattr(self, "llm_primitives", None),
                            tool_name=tool_name,
                            tool=shadow_tool,
                            original_kwargs=original_kwargs,
                            state=shadow_state,
                            role=shadow_role,
                            prepared=prepared,
                            validation=validation,
                            outcome=outcome,
                            receipt_path=(
                                get_config().paths.artifacts_dir
                                / "typed_decisions"
                                / "decision_receipts.jsonl"
                            ),
                            mode="json",
                            joint_tools=shadow_joint_tools,
                            **shadow_extra,
                        )
                except Exception:
                    log.exception("could not submit tool argument shadow")
        if chain_id:
            self._active_tool_chain_index = chain_index + 1

        # Track in research context
        if hasattr(self, "_research_context"):
            from src.repl_environment.parallel_dispatch import locked_state

            try:
                with locked_state(self, "_research_lock"):
                    node_id = self._research_context.add(
                        tool="TOOL",
                        query=f"{tool_name}({', '.join(f'{k}={v!r}' for k, v in list(kwargs.items())[:3])})",
                        content=str(result)[:8000],
                        parent_id=getattr(self, "_last_research_node", None),
                    )
                    self._last_research_node = node_id
            except Exception:
                log.debug("context._invoke_tool research tracking failed", exc_info=True)

        return result

    def _tool_serving_identity(self, tool_name: str) -> dict[str, Any]:
        """UFH-TE-2: identity of what would serve ``tool_name`` right now."""
        from src.typed_decisions.serving_identity import build_serving_identity

        tool = getattr(getattr(self, "tool_registry", None), "_tools", {}).get(tool_name)
        return build_serving_identity(tool)

    def _tool_decision_snapshot(self) -> tuple[dict[str, Any], dict[str, str], str]:
        """Capture the live tool catalogue and task inputs for dispatch recheck."""
        from src.typed_decisions.prepared_action import fingerprint

        registry = getattr(self, "tool_registry", None)
        tools = getattr(registry, "_tools", None)
        catalog = {
            name: {
                "parameters": getattr(tool, "parameters", None),
                "allowed_callers": getattr(tool, "allowed_callers", None),
                "code_hash": getattr(tool, "code_hash", None),
                "handler_identity": id(getattr(tool, "handler", None)),
                "side_effects": getattr(tool, "side_effects", None),
                "destructive": getattr(tool, "destructive", False),
            }
            for name, tool in (tools.items() if isinstance(tools, dict) else ())
        }
        manager = getattr(self, "_task_manager", None)
        task_id = getattr(manager, "current_task_id", None)
        try:
            task = manager.get(task_id) if task_id is not None else None
        except (AttributeError, KeyError):
            task = None
        revision = fingerprint(
            {
                "context": str(getattr(self, "context", "")),
                "task_revision": str(getattr(self, "_task_revision", "")),
                "task_id": task_id,
                "task_status": getattr(task, "status", None),
                "task_subject": getattr(task, "subject", None),
                "task_description": getattr(task, "description", None),
            }
        )
        budget = manager.current_task_budget() if manager is not None else None
        primitives = getattr(self, "llm_primitives", None)
        urls = getattr(primitives, "server_urls", None)
        selector_url = ""
        if isinstance(urls, dict):
            from src.features import features as _features

            if _features().typed_decisions_cpu_sidecar:
                from src.typed_decisions.sidecar_profiles import (
                    QuestionFamily,
                    resolve_sidecar_route,
                )

                _pa_role = resolve_sidecar_route(
                    QuestionFamily.PREPARED_ACTION,
                    fallback_role=str(self.role),
                    enabled=True,
                ).role
                selector_url = str(
                    urls.get(_pa_role) if _pa_role in urls else urls.get(str(self.role))
                )
            else:
                selector_url = str(urls.get(str(self.role)))
        read_set = {
            "role": str(getattr(self, "role", "")),
            "tool_context": repr(getattr(self, "tool_context", None)),
            "selector_instance": str(id(primitives)),
            "selector_backend_url": selector_url,
            "budget_remaining": budget.remaining_summary() if budget is not None else "",
        }
        return catalog, read_set, revision

    def _eligible_tool_choices(self, catalog: dict[str, Any], caller_type: str) -> tuple[str, ...]:
        """Read current tool existence and policy; never infer permission from selection."""
        registry = getattr(self, "tool_registry", None)
        can_use = getattr(registry, "can_use_tool", None)
        if not callable(can_use):
            return ()
        choices = []
        for name in catalog:
            tool = registry._tools[name]
            if caller_type not in (getattr(tool, "allowed_callers", None) or [caller_type]):
                continue
            try:
                if can_use(self.role, name, context=getattr(self, "tool_context", None)):
                    choices.append(name)
            except Exception:
                log.debug("eligible tool check failed", exc_info=True)
                continue
        return tuple(sorted(choices))

    def _selector_model_available(self) -> bool:
        """Recheck the selector seam and any configured backend circuit."""
        primitives = getattr(self, "llm_primitives", None)
        if not callable(getattr(primitives, "llm_call", None)):
            return False
        urls = getattr(primitives, "server_urls", None)
        backend_url = None
        if isinstance(urls, dict):
            from src.features import features as _features

            if _features().typed_decisions_cpu_sidecar:
                from src.typed_decisions.sidecar_profiles import (
                    QuestionFamily,
                    resolve_sidecar_route,
                )

                _pa_role = resolve_sidecar_route(
                    QuestionFamily.PREPARED_ACTION,
                    fallback_role=str(self.role),
                    enabled=True,
                ).role
                backend_url = urls.get(_pa_role) if _pa_role in urls else urls.get(str(self.role))
            else:
                backend_url = urls.get(str(self.role))
        tracker = getattr(primitives, "health_tracker", None)
        if backend_url and tracker is not None:
            try:
                return bool(tracker.is_available(backend_url))
            except Exception:
                return False
        return True

    def _typed_tool_arguments(self, tool_name: str) -> dict[str, Any] | None:
        """Closed-set typed arguments for one tool call (TD-4), or ``None``.

        Delegates to ``src.typed_decisions.tool_args_integration``, which owns
        the default-off flag and the fail-open contract. The import is lazy so
        the REPL package does not depend on jsonschema at import time, and the
        call never raises: any failure returns ``None`` and the caller keeps
        the model-provided arguments.
        """
        registry = getattr(self, "tool_registry", None)
        tools = getattr(registry, "_tools", None)
        tool = tools.get(tool_name) if isinstance(tools, dict) else None
        if tool is None:
            return None
        try:
            from src.features import features
            from src.typed_decisions.tool_args_integration import (
                maybe_typed_arguments,
                registry_parameters_to_schema,
            )

            eff_role = getattr(self, "role", "")
            extra_kwargs: dict[str, Any] = {}
            if features().typed_decisions_cpu_sidecar:
                from src.typed_decisions.sidecar_profiles import (
                    QuestionFamily,
                    resolve_sidecar_route,
                )

                ta_res = resolve_sidecar_route(
                    QuestionFamily.TOOL_ARGS,
                    fallback_role=str(eff_role),
                    enabled=True,
                )
                eff_role = ta_res.role
                extra_kwargs["question_family"] = ta_res.family.value

            return maybe_typed_arguments(
                tool_name=tool_name,
                parameters=registry_parameters_to_schema(getattr(tool, "parameters", None)),
                state=getattr(self, "context", None),
                primitives=getattr(self, "llm_primitives", None),
                role=eff_role,
                **extra_kwargs,
            )
        except Exception:  # pragma: no cover - defensive: never break dispatch
            return None

    def _tool_budget_bucket(self, tool: Any) -> str | None:
        """Map tool metadata to a coarse budget bucket."""
        side_effects = set(getattr(tool, "side_effects", []) or [])
        if "calls_llm" in side_effects:
            return "llm"
        if "local_exec" in side_effects:
            return "exec"
        if "modifies_files" in side_effects or "system_state" in side_effects:
            return "write"
        if "read_only" in side_effects:
            return "read"

        category = str(getattr(getattr(tool, "category", None), "value", ""))
        if category in {"code", "system"}:
            return "exec"
        if category in {"file", "web", "data", "math", "llm", "specialized"}:
            return "read"
        return None

    def _call_tool(self, tool_name: str, **kwargs) -> str:
        """Invoke a registered tool and return JSON-serialized result.

        Args:
            tool_name: Name of the tool to invoke.
            **kwargs: Tool arguments.

        Returns:
            JSON-serialized string of the tool result.
        """
        import json as _json

        result = self._invoke_tool(tool_name, **kwargs)
        # CM-3: ToolRegistry.invoke() returns a ToolOutput envelope when
        # structured_read_only or structured_tool_output is enabled. Serialize
        # success outputs transparently and error/pending envelopes via to_machine()
        # so json.loads(CALL(...)) never receives a repr string.
        if hasattr(result, "to_machine") and hasattr(result, "ok"):
            payload = (
                result.output
                if result.ok and getattr(result, "status", "success") == "success"
                else result.to_machine()
            )
        else:
            payload = result
        try:
            return _json.dumps(payload, indent=2, default=str)
        except (TypeError, ValueError):
            return str(payload)

    def _list_tools(self, deferred: bool = False) -> list[dict[str, Any]]:
        """List available tools for the current role.

        Args:
            deferred: UFH14-TOOLS-1. With the ``tool_surface_cap`` flag on, False returns only the
                role's allowlisted tools and True returns the deferred rest. Flag off: ignored,
                the full list is returned (unchanged behaviour).

        Returns:
            List of tool info dicts.
        """
        if self.tool_registry is None:
            return []

        tools = self.tool_registry.list_tools(
            role=self.role,
            context=getattr(self, "tool_context", None),
        )
        from src.features import features as _features

        if getattr(_features(), "tool_surface_cap", False):
            from src.repl_environment.tool_surface import split_tools

            visible, rest = split_tools(self.role, tools)
            if deferred:
                return rest
            tools = visible
        if getattr(_features(), "repl_pure_stdlib_arm", False) and not deferred:
            from src.repl_environment.tool_surface import filter_pure_stdlib_surface

            tools = filter_pure_stdlib_surface(tools, enabled=True)
        return tools

    def _grep_history(
        self,
        pattern: str,
        context_lines: int = 0,
        offset: int = 0,
        count: bool = False,
        page_size: int = 10,
    ) -> str:
        from src.repl_environment.history_search import search

        return search(self, pattern, context_lines, offset, count, page_size)

    def _ms_search(
        self,
        text: str,
        scope: str = "session",
        *,
        from_ts: str | None = None,
        to_ts: str | None = None,
        exclude_seen_sessions: bool = False,
        count_only: bool = False,
        group_by_session: bool = False,
        limit: int | None = None,
        offset: int = 0,
        snippet_max_chars: int | None = None,
    ) -> dict[str, Any] | int:
        """UTM-B1/B2 (flag ``trace_navigation_tools``): search THIS session's trace store."""
        from src.repl_environment.trace_navigation_tools import ms_search

        return ms_search(
            self,
            text,
            scope,
            from_ts=from_ts,
            to_ts=to_ts,
            exclude_seen_sessions=exclude_seen_sessions,
            count_only=count_only,
            group_by_session=group_by_session,
            limit=limit,
            offset=offset,
            snippet_max_chars=snippet_max_chars,
        )

    def _ms_expand(
        self,
        event_ids: list[int],
        scope: str = "session",
        *,
        window: int = 0,
    ) -> dict[str, Any]:
        """UTM-B1/B2 (flag ``trace_navigation_tools``): expand exact trace event ids of THIS session."""
        from src.repl_environment.trace_navigation_tools import ms_expand

        return ms_expand(self, event_ids, scope, window=window)

    def _invoke_script(self, script_id: str, **kwargs) -> Any:
        """Invoke a prepared script by ID.

        Args:
            script_id: Script identifier.
            **kwargs: Script arguments.

        Returns:
            Script result.
        """
        # INF-78 OAB-1: unavailable in a task_root-scoped request (no-op otherwise).
        from src.repl_environment.task_root import scope_refusal as _scope_refusal

        _scope_denial = _scope_refusal("SCRIPT")
        if _scope_denial is not None:
            raise PermissionError(_scope_denial)
        if self.script_registry is None:
            raise RuntimeError("No script registry configured")

        # Pass sandbox globals for code execution
        return self.script_registry.invoke(
            script_id,
            sandbox_globals=self._globals,
            **kwargs,
        )

    def _find_scripts(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Find scripts matching a natural language query.

        Args:
            query: Search query.
            limit: Maximum results to return.

        Returns:
            List of matching script info dicts.
        """
        if self.script_registry is None:
            return []

        matches = self.script_registry.find_scripts(query, limit=limit)
        return [
            {
                "id": m.script.id,
                "description": m.script.description,
                "score": round(m.score, 2),
                "matched_on": m.matched_on,
            }
            for m in matches
        ]
