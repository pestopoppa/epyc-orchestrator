"""External access tools for the REPL environment.

Network access (web_fetch) and sandboxed shell execution (run_shell).
"""

from __future__ import annotations

import logging
import shlex
import subprocess

from src.config import _registry_timeout
from src.repl_environment.tool_pin import popen_kwargs as _tool_pin_kwargs

logger = logging.getLogger(__name__)

# Default shell command timeout from registry
_SHELL_TIMEOUT = int(_registry_timeout("repl", "shell_command", 30))
_SHELL_OUTPUT_CHARS = 8000


def _collapse_progress(stream: bytes) -> bytes:
    """Keep the final frame on each physical line, recognizing CRLF as a newline."""
    if b"\r" not in stream:
        return stream
    return b"\n".join(line.rstrip(b"\r").rsplit(b"\r", 1)[-1] for line in stream.split(b"\n"))


def _shell_output(repl, stdout: bytes, stderr: bytes, *, status: str = "") -> str:
    """Render a bounded preview and register an intact spill for oversized output."""
    from src.repl_environment.codemode_guards import truncate_middle_output
    from src.tool_output.compress import bound_tool_output

    separator = b"\n[STDERR]\n" if stderr else b""
    preview = (_collapse_progress(stdout) + separator + _collapse_progress(stderr)).decode(
        "utf-8", errors="replace"
    )
    full_output = (stdout + separator + stderr).decode("utf-8", errors="surrogateescape")
    if len(full_output) <= _SHELL_OUTPUT_CHARS - len(status):
        return status + preview

    try:
        from src.repl_environment.history_search import recovery_pointer
        from src.repl_environment.knowledge_fence import check_path

        spill_dir = repl._session_artifact_dir
        spill_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        bounded = bound_tool_output(
            full_output, _SHELL_OUTPUT_CHARS - len(status), spill_dir=spill_dir,
            encoding_errors="surrogateescape",
        )
        path = bounded.spill_path
        if path is None:
            raise OSError("no spill was created")
        # A session owns only the exact registered file, including for a scoped request.
        pointer = recovery_pointer(str(path), 0, bounded.original_bytes)
        note = f"[full output: {pointer}]\n"
        if (
            len(note) + len(status) >= _SHELL_OUTPUT_CHARS
            or check_path(str(path)) is not None
            or not repl._register_session_artifact(str(path), repl.task_id)
        ):
            path.unlink(missing_ok=True)
            raise OSError("session artifact registration failed")
    except (OSError, ValueError):
        logger.debug("run_shell output spill failed", exc_info=True)
        note = "[ERROR: Full shell output spill failed]\n"

    bounded_preview, _ = truncate_middle_output(
        preview, max_chars=_SHELL_OUTPUT_CHARS - len(status) - len(note)
    )
    return status + note + bounded_preview


def _get_project_root() -> str:
    """Get project root from config with log-once fallback (A4-20)."""
    from src.repl_environment._paths import project_root_str

    return project_root_str()


class _ExternalAccessMixin:
    """Mixin providing network and shell access tools (_web_fetch, _run_shell).

    Required attributes (provided by REPLEnvironment.__init__):
        _exploration_calls: int — exploration call counter
        _exploration_log: ExplorationLog — exploration event history
    """

    @staticmethod
    def _audit(self, tool, text, cwd, started, aud, result) -> None:
        """SEC-EXEC-4: one durable record per call, refused/timed-out/errored included."""
        from src.repl_environment.exec_containment import audit_tool_call

        outcome = aud.get("outcome")
        refusal = aud.get("refusal")
        if outcome is None:
            if isinstance(result, str) and result.startswith("[ERROR"):
                outcome, refusal = "refused", result[:500]
            else:
                outcome = "ok"
        audit_tool_call(
            tool, text=text, cwd=aud.get("cwd", cwd), started=started, outcome=outcome,
            exit_code=aud.get("exit"), refusal=refusal,
            role=getattr(self, "role", None), request_id=getattr(self, "task_id", None),
            write_outside_root=aud.get("write_outside_root"), spawned_process=aud.get("spawned_process"),
        )

    def _web_fetch(self, url: str, max_chars: int = 10000) -> str:
        import time as _t

        started = _t.time()
        aud: dict = {}
        result = ""
        try:
            result = _ExternalAccessMixin._web_fetch_inner(self, url, max_chars, aud)
            return result
        finally:
            _ExternalAccessMixin._audit(self, "web_fetch", url, None, started, aud, result)

    def _web_fetch_inner(self, url: str, max_chars: int, aud: dict) -> str:
        """Fetch content from a URL.

        Args:
            url: URL to fetch (must be http or https).
            max_chars: Maximum characters to return (default 10000).

        Returns:
            Plain text content from the URL, truncated to max_chars.
        """
        self._exploration_calls += 1
        import requests

        # Validate URL
        if not url.startswith(("http://", "https://")):
            return "[ERROR: Only http/https URLs are allowed]"

        try:
            _headers = {"User-Agent": "Mozilla/5.0 (compatible; OrchestratorBot/1.0)"}
            from src.repl_environment.exec_containment import flag_enabled

            if flag_enabled("web_fetch_guard"):
                # SEC-EXEC-3: private/loopback/link-local/metadata deny, re-checked per redirect
                # hop and at connect time. Refusals are logged and audited with their reason.
                from src.repl_environment import web_guard

                try:
                    resp = web_guard.fetch(url, _headers, 30)
                except web_guard.WebGuardRefusal as refusal:
                    web_guard.log_refusal("web_fetch", url, str(refusal))
                    aud["outcome"] = "refused"
                    aud["refusal"] = str(refusal)
                    return f"[ERROR: WEB_FETCH DENIED: {refusal}]"
            else:
                resp = requests.get(url, timeout=30, headers=_headers)
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "")

            # Handle HTML - extract text
            if "text/html" in content_type:
                try:
                    from bs4 import BeautifulSoup

                    soup = BeautifulSoup(resp.text, "html.parser")
                    # Remove script and style elements
                    for elem in soup(["script", "style", "nav", "footer"]):
                        elem.decompose()
                    text = soup.get_text(separator="\n", strip=True)
                except ImportError:
                    # Fallback: basic tag stripping
                    import re

                    text = re.sub(r"<[^>]+>", "", resp.text)
            else:
                text = resp.text

            result = text[:max_chars]
            if len(text) > max_chars:
                result += f"\n[... truncated at {max_chars} chars, total: {len(text)}]"

            self._exploration_log.add_event("web_fetch", {"url": url}, result)
            return result

        except requests.exceptions.Timeout:
            aud["outcome"] = "timeout"
            return "[ERROR: Request timed out after 30s]"
        except requests.exceptions.RequestException as e:
            aud["outcome"] = "error"
            return f"[ERROR: Request failed: {e}]"
        except Exception as e:
            logger.debug("web_fetch failed", exc_info=True)
            aud["outcome"] = "error"
            return f"[ERROR: {type(e).__name__}: {e}]"

    def _run_shell(self, cmd: str, timeout: int = _SHELL_TIMEOUT) -> str:
        import time as _t

        started = _t.time()
        aud: dict = {}
        result = ""
        try:
            result = _ExternalAccessMixin._run_shell_inner(self, cmd, timeout, aud)
            return result
        finally:
            _ExternalAccessMixin._audit(self, "run_shell", cmd, None, started, aud, result)

    def _run_shell_inner(self, cmd: str, timeout: int, aud: dict) -> str:
        """Run a sandboxed shell command (read-only operations only).

        Args:
            cmd: Shell command to execute.
            timeout: Maximum execution time in seconds (from registry, max 120).

        Returns:
            Command output (stdout + stderr combined).
        """
        self._exploration_calls += 1

        # Parse command
        try:
            parts = shlex.split(cmd)
        except ValueError as e:
            return f"[ERROR: Invalid command syntax: {e}]"

        if not parts:
            return "[ERROR: Empty command]"

        # Allowlist of safe commands
        SAFE_COMMANDS = {
            "ls",
            "find",
            "wc",
            "du",
            "file",
            "head",
            "tail",
            "cat",
            "grep",
            "awk",
            "sed",
            "sort",
            "uniq",
            "tr",
            "cut",
            "git",
            "pwd",
            "whoami",
            "date",
            "echo",
            "printf",
            # python/python3 deliberately absent (SEC-EXEC-2): run_python_code is the
            # sanctioned Python path; a shell interpreter would bypass the exec refusals.
        }

        # Commands that are always blocked
        BLOCKED_COMMANDS = {
            "rm",
            "mv",
            "cp",
            "chmod",
            "chown",
            "chgrp",
            "dd",
            "mkfs",
            "mount",
            "umount",
            "kill",
            "pkill",
            "killall",
            "sudo",
            "su",
            "bash",
            "sh",
            "zsh",
            "csh",
            "wget",
            "curl",  # Blocked to prevent downloads
            "nc",
            "netcat",
            "ncat",  # Network tools
        }

        base_cmd = parts[0].split("/")[-1]  # Handle /usr/bin/ls -> ls

        if base_cmd in BLOCKED_COMMANDS:
            from src.denial_hints import blocked_command_message

            return blocked_command_message(base_cmd, SAFE_COMMANDS)

        if base_cmd not in SAFE_COMMANDS:
            return f"[ERROR: Command '{base_cmd}' not in allowlist: {sorted(SAFE_COMMANDS)}]"

        # Additional git restrictions
        if base_cmd == "git":
            if len(parts) > 1:
                git_subcmd = parts[1]
                safe_git = {"status", "log", "diff", "branch", "show", "ls-files", "rev-parse"}
                if git_subcmd not in safe_git:
                    return f"[ERROR: git {git_subcmd} not allowed. Safe: {sorted(safe_git)}]"

        # Timeout cap
        timeout = min(timeout, 120)

        try:
            # BEP harness (Phase 1, #5): run model shell/tests from the scratch task-root when
            # ORCHESTRATOR_EDIT_ROOT is active; else project root (default-off parity).
            from src.repl_environment.task_root import get_task_root, task_root_active

            _shell_cwd = str(get_task_root()) if task_root_active() else _get_project_root()
            aud["cwd"] = _shell_cwd
            # AP-54 eval knowledge fence (no-op unless the request carried `eval_fence`).
            from src.repl_environment.knowledge_fence import check_shell

            fence_denial = check_shell(parts, str(_shell_cwd))
            if fence_denial is not None:
                return f"[ERROR: {fence_denial}]"
            # INF-78 OAB-1: task_root-scoped request — no shell writers, reads confined to
            # task_root + read_roots (no-op without a request scope).
            from src.repl_environment.task_root import check_shell_scope

            scope_denial = check_shell_scope(parts, str(_shell_cwd))
            if scope_denial is not None:
                return f"[ERROR: {scope_denial}]"
            # SEC-EXEC-2: interpreter / find-awk-sed exec forms refused unscoped in production.
            from src.repl_environment.task_root import check_shell_exec

            exec_denial = check_shell_exec(parts)
            if exec_denial is not None:
                return f"[ERROR: {exec_denial}]"
            # AP-54: an ARMED eval request runs the command under kernel
            # enforcement (Landlock) when available; otherwise, and in
            # production, the launch is unchanged.
            from src.repl_environment.knowledge_fence import shell_fence_command

            from src.repl_environment import exec_sandbox
            from src.repl_environment.exec_containment import flag_enabled as _flag

            _use_broker_v6 = _flag("broker_v6_kernel_floor")
            _policy = exec_sandbox.current_policy()
            try:
                shell_argv, shell_env, shell_scratch = shell_fence_command(shlex.split(cmd))
                if shell_env is None:  # SEC-EXEC-1: unfenced children get the minimal env too
                    from src.repl_environment.exec_containment import child_env

                    shell_env = child_env(task_id=getattr(self, "task_id", None))
                    if not _use_broker_v6 and _policy is not None:  # SEC-EXEC-3/5: Landlock + seccomp, or refuse
                        shell_argv, _extra = exec_sandbox.wrap(
                            shell_argv, policy=_policy, extra_allow=[shell_env["HOME"], _shell_cwd],
                        )
                        shell_env.update(_extra)
            except exec_sandbox.ContainmentUnavailable as exc:
                reason = exec_sandbox.describe_refusal(exc)
                logger.warning("run_shell REFUSED: %s", reason)
                aud["outcome"] = "refused"
                aud["refusal"] = reason
                return f"[ERROR: {reason}]"

            if _flag("exec_write_flags"):  # SEC-EXEC-7 (static: run_shell has no shell syntax)
                from src.repl_environment import write_audit

                aud["write_outside_root"] = write_audit.shell_write_flag(
                    parts, str(_shell_cwd),
                    write_audit.allowed_write_roots([shell_env.get("HOME")]),
                )
            try:
                if _use_broker_v6 and shell_scratch is None:
                    from src.repl_environment import broker_v6
                    from src.tool_policy import TOOL_GROUPS

                    _b6_layers = getattr(self, "_broker_v6_policy_layers", ())
                    _b6_all_tools = getattr(
                        self,
                        "_broker_v6_all_tools",
                        TOOL_GROUPS["group:code"] | TOOL_GROUPS["group:read"],
                    )
                    _b6_wroots = getattr(self, "_broker_v6_writable_roots", None)
                    _b6_policy = broker_v6.lower_policy_chain_to_broker_v6(
                        _b6_layers,
                        _b6_all_tools,
                        writable_roots=_b6_wroots if _b6_wroots is not None else [shell_env["HOME"], _shell_cwd],
                        deny_paths=getattr(self, "_broker_v6_deny_paths", ()),
                        protected_paths=getattr(self, "_broker_v6_protected_paths", ()),
                        allow_endpoints=getattr(self, "_broker_v6_allow_endpoints", ()),
                        context=getattr(self, "_broker_v6_policy_context", None),
                    )
                    try:
                        _b6_res = broker_v6.run_contained(
                            shell_argv,
                            policy=_b6_policy,
                            cwd=str(_shell_cwd),
                            env=shell_env,
                            timeout=timeout,
                            capture_raw=True,
                        )
                    except (broker_v6.BrokerV6Unavailable, broker_v6.BrokerV6PolicyRefused) as exc:
                        reason = broker_v6.describe_refusal(exc)
                        logger.warning("run_shell REFUSED (broker-v6): %s", reason)
                        aud["outcome"] = "refused"
                        aud["refusal"] = reason
                        return f"[ERROR: {reason}]"
                    if _b6_res.timed_out:
                        stdout, stderr = _b6_res.raw_output
                        raise subprocess.TimeoutExpired(shell_argv, timeout, stdout, stderr)
                    _b6_note = broker_v6.shim_failure_note(_b6_res.returncode, _b6_res.stderr)
                    if _b6_note is not None:
                        reason = broker_v6.describe_refusal(_b6_note)
                        logger.warning("run_shell REFUSED (broker-v6): %s", reason)
                        aud["exit"] = _b6_res.returncode
                        aud["outcome"] = "refused"
                        aud["refusal"] = reason
                        return f"[ERROR: {reason}]"
                    result = subprocess.CompletedProcess(
                        shell_argv, _b6_res.returncode, *_b6_res.raw_output
                    )
                else:
                    result = subprocess.run(
                        shell_argv,
                        capture_output=True,
                        timeout=timeout,
                        cwd=_shell_cwd,  # task-root under A/B, else project root
                        env=shell_env,
                        **_tool_pin_kwargs(),
                    )
            finally:
                if shell_scratch is not None:
                    import shutil

                    shutil.rmtree(shell_scratch, ignore_errors=True)

            aud["exit"] = result.returncode
            _shim_note = (
                exec_sandbox.shim_failure_note(
                    result.returncode, result.stderr.decode("utf-8", errors="replace")
                ) if _policy is not None else None
            )
            if _shim_note is not None:  # the kernel layer could not be applied: visible refusal
                reason = exec_sandbox.describe_refusal(_shim_note)
                logger.warning("run_shell REFUSED: %s", reason)
                aud["outcome"] = "refused"
                aud["refusal"] = reason
                return f"[ERROR: {reason}]"
            output = _shell_output(self, result.stdout, result.stderr)

            self._exploration_log.add_event("run_shell", {"cmd": cmd}, output)
            if self._exploration_log.supersede_log is not None and self._exploration_log.supersede_log:
                self._exploration_log.supersede_log[-1]["exit_code"] = result.returncode
                if result.returncode != 0:
                    self._exploration_log.supersede_log[-1]["is_error"] = True
            return output

        except subprocess.TimeoutExpired as exc:
            aud["outcome"] = "timeout"
            status = f"[ERROR: Command timed out after {timeout}s]"
            if not (exc.stdout or exc.stderr):
                return status
            return _shell_output(self, exc.stdout or b"", exc.stderr or b"", status=f"{status}\n")
        except Exception as e:
            aud["outcome"] = "error"
            logger.debug("run_shell failed", exc_info=True)
            return f"[ERROR: {type(e).__name__}: {e}]"

    def _run_python_code(
        self, code: str, stdin_data: str = "", timeout: int = 60,
    ) -> str:
        import time as _t

        started = _t.time()
        aud: dict = {}
        result = ""
        try:
            result = _ExternalAccessMixin._run_python_code_inner(self, code, stdin_data, timeout, aud)
            return result
        finally:
            _ExternalAccessMixin._audit(self, "run_python_code", code, None, started, aud, result)

    def _run_python_code_inner(
        self, code: str, stdin_data: str, timeout: int, aud: dict,
    ) -> str:
        """Run a Python code string as a subprocess.

        Convenience wrapper: writes code to a temp file, runs it with python3,
        and returns stdout/stderr.  Use this instead of exec() for testing
        solutions that need stdin/stdout.

        Args:
            code: Python source code to run.
            stdin_data: Optional input to feed via stdin.
            timeout: Max execution time in seconds (capped at 120).

        Returns:
            Combined stdout + stderr output.
        """
        # INF-78 OAB-1: unavailable in a task_root-scoped request (no-op otherwise).
        from src.repl_environment.task_root import scope_refusal as _scope_refusal

        _scope_denial = _scope_refusal('run_python_code')
        if _scope_denial is not None:
            return f"[ERROR: {_scope_denial}]"
        from src.repl_environment.unicode_sanitizer import sanitize_code_unicode

        code = sanitize_code_unicode(code)
        self._exploration_calls += 1
        # AP-54 eval knowledge fence (no-op unless armed on this request).
        from src.repl_environment.knowledge_fence import check_python_source

        fence_denial = check_python_source(code)
        if fence_denial is not None:
            return f"[ERROR: {fence_denial}]"
        timeout = min(timeout, 120)

        import tempfile
        import os

        try:
            from src.config import get_config as _gc
            tmp_dir = str(_gc().paths.tmp_dir)
        except Exception:
            tmp_dir = "/mnt/raid0/llm/tmp"
        os.makedirs(tmp_dir, exist_ok=True)

        fence_launch = None
        # AP-54: a fenced request runs in a private per-call directory (its only
        # fully readable scratch space under kernel enforcement). None in production.
        from src.repl_environment.knowledge_fence import python_fence_run_dir

        fence_run_dir = python_fence_run_dir(tmp_dir)
        script_dir = fence_run_dir or tmp_dir
        from src.repl_environment import exec_sandbox
        from src.repl_environment.exec_containment import flag_enabled as _flag

        _policy = exec_sandbox.current_policy()
        _use_broker_v6 = _flag("broker_v6_kernel_floor")
        _write_flags = _flag("exec_write_flags")
        side_file = None
        _write_roots: list[str] = []
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", dir=script_dir, delete=False,
            ) as f:
                f.write(code)
                script_path = f.name

            # AP-54: under an eval fence (armed or control arm) the child runs
            # behind the audit-hook bootstrap; production launches exactly as before.
            from src.repl_environment.knowledge_fence import python_fence_launch

            from src.repl_environment.exec_containment import child_env

            aud["cwd"] = tmp_dir if fence_run_dir is None else script_dir
            try:
                fence_launch = python_fence_launch(script_path, script_dir)
                if fence_launch is None:
                    _env = child_env(task_id=getattr(self, "task_id", None))  # SEC-EXEC-1: no inherited API secrets
                    _argv = ["python3", script_path]
                    if _write_flags:  # SEC-EXEC-7: audit-hook bootstrap + side file (flag off: unchanged launch)
                        from src.repl_environment import write_audit

                        _fd, side_file = tempfile.mkstemp(prefix=".write_audit.", dir=tmp_dir)
                        os.close(_fd)
                        _env[write_audit.SIDE_FILE_ENV] = side_file
                        _argv = write_audit.python_argv(script_path)
                        _write_roots = write_audit.allowed_write_roots([_env.get("HOME"), tmp_dir])
                    if _use_broker_v6:
                        from src.repl_environment import broker_v6
                        from src.tool_policy import TOOL_GROUPS

                        _b6_layers = getattr(self, "_broker_v6_policy_layers", ())
                        _b6_all_tools = getattr(
                            self,
                            "_broker_v6_all_tools",
                            TOOL_GROUPS["group:code"] | TOOL_GROUPS["group:read"],
                        )
                        _b6_wroots = getattr(self, "_broker_v6_writable_roots", None)
                        _b6_policy = broker_v6.lower_policy_chain_to_broker_v6(
                            _b6_layers,
                            _b6_all_tools,
                            writable_roots=_b6_wroots if _b6_wroots is not None else [_env["HOME"], tmp_dir],
                            deny_paths=getattr(self, "_broker_v6_deny_paths", ()),
                            protected_paths=getattr(self, "_broker_v6_protected_paths", ()),
                            allow_endpoints=getattr(self, "_broker_v6_allow_endpoints", ()),
                            context=getattr(self, "_broker_v6_policy_context", None),
                        )
                        try:
                            _b6_res = broker_v6.run_contained(
                                _argv,
                                policy=_b6_policy,
                                cwd=tmp_dir,
                                env=_env,
                                stdin_data=stdin_data or None,
                                timeout=timeout,
                            )
                        except (broker_v6.BrokerV6Unavailable, broker_v6.BrokerV6PolicyRefused) as exc:
                            reason = broker_v6.describe_refusal(exc)
                            logger.warning("run_python_code REFUSED (broker-v6): %s", reason)
                            aud["outcome"] = "refused"
                            aud["refusal"] = reason
                            return f"[ERROR: {reason}]"
                        if _b6_res.timed_out:
                            raise subprocess.TimeoutExpired(_argv, timeout)
                        _b6_note = broker_v6.shim_failure_note(_b6_res.returncode, _b6_res.stderr)
                        if _b6_note is not None:
                            reason = broker_v6.describe_refusal(_b6_note)
                            logger.warning("run_python_code REFUSED (broker-v6): %s", reason)
                            aud["exit"] = _b6_res.returncode
                            aud["outcome"] = "refused"
                            aud["refusal"] = reason
                            return f"[ERROR: {reason}]"
                        result = subprocess.CompletedProcess(
                            _argv, _b6_res.returncode, _b6_res.stdout, _b6_res.stderr
                        )
                    else:
                        if _policy is not None:  # SEC-EXEC-3/5: Landlock + seccomp, or refuse
                            _argv, _extra = exec_sandbox.wrap(
                                _argv, policy=_policy, extra_allow=[_env["HOME"], tmp_dir],
                            )
                            _env.update(_extra)
                        result = subprocess.run(
                            _argv,
                            input=stdin_data or None,
                            capture_output=True,
                            text=True,
                            timeout=timeout,
                            cwd=tmp_dir,
                            env=_env,
                            **_tool_pin_kwargs(),
                        )
                else:
                    result = subprocess.run(
                        fence_launch.argv,
                        input=stdin_data or None,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        cwd=script_dir,
                        env=fence_launch.env,
                        **_tool_pin_kwargs(),
                    )
            except exec_sandbox.ContainmentUnavailable as exc:
                reason = exec_sandbox.describe_refusal(exc)
                logger.warning("run_python_code REFUSED: %s", reason)
                aud["outcome"] = "refused"
                aud["refusal"] = reason
                return f"[ERROR: {reason}]"

            _shim_note = (
                exec_sandbox.shim_failure_note(result.returncode, result.stderr) if _policy is not None else None
            )
            if _shim_note is not None:  # the kernel layer could not be applied: visible refusal
                reason = exec_sandbox.describe_refusal(_shim_note)
                logger.warning("run_python_code REFUSED: %s", reason)
                aud["exit"] = result.returncode
                aud["outcome"] = "refused"
                aud["refusal"] = reason
                return f"[ERROR: {reason}]"

            aud["exit"] = result.returncode
            output = result.stdout
            if result.stderr:
                output += "\n[STDERR]\n" + result.stderr

            if len(output) > 8000:
                output = output[:8000] + "\n[... truncated at 8000 chars]"

            self._exploration_log.add_event(
                "run_python_code",
                {"code_len": len(code), "has_stdin": bool(stdin_data)},
                output,
            )
            if self._exploration_log.supersede_log is not None and self._exploration_log.supersede_log:
                import hashlib

                last_rec = self._exploration_log.supersede_log[-1]
                last_rec["exit_code"] = result.returncode
                last_rec["args"]["code_sha256"] = hashlib.sha256(
                    code.encode("utf-8", "replace")
                ).hexdigest()
                if result.returncode != 0:
                    last_rec["is_error"] = True
            return output

        except subprocess.TimeoutExpired:
            aud["outcome"] = "timeout"
            return f"[ERROR: Python code timed out after {timeout}s]"
        except Exception as e:
            aud["outcome"] = "error"
            logger.debug("run_python_code failed", exc_info=True)
            return f"[ERROR: {type(e).__name__}: {e}]"
        finally:
            if side_file is not None:
                from src.repl_environment import write_audit

                aud["write_outside_root"], aud["spawned_process"] = write_audit.read_python_flags(
                    side_file, _write_roots,
                )
                try:
                    os.unlink(side_file)
                except OSError:
                    pass
            try:
                os.unlink(script_path)
            except Exception:
                pass
            if fence_launch is not None:
                from src.repl_environment.knowledge_fence import fold_python_touched

                fold_python_touched(fence_launch.touched_file)
            if fence_run_dir is not None:
                import shutil

                shutil.rmtree(fence_run_dir, ignore_errors=True)
