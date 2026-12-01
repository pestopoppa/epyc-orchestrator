"""AP-54 fence path rules: standalone, stdlib-only, import-free.

This file is the single source of the path classification rules. Two places use it:
``knowledge_fence`` imports it, and the ``run_python_code`` audit-hook bootstrap
embeds its SOURCE TEXT verbatim into the child interpreter. That second use is why
it must not import anything outside the stdlib and must not use relative imports.
"""

import os

KNOWLEDGE_SUBDIRS = ("wiki", "handoffs", "research", "progress")
KNOWLEDGE_NESTED = (("docs", "chapters"),)
KNOWLEDGE_CHECKOUT_PREFIXES = ("epyc-root", "root-archetype")
GOLD_PAIRS = (("benchmarks", "prompts"), ("benchmarks", "results"), ("data", "kb_rag"))
GOLD_BASENAMES = ("sentinel_questions.yaml", "tool_sentinels.yaml")
PHYSREASON_DIR = "PhysReason_full"
PYTHON_EXECUTABLE_PREFIXES = ("python", "pypy")
RECURSIVE_COMMANDS = ("find", "du", "tree", "rg", "fd")

# Per-layer recursion policy (A4-19):
# - knowledge_fence._check_shell treats `grep` as recursive only with -r/-R/--recursive.
# - _fence_audit_hook uses HOOK_RECURSIVE_COMMANDS, which treats `grep`/`ag`/`ack`/`rg`
#   and archive/copy tools as unconditionally recursive for defense-in-depth.
HOOK_RECURSIVE_COMMANDS = frozenset(RECURSIVE_COMMANDS) | frozenset({
    "tar", "cp", "rsync", "zip", "git", "scp", "7z", "cpio", "rg", "ag", "ack", "grep",
})
HOOK_INTERPRETER_SUFFIXES = (
    "perl", "ruby", "node", "php", "lua", "tclsh", "Rscript",
    "julia", "deno", "bun", "busybox",
)
SHELL_OPERATORS = frozenset({
    ";", "&&", "||", "|", "&", "(", ")", "|&", ";;", ">", "<", ">>",
})
COMMAND_WRAPPERS = frozenset({
    "env", "timeout", "nice", "nohup", "xargs", "stdbuf", "time", "exec",
    "command", "setsid", "taskset", "numactl", "sudo", "doas", "chroot",
    "unshare", "nsenter", "flock", "ionice", "chrt", "watch", "parallel",
})
SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "fish", "csh", "tcsh"})
SHELL_META = ("$", "`", "*", "?", "[", "{", "~")
CTYPES_FENCE_SYMBOLS = frozenset({
    "open", "open64", "openat", "openat64", "openat2", "fopen", "fopen64", "freopen",
    "opendir", "fdopendir", "scandir", "scandirat", "nftw", "ftw", "fts_open", "creat",
    "syscall", "execve", "execv", "execvp", "execvpe", "execl", "execlp", "fexecve",
    "system", "popen", "posix_spawn", "posix_spawnp", "fork", "vfork", "clone",
    "dlopen", "dlmopen", "readlink", "readlinkat", "name_to_handle_at",
    "open_by_handle_at", "sendfile", "copy_file_range", "splice", "mmap", "mmap64",
    "link", "linkat", "rename", "renameat", "renameat2", "symlink", "symlinkat", "chdir",
    "fchdir", "getdents", "getdents64",
})
INTEGRITY_EVENTS = frozenset({
    "gc.get_objects", "gc.get_referrers", "gc.get_referents",
    "sys._current_frames", "sys._current_exceptions",
    "sys.setprofile", "sys.settrace",
})


def is_recursive_ls_flag(flag):
    """True when ``flag`` enables recursive listing in ``ls``."""
    return flag == "--recursive" or (flag.startswith("-") and not flag.startswith("--") and "R" in flag)


def is_recursive_grep_flag(flag):
    """True when ``flag`` enables recursive search in ``grep``."""
    if flag in ("-r", "-R", "--recursive", "--dereference-recursive"):
        return True
    return flag.startswith("-") and not flag.startswith("--") and ("r" in flag[1:] or "R" in flag[1:])


def parse_argv(
    words,
    commands,
    cwd,
    recursive_commands=None,
    grep_flag_aware=False,
    exists_fn=None,
    basename_fn=None,
    join_fn=None,
):
    """Pure argv analysis shared by the audit hook and shell checks (A4-19).

    Expands wrapper commands, determines whether the command is recursive under
    the caller's explicit ``recursive_commands`` policy, and extracts path-like
    positional/flag-value arguments.

    Returns ``(expanded_commands, path_words, recursive)``.
    """
    _exists = exists_fn or os.path.exists
    _basename = basename_fn or os.path.basename
    _join = join_fn or os.path.join
    _rec_cmds = HOOK_RECURSIVE_COMMANDS if recursive_commands is None else recursive_commands

    expanded = list(commands)
    for i, word in enumerate(words):
        if _basename(word) in COMMAND_WRAPPERS:
            for follower in words[i + 1:]:
                if follower in SHELL_OPERATORS:
                    break
                if not follower.startswith("-"):
                    expanded.append(_basename(follower))

    flags = [w for w in words if w.startswith("-")]
    recursive = any(c in _rec_cmds for c in expanded) or (
        "ls" in expanded and any(is_recursive_ls_flag(f) for f in flags)
    )
    if not recursive and grep_flag_aware and "grep" in expanded:
        recursive = any(is_recursive_grep_flag(f) for f in flags)

    path_words = []
    for word in words:
        if word in SHELL_OPERATORS or (_basename(word) in expanded and "/" not in word):
            continue
        value = word.split("=", 1)[1] if word.startswith("--") and "=" in word else word
        if not value or value.startswith("-"):
            continue
        if "/" in value or value in (".", "..") or _exists(_join(cwd, value)):
            path_words.append(value)

    return expanded, path_words, recursive


def is_under(path, root):
    root = root.rstrip("/") or "/"
    if root == "/":
        return True
    return path == root or path.startswith(root + "/")


def component_reason(path):
    """Classify a normalized absolute path by its components alone."""
    parts = [p for p in path.split("/") if p]
    if path.startswith("/workspace/") and len(parts) >= 2:
        if parts[1] in KNOWLEDGE_SUBDIRS or tuple(parts[1:3]) in KNOWLEDGE_NESTED:
            return "knowledge_root"
    for i, part in enumerate(parts[:-1]):
        if part.startswith(KNOWLEDGE_CHECKOUT_PREFIXES):
            if parts[i + 1] in KNOWLEDGE_SUBDIRS or tuple(parts[i + 1 : i + 3]) in KNOWLEDGE_NESTED:
                return "knowledge_root"
        if (part, parts[i + 1]) in GOLD_PAIRS:
            return "knowledge_root" if part == "data" else "eval_gold"
        if part == PHYSREASON_DIR:
            # <PhysReason_full>/<problem>/images/... is the served image; the rest
            # (problem.json) carries the solution.
            if not (len(parts) > i + 2 and parts[i + 2] == "images"):
                return "eval_gold"
    if parts and parts[-1] in GOLD_BASENAMES:
        return "eval_gold"
    return None


def safe_realpath(path):
    """``os.path.realpath`` that never raises; ``None`` when it cannot resolve."""
    try:
        return os.path.realpath(path).rstrip("/") or "/"
    except (OSError, ValueError):
        return None


def candidates(path, cwd):
    """(lexical, real-or-None) spellings of ``path`` resolved against ``cwd``."""
    raw = os.path.expanduser(path)
    if not os.path.isabs(raw):
        raw = os.path.join(cwd, raw)
    lexical = os.path.normpath(raw)
    return lexical, safe_realpath(raw)


def classify(path, cwd, fenced_dirs, explicit_roots, tree_only=(), tree=False):
    """Why ``path`` is fenced, or ``None``.

    ``fenced_dirs`` are the concrete fenced directories (the knowledge folders of
    every discovered checkout, and every gold directory), and ``explicit_roots``
    are extra fenced files and roots. ``tree_only`` are directories whose
    component rule is finer than a prefix (PhysReason keeps its images readable);
    they count only as walk roots. With ``tree=True``, a directory that CONTAINS
    fenced data is refused too (a recursive walk root). A path that cannot be
    resolved is reported as ``unresolvable_path``.
    """
    lexical, real = candidates(path, cwd)
    spellings = [lexical] if real in (None, lexical) else [lexical, real]
    for cand in spellings:
        reason = component_reason(cand)
        if reason:
            return reason
        for root in explicit_roots:
            if is_under(cand, root):
                return "knowledge_root"
        for root in fenced_dirs:
            if is_under(cand, root):
                return "eval_gold" if component_reason(root + "/x") == "eval_gold" else "knowledge_root"
    if tree:
        for cand in spellings:
            if cand == "/":
                return "walk_contains_fenced_root"
            for root in list(fenced_dirs) + list(explicit_roots) + list(tree_only):
                if is_under(root, cand):
                    return "walk_contains_fenced_root"
    if real is None:
        return "unresolvable_path"
    return None
