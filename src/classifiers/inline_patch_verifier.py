"""Verify unified diffs against source files embedded in a prompt."""

import json
import re
from dataclasses import dataclass

_CONTEXT = re.compile(r"(?m)(?:^|\r?\n)---[ \t]+CONTEXT[ \t]+---[ \t]*\r?$")
_SECTION = re.compile(r"(?m)^\[([^\[\]\r\n]+)\]\r?\n")
_FILE = re.compile(
    r"(?:[\w./-]*/[\w./-]+|[\w.-]+\.(?:py|cpp|h|c|md|json|yaml|yml|sh|ts|js|toml|txt))"
)
_CHUNK = re.compile(r"# --- lines \d+-\d+ of \d+ ---")
_NUMBERED = re.compile(r"(\d+):(?: (.*))?")
_FENCE = re.compile(r"(?mi)^[ \t]*```(?:diff|patch)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$", re.S)
_PATCH = re.compile(
    r"(?m)^(?:diff --git [^\n]*\n(?:[a-z][^\n]*\n)*)?"
    r"--- ([^\t\n]+)(?:\t[^\n]*)?\n\+\+\+ ([^\t\n]+)(?:\t[^\n]*)?\n"
)
_HUNK = re.compile(r"(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@([^\n]*)\n")
_NO_NEWLINE = r"\ No newline at end of file"


@dataclass
class PatchVerifyResult:
    has_diff: bool
    verified: bool
    repaired: bool
    normalized_answer: str
    reason: str
    target_files: tuple[str, ...]


def _path(path: str, prefix: str = "a/") -> str:
    return path.removeprefix(prefix).removeprefix("./")


def extract_context_files(prompt: str, context: str | None = None) -> dict[str, str]:
    sections = _CONTEXT.split(prompt)[1:] + _CONTEXT.split(context or "")
    files = {}
    mappings = []
    has_parent = False
    for section in sections:
        headers = list(_SECTION.finditer(section))
        boundaries = []
        for index, header in enumerate(headers):
            name = header[1]
            has_parent |= name == "files_at_parent"
            end = headers[index + 1].start() if index + 1 < len(headers) else len(section)
            content = section[header.end() : end]
            mapping = None
            if content.lstrip().startswith("{"):
                try:
                    value = json.loads(content)
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(value, dict) and all(isinstance(v, str) for v in value.values()):
                        mapping = value
                        mappings.append((name, mapping))
            is_file = _FILE.fullmatch(name) is not None
            if is_file or mapping is not None or name in {"files_at_parent", "targeted_tests"}:
                boundaries.append((header, is_file and mapping is None))
        for index, (header, is_file) in enumerate(boundaries):
            if is_file:
                following = boundaries[index + 1][0] if index + 1 < len(boundaries) else None
                content = section[header.end() : following.start() if following else len(section)]
                files[_path(header[1])] = content.removesuffix("\n\n") if following else content
    for name, mapping in mappings:
        if name != "targeted_tests" or not has_parent:
            files.update(
                (_path(path), content) for path, content in mapping.items() if _FILE.fullmatch(path)
            )
    return files


def extract_diff_block(answer: str) -> str | None:
    if match := _FENCE.search(answer):
        return match[1].removesuffix("\n")
    if match := re.search(r"(?m)^--- ", answer):
        return re.sub(r"(?m)\n[ \t]*```[ \t]*\r?\n?\Z", "", answer[match.start() :]).removesuffix(
            "\n"
        )
    return None


def _source_lines(content: str) -> dict[int, str]:
    lines = content.splitlines(keepends=True)
    excerpt = [line.rstrip("\r\n") for line in lines if not _CHUNK.fullmatch(line.rstrip("\r\n"))]
    numbered = [match for line in excerpt if (match := _NUMBERED.fullmatch(line))]
    if numbered and 2 * len(numbered) >= len(excerpt):
        return {int(match[1]): (match[2] or "") + "\n" for match in numbered}
    return dict(enumerate(lines, 1))


def _match_at(source, old, start, minimum):
    if not old:
        valid_gap = start in source or start + 1 in source or (start == 0 and not source)
        return (start if start >= minimum - 1 and valid_gap else None), False
    if start >= minimum and all(source.get(start + i) == line for i, line in enumerate(old)):
        return start, False
    for strip in (False, True) if len(old) >= 2 else (False,):
        needle = [line.strip() for line in old] if strip else old
        haystack = {i: line.strip() for i, line in source.items()} if strip else source
        hits = [
            anchor
            for anchor, line in haystack.items()
            if line == needle[0]
            and all(haystack.get(anchor + i) == expected for i, expected in enumerate(needle))
        ]
        if hits:
            return (hits[0] if len(hits) == 1 and hits[0] >= minimum else None), strip
    return None, False


def _apply(body, source, path):
    hunks = list(_HUNK.finditer(body))
    if not hunks or hunks[0].start():
        raise ValueError(f"{path}: missing or malformed hunk header")
    output, minimum, delta, changed = [], 1, 0, False
    for index, hunk in enumerate(hunks):
        end = hunks[index + 1].start() if index + 1 < len(hunks) else len(body)
        payload = body[hunk.end() : end]
        rows = []
        for line in payload.split("\n"):
            if line == _NO_NEWLINE and rows:
                kind, previous = rows[-1]
                rows[-1] = kind, previous.removesuffix("\n")
            elif line[:1] in (" ", "-", "+"):
                rows.append((line[0], line[1:] + "\n"))
            elif line:
                raise ValueError(f"{path}: hunk {index + 1}: invalid line {line!r}")
        if not any(kind in "+-" for kind, _ in rows):
            raise ValueError("empty_hunk")
        old = [line for kind, line in rows if kind != "+"]
        new_count = sum(kind != "-" for kind, _ in rows)
        old_start, old_count, new_start, stated_new_count = (
            int(value or 1) for value in hunk.groups()[:4]
        )
        stated = old_start
        if not old and old_count:
            stated -= 1
        anchor, stripped = _match_at(source, old, stated, minimum)
        if anchor is None:
            mismatch = next((i for i, line in enumerate(old) if source.get(stated + i) != line), 0)
            line = old[mismatch].rstrip("\n") if old else ""
            raise ValueError(f"{path}: hunk {index + 1}: no unique match at {line!r}")
        actual_new_start = anchor + delta + (not old) - (not new_count)
        actual_header = (anchor, len(old), actual_new_start, new_count)
        changed |= stripped or actual_header != (old_start, old_count, new_start, stated_new_count)
        output.append(f"@@ -{anchor},{len(old)} +{actual_new_start},{new_count} @@{hunk[5]}")
        cursor = anchor
        for kind, line in rows:
            if kind != "+":
                line = source[cursor]
                cursor += 1
            output.append(kind + line.removesuffix("\n"))
            if not line.endswith("\n"):
                output.append(_NO_NEWLINE)
        minimum = cursor if old else anchor + 1
        delta += new_count - len(old)
    return "\n".join(output), changed


def verify_and_repair_inline_patch(
    answer: str, prompt: str, context: str | None = None
) -> PatchVerifyResult:
    diff = extract_diff_block(answer)
    if diff is None:
        return PatchVerifyResult(False, False, False, answer, "no_diff_block", ())
    diff = diff.replace("\r\n", "\n")
    patches = list(_PATCH.finditer(diff))
    targets = tuple(
        _path(patch[2], "b/") if patch[2] != "/dev/null" else _path(patch[1]) for patch in patches
    )
    files = extract_context_files(prompt, context)
    if not files:
        return PatchVerifyResult(True, True, False, answer, "no_context_files", targets)
    if not patches:
        return PatchVerifyResult(True, False, False, answer, "missing_file_headers", targets)
    parts, repaired = [], False
    try:
        for index, (patch, path) in enumerate(zip(patches, targets, strict=True)):
            end = patches[index + 1].start() if index + 1 < len(patches) else len(diff)
            part = diff[patch.start() : end].rstrip("\n")
            matches = (
                [path]
                if path in files
                else [key for key in files if key.endswith("/" + path) or path.endswith("/" + key)]
            )
            if len(matches) > 1:
                raise ValueError(f"{path}: ambiguous context file")
            if matches:
                if patch[1] == "/dev/null" or patch[2] == "/dev/null" or _path(patch[1]) != path:
                    raise ValueError(f"{path}: expected an in-place source edit")
                source = _source_lines(files[matches[0]])
                hunks, changed = _apply(diff[patch.end() : end], source, path)
                repaired |= changed
                if changed:
                    part = diff[patch.start() : patch.end()] + hunks
            parts.append(part)
    except ValueError as exc:
        return PatchVerifyResult(True, False, False, answer, str(exc), targets)
    normalized = "```diff\n" + "\n".join(filter(None, parts)) + "\n```" if repaired else answer
    reason = "repaired" if repaired else "verified"
    return PatchVerifyResult(True, True, repaired, normalized, reason, targets)


def build_patch_repair_prompt(base_prompt: str, reason: str, previous_answer: str) -> str:
    return (
        f"{base_prompt}\n\nThe previous patch failed verification: {reason}\n"
        "Output ONLY a valid ```diff block matching exact lines from the provided context.\n"
        f"Previous answer:\n{previous_answer[-3000:]}"
    )
