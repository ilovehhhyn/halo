"""Builds the redacted archive of coding-agent session logs that the competition calls trajectories.

Input contract: a selection file (JSON) that names the Claude Code project folder, the session
IDs to take from it, and the Codex rollout files. Output: `trajectories.tar.gz` and a copy of
its `MANIFEST.json` in the output folder. Text files are redacted line by line: secrets, the
text of the participant's private instruction files, and the participant's name and account
names. Binary files (screenshots, PDFs) and embedded base64 images are left out, because no
text scan can clear them. The build fails if a redaction breaks a JSON line, or if a second
scan of the written archive still finds anything to redact.

Run with: uv run --no-project --python 3.12 --with pyahocorasick python build_trajectories.py ...
"""

# ruff: noqa: T201
import argparse
import dataclasses
import gzip
import hashlib
import io
import json
import pathlib
import re
import sys
import tarfile

import ahocorasick

SELECTION_KEYS = frozenset({"claude_code_project_dir", "claude_code_sessions", "codex_sessions_dir", "codex_rollouts"})
TEXT_SUFFIXES = frozenset({".jsonl", ".json", ".txt", ".md"})
# A literal shorter than this is too likely to be an ordinary word or number to redact safely.
MINIMUM_LITERAL_LENGTH = 12
# A line of a private document shorter than this (a heading, a code fence) is removed only inside
# the document's own quoted block; elsewhere it is ordinary text.
MINIMUM_PRIVATE_LINE_LENGTH = 16
ARCHIVE_NAME = "trajectories.tar.gz"
MANIFEST_NAME = "MANIFEST.json"
ARCHIVE_ROOT = "trajectories"
IMAGE_PLACEHOLDER = "[IMAGE OMITTED]"
PRIVATE_PLACEHOLDER = "[PRIVATE INSTRUCTIONS REMOVED]"
LIST_MARKER = re.compile(r"^(?:[-*>#]+|\d+\.)\s+")
SENTENCE_BREAK = re.compile(r"(?<=[.;:?!])\s+")

# Embedded images are removed before the secret patterns run: long base64 runs match them by chance.
IMAGE_PATTERNS = (
    re.compile(r'(\\?"data\\?":\s*\\?")[A-Za-z0-9+/=]{2000,}'),
    re.compile(r"(data:image/[a-z+]+;base64,)[A-Za-z0-9+/=]{200,}"),
)

# Each pattern's last group is the secret; any earlier text of the match is kept.
SECRET_PATTERNS = {
    "anthropic_key": re.compile(r"()\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "openai_key": re.compile(r"()\bsk-(?:proj-)?[A-Za-z0-9]{32,}"),
    "huggingface_token": re.compile(r"()\bhf_[A-Za-z0-9]{30,}"),
    "github_token": re.compile(r"()\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})"),
    "aws_access_key": re.compile(r"()\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "modal_token": re.compile(r"()\ba[ks]-[A-Za-z0-9]{20,}\b"),
    "slack_token": re.compile(r"()\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    "private_key": re.compile(r"()-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----"),
    "json_web_token": re.compile(r"()\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "bearer_token": re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/-]{20,}=*"),
    "lovable_preview_receipt": re.compile(r"(__lovable_receipt=)[A-Za-z0-9._%-]{12,}"),
    "assigned_secret": re.compile(
        r"(\b[A-Z0-9_]*(?:API_?KEY|SECRET|TOKEN|PASSWORD)[A-Z0-9_]*\\?[\"']?\s*[=:]\s*\\?[\"']?)"
        r"(?=[A-Za-z0-9_+=-]*[0-9])(?=[A-Za-z0-9_+=-]*[A-Za-z])[A-Za-z0-9_+=-]{20,}"
    ),
}


class TrajectoryBuildError(Exception):
    """Reports a selection, input or verification failure of the trajectory build."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Selection:
    """The session logs that belong to this submission."""

    claude_code_project_dir: pathlib.Path
    claude_code_sessions: tuple[str, ...]
    codex_sessions_dir: pathlib.Path
    codex_rollouts: tuple[str, ...]


@dataclasses.dataclass(frozen=True, kw_only=True)
class SourceFile:
    """One file on disk and the path it takes inside the archive."""

    source: pathlib.Path
    archive_path: str


@dataclasses.dataclass(frozen=True, kw_only=True)
class Redactor:
    """Everything one line is checked against, in the order `redact_line` applies it."""

    secret_literals: tuple[str, ...]
    private_blocks: tuple[re.Pattern, ...]
    private_lines: ahocorasick.Automaton | None
    replacements: tuple[tuple[str, str], ...]


def parse_selection(text: str) -> Selection:
    """Parse the selection file, rejecting unknown or missing keys."""
    raw = json.loads(text)
    if set(raw) != SELECTION_KEYS:
        raise TrajectoryBuildError(f"selection keys must be exactly {sorted(SELECTION_KEYS)}; got {sorted(raw)}")
    return Selection(
        claude_code_project_dir=pathlib.Path(raw["claude_code_project_dir"]).expanduser(),
        claude_code_sessions=tuple(sorted(raw["claude_code_sessions"])),
        codex_sessions_dir=pathlib.Path(raw["codex_sessions_dir"]).expanduser(),
        codex_rollouts=tuple(sorted(raw["codex_rollouts"])),
    )


def read_secret_literals(sources: list[pathlib.Path], extra: list[str]) -> tuple[str, ...]:
    """Collect exact strings to redact: every long value in the given credential files, plus `extra`.

    A credential file holds `NAME=value` or `name = "value"` lines, or one bare value per line.
    Only the value is taken, so a variable name is never redacted.
    """
    literals = set(extra)
    for source in sources:
        for line in source.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith(("#", "[")):
                continue
            value = re.split(r"[=:]", stripped, maxsplit=1)[-1].strip().strip("\"'")
            if len(value) >= MINIMUM_LITERAL_LENGTH:
                literals.add(value)
    return tuple(sorted(literals, key=len, reverse=True))


def escaped_forms(text: str) -> set[str]:
    """Return `text` as it appears raw, inside a JSON string, and inside a JSON string nested in one."""
    once = {json.dumps(text, ensure_ascii=flag)[1:-1] for flag in (True, False)}
    twice = {json.dumps(form, ensure_ascii=flag)[1:-1] for form in once for flag in (True, False)}
    return {text} | once | twice


def private_fragments(line: str) -> set[str]:
    """Return the forms of one private line to search for: the line, the line without its list or
    heading marker, and each of its sentences, so that a partial quote is found too."""
    stripped = line.strip()
    unmarked = LIST_MARKER.sub("", stripped)
    candidates = {stripped, unmarked} | {sentence.strip() for sentence in SENTENCE_BREAK.split(unmarked)}
    candidates |= {candidate.rstrip(".;:?!") for candidate in candidates}
    return {candidate for candidate in candidates if len(candidate) >= MINIMUM_PRIVATE_LINE_LENGTH}


def build_private_matchers(documents: list[pathlib.Path]) -> tuple[tuple[re.Pattern, ...], ahocorasick.Automaton | None]:
    """Build the two matchers for private documents: their quoted blocks, and their lines anywhere."""
    blocks = tuple(
        re.compile(
            "(Contents of " + re.escape(str(document)) + r" \([^)]{0,200}\):)(?! " + re.escape(PRIVATE_PLACEHOLDER) + ")"
            r".*?(?=Contents of /|</system-reminder>|$)"
        )
        for document in documents
    )
    automaton = ahocorasick.Automaton()
    for document in documents:
        for line in document.read_text().splitlines():
            for fragment in private_fragments(line):
                for form in escaped_forms(fragment):
                    automaton.add_word(form, len(form))
    if len(automaton) == 0:
        return blocks, None
    automaton.make_automaton()
    return blocks, automaton


def parse_replacements(pairs: list[str]) -> tuple[tuple[str, str], ...]:
    """Parse `OLD=NEW` arguments; longer `OLD` strings are applied first."""
    parsed = []
    for pair in pairs:
        old, separator, new = pair.partition("=")
        if not separator or not old:
            raise TrajectoryBuildError(f"--replace takes OLD=NEW; got `{pair}`")
        parsed.append((old, new))
    return tuple(sorted(parsed, key=lambda item: len(item[0]), reverse=True))


def remove_private_lines(line: str, automaton: ahocorasick.Automaton) -> tuple[str, int]:
    """Replace every occurrence of a private document's line; return the new line and the count."""
    spans = sorted((end - length + 1, end + 1) for end, length in automaton.iter(line))
    if not spans:
        return line, 0
    pieces, cursor, removed = [], 0, 0
    for start, stop in spans:
        if start < cursor:
            cursor = max(cursor, stop)
            continue
        pieces.append(line[cursor:start])
        pieces.append(PRIVATE_PLACEHOLDER)
        cursor, removed = stop, removed + 1
    pieces.append(line[cursor:])
    return "".join(pieces), removed


def redact_line(line: str, redactor: Redactor) -> tuple[str, dict[str, int]]:
    """Apply every redaction to one line; return the line and the counts by kind."""
    counts: dict[str, int] = {}
    for pattern in IMAGE_PATTERNS:
        line, replaced = pattern.subn(lambda match: match.group(1) + IMAGE_PLACEHOLDER, line)
        counts["embedded_image"] = counts.get("embedded_image", 0) + replaced
    for literal in redactor.secret_literals:
        replaced = line.count(literal)
        if replaced > 0:
            line = line.replace(literal, "[REDACTED:known_literal]")
            counts["known_literal"] = counts.get("known_literal", 0) + replaced
    for kind, pattern in SECRET_PATTERNS.items():
        line, counts[kind] = pattern.subn(lambda match, kind=kind: f"{match.group(1)}[REDACTED:{kind}]", line)
    for pattern in redactor.private_blocks:
        line, replaced = pattern.subn(lambda match: f"{match.group(1)} {PRIVATE_PLACEHOLDER} ", line)
        counts["private_block"] = counts.get("private_block", 0) + replaced
    if redactor.private_lines is not None:
        line, counts["private_line"] = remove_private_lines(line, redactor.private_lines)
    for old, new in redactor.replacements:
        replaced = line.count(old)
        if replaced > 0:
            line = line.replace(old, new)
            counts["identity"] = counts.get("identity", 0) + replaced
    return line, {kind: count for kind, count in counts.items() if count > 0}


def is_json(text: str) -> bool:
    """Return whether `text` is one JSON value."""
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def redact_file(source: pathlib.Path, redactor: Redactor) -> tuple[bytes, dict[str, int]]:
    """Redact one text file; raise if a redaction turns a JSON line into invalid JSON."""
    totals: dict[str, int] = {}
    lines: list[str] = []
    check_json = source.suffix == ".jsonl"
    with source.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            redacted, counts = redact_line(line, redactor)
            if check_json and counts and is_json(line) and not is_json(redacted):
                raise TrajectoryBuildError(f"{source.name} line {number}: redaction of {sorted(counts)} broke the JSON")
            lines.append(redacted)
            for kind, count in counts.items():
                totals[kind] = totals.get(kind, 0) + count
    return "".join(lines).encode("utf-8"), totals


def list_source_files(selection: Selection) -> tuple[list[SourceFile], list[str]]:
    """Return the text files to archive and the archive paths of the binary files left out."""
    candidates: list[SourceFile] = []
    for session_id in selection.claude_code_sessions:
        transcript = selection.claude_code_project_dir / f"{session_id}.jsonl"
        if not transcript.is_file():
            raise TrajectoryBuildError(f"session transcript {transcript} is missing; fix the selection file")
        candidates.append(SourceFile(source=transcript, archive_path=f"claude-code/{session_id}.jsonl"))
        session_dir = selection.claude_code_project_dir / session_id
        for path in sorted(session_dir.rglob("*")):
            if path.is_file():
                relative = path.relative_to(selection.claude_code_project_dir).as_posix()
                candidates.append(SourceFile(source=path, archive_path=f"claude-code/{relative}"))
    for rollout in selection.codex_rollouts:
        path = selection.codex_sessions_dir / rollout
        if not path.is_file():
            raise TrajectoryBuildError(f"codex rollout {path} is missing; fix the selection file")
        candidates.append(SourceFile(source=path, archive_path=f"codex/{path.name}"))
    kept = [item for item in candidates if item.source.suffix in TEXT_SUFFIXES]
    left_out = sorted(item.archive_path for item in candidates if item.source.suffix not in TEXT_SUFFIXES)
    return kept, left_out


def write_archive(archive: pathlib.Path, members: dict[str, bytes]) -> None:
    """Write a reproducible tar.gz: sorted members, zero timestamps, no owner names."""
    temporary = archive.with_suffix(".partial")
    with (
        temporary.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped,
        tarfile.open(fileobj=zipped, mode="w") as tar,
    ):
        for name in sorted(members):
            info = tarfile.TarInfo(f"{ARCHIVE_ROOT}/{name}")
            info.size = len(members[name])
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(members[name]))
    temporary.replace(archive)


def verify_archive(archive: pathlib.Path, redactor: Redactor) -> int:
    """Rescan the written archive; raise if any member still holds something to redact. Return the member count."""
    member_count = 0
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            member_count += 1
            if member.name.endswith(MANIFEST_NAME):
                continue
            extracted = tar.extractfile(member)
            assert extracted is not None, "every member of this archive is a regular file"
            for line in io.TextIOWrapper(extracted, encoding="utf-8"):
                _, counts = redact_line(line, redactor)
                if counts:
                    raise TrajectoryBuildError(f"{member.name} still holds {sorted(counts)} after redaction")
    return member_count


def build(selection: Selection, redactor: Redactor, output_dir: pathlib.Path) -> dict:
    """Redact the selected files, write the archive and its manifest, and verify the archive."""
    kept, left_out = list_source_files(selection)
    members: dict[str, bytes] = {}
    files = []
    totals: dict[str, int] = {}
    for item in kept:
        data, counts = redact_file(item.source, redactor)
        members[item.archive_path] = data
        files.append({"path": item.archive_path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "redactions": dict(sorted(counts.items()))})
        for kind, count in counts.items():
            totals[kind] = totals.get(kind, 0) + count
    manifest = {
        "claude_code_sessions": list(selection.claude_code_sessions),
        "codex_rollouts": [pathlib.PurePosixPath(rollout).name for rollout in selection.codex_rollouts],
        "redaction_totals": dict(sorted(totals.items())),
        "binary_files_left_out": left_out,
        "files": files,
    }
    manifest_bytes = (json.dumps(manifest, indent=1) + "\n").encode("utf-8")
    members[MANIFEST_NAME] = manifest_bytes
    output_dir.mkdir(parents=True, exist_ok=True)
    write_archive(output_dir / ARCHIVE_NAME, members)
    (output_dir / MANIFEST_NAME).write_bytes(manifest_bytes)
    manifest["verified_members"] = verify_archive(output_dir / ARCHIVE_NAME, redactor)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=pathlib.Path, required=True, help="JSON file naming the sessions")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True, help="folder for the archive and manifest")
    parser.add_argument("--secret-source", type=pathlib.Path, action="append", default=[], help="credential file whose values are redacted wherever they occur; repeatable")
    parser.add_argument("--redact-literal", action="append", default=[], help="exact string to redact, for example an email address; repeatable")
    parser.add_argument("--private-document", type=pathlib.Path, action="append", default=[], help="private instruction file whose text is removed wherever the logs quote it; repeatable")
    parser.add_argument("--replace", action="append", default=[], metavar="OLD=NEW", help="replace a name or account name by a placeholder; repeatable")
    arguments = parser.parse_args()
    selection = parse_selection(arguments.selection.read_text())
    private_documents = [document.expanduser().resolve() for document in arguments.private_document]
    private_blocks, private_lines = build_private_matchers(private_documents)
    redactor = Redactor(
        secret_literals=read_secret_literals(arguments.secret_source, arguments.redact_literal),
        private_blocks=private_blocks,
        private_lines=private_lines,
        replacements=parse_replacements(arguments.replace),
    )
    manifest = build(selection, redactor, arguments.output_dir)
    archive_bytes = (arguments.output_dir / ARCHIVE_NAME).stat().st_size
    print(json.dumps({"archive_bytes": archive_bytes, "files": len(manifest["files"]), "binary_files_left_out": len(manifest["binary_files_left_out"]), "redaction_totals": manifest["redaction_totals"], "verified_members": manifest["verified_members"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
