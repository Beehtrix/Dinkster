"""Reject cross-file copies of 10 significant Python logical lines.

Whitespace, comments, docstrings and import statements are ignored. Names,
operators and literal values are retained. Exceptions identify exact content
and file pairs, so editing or adding a copy requires reviewing its shared home.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import subprocess
import sys
import tokenize
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 10
ALLOWLIST = ROOT / "scripts/duplicate_code_exceptions.json"


def source_lines(path: Path) -> list[tuple[int, str]]:
    source = path.read_text("utf-8")
    ignored: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            ignored.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    lines: dict[int, list[str]] = defaultdict(list)
    number: int | None = None
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.NEWLINE:
            number = None
        if (
            token.type
            not in {
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENDMARKER,
                tokenize.ENCODING,
            }
            and token.start[0] not in ignored
        ):
            if number is None:
                number = token.start[0]
            lines[number].append(token.string)
    return [(number, " ".join(tokens)) for number, tokens in sorted(lines.items())]


def inventory(root: Path) -> list[dict[str, object]]:
    roots = [root / "src", root / "packages/dinkster-supervisor/shared"]
    roots.extend(sorted((root / "packages").glob("*/src")))
    files = {
        path.relative_to(root).as_posix(): source_lines(path)
        for directory in roots
        for path in sorted(directory.rglob("*.py"))
    }
    windows: dict[tuple[str, ...], list[tuple[str, int]]] = defaultdict(list)
    matches: list[dict[str, object]] = []
    for path, lines in sorted(files.items()):
        values = [value for _, value in lines]
        for start in range(len(values) - THRESHOLD + 1):
            window = tuple(values[start : start + THRESHOLD])
            for other, offset in windows[window]:
                if other == path:
                    continue
                previous = files[other]
                if start and offset and values[start - 1] == previous[offset - 1][1]:
                    continue
                length = THRESHOLD
                while (
                    start + length < len(lines)
                    and offset + length < len(previous)
                    and values[start + length] == previous[offset + length][1]
                ):
                    length += 1
                digest = hashlib.sha256(
                    "\n".join(values[start : start + length]).encode()
                ).hexdigest()
                matches.append(
                    {
                        "files": [other, path],
                        "starts": [previous[offset][0], lines[start][0]],
                        "ends": [previous[offset + length - 1][0], lines[start + length - 1][0]],
                        "lines": length,
                        "sha256": digest,
                    }
                )
            windows[window].append((path, start))
    return matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--baseline-ref", help="exceptions may only shrink from this Git ref")
    args = parser.parse_args()
    matches = inventory(args.root)
    allowed = json.loads(ALLOWLIST.read_text("utf-8"))

    def key(item: dict[str, object]) -> str:
        return json.dumps([item["files"], item["sha256"]], sort_keys=True)

    limits = Counter({key(item): item["count"] for item in allowed})
    counts = Counter(key(match) for match in matches)
    failed = False
    if args.baseline_ref:
        relative = ALLOWLIST.relative_to(ROOT).as_posix()
        exists = subprocess.run(
            ["git", "ls-tree", args.baseline_ref, "--", relative],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        # The first introduction has no exception file on its target branch.
        if exists:
            baseline = json.loads(
                subprocess.run(
                    ["git", "show", f"{args.baseline_ref}:{relative}"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            previous = {key(item): item["count"] for item in baseline}
            for identity, count in limits.items():
                if count > previous.get(identity, 0):
                    print(f"Exception list may only shrink: {identity}", file=sys.stderr)
                    failed = True
    for identity, count in limits.items():
        if counts[identity] < count:
            print(f"Remove stale duplicate exception: {identity}", file=sys.stderr)
            failed = True
    unrecorded = [match for match in matches if counts[key(match)] > limits[key(match)]]
    if args.json:
        print(json.dumps(matches, indent=2))
    else:
        for match in unrecorded:
            print(json.dumps(match, sort_keys=True))
        print(
            f"Duplicate blocks: {len(matches)}; "
            f"unrecorded: {len(unrecorded)}; "
            f"duplicated significant lines: {sum(int(m['lines']) for m in matches)}"
        )
    return int(failed or bool(unrecorded))


if __name__ == "__main__":
    raise SystemExit(main())
