"""Keep sibling checkout revisions in .github/ci-siblings.json only.

Count literal commits in sibling-related workflows and script files, including
arbitrarily named variables. YAML checkout mappings for other repositories and
action references are excluded so their independent pins remain independent.
Other repositories' checkout refs, action pins, and SHA-256 digests do not count.
The permitted count outside the pin file is zero; there is no allowlist.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import yaml
from staging.inventory import SELECTION, inventory
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

PINS = Path(".github/ci-siblings.json")
COMMIT = re.compile(r"\b[0-9a-fA-F]{40}\b")
SIBLING = re.compile(
    r"(?<![\w-])(?:dinkster-nodes|Dinkster-Frontend)(?![\w-])|"
    r"\b(?:FRONTEND|(?:DEFAULT_|DECLARATION_)?PACKS|NODES)_(?:REF|COMMIT|SHA)\b",
    re.IGNORECASE,
)


def yaml_sites(node: Node) -> list[int]:
    if isinstance(node, ScalarNode):
        return [
            node.start_mark.line + offset + (2 if node.style in {"|", ">"} else 1)
            for offset, line in enumerate(node.value.splitlines())
            if COMMIT.search(line)
        ]
    if isinstance(node, SequenceNode):
        return [line for child in node.value for line in yaml_sites(child)]
    if isinstance(node, MappingNode):
        for key, value in node.value:
            if (
                isinstance(key, ScalarNode)
                and key.value == "repository"
                and isinstance(value, ScalarNode)
                and not SIBLING.search(value.value)
            ):
                return []
        return [
            line
            for key, value in node.value
            if not (isinstance(key, ScalarNode) and key.value == "uses")
            for child in (key, value)
            for line in yaml_sites(child)
        ]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root.resolve()
    pins = json.loads((root / PINS).read_text(encoding="utf-8"))
    if set(pins) != {"FRONTEND_REF", "DEFAULT_PACKS_REF"} or not all(
        isinstance(value, str) and COMMIT.fullmatch(value) for value in pins.values()
    ):
        print(f"{PINS}: require exactly FRONTEND_REF and DEFAULT_PACKS_REF as full commits")
        return 1
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root, text=True)
    errors: set[str] = set()
    for name in tracked.split("\0"):
        path = Path(name)
        if not name or path == PINS or not (root / path).is_file():
            continue
        if not {".github", "scripts", "tools"}.intersection(path.parts) and not (
            len(path.parts) == 1 and path.suffix in {".py", ".sh", ".ps1", ".mjs", ".js"}
        ):
            continue
        if path == SELECTION:
            # Only a complete, canonical proof inventory can carry producer identities.
            try:
                inventory(root)
            except (
                KeyError,
                TypeError,
                ValueError,
                AttributeError,
                subprocess.CalledProcessError,
            ) as error:
                print(f"{path}: invalid release inventory: {error}")
                return 1
            continue
        text = (root / path).read_text(encoding="utf-8", errors="replace")
        if not SIBLING.search(text) or not COMMIT.search(text):
            continue
        if path.suffix in {".yml", ".yaml"}:
            document = yaml.compose(text)
            lines = yaml_sites(document) if document is not None else []
        else:
            lines = [
                number for number, line in enumerate(text.splitlines(), 1) if COMMIT.search(line)
            ]
        errors.update(f"{path}:{line}: move sibling commit to {PINS}" for line in lines)
    for error in sorted(errors):
        print(error)
    print(f"Sibling pins outside {PINS}: {len(errors)} (ceiling 0)")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
