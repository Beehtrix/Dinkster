from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dinkster_library._settings import model_preferences


def save_model_settings(document: Mapping[str, object]) -> None:
    """Patch a model settings wire document into the account settings under DINKSTER_HOME."""
    rows = cast("list[dict[str, object]]", document.get("locations", []))
    locations = {str(row["id"]): {k: v for k, v in row.items() if k != "id"} for row in rows}
    patch: dict[str, object] = {"locations": locations, "order": list(locations)}
    for name in ("downloadLocation", "readFoldersWhileRunning"):
        if name in document:
            patch[name] = document[name]
    current = cast("dict[str, object]", model_preferences("folders.models.get", {})["folders"])
    model_preferences("folders.models.patch", {"revision": current["revision"], "patch": patch})
