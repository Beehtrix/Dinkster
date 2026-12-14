"""Project records go permanently; shared grants and stored contents stay."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

from ._records import object_value
from ._settings import preference
from .client import LibraryError

if TYPE_CHECKING:
    from ._records import Records


def project_removal(records: Records, identifier: str) -> dict[str, object]:
    """Describe what permanent deletion removes and which owned folders may go."""
    from ._folder_removal import folder_rows

    project = records.get_project(identifier)
    if project is None or project["deleted"]:
        raise LibraryError("missing", "project is unavailable")
    counts = dict(
        records.db.execute(
            "SELECT json_extract(document,'$.mediaType'),COUNT(*) FROM saved_records "
            "WHERE project=? AND deleted=0 GROUP BY json_extract(document,'$.mediaType')",
            (identifier,),
        )
    )
    history = records.db.execute(
        "SELECT COUNT(*) FROM finished_history WHERE project=? AND deleted=0", (identifier,)
    ).fetchone()[0]
    folders = folder_rows(records, for_project=project)
    for folder in folders:
        folder["canDelete"] = (
            folder["createdByProject"] == project["uid"]
            and folder["available"]
            and folder["writable"]
            and folder["files"] is not None
            and not any(
                other["id"] != identifier
                for other in cast("list[dict[str, object]]", folder["usedBy"])
            )
        )
    grants = object_value(preference(records, "folders.grants.get", {})["folders"], "grants")
    memberships = object_value(
        preference(records, "folders.projects.get", {})["folders"], "project folders"
    )
    return {
        "project": project,
        "workflows": counts.get("application/x-dinkster-workflow+json", 0),
        "history": history,
        "folders": folders,
        "folderRevision": grants["revision"],
        "projectFoldersRevision": memberships["revision"],
    }


def delete_project(
    records: Records, document: dict[str, object], arguments: dict[str, object]
) -> dict[str, object]:
    """Commit project removal before attempting the explicitly requested folder cleanup."""
    from ._folder_removal import folder_operation

    if set(arguments) - {
        "id",
        "revision",
        "expectedUid",
        "deleteFolders",
        "folderRevision",
        "projectFoldersRevision",
    }:
        raise LibraryError("invalid", "unknown project deletion field")
    deleting_folders = arguments.get("deleteFolders", False)
    if type(deleting_folders) is not bool:
        raise LibraryError("invalid", "deleteFolders must be a boolean")
    folders: list[dict[str, object]] = []
    revision: object = None
    if deleting_folders:
        preview = project_removal(records, cast(str, document["id"]))
        for key in ("folderRevision", "projectFoldersRevision"):
            if type(arguments.get(key)) is not int or arguments[key] != preview[key]:
                raise LibraryError(
                    "stale", "project folders changed; read them again before deleting"
                )
        folders = [
            folder
            for folder in cast("list[dict[str, object]]", preview["folders"])
            if folder["canDelete"]
        ]
        revision = preview["folderRevision"]
    remove_project(records, document)
    if not deleting_folders:
        return {"deleted": True}
    # Disk removal is not transactional. A failed cleanup must not restore the project.
    records.db.commit()
    results: list[dict[str, object]] = []
    for folder in folders:
        try:
            result = folder_operation(
                records,
                "folders.removal.delete",
                {"id": folder["id"], "revision": revision},
                created_by_project=cast(str, document["uid"]),
            )
            if result["removed"]:
                revision = cast(int, revision) + 1
        except (LibraryError, OSError) as error:
            result = {"removed": False, "remainingFiles": folder["files"], "error": str(error)}
        results.append({"id": folder["id"], "path": folder["path"], **result})
    return {"deleted": True, "folders": results}


def remove_project(records: Records, document: dict[str, object]) -> None:
    """Remove project-only records within the caller's write transaction."""
    identifier = cast(str, document["id"])
    records.db.execute(
        "DELETE FROM saved_records WHERE project=? AND (deleted=1 OR "
        "json_extract(document,'$.mediaType')=?)",
        (identifier, "application/x-dinkster-workflow+json"),
    )
    records.db.execute(
        "UPDATE saved_records SET project='',revision=revision+1,"
        "document=json_set(document,'$.project','','$.revision',revision+1) WHERE project=?",
        (identifier,),
    )
    records.db.execute(
        "UPDATE asset_observations SET project='',document=json_set(document,'$.project','') "
        "WHERE project=?",
        (identifier,),
    )
    for table in ("workflow_facts", "finished_history"):
        records.db.execute(f"DELETE FROM {table} WHERE project=?", (identifier,))
    folders = object_value(
        preference(records, "folders.projects.get", {})["folders"], "project folders"
    )
    values = object_value(folders["values"], "project folders")
    paths = [
        [key, identifier]
        for key in ("projects", "excluded", "outputs", "inputs", "hiddenModels")
        if identifier in object_value(values.get(key, {}), key)
    ]
    if paths:
        preference(
            records,
            "folders.projects.patch",
            {"revision": folders["revision"], "remove": paths},
        )
    records.db.execute("DELETE FROM project_openings WHERE id=?", (identifier,))
    records.db.execute("INSERT OR IGNORE INTO deleted_project_ids VALUES (?)", (identifier,))
    records.db.execute("DELETE FROM projects WHERE id=?", (identifier,))
    records.db.execute(
        "INSERT INTO changes(kind,id,revision) VALUES ('project',?,?)",
        (identifier, cast(int, document["revision"]) + 1),
    )


def retire_deleted_projects(records: Records) -> None:
    """Finish old soft deletions without touching folders or their contents."""
    for (raw,) in records.db.execute(
        "SELECT document FROM projects WHERE json_extract(document,'$.deleted')=1 AND id<>'default'"
    ).fetchall():
        remove_project(records, object_value(json.loads(raw), "deleted project"))
