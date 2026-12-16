"""Durable project membership and ordering, separate from filesystem grants."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from dinkster_assets import MountConfiguration, MountDef, MountsError
from dinkster_assets.mounts import MOUNT_ID_PATTERN
from dinkster_library import LibraryClient, LibraryError
from dinkster_store.primitives import read_text, replace_file
from dinkster_values.asset_folders import AssetFolderContext


@dataclass(frozen=True)
class HiddenModelPreference:
    name: str
    kind: str
    identities: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.kind.startswith("model/") or not self.identities:
            raise ValueError("hidden model requires name, model kind and identities")
        AssetFolderContext((), hidden_models=self.identities)

    def to_wire(self) -> dict[str, object]:
        return {"name": self.name, "kind": self.kind, "identities": list(self.identities)}


class ProjectFolders:
    def __init__(self, path: Path | LibraryClient | None, *, shared_grants: bool = False) -> None:
        self._helper = path if isinstance(path, LibraryClient) else None
        self._shared_grants = shared_grants
        self._grants: MountConfiguration | None = None
        self._grants_revision: int | None = None
        self.names: dict[str, str] = {}
        if shared_grants and (
            self._helper is None
            or "folders.transactions" not in cast("list[str]", self._helper.hello["capabilities"])
        ):
            raise MountsError("library helper does not support joint folder settings")
        self._path = path if isinstance(path, Path) else None
        self._revision = 0
        self._document: dict[str, object] = {}
        self._shared: list[str] = []
        self._projects: dict[str, list[str]] = {}
        self._excluded: dict[str, list[str]] = {}
        self._outputs: dict[str, str | None] = {}
        self._inputs: dict[str, str] = {}
        self._hidden_models: dict[str, list[HiddenModelPreference]] = {}
        self._initialized = self._path is not None and self._path.exists()
        if self._helper is not None:
            if "folders.projects" not in cast("list[str]", self._helper.hello["capabilities"]):
                raise MountsError("library helper does not support project folders")
            self._sync()
        elif self._path is not None and self._path.exists():
            try:
                self._load(json.loads(read_text(self._path, "utf-8")))
            except (OSError, UnicodeError, ValueError) as exc:
                raise MountsError(f"cannot load project asset folders: {exc}") from exc

    def _load(self, raw: object) -> None:
        previous = self._state()
        self._shared = []
        self._projects = {}
        self._excluded = {}
        self._outputs = {}
        self._inputs = {}
        self._hidden_models = {}
        try:
            if (
                not isinstance(raw, dict)
                or not {"version", "shared", "projects", "excluded", "outputs"} <= set(raw)
                or self._helper is None
                and set(raw)
                - {"version", "shared", "projects", "excluded", "outputs", "inputs", "hiddenModels"}
                or raw["version"] != 1
            ):
                raise ValueError("invalid project folders document")
            self._shared = self._mount_ids(raw["shared"])
            for key, target in (("projects", self._projects), ("excluded", self._excluded)):
                if not isinstance(raw[key], dict):
                    raise ValueError(f"{key} must be an object")
                for project, ids in raw[key].items():
                    self.validate_project(project)
                    target[project] = self._mount_ids(ids)
            if not isinstance(raw["outputs"], dict):
                raise ValueError("outputs must be an object")
            for project, mount_id in raw["outputs"].items():
                self.validate_project(project)
                if mount_id is not None:
                    self._mount_ids([mount_id])
                self._outputs[project] = mount_id
            inputs = raw.get("inputs", {})
            if not isinstance(inputs, dict):
                raise ValueError("inputs must be an object")
            for project, mount_id in inputs.items():
                self.validate_project(project)
                self._mount_ids([mount_id])
                self._inputs[project] = mount_id
            hidden = raw.get("hiddenModels", {})
            if not isinstance(hidden, dict):
                raise ValueError("hidden models must be an object")
            for project, preferences in hidden.items():
                self.validate_project(project)
                if not isinstance(preferences, list):
                    raise ValueError("hidden models must be a list")
                parsed: list[HiddenModelPreference] = []
                for preference in preferences:
                    if (
                        not isinstance(preference, dict)
                        or not {"name", "kind", "identities"} <= set(preference)
                        or self._helper is None
                        and set(preference) != {"name", "kind", "identities"}
                        or not isinstance(preference["name"], str)
                        or not isinstance(preference["kind"], str)
                        or not isinstance(preference["identities"], list)
                    ):
                        raise ValueError("invalid hidden model preference")
                    parsed.append(
                        HiddenModelPreference(
                            preference["name"], preference["kind"], tuple(preference["identities"])
                        )
                    )
                self._hidden_models[project] = parsed
            if (
                self._helper is None
                and "hiddenModels" in raw
                and not any(self._hidden_models.values())
            ):
                self._persist(self._state())
        except (OSError, UnicodeError, ValueError, MountsError) as exc:
            (
                self._shared,
                self._projects,
                self._excluded,
                self._outputs,
                self._inputs,
                self._hidden_models,
            ) = previous
            raise MountsError(f"cannot load project asset folders: {exc}") from exc

    def _sync(self) -> None:
        if self._helper is None:
            return
        try:
            if self._shared_grants:
                state = self._helper.call("folders.get")
                self.names = cast("dict[str, str]", state.get("names", {}))
                grants_record = cast("dict[str, object]", state["grants"])
                grants_rev = grants_record.get("revision")
                if (
                    self._grants is not None
                    and isinstance(grants_rev, int)
                    and grants_rev == self._grants_revision
                ):
                    grants = self._grants
                else:
                    grants = MountConfiguration.from_record(self._helper, grants_record)
                    self._grants_revision = grants_rev if isinstance(grants_rev, int) else None
                record = cast("dict[str, object]", state["projects"])
            else:
                grants = None
                record = cast(
                    "dict[str, object]", self._helper.call("folders.projects.get")["folders"]
                )
            revision = cast(int, record["revision"])
            if revision != self._revision:
                document = cast("dict[str, object]", record["values"])
                self._load(document)
                self._document = document
                self._revision = revision
                self._initialized = True
            self._grants = grants
        except LibraryError as exc:
            raise MountsError(f"cannot load project asset folders: {exc}") from exc

    @staticmethod
    def validate_project(project: str) -> None:
        if (
            not isinstance(project, str)
            or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", project) is None
        ):
            raise MountsError("project must be a lowercase project id of at most 64 characters")

    @staticmethod
    def _mount_ids(raw: object) -> list[str]:
        if not isinstance(raw, list) or any(
            not isinstance(item, str) or not MOUNT_ID_PATTERN.fullmatch(item) for item in raw
        ):
            raise MountsError("mounts must be a list of mount ids")
        if len(set(raw)) != len(raw):
            raise MountsError("mount ids must be unique")
        return list(raw)

    @property
    def revision(self) -> int:
        return self._revision

    def sync(self) -> None:
        self._sync()

    def ordered(
        self,
        project: str,
        available: tuple[str, ...],
        *,
        modes: Mapping[str, str] | None = None,
        sync: bool = True,
    ) -> tuple[str, ...]:
        if sync:
            self._sync()
        self.validate_project(project)
        modes = modes or {}
        known = set(available)
        selected = self._projects.get(project, ())
        excluded = set(self._excluded.get(project, ()))
        defaults = (
            mount_id for mount_id in available if modes.get(mount_id) in {"always-on", "default-on"}
        )
        return tuple(
            dict.fromkeys(
                mount_id
                for mount_id in (*selected, *self._shared, *defaults)
                if mount_id in known
                and modes.get(mount_id) != "disabled"
                and (
                    modes.get(mount_id) == "always-on"
                    or mount_id not in excluded
                    and (modes.get(mount_id) != "opt-in" or mount_id in selected)
                )
            )
        )

    def output(self, project: str, fallback: str | None, *, sync: bool = True) -> str | None:
        if sync:
            self._sync()
        self.validate_project(project)
        return self._outputs.get(project, fallback)

    def input(self, project: str, fallback: str | None, *, sync: bool = True) -> str | None:
        if sync:
            self._sync()
        self.validate_project(project)
        return self._inputs.get(project, fallback)

    @property
    def grants(self) -> MountConfiguration:
        self._sync()
        if self._grants is None:
            raise MountsError("filesystem grants require joint helper storage")
        return self._grants

    def save_grants(
        self,
        mounts: Sequence[MountDef],
        *,
        output_mount: str | None,
        revision: int,
        registration: tuple[str, str, bool] | None = None,
    ) -> None:
        """Publish against the last joint view, without re-reading policy inputs."""
        if self._grants is None or self._grants.revision != revision:
            raise MountsError(
                "filesystem grants changed; read them again before saving"
            ) from LibraryError("stale", "filesystem grants changed")
        changes = self._grants.changes(mounts, output_mount=output_mount)
        previous = self._state()
        if registration is not None:
            mount_id, project, shared = registration
            self._register(mount_id, project=project, shared=shared)
        self._persist(previous, grants=changes)

    def register(self, mount_id: str, *, project: str, shared: bool) -> None:
        self._sync()
        state = self._state()
        self._register(mount_id, project=project, shared=shared)
        self._persist(state)

    def _register(self, mount_id: str, *, project: str, shared: bool) -> None:
        self.validate_project(project)
        self._mount_ids([mount_id])
        self._shared = [item for item in self._shared if item != mount_id]
        for memberships in (self._projects, self._excluded):
            for owner, ids in memberships.items():
                memberships[owner] = [item for item in ids if item != mount_id]
        self._outputs = {key: value for key, value in self._outputs.items() if value != mount_id}
        self._inputs = {key: value for key, value in self._inputs.items() if value != mount_id}
        if shared:
            self._shared.append(mount_id)
        else:
            mounts = self._projects.setdefault(project, [])
            mounts.append(mount_id)

    def initialize(
        self,
        mount_ids: tuple[str, ...],
        *,
        shared_defaults: tuple[str, ...] = (),
        groups: tuple[tuple[str, ...], ...] = (),
    ) -> None:
        """Seed shared grants, adding defaults only where no project decision exists."""
        for attempt in range(3):
            self._sync()
            state = self._state()
            if not self._initialized:
                self._shared = list(mount_ids)
            else:
                known = set(self._shared).union(*self._projects.values(), *self._excluded.values())
                self._shared.extend(
                    mount_id for mount_id in shared_defaults if mount_id not in known
                )
            for project in set(self._projects) | set(self._excluded):
                selected = self._projects.get(project, [])
                excluded = self._excluded.get(project, [])
                for group in groups:
                    if set(group).intersection(selected):
                        selected.extend(mount_id for mount_id in group if mount_id not in selected)
                        excluded[:] = [mount_id for mount_id in excluded if mount_id not in group]
                    elif set(group).intersection(excluded):
                        excluded.extend(mount_id for mount_id in group if mount_id not in excluded)
            try:
                if not self._initialized or self._state() != state:
                    self._persist(state)
            except MountsError as exc:
                cause = exc.__cause__
                if attempt < 2 and isinstance(cause, LibraryError) and cause.code == "stale":
                    continue
                raise
            self._initialized = True
            return

    def update(
        self,
        project: str,
        mounts: object,
        *,
        available: tuple[str, ...],
        output: str | None,
        input_mount: str | None = None,
        required: tuple[str, ...] = (),
        groups: tuple[tuple[str, ...], ...] = (),
        group_choice: tuple[tuple[str, ...], bool] | None = None,
        grant_revision: int | None = None,
        preserve_output: bool = False,
    ) -> None:
        self._sync()
        if grant_revision is not None and (
            self._grants is None or self._grants.revision != grant_revision
        ):
            raise MountsError(
                "filesystem grants changed; read them again before saving"
            ) from LibraryError("stale", "filesystem grants changed")
        self.validate_project(project)
        ordered = self._mount_ids(mounts)
        for group in groups:
            included = set(group).intersection(ordered)
            if included and included != set(group).intersection(available):
                raise MountsError("enable or disable the complete model location")
        if set(required) - set(ordered):
            raise MountsError("always-on model folders cannot be disabled for a project")
        if set(ordered) - set(available):
            raise MountsError("project refers to an unknown mount")
        if output is not None and output not in ordered:
            raise MountsError("project output must be included in its folders")
        selected_input = input_mount if input_mount is not None else self._inputs.get(project)
        if selected_input is not None and selected_input not in ordered:
            raise MountsError("select an enabled input folder for the project")
        if preserve_output and output is None and self._outputs.get(project) is not None:
            raise MountsError("select a replacement output folder for the project")
        state = self._state()
        # Remember whole-location choices even while some category folders are absent.
        excluded = [mount_id for mount_id in self._shared if mount_id not in ordered]
        for group in groups:
            if set(group).intersection(ordered):
                ordered.extend(mount_id for mount_id in group if mount_id not in ordered)
            elif not set(group).intersection(available):
                ordered.extend(
                    mount_id for mount_id in group if mount_id in self._projects.get(project, ())
                )
        excluded = [mount_id for mount_id in excluded if mount_id not in ordered]
        if group_choice is not None:
            group, enabled = group_choice
            ordered = [mount_id for mount_id in ordered if mount_id not in group]
            excluded = [mount_id for mount_id in excluded if mount_id not in group]
            (ordered if enabled else excluded).extend(group)
        self._projects[project] = ordered
        self._excluded[project] = excluded
        self._outputs[project] = output
        if selected_input is not None:
            self._inputs[project] = selected_input
        self._persist(state)

    def hidden_models(self, project: str, *, sync: bool = True) -> tuple[str, ...]:
        if sync:
            self._sync()
        self.validate_project(project)
        return tuple(
            dict.fromkeys(
                identity
                for row in self._hidden_models.get(project, ())
                for identity in row.identities
            )
        )

    def hidden_model_preferences(self, project: str) -> list[dict[str, object]]:
        self._sync()
        self.validate_project(project)
        return [row.to_wire() for row in self._hidden_models.get(project, ())]

    def set_model_hidden(
        self, project: str, preference: HiddenModelPreference, hidden: bool
    ) -> None:
        self._sync()
        self.validate_project(project)
        state = self._state()
        selected = [
            row
            for row in self._hidden_models.get(project, ())
            if not set(row.identities).intersection(preference.identities)
        ]
        if hidden:
            selected.append(preference)
        self._hidden_models[project] = selected
        self._persist(state)

    def output_projects(self, mount_id: str) -> tuple[str, ...]:
        self._sync()
        return tuple(
            sorted(project for project, output in self._outputs.items() if output == mount_id)
        )

    def _state(
        self,
    ) -> tuple[
        list[str],
        dict[str, list[str]],
        dict[str, list[str]],
        dict[str, str | None],
        dict[str, str],
        dict[str, list[HiddenModelPreference]],
    ]:
        return (
            list(self._shared),
            {key: list(value) for key, value in self._projects.items()},
            {key: list(value) for key, value in self._excluded.items()},
            dict(self._outputs),
            dict(self._inputs),
            {key: list(value) for key, value in self._hidden_models.items()},
        )

    def _persist(
        self,
        previous: tuple[
            list[str],
            dict[str, list[str]],
            dict[str, list[str]],
            dict[str, str | None],
            dict[str, str],
            dict[str, list[HiddenModelPreference]],
        ],
        *,
        grants: dict[str, object] | None = None,
    ) -> None:
        if self._helper is not None:
            values: dict[str, object] = {
                "version": 1,
                "shared": self._shared,
                "projects": self._projects,
                "excluded": self._excluded,
                "outputs": self._outputs,
                "inputs": self._inputs,
                "hiddenModels": {
                    project: [row.to_wire() for row in rows]
                    for project, rows in self._hidden_models.items()
                },
            }
            patch: dict[str, object] = {}
            remove: list[list[str]] = []
            for field, value in values.items():
                old = self._document.get(field)
                if value == old:
                    continue
                if isinstance(value, dict):
                    current = cast("dict[str, object]", value)
                    stored = cast("dict[str, object]", old) if isinstance(old, dict) else {}
                    changed = {
                        key: item
                        for key, item in current.items()
                        if key not in stored or item != stored[key]
                    }
                    if field == "hiddenModels":
                        for project, items in changed.items():
                            originals: dict[tuple[str, ...], deque[dict[str, object]]] = {}
                            for row in cast("list[dict[str, object]]", stored.get(project, [])):
                                identities = tuple(cast("list[str]", row["identities"]))
                                originals.setdefault(identities, deque()).append(row)
                            retained: list[dict[str, object]] = []
                            for item in cast("list[dict[str, object]]", items):
                                candidates = originals.get(
                                    tuple(cast("list[str]", item["identities"]))
                                )
                                retained.append(
                                    {**(candidates.popleft() if candidates else {}), **item}
                                )
                            changed[project] = retained
                    patch[field] = changed
                    remove.extend([field, key] for key in stored if key not in current)
                else:
                    patch[field] = value
            try:
                changes = {"revision": self._revision, "patch": patch, "remove": remove}
                if self._grants is not None:
                    result = self._helper.call(
                        "folders.patch",
                        grants=grants
                        if grants is not None
                        else {"revision": self._grants.revision},
                        projects=changes,
                    )
                    updated_grants = MountConfiguration.from_record(self._helper, result["grants"])
                    record = cast("dict[str, object]", result["projects"])
                    self._grants = updated_grants
                else:
                    record = cast(
                        "dict[str, object]",
                        self._helper.call("folders.projects.patch", **changes)["folders"],
                    )
                self._revision = cast(int, record["revision"])
                self._document = cast("dict[str, object]", record["values"])
                self._initialized = True
            except LibraryError as exc:
                (
                    self._shared,
                    self._projects,
                    self._excluded,
                    self._outputs,
                    self._inputs,
                    self._hidden_models,
                ) = previous
                raise MountsError(f"cannot save project asset folders: {exc}") from exc
            return
        if self._path is None:
            self._revision += 1
            return
        temporary: str | None = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(
                prefix=".project-folders-", dir=self._path.parent
            )
            hidden_models = {
                project: [row.to_wire() for row in rows]
                for project, rows in self._hidden_models.items()
                if rows
            }
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
                json.dump(
                    {
                        "version": 1,
                        "shared": self._shared,
                        "projects": self._projects,
                        "excluded": self._excluded,
                        "outputs": self._outputs,
                        # Releases through 0.0.14 reject even an empty unknown field.
                        **({"inputs": self._inputs} if self._inputs else {}),
                        **({"hiddenModels": hidden_models} if hidden_models else {}),
                    },
                    file,
                    sort_keys=True,
                    indent=2,
                )
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            replace_file(Path(temporary), self._path, durable=False)
            self._revision += 1
        except OSError:
            (
                self._shared,
                self._projects,
                self._excluded,
                self._outputs,
                self._inputs,
                self._hidden_models,
            ) = previous
            raise
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
