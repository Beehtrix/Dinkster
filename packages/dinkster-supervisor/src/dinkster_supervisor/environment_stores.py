"""One registered data directory per project volume, with explicit project references."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import cast
from uuid import uuid4

from .environment_state import (
    EnvironmentError,
    atomic_write,
    dinkster_home,
    durable_unlink,
    library_root,
    read_document,
    read_environment_identity,
    write_document,
    writer_lock,
)


def registry_path() -> Path:
    if os.name == "nt":
        parent = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
    else:
        parent = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")))
    if not parent.is_absolute():
        raise EnvironmentError("user data directory must be absolute")
    return parent / "dinkster" / "stores.json"


def volume(path: Path) -> str:
    parent = path.resolve()
    while not parent.exists():
        parent = parent.parent
    return str(parent.stat().st_dev)


def registered_stores(path: Path | None = None) -> dict[str, str]:
    path = path or registry_path()
    if not path.exists():
        return {}
    document = read_document(path)
    if document.get("format") != "dinkster.stores/1" or not isinstance(
        document.get("volumes"), dict
    ):
        raise EnvironmentError("invalid store registry")
    entries = cast("dict[str, object]", document["volumes"])
    if any(
        not key.isdecimal() or not isinstance(value, str) or not Path(value).is_absolute()
        for key, value in entries.items()
    ):
        raise EnvironmentError("store registry requires volume ids and absolute paths")
    return cast("dict[str, str]", entries)


def select_store(root: Path, requested: Path | None) -> Path:
    """Read-only selection; the caller rechecks under the registry writer lock."""
    device = volume(root)
    registered = registered_stores().get(device)
    missing = None
    if registered is not None and not Path(registered).exists():
        missing = registered
        registered = None
    if requested is not None and not requested.is_absolute():
        raise EnvironmentError("--data must be absolute")
    selected = requested or (Path(registered) if registered else root.parent / "dinkster-data")
    selected = selected.resolve()
    root = root.resolve()
    if registered is not None and selected != Path(registered).resolve():
        raise EnvironmentError(f"volume already uses store {registered}")
    if volume(selected) != device:
        raise EnvironmentError("environment and wheel store must be on the same volume")
    if selected.is_relative_to(root) or root.is_relative_to(selected):
        raise EnvironmentError("environment and wheel store must not contain each other")
    if missing is not None:
        print(f"replacing missing registered store {missing} with {selected}", file=sys.stderr)
    return selected


def store_projects(store: Path) -> list[str]:
    path = store / "projects.json"
    if not path.exists():
        return []
    document = read_document(path)
    projects = document.get("projects")
    if document.get("format") != "dinkster.store/1" or not isinstance(projects, list):
        raise EnvironmentError("invalid store environment references")
    values = cast("list[object]", projects)
    if any(not isinstance(value, str) or not Path(value).is_absolute() for value in values):
        raise EnvironmentError("store environment references must be absolute")
    return sorted(set(cast("list[str]", values)))


def store_installations(store: Path) -> dict[str, list[str]]:
    """Stable current-environment pointers and all roots retained for each installation."""
    path = store / "installations.json"
    if not path.exists():
        return {}
    document = read_document(path)
    entries = document.get("installations")
    if document.get("format") != "dinkster.installations/1" or not isinstance(entries, dict):
        raise EnvironmentError("invalid store installations")
    members: set[str] = set()
    for pointer, roots in cast("dict[str, object]", entries).items():
        if (
            not Path(pointer).is_absolute()
            or not isinstance(roots, list)
            or any(
                not isinstance(root, str) or not Path(root).is_absolute()
                for root in cast("list[object]", roots)
            )
        ):
            raise EnvironmentError("installation pointers and environments must be absolute")
        names = cast("list[str]", roots)
        if members.intersection(names):
            raise EnvironmentError("environment belongs to more than one installation")
        members.update(names)
    return cast("dict[str, list[str]]", entries)


def store_environment_identities(store: Path) -> dict[str, dict[str, str]]:
    path = store / "installations.json"
    document = read_document(path) if path.exists() else {}
    raw = document.get("environmentIdentities", {})
    if not isinstance(raw, dict):
        raise EnvironmentError("invalid installation environment identities")
    entries = cast("dict[str, object]", raw)
    for root, value in entries.items():
        if not Path(root).is_absolute() or not isinstance(value, dict):
            raise EnvironmentError("invalid installation environment identities")
        record = cast("dict[str, object]", value)
        if (
            set(record) != {"id", "library"}
            or not isinstance(record["id"], str)
            or re.fullmatch(r"[0-9a-f]{32}", record["id"]) is None
            or not isinstance(record["library"], str)
            or not Path(record["library"]).is_absolute()
        ):
            raise EnvironmentError("invalid installation environment identities")
    return cast("dict[str, dict[str, str]]", entries)


def store_installation_history(store: Path) -> dict[str, dict[str, str]]:
    path = store / "installation-identities.json"
    if not path.exists():
        return {}
    document = read_document(path)
    entries = document.get("installations")
    if document.get("format") != "dinkster.installation-identities/1" or not isinstance(
        entries, dict
    ):
        raise EnvironmentError("invalid installation identity history")
    for pointer, raw in cast("dict[str, object]", entries).items():
        if not Path(pointer).is_absolute() or not isinstance(raw, dict):
            raise EnvironmentError("invalid installation identity history")
        for identity, library in cast("dict[str, object]", raw).items():
            if (
                re.fullmatch(r"[0-9a-f]{32}", identity) is None
                or not isinstance(library, str)
                or not Path(library).is_absolute()
            ):
                raise EnvironmentError("invalid installation identity history")
    return cast("dict[str, dict[str, str]]", entries)


def prune_installation_references(store: Path, pointer: Path, parent: Path) -> None:
    """Caller holds the store lock; archive identity before forgetting missing paths."""
    if not parent.is_absolute():
        raise EnvironmentError("pruned environment parent must be absolute")
    parent = parent.resolve()
    key = os.path.abspath(pointer)
    entries = store_installations(store)
    projects = store_projects(store)
    others = {member for owner, roots in entries.items() if owner != key for member in roots}
    missing = {
        name
        for name in set(projects) | set(entries.get(key, ()))
        if name not in others and Path(name).is_relative_to(parent) and not Path(name).exists()
    }
    if not missing:
        return
    recorded = store_environment_identities(store)
    history = store_installation_history(store)
    archived = history.setdefault(key, {})
    for member in set(entries.get(key, ())) & missing:
        if (identity := recorded.get(member)) is not None:
            archived[identity["id"]] = identity["library"]
    # Older registration writers do not know this document and cannot erase it.
    write_document(
        store / "installation-identities.json",
        {"format": "dinkster.installation-identities/1", "installations": history},
    )
    if key in entries:
        entries[key] = [member for member in entries[key] if member not in missing]
    write_document(
        store / "installations.json",
        {
            "format": "dinkster.installations/1",
            "installations": entries,
            "environmentIdentities": {
                name: identity for name, identity in recorded.items() if name not in missing
            },
        },
    )
    write_document(
        store / "projects.json",
        {"format": "dinkster.store/1", "projects": [p for p in projects if p not in missing]},
    )


def register_installation(store: Path, pointer: Path, roots: list[Path]) -> None:
    """Caller holds the store lock; the release owner switches the pointer atomically."""
    if not pointer.is_absolute():
        raise EnvironmentError("installation pointer must be absolute")
    # Do not resolve the pointer: its identity must survive update and rollback.
    pointer = Path(os.path.abspath(pointer))
    entries = store_installations(store)
    projects = set(store_projects(store))
    members = (set(entries.get(str(pointer), ())) & projects) | {
        str(root.resolve()) for root in roots
    }
    if any(members.intersection(others) for key, others in entries.items() if key != str(pointer)):
        raise EnvironmentError("environment already belongs to another installation")
    if not members.issubset(projects):
        raise EnvironmentError("installation environments must be registered in the same store")
    previous_name = (
        next((name for root in roots if (name := installation_name(root))), None)
        if str(pointer) not in entries
        else None
    )
    entries[str(pointer)] = sorted(members)
    # Projects must still find their installation after old release folders are pruned.
    identities = store_environment_identities(store)
    history = store_installation_history(store)
    history_changed = False
    for member in members:
        root = Path(member)
        previous = identities.get(member)
        if (identity := read_environment_identity(root)) is not None:
            identities[member] = {
                "id": identity,
                "library": str(Path(library_root(root)).resolve()),
            }
        elif root.exists():
            identities.pop(member, None)
        if previous is not None and previous != identities.get(member):
            history.setdefault(str(pointer), {})[previous["id"]] = previous["library"]
            history_changed = True
    if history_changed:
        write_document(
            store / "installation-identities.json",
            {"format": "dinkster.installation-identities/1", "installations": history},
        )
    write_document(
        store / "installations.json",
        {
            "format": "dinkster.installations/1",
            "installations": entries,
            "environmentIdentities": identities,
        },
    )
    if previous_name is not None:
        installation_name(roots[0], name=previous_name)


def installation_roots(store: Path) -> set[Path]:
    """Unmarked roots stay independent; marked roots follow their active pointer, not age."""
    projects = {Path(root).resolve() for root in store_projects(store)}
    entries = store_installations(store)
    retained = {Path(root).resolve() for roots in entries.values() for root in roots}
    current = {
        selected
        for pointer, roots in entries.items()
        if (selected := Path(pointer).resolve()) in {Path(root).resolve() for root in roots}
    }
    return (projects - retained) | (projects & current)


def installation_id(root: Path) -> str:
    """The stable pointer identifies every retained root of one installation."""
    from .home_context import installation_context

    if (context := installation_context(root)) is not None:
        return str(context.windows_path(cast("str", context.call(root, "installation-id"))))
    key = str(root.resolve())
    store_path = root / "store"
    if store_path.is_file():
        store = Path(store_path.read_text(encoding="utf-8").strip())
        for pointer, members in store_installations(store).items():
            if str(Path(os.path.abspath(root))) == pointer or key in members:
                key = pointer
                break
    return key


def installation_locator(root: Path) -> str:
    """An opaque Home lookup value, stable across retained roots and Home restarts."""
    key = installation_id(root)
    path = dinkster_home() / "installation-locators.json"

    def recorded() -> dict[str, object]:
        return read_document(path) if path.exists() else {}

    entries = recorded()
    if key not in entries:
        path.parent.mkdir(parents=True, exist_ok=True)
        with writer_lock(path.parent):
            entries = recorded()
            if key not in entries:
                entries[key] = uuid4().hex
                write_document(path, entries)
    value = entries[key]
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise EnvironmentError("invalid installation locator")
    return value


def installation_environment_ids(root: Path) -> frozenset[str]:
    """Same-library identities retained by this installation, including pruned releases."""
    library = Path(library_root(root)).resolve()
    identities: set[str] = set()
    if (identity := read_environment_identity(root)) is not None:
        identities.add(identity)
    store_path = root / "store"
    if store_path.is_file():
        store = Path(store_path.read_text(encoding="utf-8").strip())
        key = installation_id(root)
        retained = store_installations(store).get(key, ())
        recorded = store_environment_identities(store)
        identities.update(
            identity
            for identity, previous_library in store_installation_history(store).get(key, {}).items()
            if Path(previous_library) == library
        )
        for member in retained:
            previous = Path(member)
            if previous.is_dir() and Path(library_root(previous)).resolve() == library:
                if (identity := read_environment_identity(previous)) is not None:
                    identities.add(identity)
            elif not previous.exists() and (entry := recorded.get(member)) is not None:
                if Path(entry["library"]).resolve() == library:
                    identities.add(entry["id"])
    return frozenset(identities)


def installation_name(root: Path, *, name: str | None = None) -> str | None:
    """Home owns names by stable pointer, independently of retained software roots."""
    from .home_context import installation_context

    if (context := installation_context(root)) is not None:
        return cast("str | None", context.call(root, "name", name))
    key = installation_id(root)
    path = dinkster_home() / "installation-names.json"

    def names() -> dict[str, object]:
        return read_document(path) if path.exists() else {}

    if name is not None:
        name = display_name(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with writer_lock(path.parent):
            entries = names()
            if name:
                entries[key] = name
            else:
                entries.pop(key, None)
            write_document(path, entries)
        return name or None
    value = names().get(key)
    if value is not None and not isinstance(value, str):
        raise EnvironmentError("installation name must be text")
    return (display_name(value) or None) if isinstance(value, str) else None


def display_name(value: str) -> str:
    """An empty name restores the folder fallback; control characters are not names."""
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise EnvironmentError("installation name must not contain control characters")
    return value.strip()


def register_project(root: Path, store: Path, *, installation: Path | None = None) -> None:
    """Caller holds registry, store and project locks, after journal publication."""
    if select_store(root, store) != store:
        raise EnvironmentError("store selection changed after planning")
    projects = store_projects(store)
    projects.append(str(root.resolve()))
    write_document(
        store / "projects.json", {"format": "dinkster.store/1", "projects": sorted(set(projects))}
    )
    if installation is not None:
        register_installation(store, installation, [root])
    entries = registered_stores()
    entries[volume(root)] = str(store)
    write_document(registry_path(), {"format": "dinkster.stores/1", "volumes": entries})


def unregister_project(root: Path, store: Path) -> None:
    """Caller holds the store lock; a reused path must not inherit release ownership."""
    projects = [project for project in store_projects(store) if project != str(root)]
    installations = store_installations(store)
    changed = {
        pointer: [member for member in members if member != str(root)]
        for pointer, members in installations.items()
    }
    changed = {pointer: members for pointer, members in changed.items() if members}
    if changed != installations:
        identities = store_environment_identities(store)
        identities.pop(str(root), None)
        write_document(
            store / "installations.json",
            {
                "format": "dinkster.installations/1",
                "installations": changed,
                "environmentIdentities": identities,
            },
        )
    write_document(store / "projects.json", {"format": "dinkster.store/1", "projects": projects})


def setup_registration(root: Path, store: Path) -> dict[str, object]:
    """Snapshot only this setup's metadata ownership while all writer locks are held."""
    registry = registry_path()
    return {
        "store": str(store),
        "registry": str(registry),
        "project": (root / "environment.json").read_bytes().decode("utf-8")
        if (root / "environment.json").exists()
        else None,
        "pointer": (root / "store").read_bytes().decode("utf-8")
        if (root / "store").exists()
        else None,
        "addedProject": str(root) not in store_projects(store),
        "addedVolume": volume(root) not in registered_stores(),
        "previousVolume": registered_stores().get(volume(root)),
        "hadProjects": (store / "projects.json").exists(),
        "hadRegistry": registry.exists(),
    }


def restore_setup_registration(root: Path, snapshot: dict[str, object]) -> None:
    """Undo this setup's additions without restoring stale shared-document snapshots."""
    store = Path(cast("str", snapshot["store"]))
    registry = Path(cast("str", snapshot["registry"]))
    projects = store_projects(store)
    if snapshot["addedProject"]:
        unregister_project(root, store)
        projects = store_projects(store)
        if not projects and not snapshot["hadProjects"]:
            durable_unlink(store / "projects.json")
    entries = registered_stores(registry)
    device = volume(root)
    if snapshot["addedVolume"] and not projects and entries.get(device) == str(store):
        del entries[device]
    elif not projects and entries.get(device) == str(store):
        previous = snapshot.get("previousVolume")
        if isinstance(previous, str):
            entries[device] = previous
    if entries or snapshot["hadRegistry"]:
        write_document(registry, {"format": "dinkster.stores/1", "volumes": entries})
    else:
        durable_unlink(registry)
    for key, name in (("project", "environment.json"), ("pointer", "store")):
        previous = snapshot[key]
        if previous is None:
            durable_unlink(root / name)
        else:
            atomic_write(root / name, cast("str", previous))
