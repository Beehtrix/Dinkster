"""Read sealed wheel provenance without executing installed interpreters or packs."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlparse

from dinkster_store.primitives import read_bytes as read_snapshot_bytes
from packaging.utils import canonicalize_name, parse_wheel_filename
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .documents import SecurityError
from .policy import Dependency


class _Wheel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    filename: str
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    registry: str = Field(min_length=1)

    @field_validator("registry")
    @classmethod
    def issuing_registry(cls, value: str) -> str:
        issuer = urlparse(value)
        if (
            issuer.scheme not in {"http", "https"}
            or not issuer.hostname
            or issuer.username
            or issuer.password
            or issuer.query
            or issuer.fragment
        ):
            raise ValueError("installed wheel requires an uncredentialed issuing registry")
        return value


class _Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    format: Literal["dinkster.installed-wheels/1"]
    wheels: tuple[_Wheel, ...]
    inherited: tuple[str, ...]

    @model_validator(mode="after")
    def unique_distributions(self) -> _Receipt:
        if any(
            Path(wheel.filename).name != wheel.filename or "\\" in wheel.filename
            for wheel in self.wheels
        ):
            raise ValueError("installed wheel filenames must be basenames")
        names = [parse_wheel_filename(wheel.filename)[0] for wheel in self.wheels]
        if len(names) != len(set(names)) or len(self.inherited) != len(set(self.inherited)):
            raise ValueError("installed wheel receipt repeats a distribution")
        if any(canonicalize_name(name) != name for name in self.inherited):
            raise ValueError("inherited distribution names must be canonical")
        if set(names) & set(self.inherited):
            raise ValueError("installed wheel cannot also be inherited")
        return self


def generation_dependencies(
    generation: Path,
    files: Mapping[str, str],
    packs: tuple[str, ...],
    in_process_packs: tuple[str, ...],
) -> dict[str, tuple[Dependency, ...]]:
    """Include every library exposed by the parent and each pack's local venv.

    In-process packs add libraries to the shared interpreter; layered workers can
    import those libraries too, even when their own dependency lock omits them.
    Every execution part contributes its private closure to the parent release's
    inventory, but never exposes it to unrelated isolated packs.
    """

    def read_bytes(name: str) -> bytes:
        path = generation / name
        if any(item.is_symlink() or item.is_junction() for item in (path, *path.parents)):
            raise SecurityError(f"security inventory refuses linked provenance: {name}")
        try:
            raw = read_snapshot_bytes(path)
            if "sha256:" + hashlib.sha256(raw).hexdigest() != files.get(name):
                raise SecurityError(f"security inventory requires sealed provenance: {name}")
            return raw
        except (OSError, ValueError) as exc:
            raise SecurityError(f"security inventory cannot read {name}: {exc}") from exc

    def read(name: str) -> _Receipt:
        try:
            return _Receipt.model_validate_json(read_bytes(name))
        except ValueError as exc:
            raise SecurityError(f"security inventory cannot read {name}: {exc}") from exc

    shared_inference_packs: tuple[str, ...] = ()
    if "inference-process.json" in files:
        raw_process: object = json.loads(read_bytes("inference-process.json"))
        if not isinstance(raw_process, dict):
            raise SecurityError("security inventory shared inference membership is invalid")
        process = cast("dict[str, object]", raw_process)
        if process.get("format") not in {
            "dinkster.inference-process/1",
            "dinkster.inference-process/2",
        }:
            raise SecurityError("security inventory shared inference membership is invalid")
        if process["format"] == "dinkster.inference-process/2":
            members = process.get("members")
            if (
                process.get("environment") != "inference/shared-inference"
                or not isinstance(members, list)
                or any(not isinstance(name, str) for name in cast("list[object]", members))
            ):
                raise SecurityError("security inventory shared inference membership is invalid")
            shared_inference_packs = tuple(cast("list[str]", members))
            if len(set(shared_inference_packs)) != len(shared_inference_packs):
                raise SecurityError("security inventory shared inference membership is invalid")

    if set(in_process_packs) - set(packs):
        raise SecurityError("security inventory hosting names an absent pack")
    if len(set(packs)) != len(packs) or any(
        re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", name) is None for name in packs
    ):
        raise SecurityError("security inventory requires portable pack names")
    root = read("installed-wheels.json")
    if root.inherited:
        raise SecurityError("snapshot wheel provenance cannot inherit another environment")
    owners = {name: name for name in packs}
    environments = generation / "packs"
    recorded = {
        name.removeprefix("packs/").removesuffix("/installed-wheels.json")
        for name in files
        if name.startswith("packs/") and name.endswith("/installed-wheels.json")
    }
    if environments.is_dir():
        recorded.update(path.name for path in environments.iterdir())
    for owner in packs:
        for execution in recorded:
            if not execution.startswith(owner + "~"):
                continue
            part = execution.removeprefix(owner + "~")
            if re.fullmatch(r"[a-z0-9][a-z0-9-]*", part) is None or part == "main":
                raise SecurityError("security inventory execution selector is invalid")
            owners[execution] = owner
    receipts = {name: read(f"packs/{name}/installed-wheels.json") for name in owners}

    def dependency(wheel: _Wheel) -> Dependency:
        name, version, _, _ = parse_wheel_filename(wheel.filename)
        return Dependency(wheel.registry, name, str(version), "sha256:" + wheel.sha256)

    shared: dict[str, Dependency] = {}
    for receipt in (root, *(receipts[name] for name in in_process_packs)):
        for wheel in receipt.wheels:
            name = parse_wheel_filename(wheel.filename)[0]
            if name in shared:
                raise SecurityError(f"security inventory repeats a shared library: {name}")
            shared[name] = dependency(wheel)
    if set(shared_inference_packs) - owners.keys() or set(shared_inference_packs) & set(
        in_process_packs
    ):
        raise SecurityError("security inventory shared inference membership is invalid")
    if shared_inference_packs:
        inference = read("inference/shared-inference/installed-wheels.json")
        receipts.update({name: inference for name in shared_inference_packs})
    result: dict[str, tuple[Dependency, ...]] = {}
    for name, receipt in receipts.items():
        if set(receipt.inherited) - shared.keys():
            raise SecurityError(f"security inventory cannot identify inherited libraries: {name}")
        result[name] = tuple(
            sorted(
                {
                    **shared,
                    **{
                        parse_wheel_filename(wheel.filename)[0]: dependency(wheel)
                        for wheel in receipt.wheels
                    },
                }.values()
                if name in shared_inference_packs
                else set(shared.values()) | {dependency(wheel) for wheel in receipt.wheels},
                key=lambda item: (item.registry, item.name, item.version, item.digest),
            )
        )
    return {
        pack: tuple(
            sorted(
                {
                    dependency
                    for execution, dependencies in result.items()
                    if owners[execution] == pack
                    for dependency in dependencies
                },
                key=lambda item: (item.registry, item.name, item.version, item.digest),
            )
        )
        for pack in packs
    }
