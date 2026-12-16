"""Operator-owned provider selections and bounded, explicitly consented transfers."""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from http.client import HTTPException
from pathlib import Path
from typing import cast
from urllib.parse import unquote, urlsplit

from aiohttp import web
from dinkster_assets import AssetError, AssetRef, MountDef, open_verified
from dinkster_assets.civitai import CivitaiFile, select_civitai_file
from dinkster_assets.fetch import FetchAborted, ModelAccessDenied, open_model_response
from dinkster_assets.huggingface import HuggingFaceFile, select_huggingface_file
from dinkster_assets.kind import is_asset_kind
from dinkster_assets.model import hidden_model_identities, hidden_model_ref_identities
from dinkster_assets.mounts import MountsError
from dinkster_server import STATE_KEY
from dinkster_server.auth import principal_for, resolve_scope
from dinkster_server.lookups import announce_asset_kinds
from dinkster_server.routes.models import (
    MODEL_DOWNLOAD_KEY,
    ModelCredentialBody,
    ModelDownloadControls,
    ModelDownloadParams,
    ModelDownloadPlanBody,
    ModelDownloadStartBody,
    ModelReviewBody,
    ModelScopeQuery,
    download_routes,
)
from dinkster_store.http_endpoints import EndpointError, install_routes
from dinkster_values.asset_folders import use_asset_folders

from .model_downloads import ModelDownloads, ModelDownloadSpaceError
from .model_licenses import LicenseSource, ModelLicenseError
from .model_settings import filesystem_space
from .project_folders import ProjectFolders
from .provider_credentials import ProviderCredentialsError, ProviderCredentialsExpired
from .provider_sign_in import add_provider_sign_in_routes
from .template_model_sources import TemplateModelSources


@dataclass(frozen=True)
class _Plan:
    owner: str
    scope: str
    project: str
    kind: str
    target: MountDef
    selected: HuggingFaceFile | CivitaiFile
    root: Path
    credential_revision: str | None = field(repr=False)
    digest: str | None
    destination_space: dict[str, object]
    location: str | None
    expires: float = field(default_factory=lambda: time.monotonic() + 900)

    def wire(self) -> dict[str, object]:
        selected = self.selected
        return {
            "name": Path(selected.file).name,
            **({"digest": self.digest} if self.digest is not None else {}),
            "kind": self.kind,
            "project": self.project,
            "provider": "civitai" if isinstance(selected, CivitaiFile) else "huggingface",
            "source": selected.url,
            "repo": selected.repo,
            "revision": selected.revision,
            "file": selected.file,
            "sha256": selected.sha256,
            "size": selected.size,
            "license": selected.license,
            "destination": str(self.target.path / Path(selected.file).name),
            "mount": self.target.id,
        }


@dataclass
class _Job:
    plan_id: str
    plan: _Plan
    status: str = "starting"
    received: int = 0
    reused: bool = False
    result: dict[str, object] = field(default_factory=dict[str, object])
    finished: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def progress(self, status: str, received: int) -> None:
        with self.lock:
            if self.cancel.is_set():
                raise FetchAborted()
            if status == "reusing":
                self.reused = True
            else:
                self.status, self.received = status, received

    def publish(self, _ref: AssetRef, _url: str) -> None:
        self.progress("publishing", self.plan.selected.size)

    def wire(self, job_id: str) -> dict[str, object]:
        with self.lock:
            return {
                **self.plan.wire(),
                "jobId": job_id,
                "status": self.status,
                "received": self.received,
                **self.result,
            }


def add_model_download_routes(app: web.Application, downloads: ModelDownloads) -> None:
    sources = TemplateModelSources()
    planning = asyncio.Semaphore(4)
    plans: dict[str, _Plan] = {}
    jobs: dict[str, _Job] = {}
    tasks: set[asyncio.Task[None]] = set()
    instance = secrets.token_urlsafe(16)
    credential_updates = asyncio.Lock()
    credential_generation = 0

    def invalidate_credentials() -> None:
        nonlocal credential_generation
        credential_generation += 1
        for plan_id, plan in tuple(plans.items()):
            if plan.credential_revision is not None:
                del plans[plan_id]
        for job in jobs.values():
            with job.lock:
                if job.plan.credential_revision is not None and job.status not in {
                    "publishing",
                    "indexing",
                    "completed",
                }:
                    job.cancel.set()

    def validate_token(token: str) -> None:
        with open_model_response(
            "https://huggingface.co/api/whoami-v2", huggingface_token=token, timeout=15
        ) as response:
            payload = response.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            raise ValueError()
        raw: object = json.loads(payload)
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str) or not raw["name"]:
            raise ValueError()

    async def handle_credentials(request: web.Request, query: ModelScopeQuery) -> web.Response:
        authority(request, "assets:read", query.scope)
        try:
            configured = await asyncio.to_thread(downloads.credentials.token)
        except ProviderCredentialsExpired:
            return web.json_response(
                {"provider": "huggingface", "configured": False, "expired": True},
                headers={"Cache-Control": "no-store"},
            )
        except (AssetError, ProviderCredentialsError, OSError, HTTPException):
            raise EndpointError(
                409, "provider-credentials-unavailable", "Provider credentials are unavailable."
            ) from None
        except ValueError:
            raise EndpointError(
                400, "invalid-provider-credential", "The provider credential is invalid."
            ) from None
        return web.json_response(
            {"provider": "huggingface", "configured": configured is not None},
            headers={"Cache-Control": "no-store"},
        )

    async def update_credentials(
        request: web.Request, query: ModelScopeQuery, token: str | None
    ) -> web.Response:
        authority(request, "settings:write", query.scope)
        try:
            async with credential_updates:
                if token is not None:
                    await asyncio.to_thread(validate_token, token)
                invalidate_credentials()
                saving = asyncio.create_task(
                    asyncio.to_thread(downloads.credentials.set_token, token)
                )
                try:
                    await asyncio.shield(saving)
                except asyncio.CancelledError:
                    await saving
                    raise
                finally:
                    invalidate_credentials()
            return web.json_response(
                {"provider": "huggingface", "configured": token is not None},
                headers={"Cache-Control": "no-store"},
            )
        except ProviderCredentialsExpired:
            return web.json_response(
                {"provider": "huggingface", "configured": False, "expired": True},
                headers={"Cache-Control": "no-store"},
            )
        except ModelAccessDenied:
            raise EndpointError(
                401, "credential-invalid", "The provider did not accept this credential."
            ) from None
        except (AssetError, ProviderCredentialsError, OSError, HTTPException):
            raise EndpointError(
                409, "provider-credentials-unavailable", "Provider credentials are unavailable."
            ) from None
        except ValueError:
            raise EndpointError(
                400, "invalid-provider-credential", "The provider credential is invalid."
            ) from None

    async def save_credentials(
        request: web.Request, query: ModelScopeQuery, body: ModelCredentialBody
    ) -> web.Response:
        return await update_credentials(request, query, body.token)

    async def clear_credentials(request: web.Request, query: ModelScopeQuery) -> web.Response:
        return await update_credentials(request, query, None)

    def access_requirement(error: ModelAccessDenied) -> dict[str, object]:
        if error.provider == "civitai":
            return {"error": "civitai-access-required", "provider": "civitai"}
        return {
            "error": "credential-required"
            if (error.status == 401 and not error.gated) or not error.authenticated
            else "provider-grant-required",
            "provider": "huggingface",
            "requirementId": secrets.token_urlsafe(24),
        }

    def prune() -> None:
        now = time.monotonic()
        for plan_id in tuple(plans):
            if plans[plan_id].expires < now:
                del plans[plan_id]
        for job_id, job in tuple(jobs.items()):
            if job.finished is not None and job.finished + 3600 < now:
                del jobs[job_id]

    def authority(request: web.Request, capability: str, scope: object) -> tuple[str, str]:
        principal = principal_for(request)
        if not principal.is_operator:
            raise EndpointError(403, "operator-required", "A local operator is required.")
        return principal.principal_id, resolve_scope(principal, capability, scope)

    def local_status(
        name: str, kind: str, project: str, asset: AssetRef | None = None
    ) -> dict[str, object] | None:
        """Read project-granted local identity or name bindings without a source lookup."""
        mounts = downloads.mounts
        context = mounts.project_context(project)
        with use_asset_folders(context):
            if asset is not None:
                if identities := hidden_model_identities(digest=asset.digest):
                    return {
                        "status": "model-hidden",
                        "hiddenIdentities": list(identities),
                        "detail": "Model hidden for this project; unhide it in model settings",
                    }
                refs = [
                    ref
                    for mount in mounts.table.ready_snapshot()
                    if mount.mount_id in context.mounts and mount.asset_kind == kind
                    for ref in mount.refs
                    if ref.digest == asset.digest
                ]
                refs.extend(mounts.table.model_file_refs(kind))
                hidden: set[str] = set()
                for ref in refs:
                    if ref.digest != asset.digest:
                        continue
                    try:
                        path = mounts.table.resolve_location(ref.virtual_path, asset.digest)
                        if path is None:
                            continue
                        if identities := hidden_model_identities(path, asset.digest):
                            hidden.update(identities)
                            continue
                        with open_verified(path, asset.digest):
                            return {"status": "local", "name": name, "kind": kind}
                    except (AssetError, OSError):
                        pass
                if hidden:
                    return {
                        "status": "model-hidden",
                        "hiddenIdentities": sorted(hidden),
                        "detail": "Model hidden for this project; unhide it in model settings",
                    }
                disabled = downloads.disabled_locations(asset.digest, project, kind=kind)
                if disabled:
                    return {
                        "status": "folder-disabled",
                        "disabledLocations": list(disabled),
                        "detail": "Folder not enabled for this project",
                    }
                return None
            if mounts.table.bind_name(name, kind) is not None:
                return {"status": "local", "name": name, "kind": kind}
            if mounts.table.name_is_ambiguous(name, kind):
                return {"status": "duplicate"}
            with use_asset_folders(replace(context, hidden_models=())):
                ref = mounts.table.bind_name(name, kind)
            if ref is not None and (identities := hidden_model_ref_identities(ref)):
                return {
                    "status": "model-hidden",
                    "hiddenIdentities": list(identities),
                    "detail": "Model hidden for this project; unhide it in model settings",
                }
            disabled = downloads.disabled_name_locations(name, kind)
            if disabled:
                return {
                    "status": "folder-disabled",
                    "disabledLocations": list(disabled),
                    "detail": "Folder not enabled for this project",
                }
        return None

    def plan(
        name: str,
        kind: str,
        project: str,
        owner: str,
        scope: str,
        source: str | None,
        asset: AssetRef | None,
        location: str | None,
    ) -> _Plan | dict[str, object]:
        found = local_status(name, kind, project, asset)
        if found is not None:
            return found
        candidates = (source,) if source is not None else sources.for_name(name, kind)
        if len(candidates) != 1:
            return {"status": "picker-required", "sources": list(candidates)}
        target = downloads.target(kind, project, location=location)
        if target is None:
            return {"status": "destination-required"}
        credential_revision = None
        if urlsplit(candidates[0]).netloc == "civitai.com":
            selected = select_civitai_file(candidates[0], name)
            if isinstance(selected, tuple):
                return {"status": "picker-required", "sources": list(selected)}
        else:
            token, credential_revision = downloads.credentials.snapshot()
            selected = select_huggingface_file(candidates[0], token=token)
        root = target.path.resolve()
        return _Plan(
            owner,
            scope,
            project,
            kind,
            target,
            selected,
            root,
            credential_revision,
            asset.digest if asset is not None else None,
            filesystem_space(root),
            location,
        )

    def plannable(name: str) -> bool:
        return (
            0 < len(name) <= 255
            and name not in {".", ".."}
            and not any(ord(char) < 32 or ord(char) == 127 or char in "/\\" for char in name)
        )

    async def handle_presence(request: web.Request, body: ModelReviewBody) -> web.Response:
        """Report whether model names bind for a project, without planning or network."""
        try:
            project = body.project
            wanted: list[tuple[str, str]] = []
            for model in body.models:
                name, kind = model.name, model.kind
                if not name or len(name) > 4096 or not is_asset_kind(kind):
                    raise ValueError("expected a model name and supported kind")
                wanted.append((name, kind))
            ProjectFolders.validate_project(project)
            authority(request, "assets:read", body.scope)
        except (ValueError, MountsError) as exc:
            raise EndpointError(400, "invalid-request", str(exc)) from exc

        def read() -> list[dict[str, object]]:
            result: list[dict[str, object]] = []
            for name, kind in wanted:
                found = local_status(name, kind, project)
                if found is not None:
                    found.pop("hiddenIdentities", None)
                    result.append({**found, "name": name, "kind": kind})
                    continue
                result.append(
                    {
                        "name": name,
                        "kind": kind,
                        "status": "missing",
                        "plannable": plannable(name),
                    }
                )
            return result

        try:
            models_wire = await asyncio.to_thread(read)
        except (AssetError, OSError):
            raise EndpointError(
                409, "model-folders-unavailable", "Model folders are unavailable."
            ) from None
        return web.json_response({"models": models_wire}, headers={"Cache-Control": "no-store"})

    async def handle_plan(request: web.Request, body: ModelDownloadPlanBody) -> web.Response:
        if not principal_for(request).is_operator:
            raise EndpointError(403, "operator-required", "A local operator is required.")
        try:
            name, kind, project = body.name, body.kind, body.project
            if not plannable(name) or not kind.startswith("model/") or not is_asset_kind(kind):
                raise ValueError("expected a bare model name, supported kind and project")
            location = body.location
            if location is not None and (not location or len(location) > 255):
                raise ValueError("expected a model location identifier")
            asset = None
            if body.asset is not None:
                wire = body.asset.value
                if not isinstance(wire, dict):
                    raise ValueError("expected an exact asset reference")
                try:
                    asset = AssetRef.from_wire(cast("dict[str, object]", wire))
                except AssetError as exc:
                    raise ValueError("expected an exact asset reference") from exc
                if asset.name != name:
                    raise ValueError("asset name must match the model name")
            source = body.source
            if source is not None:
                if not source or len(source) > 8192:
                    raise ValueError("expected a model source URL")
                parsed = urlsplit(source)
                if (
                    parsed.scheme != "https"
                    or parsed.netloc not in {"huggingface.co", "civitai.com"}
                    or parsed.fragment
                    or any(ord(char) <= 32 or ord(char) == 127 for char in source)
                    or (
                        parsed.netloc == "huggingface.co"
                        and (parsed.query or unquote(parsed.path).rsplit("/", 1)[-1] != name)
                    )
                ):
                    raise ValueError("source must identify a Hugging Face file or Civitai model")
            ProjectFolders.validate_project(project)
            owner, scope = authority(request, "assets:read", body.scope)
        except ValueError as exc:
            raise EndpointError(400, "invalid-request", str(exc)) from exc
        prune()
        if planning.locked() or len(plans) >= 64:
            raise EndpointError(
                429, "model-planning-busy", "Too many model downloads are being planned."
            )
        async with planning:
            generation = credential_generation
            try:
                task = asyncio.create_task(
                    asyncio.to_thread(
                        plan,
                        name,
                        kind,
                        project,
                        owner,
                        scope,
                        source,
                        asset,
                        location,
                    )
                )
                try:
                    result = await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise
            except ProviderCredentialsExpired:
                raise EndpointError(
                    409,
                    "credential-required",
                    "Sign in to Hugging Face again.",
                    provider="huggingface",
                    expired=True,
                    requirementId=secrets.token_urlsafe(24),
                ) from None
            except ModelAccessDenied as exc:
                requirement = access_requirement(exc)
                code = str(requirement.pop("error"))
                raise EndpointError(
                    409, code, "The provider requires access to this model.", **requirement
                ) from exc
            except (AssetError, ProviderCredentialsError, OSError, HTTPException):
                raise EndpointError(
                    409, "model-source-unavailable", "The model source is unavailable."
                ) from None
        if (
            generation != credential_generation
            and isinstance(result, _Plan)
            and result.credential_revision is not None
        ):
            raise EndpointError(
                409,
                "provider-credentials-changed",
                "Provider credentials changed. Review the download again.",
            )
        if isinstance(result, _Plan):
            if len(plans) >= 64:
                raise EndpointError(
                    429, "model-planning-busy", "Too many model downloads are being planned."
                )
            plan_id = secrets.token_urlsafe(24)
            plans[plan_id] = result
            document = {
                **result.wire(),
                "status": "consent-required",
                "planId": plan_id,
                "destinationSpace": result.destination_space,
                "licenseDecision": await asyncio.to_thread(
                    downloads.licenses.decision,
                    LicenseSource.selected(result.selected),
                    result.selected.url,
                    owner,
                ),
            }
        else:
            document = result
        return web.json_response(document, headers={"Cache-Control": "no-store"})

    def publish_downloads_changed() -> None:
        state = app.get(STATE_KEY)
        if state is not None:
            state.hub.publish({"type": "model_downloads_changed"}, client_id=None, droppable=False)

    async def run(job: _Job) -> None:
        try:
            job.progress("starting", 0)
            ref = await asyncio.to_thread(
                downloads.download_selected,
                job.plan.selected,
                job.plan.target,
                job.plan.project,
                job.publish,
                digest=job.plan.digest,
                progress=job.progress,
                expected_root=job.plan.root,
                expected_credential_revision=job.plan.credential_revision,
                principal=job.plan.owner,
            )
            job.progress("indexing", ref.size)
            if ref.virtual_path.startswith("model-files/"):
                with use_asset_folders(downloads.mounts.project_context(job.plan.project)):
                    actual_path = downloads.mounts.table.ref(ref.virtual_path).local_path()
            else:
                actual_path = job.plan.root / ref.virtual_path.split("/", 2)[2]
            with job.lock:
                job.result = {
                    "asset": ref.to_wire(),
                    "path": str(actual_path),
                    "reused": job.reused,
                    "renamed": not job.reused and ref.name != Path(job.plan.selected.file).name,
                }
            try:
                await asyncio.to_thread(
                    downloads.mounts.table.refresh_publication, job.plan.target.id
                )
            except (AssetError, OSError):
                with job.lock:
                    job.result["indexingPending"] = True
            else:
                announce_asset_kinds(app, (job.plan.target.kind,))
            with job.lock:
                job.status = "completed"
        except FetchAborted:
            with job.lock:
                job.status = "cancelled"
        except ProviderCredentialsExpired:
            with job.lock:
                job.status = "failed"
                job.result = {
                    "error": "credential-required",
                    "provider": "huggingface",
                    "expired": True,
                    "requirementId": secrets.token_urlsafe(24),
                }
        except ModelAccessDenied as exc:
            with job.lock:
                job.status = "failed"
                job.result = access_requirement(exc)
        except ModelDownloadSpaceError as exc:
            with job.lock:
                job.status = "failed"
                job.result = {"error": str(exc)}
        except Exception:
            with job.lock:
                job.status = "failed"
                job.result = {"error": "model-download-failed"}
        finally:
            job.finished = time.monotonic()
            publish_downloads_changed()

    async def handle_start(
        request: web.Request, query: ModelScopeQuery, body: ModelDownloadStartBody
    ) -> web.Response:
        owner, scope = authority(request, "assets:write", query.scope)
        resolve_scope(principal_for(request), "jobs:submit", scope)
        prune()
        selected = plans.get(body.plan_id)
        if selected is None or (selected.owner, selected.scope) != (owner, scope):
            raise EndpointError(
                404, "download-plan-unavailable", "This download plan is unavailable."
            )
        try:
            await asyncio.to_thread(
                downloads.licenses.require,
                LicenseSource.selected(selected.selected),
                selected.selected.url,
                owner,
            )
        except ModelLicenseError as error:
            raise EndpointError(
                409,
                "model-license-required",
                "Review the model license before downloading.",
                models=[error.decision],
            ) from error
        with use_asset_folders(downloads.mounts.project_context(selected.project)):
            if (
                downloads.hidden_digest(selected.digest, selected.project)
                if selected.digest is not None
                else downloads.hidden_name(Path(selected.selected.file).name, selected.kind)
            ):
                raise EndpointError(409, "model-hidden", "This model is hidden for this project.")
        try:
            credential_revision = None
            if selected.credential_revision is not None:
                _, credential_revision = await asyncio.to_thread(downloads.credentials.snapshot)
        except ProviderCredentialsExpired:
            raise EndpointError(
                409,
                "credential-required",
                "Sign in to Hugging Face again.",
                provider="huggingface",
                expired=True,
                requirementId=secrets.token_urlsafe(24),
            ) from None
        except (ProviderCredentialsError, AssetError, OSError, HTTPException):
            raise EndpointError(
                409, "provider-credentials-unavailable", "Provider credentials are unavailable."
            ) from None
        if plans.get(body.plan_id) is not selected or (
            credential_revision != selected.credential_revision
        ):
            raise EndpointError(
                409,
                "provider-credentials-changed",
                "Provider credentials changed. Review the download again.",
            )
        for job_id, job in jobs.items():
            if job.plan_id == body.plan_id:
                return web.json_response(job.wire(job_id), status=200)
        if (
            downloads.target(selected.kind, selected.project, location=selected.location)
            != selected.target
            or selected.target.path.resolve() != selected.root
        ):
            raise EndpointError(
                409,
                "download-destination-changed",
                "The download destination changed. Review it again.",
            )
        if (
            len(jobs) >= 64
            or len(tasks) >= 4
            or any(job.finished is None and job.plan.root == selected.root for job in jobs.values())
        ):
            raise EndpointError(
                409, "model-download-busy", "Another model download is using this destination."
            )
        job_id = secrets.token_urlsafe(24)
        job = _Job(body.plan_id, selected)
        jobs[job_id] = job
        task = asyncio.create_task(run(job))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        publish_downloads_changed()
        return web.json_response(
            job.wire(job_id), status=202, headers={"Cache-Control": "no-store"}
        )

    def job_authority(request: web.Request, query: ModelScopeQuery) -> tuple[str, str]:
        owner, scope = authority(request, "assets:read", query.scope)
        resolve_scope(principal_for(request), "jobs:read", scope)
        prune()
        return owner, scope

    async def handle_jobs(request: web.Request, query: ModelScopeQuery) -> web.Response:
        owner, scope = job_authority(request, query)
        return web.json_response(
            {
                "instance": instance,
                "jobs": [
                    job.wire(key)
                    for key, job in jobs.items()
                    if (job.plan.owner, job.plan.scope) == (owner, scope)
                ],
            },
            headers={"Cache-Control": "no-store"},
        )

    def owned_job(
        request: web.Request, params: ModelDownloadParams, query: ModelScopeQuery
    ) -> tuple[_Job, str]:
        owner, scope = job_authority(request, query)
        job = jobs.get(params.job_id)
        if job is None or (job.plan.owner, job.plan.scope) != (owner, scope):
            raise EndpointError(
                404, "download-job-unavailable", "This download job is unavailable."
            )
        return job, scope

    async def handle_job(
        request: web.Request, params: ModelDownloadParams, query: ModelScopeQuery
    ) -> web.Response:
        job, _scope = owned_job(request, params, query)
        return web.json_response(job.wire(params.job_id), headers={"Cache-Control": "no-store"})

    async def cancel_job(
        request: web.Request, params: ModelDownloadParams, query: ModelScopeQuery
    ) -> web.Response:
        job, scope = owned_job(request, params, query)
        resolve_scope(principal_for(request), "assets:write", scope)
        resolve_scope(principal_for(request), "jobs:cancel", scope)
        with job.lock:
            if job.status in {"publishing", "indexing", "completed"}:
                raise EndpointError(
                    409, "download-publication-started", "Download publication has already started."
                )
            if job.finished is None:
                job.cancel.set()
                job.status = "cancelling"
        publish_downloads_changed()
        return web.json_response(job.wire(params.job_id), headers={"Cache-Control": "no-store"})

    async def cleanup(_app: web.Application) -> None:
        for job in jobs.values():
            with job.lock:
                if job.status not in {"publishing", "indexing", "completed"}:
                    job.cancel.set()
        if tasks:
            await asyncio.gather(*tasks)

    app.on_cleanup.append(cleanup)
    add_provider_sign_in_routes(app, downloads.credentials, invalidate_credentials)
    app[MODEL_DOWNLOAD_KEY] = ModelDownloadControls(
        handle_credentials,
        save_credentials,
        clear_credentials,
        handle_presence,
        handle_plan,
        handle_start,
        handle_jobs,
        handle_job,
        cancel_job,
    )
    install_routes(app, download_routes)
