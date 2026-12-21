"""Task-local facts supplied by the worker host for one node execution."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol

from dinkster_assets import AssetRef
from dinkster_protocol import (
    AssetFolderContext,
    AttentionCapabilityEvidence,
    AttentionPolicy,
    AttentionPolicyConfig,
    AttentionRouteToken,
    ExportSnapshot,
    MediaSourceAuthority,
    PreviewAnimation,
    PreviewMode,
    canonical_attention_route_token_bytes,
    derive_attention_route_token,
    is_extension_snapshot_digest,
    resolve_attention_runtime_status,
    use_export_snapshot,
    use_sampling_model_preparer,
    validate_preview_animation,
    validate_preview_mode,
)
from dinkster_schema import report_preview, report_progress
from dinkster_values.asset_folders import use_asset_folders
from dinkster_values.media_work import MediaFeedback, media_feedback


def _not_cancelled() -> bool:
    return False


class SourceMaterializer(Protocol):
    def __call__(self, asset: AssetRef, kind: str, category: str) -> str: ...


class ArtifactSink(Protocol):
    def __call__(self, node_id: str, filename: str, subfolder: str, folder_type: str) -> None: ...


class SourceStagingSession(Protocol):
    def materialize(self, asset: AssetRef, kind: str, category: str) -> str: ...

    def close(self) -> None: ...


class SourceStagingProvider(Protocol):
    def sweep(self) -> None: ...

    def open(
        self, invocation_id: str, authorities: Sequence[MediaSourceAuthority]
    ) -> SourceStagingSession: ...


@dataclass(frozen=True)
class ExecutionContext:
    """Host-authoritative facts for one worker invocation.

    ``node_id`` is the executing graph node's id; ``job_ref`` identifies its
    run. Both come from the invocation, not any enclosing execution context.
    """

    arm: str | None
    expected_execution_identity: str | None
    fp8_matmul: bool = False
    diffusion_dtype: str | None = None
    text_dtype: str | None = None
    vae_dtype: str | None = None
    attention_policy: AttentionPolicy = "auto"
    attention_route_token: AttentionRouteToken | None = None
    attention_capabilities: AttentionCapabilityEvidence | None = None
    attention_runtime: object | None = None
    extension_snapshot_digest: str | None = None
    preview_mode: PreviewMode = "off"
    preview_animation: PreviewAnimation = "ring"
    cancelled: Callable[[], bool] = _not_cancelled
    node_id: str | None = None
    export_snapshot: ExportSnapshot | None = None
    asset_folders: AssetFolderContext | None = None
    materialize_source: SourceMaterializer | None = None
    artifact_sink: ArtifactSink | None = None
    started_at_ns: int = 0
    job_ref: str | None = None
    image_storage_float16: bool = False

    def __post_init__(self) -> None:
        if type(self.image_storage_float16) is not bool:
            raise ValueError("ExecutionContext.image_storage_float16 must be a boolean")
        if self.extension_snapshot_digest is not None and not is_extension_snapshot_digest(
            self.extension_snapshot_digest
        ):
            raise ValueError("ExecutionContext.extension_snapshot_digest must be a sha256 digest")
        if self.fp8_matmul and self.expected_execution_identity is None:
            raise ValueError("ExecutionContext.fp8_matmul requires expected_execution_identity")
        dtypes = (self.diffusion_dtype, self.text_dtype, self.vae_dtype)
        if any(dtype is not None for dtype in dtypes) and (
            self.expected_execution_identity is None
            or not all(isinstance(dtype, str) and dtype for dtype in dtypes)
        ):
            raise ValueError(
                "ExecutionContext component dtypes must be complete and require expected identity"
            )
        resolve_attention_runtime_status(self.attention_policy, self.attention_route_token)
        if self.attention_capabilities is not None:
            if self.attention_route_token is None:
                raise ValueError(
                    "ExecutionContext attention capabilities require an attention route token"
                )
            expected_token = derive_attention_route_token(
                self.attention_capabilities,
                AttentionPolicyConfig(
                    self.attention_policy,
                    self.attention_route_token.requested_role_policies,
                ),
            )
            if canonical_attention_route_token_bytes(
                expected_token
            ) != canonical_attention_route_token_bytes(self.attention_route_token):
                raise ValueError(
                    "ExecutionContext attention route token does not match worker capabilities"
                )
        validate_preview_mode(self.preview_mode)
        validate_preview_animation(self.preview_animation)
        if self.started_at_ns < 0:
            raise ValueError("ExecutionContext.started_at_ns must be nonnegative")


_execution_context: ContextVar[ExecutionContext | None] = ContextVar(
    "dinkster_execution_context", default=None
)


def current_execution_context() -> ExecutionContext | None:
    """The current worker invocation's host-authoritative execution facts."""
    return _execution_context.get()


@contextmanager
def use_execution_context(context: ExecutionContext) -> Generator[None]:
    def prepare_model(model: object) -> object:
        prepare = getattr(context.attention_runtime, "prepare_sampling_model", None)
        if not callable(prepare):
            raise RuntimeError("worker attention runtime cannot prepare a sampling model")
        return prepare(model, context.attention_route_token)

    def preview(data: bytes, width: int, height: int) -> None:
        report_preview(data, width=width, height=height)

    token = _execution_context.set(context)
    feedback = media_feedback.set(
        MediaFeedback(
            context.cancelled,
            lambda step, total, text: report_progress(step, total, text=text),
            preview if context.preview_mode != "off" else None,
        )
    )
    try:
        with (
            use_export_snapshot(context.export_snapshot),
            use_asset_folders(context.asset_folders),
            use_sampling_model_preparer(
                prepare_model if context.attention_route_token is not None else None
            ),
        ):
            yield
    finally:
        media_feedback.reset(feedback)
        _execution_context.reset(token)
