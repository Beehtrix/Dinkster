"""Worker-process attention routing for fork-backed sampling."""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Callable
from typing import Any, cast

from dinkster_inference_wire.process import initialize_inference_process
from dinkster_protocol import (
    ATTENTION_POLICIES,
    AttentionCapabilityEvidence,
    AttentionPolicyConfig,
    AttentionRouteToken,
    derive_attention_route_token,
)

torch = cast("Any", importlib.import_module("torch"))

_ADAPTER_CONTRACT = "dinkster.attention-kernel.v1"
_POLICY_FUNCTIONS = {
    "sdpa": "pytorch",
    "flash": "flash",
    "xformers": "xformers",
    "sage": "sage",
    "sage3": "sage3",
    "comfy_kitchen_int8": "comfy_kitchen_int8",
}
_PROVIDER_DISTRIBUTIONS = {
    "comfy_kitchen_int8": ("comfy-kitchen", "comfy-kitchen"),
    "flash": ("flash-attn", "flash-attn"),
    "sage": ("sageattention", "sageattention"),
    "sage3": ("sageattention", "sageattention"),
    "xformers": ("xformers", "xformers"),
}


def _package_version(distribution: str) -> str:
    return importlib.metadata.version(distribution)


class AttentionRuntime:
    """Resolve worker routes through upstream's named attention functions."""

    def __init__(self) -> None:
        initialize_inference_process()
        attention = cast("Any", importlib.import_module("dinkster_inference.ldm.modules.attention"))
        available = tuple(
            policy
            for policy in ATTENTION_POLICIES
            if policy != "auto"
            and policy in _POLICY_FUNCTIONS
            and attention.get_attention_function(_POLICY_FUNCTIONS[policy], None) is not None
        )
        providers: dict[str, str] = {"torch": torch.__version__}
        for policy in available:
            provider = _PROVIDER_DISTRIBUTIONS.get(policy)
            if provider is not None:
                providers[provider[0]] = _package_version(provider[1])
        if torch.version.hip is not None:
            device_kind = "rocm"
            device_sm = None
            providers["hip"] = torch.version.hip
        elif torch.cuda.is_available():
            device_kind = "cuda"
            major, minor = torch.cuda.get_device_capability()
            device_sm = major * 10 + minor
        else:
            device_kind = "cpu"
            device_sm = None
        self.capabilities = AttentionCapabilityEvidence(
            version=1,
            device_kind=device_kind,
            device_sm=device_sm,
            sdpa_torch_runtime=torch.__version__.split("+")[0],
            adapter_contract_revision=_ADAPTER_CONTRACT,
            available_policies=cast("tuple[Any, ...]", available),
            provider_versions=tuple(sorted(providers.items())),
        )
        self.route_token = derive_attention_route_token(self.capabilities, AttentionPolicyConfig())

    def resolve(self, token: AttentionRouteToken, role: str = "unet") -> Callable[..., Any]:
        attention = cast("Any", importlib.import_module("dinkster_inference.ldm.modules.attention"))
        route = next(route for route in token.routes if route.role == role)
        for policy in (route.primary, route.fallback):
            if policy is None:
                continue
            name = _POLICY_FUNCTIONS.get(policy)
            selected = None if name is None else attention.get_attention_function(name, None)
            if selected is not None:
                return cast("Callable[..., Any]", selected)
        raise RuntimeError(f"worker attention route for {role!r} is unavailable")

    def prepare_sampling_model(self, model: object, token: AttentionRouteToken) -> object:
        sampling_model = cast("Any", model).clone()
        sampling_model.set_model_optimized_attention(self.resolve(token))
        return sampling_model


def create_attention_runtime() -> AttentionRuntime:
    return AttentionRuntime()


__all__ = ["AttentionRuntime", "create_attention_runtime"]
