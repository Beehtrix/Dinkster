"""Read host graphics-card facts and select from published base manifests."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

from dinkster_store.primitives import read_text

logger = logging.getLogger(__name__)


class GraphicsCard(TypedDict):
    id: str
    name: str
    driver: str | None
    computeCapability: str | None
    memoryMiB: int | None
    vendor: NotRequired[str]
    detectionError: NotRequired[str]
    detectionTool: NotRequired[str]
    pciAddress: NotRequired[str]
    driverSource: NotRequired[Literal["kernel", "module"]]
    driverChecked: NotRequired[bool]


def hardware_command(arguments: list[str]) -> str:
    if (
        sys.platform == "win32"
        and arguments[0] == "powershell.exe"
        and (root := os.environ.get("SystemRoot"))
    ):
        arguments = [
            str(Path(root) / "System32/WindowsPowerShell/v1.0/powershell.exe"),
            *arguments[1:],
        ]
    try:
        return subprocess.run(
            arguments, capture_output=True, text=True, check=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(
            "Graphics detection command failed: %s; stdout=%r; stderr=%r",
            arguments,
            getattr(exc, "stdout", None),
            getattr(exc, "stderr", None),
            exc_info=True,
        )
        raise


def pci_address(value: object) -> str:
    match = re.fullmatch(r"([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2}\.[0-7])", str(value).lower())
    if match is None:
        raise ValueError("Invalid PCI address")
    return f"{int(match[1], 16):04x}:{match[2]}:{match[3]}"


def intel_runtime_version() -> str | None:
    """Read Level Zero library metadata without loading a GPU runtime."""
    output = hardware_command([shutil.which("ldconfig") or "/sbin/ldconfig", "-p"])
    try:
        for line in output.splitlines():
            if (
                line.strip().startswith("libze_intel_gpu.so.1 ")
                and "x86-64" in line
                and " => " in line
            ):
                library = Path(line.split(" => ", 1)[1].strip()).resolve(strict=True)
                match = re.fullmatch(r"libze_intel_gpu\.so\.(\d+\.\d+\.\d+)", library.name)
                if match:
                    return match[1]
    except (OSError, ValueError):
        pass
    return None


def card_inventory() -> list[GraphicsCard] | None:
    vendors = {"10de": "nvidia", "1002": "amd", "8086": "intel"}
    cards: list[GraphicsCard] = []
    try:
        if sys.platform == "linux":
            devices = Path("/sys/bus/pci/devices")
            if not devices.is_dir():
                logger.warning("Graphics-card inventory unavailable: %s is missing", devices)
                return None
            for device in sorted(devices.iterdir()):
                vendor = vendors.get(read_text(device / "vendor").strip().removeprefix("0x"))
                if vendor and read_text(device / "class").startswith(("0x03", "0x12")):
                    cards.append(
                        {
                            "id": device.name,
                            "name": "",
                            "vendor": vendor,
                            "pciAddress": pci_address(device.name),
                            "driver": None,
                            "computeCapability": None,
                            "memoryMiB": None,
                        }
                    )
                    if vendor == "intel":
                        card = cards[-1]
                        card.update(
                            id=str(sum(other.get("vendor") == "intel" for other in cards) - 1),
                            name="Intel graphics",
                            detectionTool="libze_intel_gpu",
                        )
                        try:
                            if (device / "driver").resolve(strict=True).name not in {"xe", "i915"}:
                                continue
                            if not any((device / "drm").glob("renderD*")):
                                continue
                        except OSError:
                            continue
                        try:
                            card["driver"] = intel_runtime_version()
                        except (OSError, subprocess.SubprocessError):
                            card["detectionError"] = "detection-tool-failed"
                        try:
                            card["name"] = (
                                read_text(device / "product_name").strip() or card["name"]
                            )
                        except OSError:
                            pass
                    if vendor == "amd":
                        card = cards[-1]
                        try:
                            if (device / "driver").resolve(strict=True).name != "amdgpu":
                                continue
                            module_version = device / "driver/module/version"
                            card["driverSource"] = (
                                "module" if module_version.is_file() else "kernel"
                            )
                            identifier = read_text(device / "unique_id").strip().lower()
                            if (
                                re.fullmatch(r"[0-9a-f]{16}", identifier) is None
                                or int(identifier, 16) == 0
                            ):
                                continue
                            card["id"] = f"GPU-{identifier}"
                            if card["driverSource"] == "module":
                                card["driverChecked"] = False
                            release = (
                                read_text(module_version).strip()
                                if module_version.is_file()
                                else platform.release()
                            )
                            kernel = re.match(r"(\d+(?:\.\d+)+)(?:[-+]|$)", release)
                            if kernel is not None:
                                card["driver"] = kernel[1]
                        except OSError:
                            continue
                        try:
                            card["name"] = (
                                read_text(device / "product_name").strip() or card["name"]
                            )
                        except OSError:
                            pass
                        try:
                            memory = int(read_text(device / "mem_info_vram_total"))
                            card["memoryMiB"] = memory // (1024 * 1024) if memory > 0 else None
                        except (OSError, ValueError):
                            pass
            return cards
        output = hardware_command(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_VideoController | "
                "Select-Object PNPDeviceID,Name | ConvertTo-Json -Compress",
            ]
        )
        parsed: object = json.loads(output or "[]")
        rows = cast("list[object]", parsed) if isinstance(parsed, list) else [parsed]
        for value in rows:
            if not isinstance(value, dict):
                continue
            row = cast("dict[str, object]", value)
            name, identifier = row.get("Name"), row.get("PNPDeviceID")
            if not isinstance(identifier, str):
                continue
            match = re.search(r"VEN_([0-9A-F]{4})", identifier.upper())
            if match and (vendor := vendors.get(match[1].lower())):
                cards.append(
                    {
                        "id": identifier,
                        "name": name if isinstance(name, str) else "",
                        "vendor": vendor,
                        "driver": None,
                        "computeCapability": None,
                        "memoryMiB": None,
                    }
                )
        return cards
    except (OSError, ValueError, subprocess.SubprocessError):
        logger.warning("Graphics-card inventory failed", exc_info=True)
        return None


def vendor_cards(vendor: str, tool: str) -> list[GraphicsCard]:
    cards: list[GraphicsCard] = []
    if vendor in {"amd", "intel"} and sys.platform == "win32":
        vendor_id = {"amd": "1002", "intel": "8086"}[vendor]
        parsed: Any = json.loads(
            hardware_command(
                [
                    tool,
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | "
                    f"Where-Object {{ $_.PNPDeviceID -match 'VEN_{vendor_id}(?:&|\\\\|$)' }} | "
                    "Select-Object PNPDeviceID,Name,DriverVersion | ConvertTo-Json -Compress",
                ]
            )
        )
        windows_rows = cast("list[object]", parsed) if isinstance(parsed, list) else [parsed]
        devices: list[dict[str, object]] = []
        for value in windows_rows:
            if isinstance(value, dict):
                device = cast("dict[str, object]", value)
                if re.search(
                    rf"VEN_{vendor_id}(?:&|\\|$)", str(device.get("PNPDeviceID", "")).upper()
                ):
                    devices.append(device)
        for index, row in enumerate(sorted(devices, key=lambda row: str(row["PNPDeviceID"]))):
            name, driver = row.get("Name"), row.get("DriverVersion")
            if (
                isinstance(name, str)
                and name
                and isinstance(driver, str)
                and re.fullmatch(r"\d+(?:\.\d+)*", driver)
            ):
                cards.append(
                    {
                        "id": str(index),
                        "name": name,
                        "vendor": vendor,
                        "driver": driver,
                        "computeCapability": None,
                        "memoryMiB": None,
                    }
                )
        return cards
    if vendor == "nvidia":
        output = hardware_command(
            [
                tool,
                "--query-gpu=index,name,driver_version,compute_cap,memory.total,pci.bus_id",
                "--format=csv,noheader",
            ]
        )
        for row in csv.reader(io.StringIO(output), skipinitialspace=True):
            if len(row) != 6:
                continue
            index, name, driver, capability, memory, address = (value.strip() for value in row)
            if (
                not re.fullmatch(r"\d+\.\d+", capability)
                or version(capability) == (0,)
                or not re.fullmatch(r"[1-9]\d* MiB", memory)
            ):
                continue
            try:
                address = pci_address(address)
            except ValueError:
                continue
            cards.append(
                {
                    "id": index,
                    "name": name,
                    "vendor": vendor,
                    "driver": driver,
                    "computeCapability": capability,
                    "memoryMiB": int(memory.removesuffix(" MiB")),
                    "pciAddress": address,
                }
            )
    else:
        arguments = [tool, "static", "--asic", "--bus", "--driver", "--vram", "--json"]
        if vendor == "intel":
            arguments = [tool, "discovery", "-j"]
        parsed = json.loads(hardware_command(arguments))
        rows: Any
        if vendor == "intel":
            rows = parsed["device_list"]
        else:
            rows = (
                cast("dict[str, Any]", parsed).get("gpu_data", parsed)
                if isinstance(parsed, dict)
                else parsed
            )
            if isinstance(rows, dict):
                rows = [rows]
        if not isinstance(rows, list):
            raise ValueError("Invalid graphics-card facts")
        for row in cast("list[dict[str, Any]]", rows):
            try:
                if vendor == "intel":
                    index = str(row["device_id"])
                    if not index.isdecimal():
                        continue
                    row = json.loads(hardware_command([tool, "discovery", "-d", index, "-j"]))
                    name, driver = row["device_name"], row["driver_version"]
                    address = pci_address(row["pci_bdf_address"])
                    memory = row.get("memory_physical_size_byte")
                    memory = int(str(memory)) // (1024 * 1024) if str(memory).isdecimal() else None
                else:
                    index = str(row["gpu"])
                    name, driver = row["asic"]["market_name"], row["driver"]["version"]
                    address = pci_address(row["bus"]["bdf"])
                    vram = row.get("vram")
                    memory = (
                        cast("dict[str, Any]", vram).get("size") if isinstance(vram, dict) else None
                    )
                    if isinstance(memory, dict):
                        size = cast("dict[str, Any]", memory)
                        memory = size["value"] if size.get("unit") == "MB" else None
                    memory = int(str(memory)) if str(memory).isdecimal() else None
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                continue
            if not isinstance(name, str) or not isinstance(driver, str):
                continue
            source: Literal["kernel", "module"] | None = None
            if vendor == "amd" and sys.platform == "linux":
                # AMD SMI reports the kernel build string for inbox amdgpu drivers.
                kernel = re.match(r"Linuxversion(\d+(?:\.\d+)+)(?=[-+(])", driver)
                source = "kernel" if kernel is not None else "module"
                if kernel is not None:
                    driver = kernel[1]
            cards.append(
                {
                    "id": index,
                    "name": name,
                    "vendor": vendor,
                    "driver": driver,
                    "computeCapability": None,
                    "memoryMiB": memory,
                    "pciAddress": address,
                }
            )
            if source is not None:
                cards[-1]["driverSource"] = source
    return [
        card
        for card in cards
        if card["id"].isdecimal()
        and card["name"]
        and isinstance(card["driver"], str)
        and re.fullmatch(r"\d+(?:\.\d+)*", card["driver"])
        and sum(other["id"] == card["id"] for other in cards) == 1
    ]


def detect_graphics_cards() -> list[GraphicsCard] | None:
    """Inspect hardware without importing GPU runtimes or acquiring software."""
    if sys.platform == "darwin":
        return []
    inventory = card_inventory()
    cards: list[GraphicsCard] = []
    for vendor, filename in [
        ("nvidia", "nvidia-smi"),
        ("amd", "powershell.exe" if sys.platform == "win32" else "amd-smi"),
        ("intel", "powershell.exe" if sys.platform == "win32" else "xpu-smi"),
    ]:
        found = [card for card in inventory or [] if card.get("vendor") == vendor]
        # WSL may expose NVIDIA through its tool but not through PCI sysfs.
        if inventory is not None and not found and vendor != "nvidia":
            continue
        if vendor == "intel" and sys.platform == "linux":
            # Linux requirements use Level Zero's version, not xpu-smi's packed driver number.
            cards.extend(found)
            continue
        tool = filename
        if (
            vendor == "nvidia"
            and sys.platform == "linux"
            and shutil.which(tool) is None
            and Path("/usr/lib/wsl/lib/nvidia-smi").is_file()
        ):
            tool = "/usr/lib/wsl/lib/nvidia-smi"
        error = "detection-tool-failed"
        try:
            reported = vendor_cards(vendor, tool)
        except FileNotFoundError:
            reported, error = [], "detection-tool-missing"
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            logger.warning(
                "Graphics-card detection failed for %s using %s", vendor, tool, exc_info=True
            )
            reported = []
        cards.extend(reported)
        remaining = list(reported)
        unmatched: list[GraphicsCard] = []
        for card in found:
            match = next(
                (
                    other
                    for other in remaining
                    if (
                        card.get("pciAddress") == other.get("pciAddress")
                        if "pciAddress" in card
                        else card["name"] == other["name"]
                    )
                ),
                None,
            )
            if match is not None:
                if vendor == "amd" and sys.platform == "linux" and card["id"].startswith("GPU-"):
                    match["id"] = card["id"]
                if vendor == "amd" and "driverSource" in card:
                    match["driverSource"] = card["driverSource"]
                    match["driver"] = card["driver"]
                    if "driverChecked" in card:
                        match["driverChecked"] = card["driverChecked"]
                remaining.remove(match)
            else:
                unmatched.append(card)
        # Windows names may differ between CIM and the vendor tool. Pair only
        # after exact matches, and only when every remaining card was reported.
        if (
            unmatched
            and all("pciAddress" not in card for card in unmatched)
            and len(unmatched) == len(remaining)
        ):
            unmatched = []
        cards.extend(
            card
            if vendor == "amd"
            and sys.platform == "linux"
            and (card["driver"] is not None or card.get("driverChecked") is False)
            else {**card, "detectionError": error, "detectionTool": filename}
            for card in unmatched
        )
    return cards if cards or inventory is not None else None


def version(value: str) -> tuple[int, ...]:
    parts = [int(part) for part in value.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def graphics_vendor(base: dict[str, object]) -> str | None:
    return next(
        (vendor for vendor in ("nvidia", "amd", "intel") if base.get(vendor) is not None), None
    )


def minimum_driver_display(base: dict[str, object]) -> str | None:
    vendor = cast("str", graphics_vendor(base))
    minimum = cast("dict[str, str]", base[vendor])["minimumDriver"]
    if vendor != "intel" or cast("dict[str, str]", base["platform"])["os"] != "linux":
        return minimum
    # Intel's package release and Level Zero library use different version schemes.
    return {
        ("linux-intel", "1.18.40196"): "26.40.40196",
    }.get((str(base.get("variant", "")), minimum))


def supported_cards(base: dict[str, object], cards: list[GraphicsCard]) -> list[GraphicsCard]:
    vendor = graphics_vendor(base)
    if vendor is None:
        return []
    limits = cast("dict[str, str | None]", base[vendor])
    maximum = limits.get("maximumExclusiveComputeCapability")
    return [
        card
        for card in cards
        if card.get("vendor", "nvidia") == vendor
        and not card.get("detectionError")
        and (
            (
                vendor == "amd"
                and card.get("driverSource") == "module"
                and card.get("driverChecked") is False
            )
            or (
                not (vendor == "amd" and card.get("driverSource") == "module")
                and (driver := card["driver"]) is not None
                and version(driver) >= version(cast("str", limits["minimumDriver"]))
            )
        )
        and (
            vendor != "nvidia"
            or (
                (capability := card["computeCapability"]) is not None
                and version(capability) >= version(cast("str", limits["minimumComputeCapability"]))
                and (maximum is None or version(capability) < version(maximum))
            )
        )
    ]


def native_bases(manifests: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
    os_name = {"win32": "windows", "linux": "linux", "darwin": "macos"}.get(sys.platform)
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64"}.get(platform.machine().lower())
    return {
        name: base
        for name, base in manifests.items()
        if base["platform"] == {"os": os_name, "arch": arch}
    }


def supported_builds(
    manifests: dict[str, dict[str, object]], cards: list[GraphicsCard]
) -> list[str]:
    """Rank vendors by usable card memory, preserving their compatible base order."""
    native = native_bases(manifests)
    gpu = [name for name, base in native.items() if supported_cards(base, cards)]
    gpu.sort(
        key=lambda name: tuple(
            version(
                cast(
                    "dict[str, str]", native[name][cast("str", graphics_vendor(native[name]))]
                ).get(field, "0")
            )
            for field in [
                "minimumComputeCapability",
                "minimumDriver",
            ]
        ),
        reverse=True,
    )
    gpu.sort(
        key=lambda name: next(
            index
            for index, card in enumerate(cards)
            if card.get("vendor", "nvidia") == graphics_vendor(native[name])
        )
    )
    vendor_memory: dict[str | None, int] = {}
    for name in gpu:
        vendor = graphics_vendor(native[name])
        vendor_memory[vendor] = max(
            vendor_memory.get(vendor, -1),
            *(
                card["memoryMiB"] if card["memoryMiB"] is not None else -1
                for card in supported_cards(native[name], cards)
            ),
        )
    gpu.sort(key=lambda name: vendor_memory[graphics_vendor(native[name])], reverse=True)
    return gpu + [name for name, base in native.items() if graphics_vendor(base) is None]


def unusable_cards(
    manifests: dict[str, dict[str, object]], cards: list[GraphicsCard]
) -> list[dict[str, object]]:
    native = native_bases(manifests)
    result: list[dict[str, object]] = []
    for card in cards:
        vendor = card.get("vendor", "nvidia")
        bases = [base for base in native.values() if graphics_vendor(base) == vendor]
        if any(supported_cards(base, [card]) for base in bases):
            continue
        facts: dict[str, object] = {
            "id": card["id"],
            "name": card["name"] or None,
            "vendor": vendor,
        }
        if "driverSource" in card:
            facts["driverSource"] = card["driverSource"]
        if not bases:
            facts["reason"] = "no-published-build"
        elif error := card.get("detectionError"):
            facts.update(
                reason=error,
                tool=card.get(
                    "detectionTool",
                    {"nvidia": "nvidia-smi", "amd": "amd-smi", "intel": "xpu-smi"}[vendor],
                ),
            )
        elif vendor == "intel" and card["driver"] is None:
            facts.update(reason="driver-too-old", driver=None)
        elif card["driver"] is None or (vendor == "nvidia" and card["computeCapability"] is None):
            facts.update(
                reason="detection-tool-failed",
                tool=card.get(
                    "detectionTool",
                    {"nvidia": "nvidia-smi", "amd": "amd-smi", "intel": "xpu-smi"}[vendor],
                ),
            )
        elif vendor == "amd" and card.get("driverSource") == "module":
            facts.update(reason="driver-too-old", driver=card["driver"])
        else:
            limits = [cast("dict[str, str | None]", base[vendor]) for base in bases]
            if vendor == "nvidia":
                capability = version(cast("str", card["computeCapability"]))
                if all(
                    capability < version(cast("str", limit["minimumComputeCapability"]))
                    for limit in limits
                ):
                    facts["reason"] = "card-too-old"
                limits = [
                    limit
                    for limit in limits
                    if capability >= version(cast("str", limit["minimumComputeCapability"]))
                    and (
                        limit.get("maximumExclusiveComputeCapability") is None
                        or capability
                        < version(cast("str", limit["maximumExclusiveComputeCapability"]))
                    )
                ]
            if limits:
                minimum = min(
                    (cast("str", limit["minimumDriver"]) for limit in limits), key=version
                )
                facts.update(reason="driver-too-old", minimumDriver=minimum, driver=card["driver"])
            elif "reason" not in facts:
                facts["reason"] = "no-published-build"
        if vendor == "intel" and bases:
            minimum_base = min(
                bases,
                key=lambda base: version(cast("dict[str, str]", base[vendor])["minimumDriver"]),
            )
            facts.pop("minimumDriver", None)
            if minimum := minimum_driver_display(minimum_base):
                facts["minimumDriver"] = minimum
        result.append(facts)
    return result


def build_reason(base: dict[str, object], cards: list[GraphicsCard]) -> str:
    vendor = graphics_vendor(base)
    if vendor is None:
        if cast("dict[str, str]", base["platform"])["os"] == "macos":
            return "Uses the graphics built into this Mac."
        return "Does not use the graphics card and is much slower."
    brand = {"nvidia": "NVIDIA", "amd": "AMD", "intel": "Intel"}[vendor]
    if vendor == "amd" and any(
        card.get("vendor") == vendor
        and card.get("driverSource") == "module"
        and card.get("driverChecked") is False
        for card in cards
    ):
        return ""
    display = minimum_driver_display(base)
    if display is None:
        return f"Needs a newer {brand} driver."
    minimum = ".".join(str(part) for part in version(display))
    if vendor == "amd" and cast("dict[str, str]", base["platform"])["os"] == "linux":
        source = next(
            (card.get("driverSource") for card in cards if card.get("vendor") == vendor), None
        )
        if source == "kernel":
            return f"Needs Linux kernel {minimum} or newer."
        if source == "module":
            return "Needs a newer AMD driver."
    return f"Needs {brand} driver {minimum} or newer."


def build_label(variant: str) -> str:
    return {
        "win-nvidia": "NVIDIA graphics",
        "win-nvidia-cu126": "NVIDIA graphics, older drivers",
        "win-intel": "Intel graphics",
        "win-amd": "AMD graphics",
        "linux-nvidia": "NVIDIA graphics",
        "linux-intel": "Intel graphics",
        "linux-amd": "AMD graphics",
        "mac-arm64": "Mac with Apple Silicon",
        "win-cpu": "CPU only",
        "linux-cpu": "CPU only",
    }.get(variant, variant)


def hardware_selection(
    manifests: dict[str, dict[str, object]],
    cards: list[GraphicsCard] | None,
    requested: str | None = None,
    assigned: tuple[str, ...] = (),
) -> dict[str, object]:
    """Shared read-only hardware response for setup planning and CLI consumers."""
    detected_cards = cards
    if cards is None and not (
        requested is not None
        and requested in native_bases(manifests)
        and graphics_vendor(manifests[requested]) is None
    ):
        return {
            "detectedCards": None,
            "choices": None,
            "variant": None,
            "graphicsVendor": None,
            "buildLabel": None,
            "buildReason": None,
            "gpus": [],
            "refusal": {
                "code": "hardware-unavailable",
                "message": "Graphics-card detection failed. "
                "Check the graphics driver and try again.",
            },
        }
    cards = cards or []
    builds = supported_builds(manifests, cards)
    if assigned:
        gpu_default = bool(builds and graphics_vendor(manifests[builds[0]]) is not None)
        builds = [
            name
            for name in builds
            if graphics_vendor(manifests[name]) is None
            or set(assigned).issubset(
                card["id"] for card in supported_cards(manifests[name], cards)
            )
        ]
        if gpu_default and not any(graphics_vendor(manifests[name]) is not None for name in builds):
            builds = []
    if requested is not None and requested not in builds:
        raise ValueError("That build is not supported on this computer.")
    unusable = unusable_cards(manifests, cards)
    repairable = any(
        card["reason"] in {"driver-too-old", "detection-tool-missing", "detection-tool-failed"}
        for card in unusable
    )
    variant = requested or (
        builds[0]
        if builds and (graphics_vendor(manifests[builds[0]]) is not None or not repairable)
        else None
    )
    if variant is not None and (vendor := graphics_vendor(manifests[variant])) is not None:
        unusable = unusable_cards(
            {
                name: base
                for name, base in manifests.items()
                if graphics_vendor(base) != vendor or name == variant
            },
            cards,
        )
    assignments = {
        name: [
            card["id"]
            for card in supported_cards(manifests[name], cards)
            if not assigned or card["id"] in assigned
        ]
        for name in builds
    }
    return {
        "detectedCards": detected_cards,
        "unusableCards": unusable,
        "system": {"win32": "windows", "linux": "linux", "darwin": "macos"}.get(sys.platform),
        "choices": [
            {
                "variant": name,
                "vendor": graphics_vendor(manifests[name]),
                "label": manifests[name].get("displayName", build_label(name)),
                "reason": build_reason(
                    manifests[name], [card for card in cards if card["id"] in assignments[name]]
                ),
                "gpus": assignments[name],
            }
            for name in builds
        ],
        "variant": variant,
        "graphicsVendor": graphics_vendor(manifests[variant]) if variant is not None else None,
        "buildLabel": manifests[variant].get("displayName", build_label(variant))
        if variant is not None
        else None,
        "buildReason": build_reason(
            manifests[variant], [card for card in cards if card["id"] in assignments[variant]]
        )
        if variant is not None
        else None,
        "gpus": assignments[variant] if variant is not None else [],
        "refusal": None
        if builds
        else {
            "code": "unsupported-hardware",
            "message": "No published build supports this computer.",
        },
    }
