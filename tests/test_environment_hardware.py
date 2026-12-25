from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from dinkster_supervisor import environment_hardware as hardware


@pytest.mark.parametrize(
    ("system", "arch", "driver", "capability", "expected"),
    [
        ("win32", "AMD64", "580.82", "12.0", ["win-nvidia", "win-cpu"]),
        ("win32", "AMD64", "590.0", "8.0", ["win-nvidia", "win-nvidia-cu126", "win-cpu"]),
        ("win32", "AMD64", "560.76", "7.5", ["win-nvidia-cu126", "win-cpu"]),
        ("win32", "AMD64", "560.75", "7.5", ["win-cpu"]),
        ("win32", "AMD64", "580.82", "6.1", ["win-cpu"]),
        ("linux", "x86_64", "580.82", "12.0", ["linux-nvidia", "linux-cpu"]),
        ("linux", "x86_64", "580.81", "12.0", ["linux-cpu"]),
        ("linux", "x86_64", None, None, ["linux-cpu"]),
        ("darwin", "arm64", None, None, ["mac-arm64"]),
        ("darwin", "x86_64", None, None, []),
    ],
)
def test_build_selection_recommends_supported_graphics_and_offers_cpu_last(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    arch: str,
    driver: str | None,
    capability: str | None,
    expected: list[str],
) -> None:
    monkeypatch.setattr(hardware.sys, "platform", system)
    monkeypatch.setattr(hardware.platform, "machine", lambda: arch)
    manifests: dict[str, dict[str, object]] = {}
    for name, os_name, architecture, limits in [
        ("win-cpu", "windows", "x86_64", None),
        ("linux-cpu", "linux", "x86_64", None),
        ("mac-arm64", "macos", "arm64", None),
        ("win-nvidia-cu126", "windows", "x86_64", ("560.76", "7.5", "12.0")),
        ("win-nvidia", "windows", "x86_64", ("580.82.0", "8.0.0", None)),
        ("linux-nvidia", "linux", "x86_64", ("580.82.0", "8.0.0", None)),
    ]:
        manifests[name] = {
            "platform": {"os": os_name, "arch": architecture},
            "nvidia": None
            if limits is None
            else dict(
                zip(
                    (
                        "minimumDriver",
                        "minimumComputeCapability",
                        "maximumExclusiveComputeCapability",
                    ),
                    limits,
                    strict=True,
                )
            ),
        }
    cards: list[hardware.GraphicsCard] = [
        {
            "id": "0",
            "name": "NVIDIA card",
            "driver": driver,
            "computeCapability": capability,
            "memoryMiB": 8192,
        }
    ]
    cards.append({**cards[0], "id": "1", "name": "Second NVIDIA card"})
    assert hardware.supported_builds(manifests, cards) == expected
    selection = hardware.hardware_selection(manifests, cards)
    choices = selection["choices"]
    assert isinstance(choices, list)
    assert [choice["variant"] for choice in choices] == expected
    assert [choice["gpus"] for choice in choices] == [
        ["0", "1"] if "nvidia" in name else [] for name in expected
    ]
    repairable = (
        expected
        and expected[0].endswith("-cpu")
        and (
            driver is None
            or (system == "linux" and capability == "12.0")
            or (system == "win32" and capability == "7.5")
        )
    )
    assert selection["variant"] == (expected[0] if expected and not repairable else None)
    assert selection["detectedCards"] == cards
    assert selection["gpus"] == (["0", "1"] if expected and "nvidia" in expected[0] else [])
    assert (selection["refusal"] is None) == bool(expected)
    if expected and not repairable:
        assert selection["buildLabel"] and selection["buildReason"]
    empty = hardware.hardware_selection(manifests, [])
    empty_expected = {
        ("win32", "AMD64"): ["win-cpu"],
        ("linux", "x86_64"): ["linux-cpu"],
        ("darwin", "arm64"): ["mac-arm64"],
    }.get((system, arch), [])
    empty_choices = empty["choices"]
    assert isinstance(empty_choices, list)
    assert [choice["variant"] for choice in empty_choices] == empty_expected
    assert empty["variant"] == (empty_expected[0] if empty_expected else None)
    if empty_expected and empty_expected[0].endswith("-cpu"):
        assert empty["buildLabel"] == "CPU only"
        assert empty_choices[0]["label"] == "CPU only"
    assert empty["gpus"] == []
    assert (empty["refusal"] is None) == bool(empty_expected)
    if expected and "nvidia" in expected[0]:
        assert len({choice["label"] for choice in choices}) == len(choices)
        for choice in choices:
            assert "CUDA" not in choice["label"]
            if choice["variant"].endswith("-cpu"):
                assert choice["label"] == "CPU only"
                assert choice["reason"] == "Does not use the graphics card and is much slower."
                continue
            minimum = "560.76" if choice["variant"] == "win-nvidia-cu126" else "580.82"
            assert choice["reason"] == f"Needs NVIDIA driver {minimum} or newer."
        assert selection["buildReason"] == choices[0]["reason"]
        assigned = hardware.hardware_selection(manifests, cards, assigned=("1",))
        assigned_choices = assigned["choices"]
        assert isinstance(assigned_choices, list)
        assert [choice["variant"] for choice in assigned_choices] == expected
        assert [choice["gpus"] for choice in assigned_choices] == [
            ["1"] if "nvidia" in name else [] for name in expected
        ]
        assert assigned["variant"] == expected[0] and assigned["gpus"] == ["1"]
        missing = hardware.hardware_selection(manifests, cards, assigned=("missing",))
        assert missing["variant"] is None and missing["choices"] == []
        assert missing["gpus"] == [] and missing["refusal"] is not None
        cpu = hardware.hardware_selection(manifests, cards, requested=expected[-1])
        assert cpu["variant"] == expected[-1] and cpu["gpus"] == []
        assert cpu["choices"] == choices and cpu["refusal"] is None
        assert cpu["buildLabel"] == choices[-1]["label"]
        assert cpu["buildReason"] == choices[-1]["reason"]
        if expected == ["win-nvidia", "win-nvidia-cu126", "win-cpu"]:
            mixed = hardware.hardware_selection(
                manifests, [{**cards[0], "computeCapability": "12.0"}, cards[1]]
            )
            mixed_choices = mixed["choices"]
            assert isinstance(mixed_choices, list)
            assert [choice["gpus"] for choice in mixed_choices] == [["0", "1"], ["1"], []]
    with pytest.raises(ValueError, match="not supported"):
        hardware.hardware_selection(manifests, cards, requested="foreign-build")


@pytest.mark.parametrize("wsl", [False, True])
def test_card_detection_reads_nvidia_smi_without_loading_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wsl: bool
) -> None:
    monkeypatch.setattr(hardware.sys, "platform", "linux")
    pci = tmp_path / "pci"
    pci.mkdir()
    if wsl:
        tool = tmp_path / "nvidia-smi"
        tool.touch()
        monkeypatch.setattr(hardware.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        hardware,
        "Path",
        lambda path: pci if path == "/sys/bus/pci/devices" else tmp_path / "nvidia-smi",
    )

    def command(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert args == [
            "/usr/lib/wsl/lib/nvidia-smi" if wsl else "nvidia-smi",
            "--query-gpu=index,name,driver_version,compute_cap,memory.total,pci.bus_id",
            "--format=csv,noheader",
        ]
        return subprocess.CompletedProcess(
            args, 0, '0, "NVIDIA, one", 580.82, 12.0, 24576 MiB, 00000000:01:00.0\n'
        )

    monkeypatch.setattr(hardware.subprocess, "run", command)
    assert hardware.detect_graphics_cards() == [
        {
            "id": "0",
            "name": "NVIDIA, one",
            "vendor": "nvidia",
            "pciAddress": "0000:01:00.0",
            "driver": "580.82",
            "computeCapability": "12.0",
            "memoryMiB": 24576,
        }
    ]


@pytest.mark.parametrize("single", [False, True])
def test_windows_fallback_retains_card_identity_without_inventing_driver_facts(
    monkeypatch: pytest.MonkeyPatch, single: bool
) -> None:
    import json

    monkeypatch.setattr(hardware.sys, "platform", "win32")
    card = {"Name": "NVIDIA card", "PNPDeviceID": "PCI\\VEN_10DE", "AdapterCompatibility": "NVIDIA"}
    rows = card if single else [None, {"Name": 3}, {"Name": "Intel", "PNPDeviceID": "other"}, card]

    def command(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if args[0] == "nvidia-smi":
            raise FileNotFoundError("nvidia-smi")
        assert Path(args[0]).name == "powershell.exe"
        return subprocess.CompletedProcess(args, 0, json.dumps(rows))

    monkeypatch.setattr(hardware.subprocess, "run", command)
    assert hardware.detect_graphics_cards() == [
        {
            "id": "PCI\\VEN_10DE",
            "name": "NVIDIA card",
            "vendor": "nvidia",
            "detectionError": "detection-tool-missing",
            "detectionTool": "nvidia-smi",
            "driver": None,
            "computeCapability": None,
            "memoryMiB": None,
        }
    ]


def test_missing_driver_tool_does_not_hide_an_nvidia_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PciPath(Path):
        @property
        def name(self) -> str:
            # Preserve sysfs PCI names without creating invalid Windows paths.
            return super().name.replace("_", ":")

    monkeypatch.setattr(hardware.sys, "platform", "linux")
    device = tmp_path / "0000_01_00.0"
    device.mkdir()
    (device / "vendor").write_text("0x10de")
    (device / "class").write_text("0x030000\n")

    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(hardware.subprocess, "run", missing)
    monkeypatch.setattr(hardware, "Path", lambda _: PciPath(tmp_path))
    assert hardware.detect_graphics_cards() == [
        {
            "id": "0000:01:00.0",
            "name": "",
            "vendor": "nvidia",
            "pciAddress": "0000:01:00.0",
            "driver": None,
            "computeCapability": None,
            "memoryMiB": None,
            "detectionError": "detection-tool-missing",
            "detectionTool": "nvidia-smi",
        }
    ]
