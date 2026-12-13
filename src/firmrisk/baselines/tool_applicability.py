from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from firmrisk.descriptor.schema import FirmwareDescriptor

Requirement = Callable[[FirmwareDescriptor], bool]


def _file_exists(p: str | None) -> bool:
    return bool(p) and Path(p).is_file()


def _dir_exists(p: str | None) -> bool:
    return bool(p) and Path(p).is_dir()


@dataclass(frozen=True)
class ToolProfile:
    name: str
    expected_input: str
    requirement: Requirement
    reference: str


TOOLS: tuple[ToolProfile, ...] = (
    ToolProfile(
        "EMBA",
        "Firmware artifacts",
        lambda d: _file_exists(d.artifacts.firmware_image) or _dir_exists(d.artifacts.extracted_rootfs),
        "https://github.com/e-m-b-a/emba",
    ),
    ToolProfile("FACT", "Firmware artifacts", lambda d: _file_exists(d.artifacts.firmware_image), "https://github.com/fkie-cad/FACT_core"),
    ToolProfile(
        "Firmwalker", "Extracted filesystem", lambda d: _dir_exists(d.artifacts.extracted_rootfs), "https://craigsmith.net/firmwalker/"
    ),
    ToolProfile(
        "Descriptor scoring",
        "Descriptor attributes",
        lambda d: bool(d.configuration.attributes or d.configuration.services or d.structure.observed()),
        "this work",
    ),
)


def input_coverage(descriptors: Sequence[FirmwareDescriptor], tools: Sequence[ToolProfile] = TOOLS) -> list[dict]:
    n = len(descriptors)
    rows = []
    for t in tools:
        eligible = sum(1 for d in descriptors if t.requirement(d))
        rows.append(
            {
                "tool": t.name,
                "expected_input": t.expected_input,
                "eligible": eligible,
                "total": n,
                "coverage_pct": 100.0 * eligible / n if n else 0.0,
                "executed": False,
            }
        )
    return rows
