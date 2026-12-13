from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from firmrisk.descriptor.io import read_descriptor
from firmrisk.descriptor.schema import FirmwareDescriptor


@dataclass(frozen=True)
class CVEReference:
    cve_id: str
    component: str
    affected_release: str
    fixed_release: str
    advisory_id: str
    advisory_url: str
    title: str

    @property
    def transition(self) -> tuple[str, str]:
        return (self.affected_release, self.fixed_release)


CVE_REFERENCES: tuple[CVEReference, ...] = (
    CVEReference(
        "CVE-2020-7982",
        "opkg",
        "19.07.0",
        "19.07.1",
        "2020-01-31-1",
        "https://openwrt.org/advisory/2020-01-31-1",
        "Opkg susceptible to MITM",
    ),
    CVEReference(
        "CVE-2020-8597",
        "PPP",
        "19.07.1",
        "19.07.2",
        "2020-02-21-1",
        "https://openwrt.org/advisory/2020-02-21-1",
        "PPP buffer overflow vulnerability",
    ),
    CVEReference(
        "CVE-2020-28951",
        "libuci",
        "19.07.4",
        "19.07.5",
        "2020-12-09-2",
        "https://openwrt.org/advisory/2020-12-09-2",
        "libuci import heap use after free",
    ),
    CVEReference(
        "CVE-2020-25705",
        "Kernel",
        "19.07.4",
        "19.07.5",
        "2020-12-09-1",
        "https://openwrt.org/advisory/2020-12-09-1",
        "Linux kernel ICMP rate limiting facilitates DNS poisoning",
    ),
)


@dataclass(frozen=True)
class MatchedCVEPair:
    reference: CVEReference
    affected: FirmwareDescriptor
    remediated: FirmwareDescriptor


class CVEReferenceCollection:
    def __init__(self, references: Sequence[CVEReference] = CVE_REFERENCES):
        self.references = tuple(references)

    def __iter__(self) -> Iterator[CVEReference]:
        return iter(self.references)

    def __len__(self) -> int:
        return len(self.references)

    def releases(self) -> list[str]:
        rel = {r.affected_release for r in self} | {r.fixed_release for r in self}
        return sorted(rel, key=lambda v: tuple(int(x) for x in v.split(".")))

    def transitions(self) -> list[tuple[str, str]]:
        return sorted({r.transition for r in self})

    def dependency_groups(self) -> dict[tuple[str, str], list[str]]:
        groups: dict[tuple[str, str], list[str]] = {}
        for r in self:
            groups.setdefault(r.transition, []).append(r.cve_id)
        return groups

    def characterization(self) -> dict[str, int]:
        return {
            "documented_cves": len(self),
            "distinct_firmware_releases": len(self.releases()),
            "affected_remediated_cve_cases": sum(1 for r in self if r.affected_release != r.fixed_release),
            "unique_release_transitions": len(self.transitions()),
            "affected_component_categories": len({r.component for r in self}),
            "official_security_advisories": len({r.advisory_id for r in self}),
        }

    def table(self) -> list[dict[str, str]]:
        return [
            {
                "cve": r.cve_id,
                "component": r.component,
                "affected_example": r.affected_release,
                "fixed_release": r.fixed_release,
                "advisory": r.advisory_url,
            }
            for r in self
        ]

    def match(self, descriptor_dir: str | Path) -> list[MatchedCVEPair]:
        root = Path(descriptor_dir)
        index: dict[str, Path] = {}
        for p in root.glob("*.json"):
            index[p.stem] = p
        pairs = []
        for r in self:
            a = index.get(f"openwrt-{r.affected_release}") or index.get(r.affected_release)
            b = index.get(f"openwrt-{r.fixed_release}") or index.get(r.fixed_release)
            if a and b:
                pairs.append(MatchedCVEPair(r, read_descriptor(a), read_descriptor(b)))
        return pairs

    @staticmethod
    def flatten(pairs: Iterable[MatchedCVEPair]) -> tuple[list[FirmwareDescriptor], list[int], list[str]]:
        ds, labels, groups = [], [], []
        for p in pairs:
            group = "->".join(p.reference.transition)
            ds += [p.affected, p.remediated]
            labels += [1, 0]
            groups += [group, group]
        return ds, labels, groups
