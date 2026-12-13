from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.types import FloatArray
from firmrisk.utils.io import ensure_dir

DEFAULT_THRESHOLDS: tuple[float, ...] = tuple(np.round(np.arange(0.05, 1.0, 0.10), 2).tolist())
_MANIFEST_NAMES = {
    "service_exposure": "services.manifest",
    "privilege_concentration": "privileges.manifest",
    "structural_irregularity": "structure.manifest",
}


@dataclass(frozen=True)
class ManifestEncoder:
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
    active_token: str = "ACTIVE"
    inactive_token: str = "INACTIVE"

    def encode(self, attribute: str, value: float) -> str:
        lines = [f"# attribute={attribute}"]
        for t in self.thresholds:
            state = self.active_token if value >= t else self.inactive_token
            lines.append(f"indicator {attribute}_ge_{t:.2f} {state}")
        return "\n".join(lines) + "\n"

    def write(self, bench: RemediationBenchmark, root: str | Path, overwrite: bool = True) -> list[Path]:
        root = Path(root)
        if overwrite and root.exists():
            for child in root.iterdir():
                if child.is_dir() and child.name.startswith("bench-"):
                    shutil.rmtree(child)
        ensure_dir(root)
        dirs = []
        for rec in bench.records():
            d = ensure_dir(root / rec["descriptor_id"])
            for attr in bench.attributes:
                (d / _MANIFEST_NAMES.get(attr, f"{attr}.manifest")).write_text(self.encode(attr, rec[attr]), encoding="utf-8")
            dirs.append(d)
        return dirs

    @property
    def max_findings(self) -> int:
        return len(self.thresholds) * len(_MANIFEST_NAMES)


@dataclass(frozen=True)
class StaticInspectionResult:
    scores: FloatArray
    findings: np.ndarray
    latency_ms: FloatArray
    succeeded: np.ndarray
    tool: str

    def operational_summary(self) -> dict[str, float | int | str]:
        lat = self.latency_ms[self.succeeded]
        q1, med, q3 = np.percentile(lat, [25, 50, 75]) if lat.size else (np.nan,) * 3
        return {
            "tool": self.tool,
            "directories": int(self.findings.size),
            "manifests": int(self.findings.size * len(_MANIFEST_NAMES)),
            "successful_scans": int(self.succeeded.sum()),
            "execution_coverage_pct": 100.0 * float(self.succeeded.mean()) if self.succeeded.size else 0.0,
            "activated_min": int(self.findings[self.succeeded].min()) if self.succeeded.any() else 0,
            "activated_max": int(self.findings[self.succeeded].max()) if self.succeeded.any() else 0,
            "median_latency_ms": float(med),
            "latency_q1_ms": float(q1),
            "latency_q3_ms": float(q3),
        }


@dataclass
class StaticManifestInspector:
    encoder: ManifestEncoder = field(default_factory=ManifestEncoder)
    grep: str = "grep"
    timeout_s: float = 10.0

    def _binary(self) -> str:
        path = shutil.which(self.grep)
        if path is None:
            raise FileNotFoundError(f"{self.grep!r} not found on PATH")
        return path

    def version(self) -> str:
        try:
            out = subprocess.run([self._binary(), "--version"], capture_output=True, text=True, timeout=self.timeout_s)
            return out.stdout.splitlines()[0] if out.stdout else "unknown"
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    def _scan(self, directory: Path) -> tuple[int, float, bool]:
        pattern = rf" {self.encoder.active_token}$"
        cmd = [self._binary(), "-r", "-h", "-c", "-E", pattern, "--include=*.manifest", str(directory)]
        t0 = time.perf_counter_ns()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, check=False)
        except (OSError, subprocess.SubprocessError):
            return 0, float("nan"), False
        dt = (time.perf_counter_ns() - t0) / 1e6
        if proc.returncode not in (0, 1):
            return 0, dt, False
        total = sum(int(x) for x in proc.stdout.split() if x.strip().isdigit())
        return total, dt, True

    def inspect(self, directories: Sequence[Path]) -> StaticInspectionResult:
        n = len(directories)
        findings = np.zeros(n, dtype=np.int64)
        lat = np.full(n, np.nan)
        ok = np.zeros(n, dtype=bool)
        for i, d in enumerate(directories):
            findings[i], lat[i], ok[i] = self._scan(Path(d))
        scores = findings / float(self.encoder.max_findings)
        return StaticInspectionResult(scores=scores, findings=findings, latency_ms=lat, succeeded=ok, tool=self.version())
