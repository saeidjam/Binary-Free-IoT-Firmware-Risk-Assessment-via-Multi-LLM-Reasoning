from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from firmrisk.baselines.base import BenchmarkScorer
from firmrisk.benchmark.manifests import ManifestEncoder, StaticInspectionResult, StaticManifestInspector
from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.types import FloatArray


@dataclass
class GrepStaticInspection(BenchmarkScorer):
    manifest_root: Path | None = None
    encoder: ManifestEncoder = field(default_factory=ManifestEncoder)
    grep: str = "grep"
    display_name: str = "GNU grep static inspection"
    name: ClassVar[str] = "static_grep"
    family: ClassVar[str] = "static"
    last_result: StaticInspectionResult | None = field(default=None, init=False, repr=False)

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        inspector = StaticManifestInspector(self.encoder, self.grep)
        if self.manifest_root is None:
            with tempfile.TemporaryDirectory(prefix="firmrisk-manifests-") as tmp:
                dirs = self.encoder.write(bench, tmp)
                self.last_result = inspector.inspect(dirs)
        else:
            dirs = self.encoder.write(bench, self.manifest_root)
            self.last_result = inspector.inspect(dirs)
        return self.last_result.scores
