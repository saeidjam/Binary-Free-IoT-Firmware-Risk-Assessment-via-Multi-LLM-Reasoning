from __future__ import annotations

import asyncio
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np

from firmrisk.baselines.base import BenchmarkScorer
from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.llm.client import ChatClient, DecodingConfig
from firmrisk.llm.parsing import StructuredOutputError, parse_model
from firmrisk.llm.prompts import SINGLE_PROMPT, PromptTemplate
from firmrisk.llm.schemas import ProfileBatch
from firmrisk.types import FloatArray, IntArray


@dataclass(frozen=True)
class ProfileSet:
    profiles: FloatArray
    inverse: IntArray
    order: IntArray
    ids: tuple[str, ...]

    def rows(self, attributes: tuple[str, ...], decimals: int) -> list[dict[str, float | str]]:
        out = []
        for k in self.order:
            row: dict[str, float | str] = {"id": self.ids[k]}
            row.update({a: round(float(self.profiles[k, j]), decimals) for j, a in enumerate(attributes)})
            out.append(row)
        return out


def build_profiles(bench: RemediationBenchmark, decimals: int = 3, seed: int = 42) -> ProfileSet:
    profiles, inverse = bench.unique_profiles(decimals)
    order = np.random.default_rng(seed).permutation(profiles.shape[0])
    ids = tuple(f"P{k:03d}" for k in range(profiles.shape[0]))
    return ProfileSet(profiles, inverse, order.astype(np.int64), ids)


@dataclass
class SingleLLMScorer(BenchmarkScorer):
    client: ChatClient | None = None
    scores_file: Path | None = None
    decimals: int = 3
    batch_size: int = 25
    seed: int = 42
    decoding: DecodingConfig = field(default_factory=lambda: DecodingConfig(temperature=0.0, max_tokens=2000))
    display_name: str = "Single-LLM (exploratory)"
    name: ClassVar[str] = "single_llm"
    family: ClassVar[str] = "llm"

    def export_profiles(self, bench: RemediationBenchmark, path: str | Path) -> Path:
        ps = build_profiles(bench, self.decimals, self.seed)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = ps.rows(bench.attributes, self.decimals)
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return p

    def _from_file(self, ps: ProfileSet) -> dict[str, float]:
        out: dict[str, float] = {}
        with Path(self.scores_file).open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                out[row["id"]] = float(row["risk"])
        return out

    async def _query(self, ps: ProfileSet, attributes: tuple[str, ...]) -> dict[str, float]:
        rows = ps.rows(attributes, self.decimals)
        scores: dict[str, float] = {}
        for start in range(0, len(rows), self.batch_size):
            chunk = rows[start : start + self.batch_size]
            messages = SINGLE_PROMPT.render(f"batch-{start // self.batch_size:03d}", {"profiles": chunk})
            for _ in range(3):
                comp = await self.client.complete(messages, self.decoding.with_seed(self.seed))
                try:
                    batch = parse_model(comp.text, ProfileBatch)
                except StructuredOutputError as exc:
                    messages = PromptTemplate.repair(messages, comp.text, str(exc))
                    continue
                got = {s.id: s.risk for s in batch.scores}
                missing = [r["id"] for r in chunk if r["id"] not in got]
                if not missing:
                    scores.update(got)
                    break
                messages = PromptTemplate.repair(messages, comp.text, f"missing ids: {missing}")
            else:
                raise StructuredOutputError("single-LLM batch could not be completed", comp.text)
        return scores

    async def acollect(self, bench: RemediationBenchmark, path: str | Path) -> Path:
        ps = build_profiles(bench, self.decimals, self.seed)
        by_id = await self._query(ps, bench.attributes)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "risk"])
            w.writerows(sorted(by_id.items()))
        return p

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        ps = build_profiles(bench, self.decimals, self.seed)
        if self.scores_file is not None:
            by_id = self._from_file(ps)
        elif self.client is not None:
            by_id = asyncio.run(self._query(ps, bench.attributes))
        else:
            raise RuntimeError("SingleLLMScorer requires either a configured API client or a scores_file")
        missing = [i for i in ps.ids if i not in by_id]
        if missing:
            raise KeyError(f"no single-LLM score for profiles {missing[:5]}{'...' if len(missing) > 5 else ''}")
        profile_scores = np.array([by_id[i] for i in ps.ids], dtype=np.float64)
        return profile_scores[ps.inverse]
