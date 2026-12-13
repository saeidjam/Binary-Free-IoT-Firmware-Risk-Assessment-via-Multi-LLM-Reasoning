from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from firmrisk.utils.io import dump_json, ensure_dir


def _fmt(v: Any, digits: int) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "--"
        return f"{v:.{digits}f}"
    return str(v)


def _tex_escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


@dataclass
class Table:
    key: str
    caption: str
    rows: list[Mapping[str, Any]]
    columns: Sequence[str] | None = None
    digits: int = 4
    notes: list[str] = field(default_factory=list)

    @property
    def cols(self) -> list[str]:
        if self.columns:
            return list(self.columns)
        seen: list[str] = []
        for r in self.rows:
            for k in r:
                if k not in seen:
                    seen.append(k)
        return seen

    def markdown(self) -> str:
        cols = self.cols
        head = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        body = ["| " + " | ".join(_fmt(r.get(c, ""), self.digits) for c in cols) + " |" for r in self.rows]
        out = [f"**{self.caption}**", "", head, sep, *body]
        out += [""] + [f"> {n}" for n in self.notes] if self.notes else []
        return "\n".join(out) + "\n"

    def latex(self) -> str:
        cols = self.cols
        spec = "l" + "c" * (len(cols) - 1)
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            rf"\caption{{{_tex_escape(self.caption)}}}",
            rf"\label{{tab:{self.key}}}",
            rf"\begin{{tabular}}{{{spec}}}",
            r"\toprule",
            " & ".join(_tex_escape(c) for c in cols) + r" \\",
            r"\midrule",
        ]
        for r in self.rows:
            lines.append(" & ".join(_tex_escape(_fmt(r.get(c, ""), self.digits)) for c in cols) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines) + "\n"

    def write(self, out_dir: str | Path) -> dict[str, Path]:
        d = ensure_dir(out_dir)
        cols = self.cols
        paths = {
            "csv": d / f"{self.key}.csv",
            "md": d / f"{self.key}.md",
            "tex": d / f"{self.key}.tex",
            "json": d / f"{self.key}.json",
        }
        with paths["csv"].open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)
        paths["md"].write_text(self.markdown(), encoding="utf-8")
        paths["tex"].write_text(self.latex(), encoding="utf-8")
        dump_json({"key": self.key, "caption": self.caption, "rows": list(self.rows), "notes": self.notes}, paths["json"])
        return paths


class Report:
    def __init__(self, out_dir: str | Path, title: str):
        self.out_dir = ensure_dir(out_dir)
        self.title = title
        self.tables: list[Table] = []
        self.meta: dict[str, Any] = {}

    def add(self, table: Table) -> Table:
        table.write(self.out_dir / "tables")
        self.tables.append(table)
        return table

    def finalize(self) -> Path:
        parts = [f"# {self.title}", ""]
        if self.meta:
            parts += ["```", *[f"{k}: {v}" for k, v in self.meta.items()], "```", ""]
        parts += [t.markdown() for t in self.tables]
        p = self.out_dir / "REPORT.md"
        p.write_text("\n".join(parts), encoding="utf-8")
        dump_json(self.meta, self.out_dir / "run_metadata.json")
        return p
