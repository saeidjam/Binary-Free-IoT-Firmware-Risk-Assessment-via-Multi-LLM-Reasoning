from __future__ import annotations

import shlex
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class UciSection:
    type: str
    name: str | None
    options: dict[str, str] = field(default_factory=dict)
    lists: dict[str, list[str]] = field(default_factory=dict)

    def get(self, key: str, default: str | None = None) -> str | None:
        if key in self.options:
            return self.options[key]
        if key in self.lists and self.lists[key]:
            return self.lists[key][0]
        return default

    def all(self, key: str) -> list[str]:
        if key in self.lists:
            return list(self.lists[key])
        if key in self.options:
            return self.options[key].split()
        return []

    def flag(self, key: str, default: bool = False) -> bool:
        v = self.get(key)
        if v is None:
            return default
        return v.strip().lower() in {"1", "on", "true", "yes", "enabled"}


@dataclass
class UciPackage:
    name: str
    sections: list[UciSection] = field(default_factory=list)

    def of_type(self, kind: str) -> Iterator[UciSection]:
        return (s for s in self.sections if s.type == kind)

    def named(self, name: str) -> UciSection | None:
        return next((s for s in self.sections if s.name == name), None)


class UciSyntaxError(ValueError):
    pass


def parse_uci(text: str, package: str = "anonymous") -> UciPackage:
    pkg = UciPackage(name=package)
    current: UciSection | None = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError as exc:
            raise UciSyntaxError(f"{package}:{lineno}: {exc}") from exc
        if not tokens:
            continue
        head, rest = tokens[0], tokens[1:]
        if head == "package":
            pkg.name = rest[0] if rest else pkg.name
        elif head == "config":
            if not rest:
                raise UciSyntaxError(f"{package}:{lineno}: config without type")
            current = UciSection(type=rest[0], name=rest[1] if len(rest) > 1 else None)
            pkg.sections.append(current)
        elif head in ("option", "list"):
            if current is None or not rest:
                raise UciSyntaxError(f"{package}:{lineno}: {head} outside section")
            key, value = rest[0], " ".join(rest[1:])
            if head == "option":
                current.options[key] = value
            else:
                current.lists.setdefault(key, []).append(value)
        else:
            raise UciSyntaxError(f"{package}:{lineno}: unknown directive {head!r}")
    return pkg


def load_uci_dir(config_dir: Path) -> dict[str, UciPackage]:
    packages: dict[str, UciPackage] = {}
    if not config_dir.is_dir():
        return packages
    for p in sorted(config_dir.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            try:
                packages[p.name] = parse_uci(p.read_text(encoding="utf-8", errors="replace"), p.name)
            except UciSyntaxError:
                continue
    return packages
