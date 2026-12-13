from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_ENV = re.compile(r"\$\{(?P<name>[A-Z0-9_]+)(?::-(?P<default>[^}]*))?\}")


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, Path):
        return str(o)
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def _atomic_write(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def dump_json(obj: Any, path: str | os.PathLike, indent: int = 2) -> Path:
    p = Path(path)
    _atomic_write(p, json.dumps(obj, indent=indent, default=_default, ensure_ascii=False) + "\n")
    return p


def dump_jsonl(rows: Iterable[Any], path: str | os.PathLike, append: bool = False) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("a" if append else "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=_default, ensure_ascii=False) + "\n")
    return p


def load_json(path: str | os.PathLike) -> Any:
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def interpolate_env(node: Any, env: Mapping[str, str] | None = None) -> Any:
    env = os.environ if env is None else env
    if isinstance(node, str):

        def sub(m: re.Match) -> str:
            val = env.get(m["name"])
            if val is None:
                if m["default"] is None:
                    return m.group(0)
                return m["default"]
            return val

        return _ENV.sub(sub, node)
    if isinstance(node, Mapping):
        return {k: interpolate_env(v, env) for k, v in node.items()}
    if isinstance(node, list):
        return [interpolate_env(v, env) for v in node]
    return node


def load_yaml(path: str | os.PathLike, env: bool = True) -> Any:
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return interpolate_env(data) if env else data


def load_dotenv(path: str | os.PathLike = ".env", override: bool = False) -> dict[str, str]:
    p = Path(path)
    loaded: dict[str, str] = {}
    if not p.is_file():
        return loaded
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if override or key not in os.environ:
            os.environ[key] = value
        loaded[key] = value
    return loaded
