from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_SMART_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


class StructuredOutputError(ValueError):
    def __init__(self, message: str, raw: str):
        super().__init__(message)
        self.raw = raw


def _balanced_objects(text: str) -> list[str]:
    out, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                out.append(text[start : i + 1])
                start = -1
    return out


def _candidates(text: str) -> list[str]:
    cands = [m.group(1).strip() for m in _FENCE.finditer(text)]
    cands.append(text.strip())
    cands.extend(sorted(_balanced_objects(text), key=len, reverse=True))
    seen, uniq = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def extract_json(text: str) -> dict[str, Any]:
    errors = []
    for cand in _candidates(text):
        for variant in (cand, _TRAILING_COMMA.sub(r"\1", cand.translate(_SMART_QUOTES))):
            try:
                obj = json.loads(variant)
            except json.JSONDecodeError as exc:
                errors.append(str(exc))
                continue
            if isinstance(obj, dict):
                return obj
    raise StructuredOutputError(f"no JSON object found ({errors[-1] if errors else 'empty response'})", text)


def parse_model(text: str, model: type[M]) -> M:
    obj = extract_json(text)
    try:
        return model.model_validate(obj)
    except ValidationError as exc:
        raise StructuredOutputError(exc.json(include_url=False), text) from exc
