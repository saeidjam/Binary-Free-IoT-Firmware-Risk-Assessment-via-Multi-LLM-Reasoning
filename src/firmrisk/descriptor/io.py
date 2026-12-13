from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from firmrisk.descriptor.schema import FirmwareDescriptor
from firmrisk.utils.io import dump_json, dump_jsonl, load_json, load_jsonl


def read_descriptor(path: str | Path) -> FirmwareDescriptor:
    return FirmwareDescriptor.model_validate(load_json(path))


def write_descriptor(d: FirmwareDescriptor, path: str | Path) -> Path:
    return dump_json(d.model_dump(mode="json", exclude_none=True), path)


def iter_descriptors(path: str | Path) -> Iterator[FirmwareDescriptor]:
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.glob("*.json")):
            yield read_descriptor(f)
        for f in sorted(p.glob("*.jsonl")):
            yield from iter_descriptors(f)
    elif p.suffix == ".jsonl":
        for row in load_jsonl(p):
            yield FirmwareDescriptor.model_validate(row)
    else:
        yield read_descriptor(p)


def write_descriptors(ds: Iterable[FirmwareDescriptor], path: str | Path) -> Path:
    return dump_jsonl((d.model_dump(mode="json", exclude_none=True) for d in ds), path)
