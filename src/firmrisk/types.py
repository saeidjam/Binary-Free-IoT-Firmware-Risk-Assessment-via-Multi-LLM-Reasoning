from __future__ import annotations

from enum import Enum
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]


class Stage(str, Enum):
    CONFIGURATION = "configuration"
    STRUCTURE = "structure"
    FUSION = "fusion"

    @property
    def index(self) -> int:
        return _STAGE_INDEX[self]

    @classmethod
    def ordered(cls) -> tuple[Stage, Stage, Stage]:
        return (cls.CONFIGURATION, cls.STRUCTURE, cls.FUSION)


_STAGE_INDEX = {Stage.CONFIGURATION: 0, Stage.STRUCTURE: 1, Stage.FUSION: 2}


class ExposureLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DescriptorCategory(str, Enum):
    METADATA = "metadata"
    CONFIGURATION = "configuration"
    STRUCTURE = "structure"
