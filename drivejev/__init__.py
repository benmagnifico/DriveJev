"""DriveJev: a calibrated vision-language decision model for real-time driving behaviour selection.

A frozen driving VLM backbone (Qwen-Drive-1.0-4B) with decision modules. Each module adds LoRA to the
language layers and a decision head that scores every offered option in one forward pass.
"""
__version__ = "1.0.2"

from .conformal import prediction_set, slow_down  # noqa: F401
from .model import DriveJev  # noqa: F401
from .prompts import DIRECTIONS, SPEEDS  # noqa: F401
