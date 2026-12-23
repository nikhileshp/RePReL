"""Concrete domains. Importing this package registers them in ``reprel.core.DOMAINS``."""

from . import blocksworld_planning, miconic_planning  # noqa: F401  (register the planners)
from .blocksworld import BlocksworldConfig, BlocksworldDomain
from .boxworld import BoxWorldDomain
from .craftworld import CraftWorldDomain
from .dungeon import DungeonDomain
from .miconic import MiconicConfig, MiconicDomain
from .minigrid_domain import MiniGridDomain
from .office import OfficeDomain
from .taxi import TaxiConfig, TaxiDomain

__all__ = [
    "BlocksworldConfig",
    "BlocksworldDomain",
    "BoxWorldDomain",
    "CraftWorldDomain",
    "DungeonDomain",
    "MiconicConfig",
    "MiconicDomain",
    "MiniGridDomain",
    "OfficeDomain",
    "TaxiConfig",
    "TaxiDomain",
]
