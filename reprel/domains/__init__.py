"""Concrete domains. Importing this package registers them in ``reprel.core.DOMAINS``."""

from .boxworld import BoxWorldDomain
from .craftworld import CraftWorldDomain
from .dungeon import DungeonDomain
from .minigrid_domain import MiniGridDomain
from .office import OfficeDomain
from .taxi import TaxiConfig, TaxiDomain

__all__ = [
    "BoxWorldDomain",
    "CraftWorldDomain",
    "DungeonDomain",
    "MiniGridDomain",
    "OfficeDomain",
    "TaxiConfig",
    "TaxiDomain",
]
