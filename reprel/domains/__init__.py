"""Concrete domains. Importing this package registers them in ``reprel.core.DOMAINS``."""

from . import blocksworld_planning, miconic_planning  # noqa: F401  (register the planners)
from .blocksworld import BlocksworldConfig, BlocksworldDomain
from .boxworld import BoxWorldDomain
from .craftworld import CraftWorldDomain
from .miconic import MiconicConfig, MiconicDomain
from .office import OfficeDomain
from .taxi import TaxiConfig, TaxiDomain

__all__ = [
    "BlocksworldConfig",
    "BlocksworldDomain",
    "BoxWorldDomain", "CraftWorldDomain", "MiconicConfig", "MiconicDomain", "OfficeDomain",
    "TaxiConfig", "TaxiDomain"]
