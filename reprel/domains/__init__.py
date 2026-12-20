"""Concrete domains. Importing this package registers them in ``reprel.core.DOMAINS``."""

from . import blocksworld_planning  # noqa: F401  (registers the planner)
from .blocksworld import BlocksworldConfig, BlocksworldDomain
from .boxworld import BoxWorldDomain
from .craftworld import CraftWorldDomain
from .office import OfficeDomain
from .taxi import TaxiConfig, TaxiDomain

__all__ = [
    "BlocksworldConfig",
    "BlocksworldDomain",
    "BoxWorldDomain", "CraftWorldDomain", "OfficeDomain", "TaxiConfig", "TaxiDomain"]
