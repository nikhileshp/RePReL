"""Concrete domains. Importing this package registers them in ``reprel.core.DOMAINS``."""

from .boxworld import BoxWorldDomain
from .office import OfficeDomain
from .taxi import TaxiConfig, TaxiDomain

__all__ = ["BoxWorldDomain", "OfficeDomain", "TaxiConfig", "TaxiDomain"]
