"""Concrete domains. Importing this package registers them in ``reprel.core.DOMAINS``."""

from .taxi import TaxiConfig, TaxiDomain
from .taxi_adapter import TaxiAdapter

__all__ = ["TaxiAdapter", "TaxiConfig", "TaxiDomain"]
