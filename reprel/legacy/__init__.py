"""LARGO as it was on ``feature/data-driven-check`` (f8b7ce8), frozen.

Kept only as the reference for the equivalence check: the relational CMI loop
(``reprel.largo``) with its threshold going to 0 on a deterministic domain must reach the
same graphs as this code. Do not develop here. Imports were rewritten from ``reprel.dynabs``
etc. to ``reprel.legacy.*``; nothing else changed.
"""

from .adapters import boxworld as _boxworld  # noqa: F401  (registers the domain adapters)
from .adapters import office as _office  # noqa: F401
from .adapters import taxi as _taxi  # noqa: F401
