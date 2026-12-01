"""What a domain must supply to be verified, and the registry the core looks it up in.

The core never imports a concrete domain. Everything it needs to know about one comes
through its adapter: which states are legal, which values an argument can take, and how to
print a state for a person.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol, TypeVar

from reprel.core.atoms import Atom
from reprel.core.domain import Domain
from reprel.core.state import State


# The three methods below have no body on purpose: a Protocol only states what an adapter
# must offer. Each domain writes its own class with these methods (no inheritance needed).
class DomainAdapter(Protocol):
    """Domain knowledge used by the verifier."""

    # Used to throw away manufactured states that could never occur in the domain.
    def is_valid(self, state: State) -> bool:
        """True if ``state`` is a legal state of the domain as it is set up."""

    # Used by the "edit" and "collision" perturbations to pick a new value for one argument.
    def argument_values(self, state: State, atom: Atom, index: int) -> Sequence[str]:
        """Objects that could stand at argument ``index`` of ground ``atom`` in ``state``.

        One value means the argument cannot vary.
        """

    # Used when a counterexample is written out as text (``Counterexample.to_text``).
    def describe(self, state: State) -> str:
        """The state in words, for reports read by people."""


# The extra method is optional: only small domains can provide it. The exact solver in
# ``ground.py`` needs it to build the full model of a subtask instead of sampling.
class EnumerableAdapter(DomainAdapter, Protocol):
    """Adapter of a domain small enough to list every state."""

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state, each once."""


# A factory takes its own Domain subclass, so the parameter is left open.
AdapterFactory = Callable[[Any], DomainAdapter]
# Type variable that lets ``register_adapter`` return the decorated factory with its own type.
F = TypeVar("F", bound=AdapterFactory)

# Registry: domain name (``Domain.name``) -> factory that builds the adapter of that domain.
# It is filled by ``@register_adapter`` when the module defining an adapter is imported.
ADAPTERS: dict[str, AdapterFactory] = {}


def register_adapter(domain: str) -> Callable[[F], F]:
    """Register a factory ``Domain -> DomainAdapter`` under the domain's registry name."""

    def decorator(factory: F) -> F:
        """Store ``factory`` in ``ADAPTERS`` and hand it back unchanged."""
        # Record the factory under the domain name; a later registration replaces an earlier.
        ADAPTERS[domain] = factory
        # Return the factory itself so the decorated class or function stays usable by name.
        return factory

    # The decorator is what ``@register_adapter("taxi")`` applies to the factory below it.
    return decorator


def make_adapter(domain: Domain) -> DomainAdapter:
    """Adapter for ``domain``, looked up by ``domain.name``."""
    # Look up the factory registered for this domain's name (None when there is none).
    factory = ADAPTERS.get(domain.name)
    # Without an adapter the verifier cannot judge legality, so fail with the known names.
    # A usual cause is that the module defining the adapter was never imported.
    if factory is None:
        raise KeyError(
            f"no adapter registered for domain {domain.name!r}; registered: {sorted(ADAPTERS)}"
        )
    # Build the adapter around this domain instance (it reads the layout, objects, ...).
    return factory(domain)


def is_enumerable(adapter: DomainAdapter) -> bool:
    """True if ``adapter`` can list every legal state (it has ``enumerate_states``)."""
    # Checked by attribute and not by class, because adapters do not inherit from the
    # protocols; a missing attribute gives None, which is not callable.
    return callable(getattr(adapter, "enumerate_states", None))
