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


class DomainAdapter(Protocol):
    """Domain knowledge used by the verifier."""

    def is_valid(self, state: State) -> bool:
        """True if ``state`` is a legal state of the domain as it is set up."""

    def argument_values(self, state: State, atom: Atom, index: int) -> Sequence[str]:
        """Objects that could stand at argument ``index`` of ground ``atom`` in ``state``.

        One value means the argument cannot vary.
        """

    def describe(self, state: State) -> str:
        """The state in words, for reports read by people."""


class EnumerableAdapter(DomainAdapter, Protocol):
    """Adapter of a domain small enough to list every state."""

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state, each once."""


# A factory takes its own Domain subclass, so the parameter is left open.
AdapterFactory = Callable[[Any], DomainAdapter]
F = TypeVar("F", bound=AdapterFactory)

ADAPTERS: dict[str, AdapterFactory] = {}


def register_adapter(domain: str) -> Callable[[F], F]:
    """Register a factory ``Domain -> DomainAdapter`` under the domain's registry name."""

    def decorator(factory: F) -> F:
        ADAPTERS[domain] = factory
        return factory

    return decorator


def make_adapter(domain: Domain) -> DomainAdapter:
    """Adapter for ``domain``, looked up by ``domain.name``."""
    factory = ADAPTERS.get(domain.name)
    if factory is None:
        raise KeyError(
            f"no adapter registered for domain {domain.name!r}; registered: {sorted(ADAPTERS)}"
        )
    return factory(domain)


def is_enumerable(adapter: DomainAdapter) -> bool:
    return callable(getattr(adapter, "enumerate_states", None))
