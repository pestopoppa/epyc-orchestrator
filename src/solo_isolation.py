"""Request-local role pinning for forced chat without delegation."""

from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

STRICT_SOLO_LITERAL_ROLES: frozenset[str] = frozenset({"worker_fast"})

_strict_solo_role: ContextVar[str | None] = ContextVar("strict_solo_role", default=None)
_T = TypeVar("_T")


def is_strict_solo_forced(request: object) -> bool:
    return bool(getattr(request, "force_role", None)) and (
        getattr(request, "allow_delegation", None) is False
    )


def resolve_strict_solo_role(role: object) -> str:
    """Resolve a role pin while preserving literal solo serving roles."""
    from src.api.routes.chat_pipeline.routing_decision import normalize_ingress_role

    if (literal := str(role).strip()) in STRICT_SOLO_LITERAL_ROLES:
        return literal
    return str(normalize_ingress_role(role))


def get_strict_solo_role() -> str | None:
    return _strict_solo_role.get()


@contextmanager
def strict_solo_scope(role: str | None) -> Iterator[None]:
    token = _strict_solo_role.set(role)
    try:
        yield
    finally:
        _strict_solo_role.reset(token)


async def strict_solo_stream(
    iterator: AsyncGenerator[_T, None], role: str
) -> AsyncGenerator[_T, None]:
    """Bind each operation so stream iteration and closure can run in different tasks."""
    try:
        while True:
            try:
                with strict_solo_scope(role):
                    event = await anext(iterator)
            except StopAsyncIteration:
                return
            yield event
    finally:
        with strict_solo_scope(role):
            await iterator.aclose()
