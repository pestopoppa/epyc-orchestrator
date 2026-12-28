"""Synchronous reference model for paged cache ownership and replay."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass


FreshnessVerifier = Callable[[str, str], AbstractContextManager[None]]


class StalePageTableGenerationError(RuntimeError):
    """The request no longer owns the supplied table generation."""


class PartialGDNRestoreError(ValueError):
    """The checkpoint does not contain the complete recurrent state."""


@dataclass(frozen=True, eq=False)
class PageTableGeneration:
    request: str
    generation: int


class PagedTableGeneration:
    """Issue request-local generations and retain their counters after retirement."""

    def __init__(self):
        self._counters: Counter[str] = Counter()
        self._live: dict[str, PageTableGeneration] = {}

    def publish(self, request: str) -> PageTableGeneration:
        self._counters[request] += 1
        table = PageTableGeneration(request, self._counters[request])
        self._live[request] = table
        return table

    def require(self, table: PageTableGeneration) -> None:
        if self._live.get(table.request) is not table:
            raise StalePageTableGenerationError(table)

    def retire(self, table: PageTableGeneration) -> None:
        self.require(table)
        del self._live[table.request]


class TailCoWPagePool:
    """Model slot tables over immutable byte pages with bounded physical capacity.

    Each byte stands for one cache position. A table handle is valid until its
    next successful write or retirement. Reads return detached immutable bytes.
    Operations are synchronous and intended for serialized replay.
    """

    def __init__(self, page_size: int, max_pages: int):
        if page_size <= 0 or max_pages <= 0:
            raise ValueError("page size and capacity must be positive")
        self.page_size = page_size
        self.max_pages = max_pages
        self._generations = PagedTableGeneration()
        self._pages: dict[int, bytes] = {}
        self._refs: Counter[int] = Counter()
        self._tables: dict[str, tuple[int, ...]] = {}
        self._slots: dict[int, PageTableGeneration] = {}
        self._next_page = 0

    def _allocate(self, contents: tuple[bytes, ...]) -> tuple[int, ...]:
        if len(self._pages) + len(contents) > self.max_pages:
            raise MemoryError("page pool exhausted")
        pages = tuple(range(self._next_page, self._next_page + len(contents)))
        self._next_page += len(contents)
        for page, data in zip(pages, contents):
            self._pages[page] = data
            self._refs[page] = 1
        return pages

    def _publish(self, slot: int, request: str, pages: tuple[int, ...]) -> PageTableGeneration:
        table = self._generations.publish(request)
        self._tables[request] = pages
        self._slots[slot] = table
        return table

    def _retire(self, slot: int) -> None:
        table = self._slots.pop(slot)
        self._generations.retire(table)
        for page in self._tables.pop(table.request):
            self._refs[page] -= 1
            if self._refs[page] == 0:
                del self._refs[page]
                del self._pages[page]

    def _check_destination(self, slot: int, request: str) -> None:
        occupant = self._slots.get(slot)
        if request in self._tables and (occupant is None or occupant.request != request):
            raise ValueError("request already owns another slot")

    def open(self, slot: int, request: str, data: bytes = b"") -> PageTableGeneration:
        """Install a fresh request, leaving any old occupant intact if allocation fails."""
        self._check_destination(slot, request)
        pages = self._allocate(
            tuple(bytes(data[i : i + self.page_size]) for i in range(0, len(data), self.page_size))
        )
        if slot in self._slots:
            self._retire(slot)
        return self._publish(slot, request, pages)

    def fork(self, parent: PageTableGeneration, slot: int, request: str) -> PageTableGeneration:
        """Share the parent's prefix at its current position."""
        pages = self.page_ids(parent)
        if slot in self._slots or request in self._tables:
            raise ValueError("fork destination must be vacant")
        self._refs.update(pages)
        return self._publish(slot, request, pages)

    def require(self, slot: int, table: PageTableGeneration) -> None:
        self._generations.require(table)
        if self._slots.get(slot) is not table:
            raise StalePageTableGenerationError(table)

    def page_ids(self, table: PageTableGeneration) -> tuple[int, ...]:
        self._generations.require(table)
        return self._tables[table.request]

    def read(self, table: PageTableGeneration) -> bytes:
        return b"".join(self._pages[page] for page in self.page_ids(table))

    def evict(self, slot: int, table: PageTableGeneration) -> None:
        self.require(slot, table)
        self._retire(slot)

    def write_tail(
        self, slot: int, table: PageTableGeneration, value: bytes, *, overwrite: bool = False
    ) -> PageTableGeneration:
        """Append one position or replace the last position, privatizing shared pages."""
        self.require(slot, table)
        if len(value) != 1:
            raise ValueError("expected one cache position")
        pages = self.page_ids(table)
        tail = self._pages[pages[-1]] if pages else b""
        if overwrite and not tail:
            raise ValueError("cannot overwrite an empty table")
        if not overwrite and (not tail or len(tail) == self.page_size):
            updated = pages + self._allocate((bytes(value),))
        else:
            page = pages[-1]
            data = (tail[:-1] if overwrite else tail) + value
            updated = pages
            if self._refs[page] > 1:
                updated = pages[:-1] + self._allocate((data,))
                self._refs[page] -= 1
            else:
                self._pages[page] = data
        return self._publish(slot, table.request, updated)


class WholeGDNCheckpointGuard:
    """Validate a complete recurrent snapshot before swapping any live state."""

    def __init__(self, initial: Mapping[str, bytes]):
        if not initial or any(
            not isinstance(value, bytes) or not value for value in initial.values()
        ):
            raise ValueError("expected named, nonempty immutable recurrent components")
        self._sizes = {name: len(value) for name, value in initial.items()}
        self._state = dict(initial)

    def snapshot(self) -> dict[str, bytes]:
        return dict(self._state)

    def restore(self, checkpoint: Mapping[str, bytes]) -> None:
        state = dict(checkpoint)
        if state.keys() != self._sizes.keys() or any(
            not isinstance(value, bytes) or len(value) != self._sizes[name]
            for name, value in state.items()
        ):
            raise PartialGDNRestoreError("checkpoint must match the complete recurrent layout")
        self._state = state


@dataclass(frozen=True)
class ReplayRow:
    endpoint: str
    slot: int
    table: PageTableGeneration


class SiblingFanoutReplay:
    """Resolve replay rows by step identity after executor placement and admission."""

    def __init__(self, pools: Mapping[str, TailCoWPagePool]):
        self.pools = dict(pools)
        self.rows: dict[str, ReplayRow] = {}

    def verify(self, step_id: str, endpoint: str) -> ReplayRow:
        row = self.rows[step_id]
        if row.endpoint != endpoint:
            raise StalePageTableGenerationError(row)
        self.pools[endpoint].require(row.slot, row.table)
        return row

    @contextmanager
    def dispatch(self, step_id: str, endpoint: str):
        self.verify(step_id, endpoint)
        yield

    def cancel(self, step_id: str) -> None:
        """Retire the current replay row after its dependent work has stopped."""
        row = self.rows[step_id]
        self.pools[row.endpoint].evict(row.slot, row.table)
        del self.rows[step_id]

    def write(self, step_id: str, endpoint: str, value: bytes) -> None:
        row = self.verify(step_id, endpoint)
        table = self.pools[endpoint].write_tail(row.slot, row.table, value)
        self.rows[step_id] = ReplayRow(endpoint, row.slot, table)

    def restore(
        self,
        step_id: str,
        endpoint: str,
        guard: WholeGDNCheckpointGuard,
        checkpoint: Mapping[str, bytes],
    ) -> None:
        self.verify(step_id, endpoint)
        guard.restore(checkpoint)
