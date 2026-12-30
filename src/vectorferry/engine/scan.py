"""Read a whole collection page by page, starting over when the source moved under the scan."""

from __future__ import annotations

from collections.abc import Callable, Iterator

from ..connectors.base import ScanDisturbed, Source
from ..core.model import CollectionSpec, Record
from .copy import with_retries
from .events import Emit, Event, noop

ATTEMPTS = 5


def stable_pages(
    source: Source,
    spec: CollectionSpec,
    batch_size: int,
    *,
    on_restart: Callable[[], None],
    emit: Emit = noop,
    should_stop: Callable[[], bool] = lambda: False,
    attempts: int = ATTEMPTS,
) -> Iterator[list[Record]]:
    """Yield every page of the collection once. If the source reports that records moved
    (ScanDisturbed), call on_restart() so the caller can forget what it collected, and read
    from the beginning again. After `attempts` disturbed scans the error is passed on."""
    for attempt in range(1, attempts + 1):
        cursor: str | None = None
        try:
            while True:
                if should_stop():
                    return
                batch = with_retries(
                    lambda c=cursor: source.scan(spec, c, batch_size),
                    what="read",
                    collection=spec.name,
                    emit=emit,
                )
                if batch.records:
                    yield batch.records
                cursor = batch.next_cursor
                if cursor is None:
                    return
        except ScanDisturbed as e:
            if attempt == attempts:
                raise
            emit(Event("warning", spec.name, message=f"{e}; reading it again"))
            on_restart()
