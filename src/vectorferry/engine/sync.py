"""Make the sink equal to the source again, on a source that is still taking writes.

One pass over a collection:

1. Read the source page by page and compare each record with the sink's copy: content by
   checksum, vector by value (see core.hashing). A record that is missing or different is
   written again.
2. Every id the sink holds that the pass did not see in the source is looked up in the
   source once more, and deleted only if it is still not there.

A pass that found nothing to do is a clean pass. A collection counts as moved after two
clean passes in a row: on a live source one pass can race a write (it may put back a record
that was deleted a moment later), and the next pass is what catches that.

Two guards keep a pass from undoing a newer write:

* Records about to be written are read from the source again just before the write.
* Sinks that count their writes (write_version) refuse the repair when someone else wrote
  to the collection since the page was read. The page is then compared again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..connectors.base import Sink, Source
from ..core.hashing import same_record, strip_nul
from ..core.model import CollectionSpec, Record
from .copy import with_retries
from .events import Emit, Event, noop

MAX_LISTED = 1000
ATTEMPTS = 5


@dataclass(slots=True)
class SyncReport:
    collection: str
    source_count: int = 0
    sink_count: int = 0
    checked: int = 0
    missing: int = 0  # in the source, not in the sink
    different: int = 0  # in both, not equal
    extra: int = 0  # in the sink, gone from the source
    repaired: int = 0
    deleted: int = 0
    busy: int = 0  # pages given up on because the collection kept changing
    stopped: bool = False
    ids: list[str] = field(default_factory=list)  # first MAX_LISTED ids that needed work

    @property
    def diff(self) -> int:
        return self.missing + self.different + self.extra + self.busy

    @property
    def clean(self) -> bool:
        return self.diff == 0 and not self.stopped


def sync_collection(
    source: Source,
    sink: Sink,
    spec: CollectionSpec,
    *,
    batch_size: int = 500,
    repair: bool = True,
    emit: Emit = noop,
    should_stop: Callable[[], bool] = lambda: False,
) -> SyncReport:
    """One pass. repair=False only reports. The pass is recorded by sinks that track passes."""
    rep = SyncReport(spec.name)
    sink.ensure_collection(spec)
    total = source.count(spec)
    seen: set[str] = set()

    def read(what: str, fn):
        return with_retries(fn, what=what, collection=spec.name, emit=emit)

    cursor: str | None = None
    while True:
        if should_stop():
            rep.stopped = True
            break
        batch = read("read", lambda c=cursor: source.scan(spec, c, batch_size))
        seen.update(strip_nul(r.id) for r in batch.records)
        if batch.records:
            _page(source, sink, spec, batch.records, rep, repair, read)
            rep.checked += len(batch.records)
            emit(Event("batch_done", spec.name, rep.checked, total))
        cursor = batch.next_cursor
        if cursor is None:
            break

    if not rep.stopped:
        _extras(source, sink, spec, seen, rep, repair, batch_size, read)
        rep.source_count, rep.sink_count = source.count(spec), sink.count(spec)
        if repair and hasattr(sink, "record_pass"):
            sink.record_pass(spec, rep.source_count, rep.sink_count, rep.diff)
    emit(
        Event(
            "collection_done",
            spec.name,
            rep.checked,
            total,
            "clean" if rep.clean else f"{rep.diff} to fix",
            data={"missing": rep.missing, "different": rep.different, "extra": rep.extra},
        )
    )
    return rep


def _version(sink: Sink, spec: CollectionSpec) -> int | None:
    return sink.write_version(spec) if hasattr(sink, "write_version") else None


def _write(sink, spec, records: list[Record], delete_ids: list[str], version) -> bool:
    if hasattr(sink, "repair"):
        return sink.repair(spec, records, delete_ids, version)
    sink.delete(spec, delete_ids)
    sink.upsert(spec, records)
    return True


def _differences(sink: Sink, spec: CollectionSpec, records: list[Record]):
    got = {r.id: r for r in sink.fetch(spec, [r.id for r in records])}
    missing, different = [], []
    for r in records:
        other = got.get(strip_nul(r.id))
        if other is None:
            missing.append(r)
        elif not same_record(other, r):
            different.append(r)
    return missing, different


def _page(source, sink, spec, records: list[Record], rep: SyncReport, repair: bool, read) -> None:
    counted = False
    for _ in range(ATTEMPTS):
        version = _version(sink, spec)
        missing, different = _differences(sink, spec, records)
        if not counted:
            # Count what the pass found the first time it looked, not once per retry.
            rep.missing += len(missing)
            rep.different += len(different)
            _list(rep, missing + different)
            counted = True
        if not (missing or different):
            return
        if not repair:
            return
        # The source may have changed since the page was read: take these records as they
        # are now. One that is gone by now is left for the extras step.
        ids = [r.id for r in missing + different]
        fresh = read("read", lambda i=ids: source.fetch(spec, i))
        if _write(sink, spec, fresh, [], version):
            rep.repaired += len(fresh)
            return
        records = read("read", lambda i=[r.id for r in records]: source.fetch(spec, i))
    rep.busy += 1


def _extras(source, sink, spec, seen: set[str], rep: SyncReport, repair, batch_size, read) -> None:
    try:
        version = _version(sink, spec)
        candidates = [i for i in sink.ids(spec) if i not in seen]
    except NotImplementedError:
        return
    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        for _ in range(ATTEMPTS):
            # Written to both stores after the scan passed that point: not an extra.
            alive = {strip_nul(r.id) for r in read("read", lambda c=chunk: source.fetch(spec, c))}
            gone = [i for i in chunk if i not in alive]
            if not gone:
                break
            if not repair or _write(sink, spec, [], gone, version):
                rep.extra += len(gone)
                rep.deleted += len(gone) if repair else 0
                if len(rep.ids) < MAX_LISTED:
                    rep.ids.extend(gone[: MAX_LISTED - len(rep.ids)])
                break
            version = _version(sink, spec)
        else:
            rep.busy += 1
        # Our own delete moved the counter.
        version = _version(sink, spec)


def _list(rep: SyncReport, records: list[Record]) -> None:
    room = MAX_LISTED - len(rep.ids)
    if room > 0:
        rep.ids.extend(r.id for r in records[:room])
