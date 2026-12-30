"""Make the sink equal to the source again, on a source that is still taking writes.

One pass over a collection:

1. Read the source page by page and compare each record with the sink's copy: content by
   checksum, vector by value (see core.hashing). A record that is missing or different is
   written again.
2. Every id the sink holds that the pass did not see in the source is looked up in the
   source once more. If it is there, it is compared like any other record. If it is still
   not there, it is deleted from the sink.

A pass that found nothing to do is a clean pass. A collection counts as moved after two
clean passes in a row: on a live source one pass can race a write (it may put back a record
that was deleted a moment later), and the next pass is what catches that.

What keeps a pass from doing harm, or from calling a collection clean when it is not:

* A source that pages by position can skip records when earlier ones are deleted during
  the scan. Such a scan is detected and read again from the start; if the source will not
  hold still, nothing is deleted and the pass is not clean.
* Records about to be written are read from the source again just before the write.
* Sinks that count their writes (write_version) refuse the repair when someone else wrote
  to the collection since the page was compared. The page is then compared again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..connectors.base import ScanDisturbed, Sink, Source
from ..core.hashing import same_record, strip_nul
from ..core.model import CollectionSpec, Record
from .copy import with_retries
from .events import Emit, Event, noop
from .scan import stable_pages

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
    busy: int = 0  # pages (or the whole scan) given up on because the data kept changing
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
    """One pass. repair=False only reports and writes nothing, not even an empty target.
    The pass is recorded by sinks that track passes."""
    rep = SyncReport(spec.name)
    total = source.count(spec)

    def done(message: str) -> SyncReport:
        emit(
            Event(
                "collection_done",
                spec.name,
                rep.checked,
                total,
                message,
                data={"missing": rep.missing, "different": rep.different, "extra": rep.extra},
            )
        )
        return rep

    if repair:
        sink.ensure_collection(spec)
    elif not sink.has_collection(spec):
        rep.source_count = rep.missing = total
        return done(f"{total} to fix")

    def retry(what: str, fn):
        return with_retries(fn, what=what, collection=spec.name, emit=emit)

    seen: set[str] = set()

    def start_over() -> None:
        # Ids collected from a scan with gaps must not decide what gets deleted.
        seen.clear()
        rep.checked = 0

    def stop() -> bool:
        rep.stopped = rep.stopped or should_stop()
        return rep.stopped

    complete = True
    try:
        for records in stable_pages(
            source, spec, batch_size, on_restart=start_over, emit=emit, should_stop=stop
        ):
            seen.update(strip_nul(r.id) for r in records)
            _page(source, sink, spec, records, rep, repair, retry)
            rep.checked += len(records)
            emit(Event("batch_done", spec.name, rep.checked, total))
    except ScanDisturbed:
        # The source would not hold still. What was compared so far is repaired; the rest
        # waits for the next pass, and nothing is deleted on a scan with gaps.
        complete = False
        rep.busy += 1

    if not rep.stopped:
        if complete:
            _extras(source, sink, spec, seen, rep, repair, batch_size, retry)
        rep.source_count, rep.sink_count = source.count(spec), sink.count(spec)
        if repair and hasattr(sink, "record_pass"):
            sink.record_pass(spec, rep.source_count, rep.sink_count, rep.diff)
    return done("clean" if rep.clean else f"{rep.diff} to fix")


def _version(sink: Sink, spec: CollectionSpec) -> int | None:
    return sink.write_version(spec) if hasattr(sink, "write_version") else None


def _write(sink, spec, records: list[Record], delete_ids: list[str], version, retry) -> bool:
    def write() -> bool:
        if hasattr(sink, "repair"):
            return sink.repair(spec, records, delete_ids, version)
        sink.delete(spec, delete_ids)
        sink.upsert(spec, records)
        return True

    return retry("write", write)


def _differences(sink: Sink, spec: CollectionSpec, records: list[Record]):
    got = {r.id: r for r in sink.fetch(spec, [r.id for r in records])}
    missing, different = [], []
    for r in records:
        other = got.get(r.id) or got.get(strip_nul(r.id))
        if other is None:
            missing.append(r)
        elif not same_record(other, r):
            different.append(r)
    return missing, different


def _page(source, sink, spec, records: list[Record], rep: SyncReport, repair: bool, retry) -> None:
    counted = False
    for _ in range(ATTEMPTS):
        version = _version(sink, spec)
        missing, different = _differences(sink, spec, records)
        if not (missing or different):
            return
        # The page was read a moment ago and the application may have written since: a
        # record deleted from both stores looks missing, one updated in both looks
        # different. Take these records as the source has them now and compare again.
        ids = [r.id for r in missing + different]
        fresh = retry("read", lambda i=ids: source.fetch(spec, i))
        missing, different = _differences(sink, spec, fresh)
        if not counted:
            # Count what the pass found the first time it looked, not once per retry.
            rep.missing += len(missing)
            rep.different += len(different)
            _list(rep, [r.id for r in missing + different])
            counted = True
        if not (missing or different) or not repair:
            return
        if _write(sink, spec, missing + different, [], version, retry):
            rep.repaired += len(missing) + len(different)
            return
        records = retry("read", lambda i=[r.id for r in records]: source.fetch(spec, i))
    rep.busy += 1


def _extras(source, sink, spec, seen: set[str], rep: SyncReport, repair, batch_size, retry) -> None:
    try:
        candidates = [i for i in sink.ids(spec) if i not in seen]
    except NotImplementedError:
        return
    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        for _ in range(ATTEMPTS):
            version = _version(sink, spec)
            alive = retry("read", lambda c=chunk: source.fetch(spec, c))
            if alive:
                # In the source after all: written to both stores after the scan passed
                # that point. Not an extra, and compared like any other record.
                _page(source, sink, spec, alive, rep, repair, retry)
                version = _version(sink, spec)
                alive = retry("read", lambda c=chunk: source.fetch(spec, c))
            here = {strip_nul(r.id) for r in alive}
            gone = [i for i in chunk if i not in here]
            if not gone:
                break
            if not repair or _write(sink, spec, [], gone, version, retry):
                rep.extra += len(gone)
                rep.deleted += len(gone) if repair else 0
                _list(rep, gone)
                break
        else:
            rep.busy += 1


def _list(rep: SyncReport, ids: list[str]) -> None:
    room = MAX_LISTED - len(rep.ids)
    if room > 0:
        rep.ids.extend(ids[:room])
