"""The shared-table layout and `vf sync`, against Chroma 1.0 and pgvector.

docker compose -f tests/compose.yml up -d chroma-10 pgvector
uv run pytest -m integration tests/test_shared.py
"""

from __future__ import annotations

import uuid

import httpx
import numpy as np
import psycopg
import pytest
from typer.testing import CliRunner

from vectorferry.cli import app
from vectorferry.connectors import open_sink, open_source
from vectorferry.core.hashing import content_hash, vector_hash
from vectorferry.core.model import Record
from vectorferry.engine.copy import copy_collection
from vectorferry.engine.state import State
from vectorferry.engine.sync import sync_collection
from vectorferry.mapping import MappingError
from vectorferry.verify import verify_collection

pytestmark = pytest.mark.integration

PG = "postgresql://vf:vf@localhost:15432/vf"
CHROMA = "http://localhost:18100"
SRC = "chroma://localhost:18100"
TENANT = "/api/v2/tenants/default_tenant"


def make_database(name: str) -> None:
    r = httpx.post(f"{CHROMA}{TENANT}/databases", json={"name": name})
    assert r.status_code in (200, 201, 409), r.text


def make_collection(
    database: str, name: str, n: int, *, metric: str = "cosine", dim: int = 24, seed: int = 0
) -> tuple[str, np.ndarray]:
    """A fresh collection with n records. Returns its id and the vectors as written."""
    base = f"{CHROMA}{TENANT}/databases/{database.replace(':', '%3A')}/collections"
    with httpx.Client(timeout=60) as http:
        http.delete(f"{base}/{name}")
        r = http.post(base, json={"name": name, "metadata": {"hnsw:space": metric, "owner": "t"}})
        r.raise_for_status()
        cid = r.json()["id"]
        vecs = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
        if n:
            add(database, cid, [f"r{i}" for i in range(n)], vecs)
    return cid, vecs


def add(database: str, cid: str, ids: list[str], vecs, docs=None, metas=None, op="add") -> None:
    base = f"{CHROMA}{TENANT}/databases/{database.replace(':', '%3A')}/collections"
    body = {
        "ids": ids,
        "embeddings": np.asarray(vecs).tolist(),
        "documents": docs or [None if i % 5 == 0 else f"doc {i} ünï ✓" for i in range(len(ids))],
        "metadatas": metas
        or [
            None if i % 7 == 0 else {"file_id": f"f{i % 3}", "n": i, "ok": i % 2 == 0}
            for i in range(len(ids))
        ],
    }
    httpx.post(f"{base}/{cid}/{op}", json=body, timeout=60).raise_for_status()


def remove(database: str, cid: str, ids: list[str]) -> None:
    base = f"{CHROMA}{TENANT}/databases/{database.replace(':', '%3A')}/collections"
    httpx.post(f"{base}/{cid}/delete", json={"ids": ids}, timeout=60).raise_for_status()


@pytest.fixture
def ns() -> str:
    """A namespace no other test or earlier run wrote to."""
    return f"t-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def pg():
    with psycopg.connect(PG, autocommit=True) as conn:
        yield conn


def spec_of(source, name):
    return next(s for s in source.list_collections() if s.name == name)


def copy(source, sink, spec, tmp_path, **kw):
    return copy_collection(source, sink, spec, State(tmp_path / "s.db"), restart=True, **kw)


# -- copy ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["cosine", "l2", "ip"])
def test_copy_and_verify(tmp_path, ns, pg, metric):
    cid, _ = make_collection("default_database", f"sh_{metric}", 700, metric=metric)
    source = open_source(SRC)
    sink = open_sink(PG, layout="shared", namespace=ns)
    spec = spec_of(source, f"sh_{metric}")
    assert copy(source, sink, spec, tmp_path, batch_size=300) == 700
    rep = verify_collection(source, sink, spec, sample=20, seed=0)
    assert rep.ok, rep
    assert rep.index_recall == 1.0  # exact search

    row = pg.execute(
        "SELECT id::text, metadata, dimension FROM vector_collections WHERE org_id = %s", (ns,)
    ).fetchone()
    # The collection keeps the source's id and metadata.
    assert row == (cid, {"hnsw:space": metric, "owner": "t"}, 24)
    # seq follows the order the source returned the records in.
    assert sink.ids(spec) == [f"r{i}" for i in range(700)]
    # Empty metadata is NULL, and both hashes are stored.
    meta, chash, vhash, emb = pg.execute(
        """SELECT r.metadata, r.content_hash, r.vector_hash, r.embedding::text
             FROM vector_records r JOIN vector_collections c ON c.id = r.collection_id
            WHERE c.org_id = %s AND r.id = 'r0'""",
        (ns,),
    ).fetchone()
    assert meta is None
    assert bytes(chash) == content_hash("r0", None, None)
    stored = np.array(emb[1:-1].split(","), dtype=np.float64).astype(np.float32)
    assert bytes(vhash) == vector_hash(stored)
    copied_at = pg.execute(
        """SELECT s.copied_at FROM vector_migration_state s
             JOIN vector_collections c ON c.id = s.collection_id WHERE c.org_id = %s""",
        (ns,),
    ).fetchone()
    assert copied_at[0] is not None


def test_two_namespaces_keep_the_same_collection_name_apart(tmp_path, ns):
    make_collection("default_database", "sh_same", 50)
    source = open_source(SRC)
    spec = spec_of(source, "sh_same")
    one = open_sink(PG, layout="shared", namespace=ns)
    two = one.with_namespace(ns + "-b")
    copy(source, one, spec, tmp_path)
    assert one.count(spec) == 50
    with pytest.raises(MappingError):
        two.count(spec)  # not created under the other namespace
    # The source id is taken, so the second namespace cannot reuse it as its own.
    with pytest.raises(psycopg.errors.UniqueViolation):
        two.ensure_collection(spec)


def test_if_absent_never_overwrites(tmp_path, ns):
    make_collection("default_database", "sh_absent", 40)
    source = open_source(SRC)
    spec = spec_of(source, "sh_absent")
    sink = open_sink(PG, layout="shared", namespace=ns, if_absent=True)
    sink.ensure_collection(spec)
    # The application wrote r3 first, with newer content than the copy is about to bring.
    newer = Record("r3", [0.5] * 24, "written by the application", {"v": 2})
    sink.repair(spec, [newer], [], None)
    copy(source, sink, spec, tmp_path, batch_size=10)
    assert sink.count(spec) == 40
    got = sink.fetch(spec, ["r3"])[0]
    assert (got.document, got.metadata) == ("written by the application", {"v": 2})
    # Without if_absent the same copy brings the source's version.
    plain = open_sink(PG, layout="shared", namespace=ns)
    copy(source, plain, spec, tmp_path, batch_size=10)
    assert plain.fetch(spec, ["r3"])[0].metadata == {"file_id": "f0", "n": 3, "ok": False}


def test_nul_bytes_are_stripped_and_still_verify(tmp_path, ns):
    cid, _ = make_collection("default_database", "sh_nul", 0)
    vecs = np.random.default_rng(1).normal(size=(3, 24)).astype(np.float32)
    add(
        "default_database",
        cid,
        ["n0", "n1", "n2"],
        vecs,
        docs=["plain", "with\x00nul", "two\x00\x00nuls"],
        metas=[{"k": "v"}, {"k": "v\x00"}, {"k": "v"}],
    )
    source = open_source(SRC)
    spec = spec_of(source, "sh_nul")
    assert "\x00" in source.fetch(spec, ["n1"])[0].document  # Chroma does keep the NUL
    sink = open_sink(PG, layout="shared", namespace=ns)
    copy(source, sink, spec, tmp_path)
    assert [r.document for r in sink.fetch(spec, ["n0", "n1", "n2"])] == [
        "plain",
        "withnul",
        "twonuls",
    ]
    assert verify_collection(source, sink, spec, sample=3, seed=0).ok
    assert sync_collection(source, sink, spec).clean


def test_dimension_limit_and_mismatch(tmp_path, ns):
    make_collection("default_database", "sh_wide", 2, dim=1537)
    make_collection("default_database", "sh_dim", 5, dim=8)
    source = open_source(SRC)
    sink = open_sink(PG, layout="shared", namespace=ns)
    with pytest.raises(MappingError, match="1536"):
        sink.ensure_collection(spec_of(source, "sh_wide"))
    spec = spec_of(source, "sh_dim")
    copy(source, sink, spec, tmp_path)
    with pytest.raises(MappingError, match="dims"):
        sink.upsert(spec, [Record("bad", [0.0] * 9)])
    assert sink.count(spec) == 5


def test_empty_collection_takes_its_dimension_from_the_first_records(tmp_path, ns, pg):
    cid, _ = make_collection("default_database", "sh_empty", 0)
    source = open_source(SRC)
    spec = spec_of(source, "sh_empty")
    assert spec.dim == 0
    sink = open_sink(PG, layout="shared", namespace=ns)
    copy(source, sink, spec, tmp_path)
    assert sync_collection(source, sink, spec).clean
    add("default_database", cid, ["a", "b"], np.ones((2, 6), dtype=np.float32))
    rep = sync_collection(source, sink, spec)  # still the spec read while it was empty
    assert (rep.missing, rep.repaired) == (2, 2)
    dim = pg.execute("SELECT dimension FROM vector_collections WHERE org_id = %s", (ns,)).fetchone()
    assert dim[0] == 6
    with pytest.raises(MappingError, match="6-dim"):
        sink.repair(spec, [Record("c", [0.0] * 7)], [], None)
    assert sink.count(spec) == 2


# -- the float32 step ----------------------------------------------------------------------------


def test_vectors_written_by_an_application_compare_equal_to_chromas_copy(ns):
    """Chroma hands cosine vectors back up to one float32 step off what was written. A
    target the application wrote itself holds the exact values; that is not a difference."""
    _, written = make_collection("default_database", "sh_step", 300, dim=1536)
    source = open_source(SRC)
    spec = spec_of(source, "sh_step")
    from_chroma = {r.id: r for r in source.fetch(spec, [f"r{i}" for i in range(300)])}
    sink = open_sink(PG, layout="shared", namespace=ns)
    sink.ensure_collection(spec)
    exact = [
        Record(f"r{i}", written[i].tolist(), from_chroma[f"r{i}"].document, r.metadata)
        for i, r in enumerate(from_chroma[f"r{i}"] for i in range(300))
    ]
    sink.repair(spec, exact, [], None)
    off = sum(
        vector_hash(from_chroma[f"r{i}"].vector) != vector_hash(written[i]) for i in range(300)
    )
    assert off > 0, "this Chroma returned every vector bit for bit; the test proves nothing"
    assert verify_collection(source, sink, spec, sample=10, seed=0).ok
    rep = sync_collection(source, sink, spec)
    assert rep.clean and rep.repaired == 0


# -- sync ----------------------------------------------------------------------------------------


def clean_passes(pg, ns):
    return pg.execute(
        """SELECT s.clean_passes, s.last_pass_diff, s.records_chroma, s.records_pg
             FROM vector_migration_state s JOIN vector_collections c ON c.id = s.collection_id
            WHERE c.org_id = %s""",
        (ns,),
    ).fetchone()


def test_sync_repairs_and_counts_clean_passes(tmp_path, ns, pg):
    cid, vecs = make_collection("default_database", "sh_sync", 600)
    source = open_source(SRC)
    spec = spec_of(source, "sh_sync")
    sink = open_sink(PG, layout="shared", namespace=ns)
    copy(source, sink, spec, tmp_path)
    assert sync_collection(source, sink, spec, batch_size=250).clean
    assert clean_passes(pg, ns) == (1, 0, 600, 600)

    # Drift in every direction: the target lost rows, holds a changed one and a stale one,
    # and the source got an update, a new record and a delete the target never saw.
    sink.delete(spec, ["r10", "r11", "r400"])
    sink.repair(spec, [Record("r20", vecs[20].tolist(), "changed in the target", None)], [], None)
    sink.repair(spec, [Record("ghost", vecs[0].tolist(), "only in the target", None)], [], None)
    add("default_database", cid, ["r30"], vecs[30:31], ["new text"], [{"v": 2}], op="update")
    add("default_database", cid, ["new1"], vecs[1:2] * 2, ["new record"], [{"v": 1}])
    remove("default_database", cid, ["r599"])

    found = sync_collection(source, sink, spec, batch_size=250, repair=False)
    assert (found.missing, found.different, found.extra) == (4, 2, 2)
    assert (found.repaired, found.deleted) == (0, 0)
    assert clean_passes(pg, ns)[0] == 1  # a dry run is not a pass

    rep = sync_collection(source, sink, spec, batch_size=250)
    assert (rep.missing, rep.different, rep.extra) == (4, 2, 2)
    assert (rep.repaired, rep.deleted) == (6, 2)
    assert set(rep.ids) == {"r10", "r11", "r400", "new1", "r20", "r30", "ghost", "r599"}
    assert not rep.clean
    assert clean_passes(pg, ns) == (0, 8, 600, 600)  # the run of clean passes starts over

    assert sync_collection(source, sink, spec, batch_size=250).clean
    assert sync_collection(source, sink, spec, batch_size=250).clean
    assert clean_passes(pg, ns) == (2, 0, 600, 600)
    assert verify_collection(source, sink, spec, sample=20, seed=0).ok
    assert sink.fetch(spec, ["r30"])[0].document == "new text"
    assert sink.fetch(spec, ["ghost", "r599"]) == []


def test_repair_is_refused_when_someone_else_wrote(tmp_path, ns):
    make_collection("default_database", "sh_guard", 30)
    source = open_source(SRC)
    spec = spec_of(source, "sh_guard")
    sink = open_sink(PG, layout="shared", namespace=ns)
    copy(source, sink, spec, tmp_path)
    seen = sink.write_version(spec)
    # Another writer changes r1 after we looked.
    sink.repair(spec, [Record("r1", [0.25] * 24, "newer", {"v": 9})], [], None)
    stale = Record("r1", [0.75] * 24, "what we read before", {"v": 1})
    assert sink.repair(spec, [stale], ["r2"], seen) is False
    assert sink.fetch(spec, ["r1"])[0].document == "newer"
    assert sink.count(spec) == 30  # the delete was refused with it
    assert sink.repair(spec, [stale], ["r2"], sink.write_version(spec)) is True
    assert sink.count(spec) == 29


class WriterInTheMiddle:
    """A sink whose collection gets a write from someone else right after sync compared a
    page, the way an application would while a pass runs."""

    def __init__(self, sink, spec, times: int):
        self._sink, self._spec, self.left = sink, spec, times

    def __getattr__(self, name):
        return getattr(self._sink, name)

    def fetch(self, spec, ids):
        got = self._sink.fetch(spec, ids)
        if self.left:
            self.left -= 1
            self._sink.repair(spec, [Record("app", [0.5] * 24, "by the app", None)], [], None)
        return got


def test_sync_compares_again_when_the_collection_changes_under_it(tmp_path, ns):
    cid, vecs = make_collection("default_database", "sh_race", 60)
    add("default_database", cid, ["app"], [[0.5] * 24], ["by the app"], [None])
    source = open_source(SRC)
    spec = spec_of(source, "sh_race")
    sink = open_sink(PG, layout="shared", namespace=ns)
    copy(source, sink, spec, tmp_path)
    sink.delete(spec, ["r5"])

    racing = WriterInTheMiddle(sink, spec, times=2)
    rep = sync_collection(source, racing, spec)
    assert (rep.missing, rep.repaired, rep.busy) == (1, 1, 0)
    assert racing.left == 0  # the page was read three times before the write went in

    sink.delete(spec, ["r6"])
    rep = sync_collection(source, WriterInTheMiddle(sink, spec, times=99), spec)
    assert (rep.missing, rep.repaired, rep.busy) == (1, 0, 1)  # gave up, said so
    assert not rep.clean
    assert sync_collection(source, sink, spec).repaired == 1


def test_sync_keeps_a_record_written_to_both_after_the_scan(tmp_path, ns):
    """The pass did not see it in the source, the target has it: it is looked up in the
    source again before anything is deleted."""
    cid, vecs = make_collection("default_database", "sh_late", 20)
    source = open_source(SRC)
    spec = spec_of(source, "sh_late")
    sink = open_sink(PG, layout="shared", namespace=ns)
    copy(source, sink, spec, tmp_path)

    real_scan = source.scan

    def scan_then_write(spec_, cursor, batch_size):
        batch = real_scan(spec_, cursor, batch_size)
        if batch.next_cursor is None:  # the scan is over: now the application writes to both
            add("default_database", cid, ["late"], [[0.1] * 24], ["late"], [{"v": 1}])
            sink.repair(spec, [Record("late", [0.1] * 24, "late", {"v": 1})], [], None)
        return batch

    source.scan = scan_then_write
    rep = sync_collection(source, sink, spec)
    assert (rep.extra, rep.deleted) == (0, 0)
    assert sink.fetch(spec, ["late"])[0].document == "late"


# -- command line --------------------------------------------------------------------------------


def test_cli_all_databases(tmp_path, pg):
    tag = uuid.uuid4().hex[:8]
    dbs = [f"db:{tag}a", f"db:{tag}b"]
    for i, db in enumerate(dbs):
        make_database(db)
        make_collection(db, "docs", 120 + i, seed=i)
        make_collection(db, "notes", 30, seed=10 + i)
    assert set(dbs) <= set(open_source(SRC).list_databases())

    run = CliRunner().invoke
    # --collection keeps the run to this test's collections; other databases on the test
    # server don't have them and are skipped by name below.
    common = ["--from", SRC, "--to", PG, "--layout", "shared", "--namespace-strip-prefix", "db:"]
    for db in dbs:
        r = run(
            app,
            ["copy", *common, "--database", db, "--if-absent", "--state", str(tmp_path / "s.db")],
        )
        assert r.exit_code == 0, r.output
    rows = pg.execute(
        """SELECT c.org_id, c.name, count(r.id) FROM vector_collections c
             LEFT JOIN vector_records r ON r.collection_id = c.id
            WHERE c.org_id IN (%s, %s) GROUP BY 1, 2 ORDER BY 1, 2""",
        (f"{tag}a", f"{tag}b"),
    ).fetchall()
    assert rows == [
        (f"{tag}a", "docs", 120),
        (f"{tag}a", "notes", 30),
        (f"{tag}b", "docs", 121),
        (f"{tag}b", "notes", 30),
    ]

    r = run(app, ["status", "--to", PG, "--namespace", f"{tag}a"])
    assert r.exit_code == 1 and "0 of 2 collection(s) moved" in r.output
    for db in dbs:
        r = run(app, ["sync", *common, "--database", db, "--passes", "2"])
        assert r.exit_code == 0, r.output
        assert "pass 2: 2 of 2 collection(s) clean" in r.output
    r = run(app, ["status", "--to", PG, "--namespace", f"{tag}a"])
    assert r.exit_code == 0 and "2 of 2 collection(s) moved" in r.output

    # A collection dropped in the source and left in the target is reported, not deleted.
    httpx.delete(f"{CHROMA}{TENANT}/databases/db%3A{tag}a/collections/notes").raise_for_status()
    r = run(app, ["sync", *common, "--database", dbs[0], "--report", str(tmp_path / "r.json")])
    assert r.exit_code == 1 and f"{tag}a/notes" in r.output
    assert pg.execute(
        "SELECT count(*) FROM vector_collections WHERE org_id = %s", (f"{tag}a",)
    ).fetchone() == (2,)


def test_cli_refuses_all_databases_with_one_table_per_collection():
    r = CliRunner().invoke(app, ["copy", "--from", SRC, "--to", PG, "--all-databases"])
    assert r.exit_code != 0 and "--layout shared" in r.output
