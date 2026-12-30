import json

import numpy as np
import pytest
import typer

from vectorferry.cli import _check_namespaces
from vectorferry.connectors._pgjson import dumps as pgjson_dumps
from vectorferry.connectors.base import ScanDisturbed
from vectorferry.connectors.chroma import ChromaError, ChromaSource, _metric_of
from vectorferry.core.arrow import from_table, to_table
from vectorferry.core.distance import distances
from vectorferry.core.hashing import (
    content_hash,
    record_hash,
    same_record,
    same_vector,
    vector_hash,
)
from vectorferry.core.model import CollectionSpec, Metric, Record
from vectorferry.engine.scan import stable_pages
from vectorferry.mapping import MappingError, check_record, index_plan, table_name
from vectorferry.snapshot import SnapshotSource, export_snapshot
from vectorferry.verify import verify_collection


def rec(i: str, v=(0.1, 0.2, 0.3), doc="d", meta=None) -> Record:
    return Record(i, list(v), doc, meta if meta is not None else {"k": 1, "tag": "x"})


# -- hashing -------------------------------------------------------------------------------------


def test_hash_ignores_metadata_key_order():
    a = rec("a", meta={"x": 1, "y": "two"})
    b = rec("a", meta={"y": "two", "x": 1})
    assert record_hash(a) == record_hash(b)


def test_hash_float64_vs_float32_roundtrip_match():
    v64 = [0.1, 0.2, 0.30000000000000004]
    v32 = np.asarray(v64, dtype=np.float32).tolist()
    assert record_hash(rec("a", v64)) == record_hash(rec("a", v32))


@pytest.mark.parametrize(
    "change",
    [
        lambda r: setattr(r, "id", "b"),
        lambda r: setattr(r, "document", None),
        lambda r: setattr(r, "document", ""),
        lambda r: r.vector.__setitem__(0, 0.5),
        lambda r: r.metadata.__setitem__("k", 2),
    ],
)
def test_hash_changes_with_any_field(change):
    r = rec("a")
    before = record_hash(r)
    change(r)
    assert record_hash(r) != before


def test_hash_fits_bigint():
    for i in range(500):
        h = record_hash(rec(str(i)))
        assert -(1 << 63) <= h < (1 << 63)


# -- arrow ---------------------------------------------------------------------------------------


def test_arrow_roundtrip_keeps_everything():
    recs = [
        rec("a"),
        Record("b", [1.0, 2.0, 3.0], None, {}),
        rec("c", meta={"n": {"deep": [1, 2]}}),
    ]
    back = from_table(to_table(recs, 3))
    assert [record_hash(r) for r in back] == [record_hash(r) for r in recs]


# -- mapping -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric,opclass,op",
    [
        (Metric.COSINE, "vector_cosine_ops", "<=>"),
        (Metric.L2, "vector_l2_ops", "<->"),
        (Metric.IP, "vector_ip_ops", "<#>"),
    ],
)
def test_index_plan_per_metric(metric, opclass, op):
    p = index_plan(CollectionSpec("c", 768, metric))
    assert (p.kind, p.opclass, p.operator, p.cast) == ("hnsw", opclass, op, None)


def test_index_plan_halfvec_and_none_by_dim():
    assert index_plan(CollectionSpec("c", 2000, Metric.COSINE)).cast is None
    p = index_plan(CollectionSpec("c", 3072, Metric.COSINE))
    assert (p.opclass, p.cast) == ("halfvec_cosine_ops", "halfvec") and p.warning
    p = index_plan(CollectionSpec("c", 4096, Metric.COSINE))
    assert p.kind == "none" and p.warning


def test_table_name_long_names_stay_unique_and_short():
    a = table_name("x" * 80 + "a")
    b = table_name("x" * 80 + "b")
    assert a != b and len(a.encode()) <= 63 and len(b.encode()) <= 63
    assert table_name("docs") == "vf_docs"
    assert table_name("docs", table_map={"docs": "my_docs"}) == "my_docs"


def test_check_record_rejects_what_postgres_would():
    check_record(rec("ok"), 3)
    with pytest.raises(MappingError, match="dims"):
        check_record(rec("a"), 4)
    with pytest.raises(MappingError, match="NUL"):
        check_record(rec("a", doc="bad\x00doc"), 3)
    with pytest.raises(MappingError, match="metadata"):
        check_record(rec("a", meta={"k": ["fine", "bad\x00"]}), 3)


# -- chroma metric detection ---------------------------------------------------------------------


def test_metric_metadata_beats_placeholder_config():
    # Chroma 0.6 reports this placeholder "l2" config for a collection created with ip.
    c = {
        "metadata": {"hnsw:space": "ip"},
        "configuration_json": {"hnsw_configuration": {"space": "l2"}},
    }
    assert _metric_of(c) == Metric.IP


def test_hnsw_settings_carry_over_with_metadata_first():
    from vectorferry.connectors.chroma import _hnsw_of

    p = _hnsw_of({"metadata": {"hnsw:M": 32, "hnsw:construction_ef": 200, "hnsw:search_ef": 10}})
    assert (p.m, p.ef_construction, p.ef_search) == (32, 200, 10)
    p = _hnsw_of(
        {
            "configuration_json": {
                "hnsw": {"max_neighbors": 24, "ef_construction": 150, "ef_search": 80}
            }
        }
    )
    assert (p.m, p.ef_construction, p.ef_search) == (24, 150, 80)
    p = _hnsw_of({})
    assert (p.m, p.ef_construction, p.ef_search) == (16, 100, 100)
    # pgvector limits are respected: ef_construction >= 2*m, everything clamped.
    spec = CollectionSpec("c", 8, Metric.L2)
    spec.hnsw.m, spec.hnsw.ef_construction, spec.hnsw.ef_search = 200, 5, 5000
    plan = index_plan(spec)
    assert (plan.m, plan.ef_construction, plan.ef_search) == (100, 200, 1000)


def test_metric_from_1x_config_and_default():
    assert (
        _metric_of({"metadata": None, "configuration_json": {"hnsw": {"space": "cosine"}}})
        == Metric.COSINE
    )
    assert (
        _metric_of({"metadata": None, "configuration_json": {"spann": {"space": "ip"}}})
        == Metric.IP
    )
    assert _metric_of({"metadata": {}}) == Metric.L2


# -- snapshot + verify (no DB needed: snapshot is a Source, an in-memory fake is the Sink) -------


class MemorySink:
    uri = "memory://"

    def __init__(self, source: SnapshotSource, spec: CollectionSpec, metric: Metric | None = None):
        self.recs = {r.id: r for r in source._all(spec)}
        self.metric = metric or spec.metric  # a different one simulates a bad mapping

    def count(self, spec):
        return len(self.recs)

    def fetch(self, spec, ids):
        return [self.recs[i] for i in ids if i in self.recs]

    def query(self, spec, vector, k, *, exact=False):
        recs = list(self.recs.values())
        m = np.asarray([r.vector for r in recs], np.float32)
        d = distances(self.metric, np.asarray(vector, np.float32), m)
        return [recs[i].id for i in np.argsort(d, kind="stable")[:k]]


def _random_snapshot(tmp_path, n=300, dim=8, metric=Metric.COSINE):
    rng = np.random.default_rng(0)
    # Varied norms so cosine, l2 and ip rank neighbours differently.
    vecs = rng.normal(size=(n, dim)) * rng.uniform(0.1, 5.0, size=(n, 1))
    recs = [Record(f"id-{i}", vecs[i].tolist(), f"doc {i}", {"i": i}) for i in range(n)]

    class ListSource(SnapshotSource):
        def __init__(self):
            self.uri = "list://"

        def list_collections(self):
            return [CollectionSpec("c", dim, metric, n)]

        def scan(self, spec, cursor, batch_size):
            from vectorferry.core.model import Batch

            o = int(cursor or 0)
            page = recs[o : o + batch_size]
            return Batch(page, str(o + len(page)) if o + len(page) < n else None)

    src = ListSource()
    path = export_snapshot(src, tmp_path / "snap", src.list_collections(), batch_size=64)
    return SnapshotSource(path), recs


def test_snapshot_roundtrip_and_verify_passes(tmp_path):
    snap, recs = _random_snapshot(tmp_path)
    spec = snap.list_collections()[0]
    assert spec.count == len(recs)
    scanned, cursor = [], None
    while True:
        b = snap.scan(spec, cursor, 50)
        scanned += b.records
        cursor = b.next_cursor
        if cursor is None:
            break
    assert [record_hash(r) for r in scanned] == [record_hash(r) for r in recs]

    rep = verify_collection(snap, MemorySink(snap, spec), spec, sample=20, k=5, seed=1)
    assert rep.ok and rep.checked == len(recs)
    assert rep.metric_violations == 0 and rep.index_recall == 1.0 and rep.source_agreement == 1.0


@pytest.mark.parametrize("source_metric", list(Metric))
@pytest.mark.parametrize("sink_metric", list(Metric))
def test_verify_catches_wrong_similarity_measure(tmp_path, source_metric, sink_metric):
    snap, _ = _random_snapshot(tmp_path, metric=source_metric)
    spec = snap.list_collections()[0]
    rep = verify_collection(
        snap, MemorySink(snap, spec, sink_metric), spec, sample=30, k=10, seed=1
    )
    assert rep.checksums_ok  # the data itself is fine either way
    if source_metric == sink_metric:
        assert rep.metric_ok and rep.ok
    else:
        assert not rep.metric_ok and not rep.ok


def test_verify_catches_missing_and_changed(tmp_path):
    snap, _ = _random_snapshot(tmp_path)
    spec = snap.list_collections()[0]
    sink = MemorySink(snap, spec)
    del sink.recs["id-3"]
    changed = sink.recs["id-7"]
    sink.recs["id-7"] = Record(changed.id, changed.vector, "edited", changed.metadata)
    rep = verify_collection(snap, sink, spec, sample=5, k=5, seed=1)
    assert not rep.ok
    assert rep.missing == ["id-3"] and rep.mismatched == ["id-7"]
    assert not rep.counts_ok


def test_snapshot_detects_corrupt_file(tmp_path):
    snap, _ = _random_snapshot(tmp_path)
    part = next((snap.root / "c").glob("*.parquet"))
    part.write_bytes(part.read_bytes()[:-10] + b"0123456789")
    with pytest.raises(ValueError, match="corrupt"):
        SnapshotSource(snap.root)


# -- two-part checksum ---------------------------------------------------------------------------

# Fixed digests. An application that writes the shared layout itself computes the same two
# hashes and asserts these same values in its own tests; change one side and a test fails.
HASH_VECTORS = [
    (
        ("a", "hello", {"file_id": "f1", "page": 3, "ok": True, "score": 0.5}),
        "4aff546b87997558e2865d8952ae12925325b1de69eadf05d827e87e3b05b006",
    ),
    (
        ("b\x00c", "nul\x00inside ünïcödé ✓", {"k\x00": "v\x00"}),
        "1a26103cf94cc348df381b43c364fae9dc8c5b29aa2c84c1677cb63c360452fc",
    ),
    (("c", None, None), "b932ccef12882c927f7084490c93e468130b89e5f0fa556dd6811ce09ab758b7"),
    (("c", "", {}), "96dc59d52951909ae8968c6f3cdb56337e9f3c0fda0c8131b52464d459edb0f1"),
]


@pytest.mark.parametrize("args, digest", HASH_VECTORS)
def test_content_hash_fixed_digests(args, digest):
    assert content_hash(*args).hex() == digest


def test_vector_hash_fixed_digest():
    digest = "650c29c48b7ddc1bdda980dfbc67ff036130e5d6690261312459c9d49d19ed51"
    assert vector_hash([0.1, -0.25, 3.0, 1e-7]).hex() == digest
    assert vector_hash(np.asarray([0.1, -0.25, 3.0, 1e-7], dtype=np.float32)).hex() == digest


def test_content_hash_ignores_nul_bytes_and_empty_metadata():
    assert content_hash("a\x00", "d\x00oc", {"k": "v\x00"}) == content_hash("a", "doc", {"k": "v"})
    assert content_hash("a", "doc", None) == content_hash("a", "doc", {})
    assert content_hash("a", None, {}) != content_hash("a", "", {})


def test_same_vector_allows_float32_steps_only():
    v = np.random.default_rng(0).normal(size=1536).astype(np.float32)
    one_step = np.nextafter(v, np.float32(np.inf))
    assert vector_hash(v) != vector_hash(one_step)
    assert same_vector(v, one_step)
    assert same_vector(v, np.nextafter(one_step, np.float32(np.inf)))
    assert not same_vector(v, v * np.float32(1.00001))
    assert not same_vector(v, v[:-1])
    changed = v.copy()
    changed[7] += np.float32(1e-3)
    assert not same_vector(v, changed)


def test_same_record_is_content_and_vector():
    a = rec("a", meta={"x": 1})
    assert same_record(a, rec("a", meta={"x": 1}))
    assert same_record(rec("a", doc="d\x00"), rec("a", doc="d"))
    assert not same_record(a, rec("a", meta={"x": 2}))
    assert not same_record(a, rec("a", v=(0.1, 0.2, 0.4), meta={"x": 1}))


# -- chroma auth ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header, sent",
    [
        ("Authorization", "Bearer s3cret"),
        ("X-Chroma-Token", "s3cret"),
        ("x-chroma-token", "s3cret"),
    ],
)
def test_chroma_token_header(monkeypatch, header, sent):
    monkeypatch.setattr(ChromaSource, "_detect_api", lambda self: "v2")
    src = ChromaSource("http://localhost:1", token="s3cret", token_header=header)
    assert src._http.headers[header] == sent
    assert "s3cret" not in src.uri


def test_chroma_no_token_sends_no_auth_header(monkeypatch):
    monkeypatch.setattr(ChromaSource, "_detect_api", lambda self: "v2")
    src = ChromaSource("http://localhost:1")
    assert "authorization" not in src._http.headers
    assert "x-chroma-token" not in src._http.headers


def test_chroma_database_name_is_escaped_in_the_path(monkeypatch):
    monkeypatch.setattr(ChromaSource, "_detect_api", lambda self: "v2")
    src = ChromaSource("http://localhost:1", database="db:one/two")
    assert src._collections_path().endswith("/databases/db%3Aone%2Ftwo/collections")


# -- paging by position --------------------------------------------------------------------------


class Pages(ChromaSource):
    """A ChromaSource over a list in memory instead of a server."""

    def __init__(self, ids):
        self.ids = list(ids)
        self.api, self.uri, self.tenant, self.database = "v2", "chroma://fake", "t", "d"

    def _call(self, method, path, **kw):
        if path.endswith("collections_count"):
            return self.total
        if path.endswith("/collections"):
            return self.listed
        if path.endswith("/count"):
            return len(self.ids)
        body = kw["json"]
        page = self.ids[body["offset"] : body["offset"] + body["limit"]]
        return {"ids": page, "embeddings": [[0.0]] * len(page)}


SPEC = CollectionSpec("c", 1, Metric.L2, extra={"chroma_id": "x"})


def read_all(src, batch_size):
    out, cursor = [], None
    while True:
        batch = src.scan(SPEC, cursor, batch_size)
        out += [r.id for r in batch.records]
        cursor = batch.next_cursor
        if cursor is None:
            return out


@pytest.mark.parametrize("n", [0, 1, 9, 10, 11, 30])
def test_scan_reads_every_record_once(n):
    ids = [f"r{i}" for i in range(n)]
    assert read_all(Pages(ids), 10) == ids


def test_scan_notices_a_delete_before_its_position():
    src = Pages([f"r{i}" for i in range(25)])
    first = src.scan(SPEC, None, 10)
    src.ids.remove("r0")  # everything moves one place down; r10 would be skipped
    with pytest.raises(ScanDisturbed):
        src.scan(SPEC, first.next_cursor, 10)


def test_scan_notices_when_the_last_record_read_is_deleted():
    src = Pages([f"r{i}" for i in range(25)])
    first = src.scan(SPEC, None, 10)
    src.ids.remove("r9")
    with pytest.raises(ScanDisturbed):
        src.scan(SPEC, first.next_cursor, 10)


def test_scan_is_not_disturbed_by_changes_after_its_position():
    src = Pages([f"r{i}" for i in range(25)])
    first = src.scan(SPEC, None, 10)
    src.ids.remove("r20")
    src.ids.append("new")
    rest = read_all_from(src, first.next_cursor, 10)
    assert rest == [f"r{i}" for i in range(10, 25) if i != 20] + ["new"]


def read_all_from(src, cursor, batch_size):
    out = []
    while cursor is not None:
        batch = src.scan(SPEC, cursor, batch_size)
        out += [r.id for r in batch.records]
        cursor = batch.next_cursor
    return out


def test_scan_accepts_the_cursor_of_an_older_resume_file():
    src = Pages([f"r{i}" for i in range(25)])
    assert [r.id for r in src.scan(SPEC, "20", 10).records] == [f"r{i}" for i in range(20, 25)]


def test_stable_pages_starts_over_and_gives_up():
    src = Pages([f"r{i}" for i in range(30)])
    real, state = src.scan, {"deletes": 1, "restarts": 0}

    def scan(spec, cursor, batch_size):
        batch = real(spec, cursor, batch_size)
        if state["deletes"] and cursor is None:
            state["deletes"] -= 1
            src.ids.remove("r1")
        return batch

    src.scan = scan
    seen: list[str] = []

    def restart():
        state["restarts"] += 1
        seen.clear()

    for page in stable_pages(src, SPEC, 10, on_restart=restart):
        seen += [r.id for r in page]
    assert state["restarts"] == 1 and seen == [f"r{i}" for i in range(30) if i != 1]

    state["deletes"] = 99
    src.ids = [f"r{i}" for i in range(300)]
    real_remove = src.ids.remove
    src.scan = lambda spec, cursor, batch_size: (
        real(spec, cursor, batch_size),
        real_remove(src.ids[0]) if cursor is None else None,
    )[0]
    with pytest.raises(ScanDisturbed):
        for _ in stable_pages(src, SPEC, 10, on_restart=lambda: None, attempts=3):
            pass


def test_a_collection_list_cut_short_is_an_error():
    src = Pages([])
    src.listed = [{"id": "a", "name": "one", "dimension": 1, "metadata": None}]
    src.total = 2
    with pytest.raises(ChromaError, match="2 collections but listed only 1"):
        src.list_collections()
    src.total = 1
    assert [c.name for c in src.list_collections()] == ["one"]


# -- jsonb text ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, text",
    [
        (1e16, "10000000000000000.0"),
        (-4e20, "-400000000000000000000.0"),
        (1e-7, "0.0000001"),
        (2.0, "2.0"),
        (0.5, "0.5"),
        (3, "3"),
        (True, "true"),
        (None, "null"),
        ('é"x', '"é\\"x"'),
    ],
)
def test_jsonb_text_keeps_the_type(value, text):
    assert pgjson_dumps(value) == text
    assert type(json.loads(pgjson_dumps(value))) is type(value)


def test_jsonb_text_of_a_dict_and_bad_numbers():
    assert pgjson_dumps({"a": 1e16, "b": [1, 2.0], "c": {"d": "x"}}) == (
        '{"a":10000000000000000.0,"b":[1,2.0],"c":{"d":"x"}}'
    )
    with pytest.raises(ValueError):
        pgjson_dumps({"a": float("nan")})


# -- namespaces ----------------------------------------------------------------------------------


def test_two_databases_cannot_share_a_namespace():
    _check_namespaces({"org_a": "a", "org_b": "b"})
    with pytest.raises(typer.BadParameter, match="'org_a', 'a'"):
        _check_namespaces({"org_a": "a", "a": "a"})
    with pytest.raises(typer.BadParameter, match="empty namespace"):
        _check_namespaces({"org_": ""})
