"""Write to one shared pgvector table instead of one table per collection.

Made for many small collections that are always searched with a filter: thousands of
tables and HNSW indexes cost more than they give there. The layout:

* vector_collections: one row per collection, grouped by a namespace (org_id).
* vector_records: every record of every collection, hash-partitioned by collection, the
  vector kept inside the row (STORAGE PLAIN) and no vector index. Search is an exact sort
  over one collection's rows.
* vector_migration_state: what `vf sync` found on its last pass over each collection.

An application can own these tables and write to them while a copy runs. Two things make
that safe: if_absent=True never overwrites a row that is already there, and repair() only
writes when no one else wrote to the collection since the caller looked (write_seq).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from ..core.hashing import content_hash, strip_nul, vector_hash
from ..core.model import CollectionSpec, Metric, Record
from ..mapping import MappingError
from ._pgjson import jsonb
from .base import Sink
from .pgvector import _mask, _to_list

PARTITIONS = 16
# The vector stays inside the row, and a row has to fit one 8 kB page.
MAX_DIMENSION = 1536
_LOCK_KEY = 4_815_162_342
_STAGE = "_vf_stage_shared"
_OPERATOR = {Metric.COSINE: "<=>", Metric.L2: "<->", Metric.IP: "<#>"}

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS vector_collections (
        id          uuid PRIMARY KEY,
        org_id      text NOT NULL,
        name        text NOT NULL,
        metadata    jsonb,
        dimension   int,
        write_seq   bigint NOT NULL DEFAULT 0,
        created_at  timestamptz NOT NULL DEFAULT now(),
        UNIQUE (org_id, name)
    )""",
    "CREATE SEQUENCE IF NOT EXISTS vector_records_seq",
    """CREATE TABLE IF NOT EXISTS vector_records (
        collection_id uuid NOT NULL,
        id            text NOT NULL,
        embedding     vector NOT NULL,
        document      text,
        metadata      jsonb,
        content_hash  bytea NOT NULL,
        vector_hash   bytea NOT NULL,
        seq           bigint NOT NULL DEFAULT nextval('vector_records_seq'),
        updated_at    timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (collection_id, id)
    ) PARTITION BY HASH (collection_id)""",
    "ALTER TABLE vector_records ALTER COLUMN embedding SET STORAGE PLAIN",
    *[
        statement
        for i in range(PARTITIONS)
        for statement in (
            f"CREATE TABLE IF NOT EXISTS vector_records_{i} PARTITION OF vector_records "
            f"FOR VALUES WITH (MODULUS {PARTITIONS}, REMAINDER {i})",
            f"ALTER TABLE vector_records_{i} ALTER COLUMN embedding SET STORAGE PLAIN",
        )
    ],
    """CREATE TABLE IF NOT EXISTS vector_migration_state (
        collection_id   uuid PRIMARY KEY,
        org_id          text NOT NULL,
        records_chroma  bigint,
        records_pg      bigint,
        copied_at       timestamptz,
        last_pass_at    timestamptz,
        last_pass_diff  int,
        clean_passes    int NOT NULL DEFAULT 0,
        verified_at     timestamptz,
        dirty           boolean NOT NULL DEFAULT false
    )""",
]
_TABLES = [
    "vector_collections",
    "vector_records",
    "vector_migration_state",
    *[f"vector_records_{i}" for i in range(PARTITIONS)],
]


@dataclass(slots=True)
class CollectionStatus:
    namespace: str
    name: str
    records_source: int | None
    records_sink: int | None
    copied: bool
    last_pass_diff: int | None
    clean_passes: int
    dirty: bool


class SharedPgvectorSink(Sink):
    def __init__(
        self,
        dsn: str,
        *,
        namespace: str = "default",
        if_absent: bool = False,
        _conn: psycopg.Connection | None = None,
    ) -> None:
        self.uri = _mask(dsn)
        self._dsn = dsn
        self.namespace = namespace
        self.if_absent = if_absent
        self._ids: dict[str, uuid.UUID] = {}
        if _conn is not None:
            self._conn = _conn
            return
        self._conn = psycopg.connect(dsn, autocommit=False)
        with self._conn.transaction():
            try:
                self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except psycopg.Error as e:
                raise MappingError(
                    "pgvector is not installed in this database and this user cannot "
                    f"install it ({e.diag.message_primary}). Run CREATE EXTENSION vector "
                    "as a superuser first."
                ) from e
        if not self._schema_complete():
            with self._conn.transaction():
                # Several writers may start together; only one creates the tables.
                self._conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
                for statement in _SCHEMA:
                    self._conn.execute(statement)
        register_vector(self._conn)

    def _schema_complete(self) -> bool:
        """True when every table is there. The statements in _SCHEMA are safe to repeat, but
        ALTER TABLE takes an exclusive lock on the records table each time: on a table an
        application is reading, that makes this tool wait for the application's open
        transactions and the application's next queries wait for this tool."""
        with self._conn.transaction():
            row = self._conn.execute(
                """SELECT count(*) FROM unnest(%s::text[]) AS t(name)
                    WHERE to_regclass(name) IS NULL""",
                (_TABLES,),
            ).fetchone()
        return row[0] == 0

    def with_namespace(self, namespace: str) -> SharedPgvectorSink:
        """The same connection, writing under another namespace."""
        return SharedPgvectorSink(
            self._dsn, namespace=namespace, if_absent=self.if_absent, _conn=self._conn
        )

    # -- helpers ------------------------------------------------------------------------------

    def target(self, spec: CollectionSpec) -> str:
        return f"vector_records/{self.namespace}/{spec.name}"

    def _id(self, spec: CollectionSpec) -> uuid.UUID:
        if spec.name not in self._ids:
            with self._conn.transaction():
                row = self._conn.execute(
                    "SELECT id FROM vector_collections WHERE org_id = %s AND name = %s",
                    (self.namespace, spec.name),
                ).fetchone()
            if row is None:
                raise MappingError(
                    f"collection {spec.name!r} of {self.namespace!r} is not in the target yet"
                )
            self._ids[spec.name] = row[0]
        return self._ids[spec.name]

    def _source_id(self, spec: CollectionSpec) -> uuid.UUID:
        """Keep the source's collection id when it has one, so both stores name it the same."""
        try:
            return uuid.UUID(str(spec.extra.get("chroma_id")))
        except ValueError:
            return uuid.uuid5(uuid.NAMESPACE_URL, f"vectorferry/{self.namespace}/{spec.name}")

    @staticmethod
    def _collection_metadata(spec: CollectionSpec) -> dict[str, Any] | None:
        metadata = dict(spec.extra.get("metadata") or {})
        # Readers take the measure from hnsw:space and assume l2 without it. A source that
        # keeps the measure elsewhere (Chroma 1.x configuration) must not lose it here.
        if not metadata.get("hnsw:space") and spec.metric is not Metric.L2:
            metadata["hnsw:space"] = spec.metric.value
        return strip_nul(metadata) or None

    def _rows(self, spec: CollectionSpec, records: list[Record]) -> list[tuple]:
        """One row per id, NUL bytes removed, last one wins."""
        rows: dict[str, tuple] = {}
        # An empty collection has no dimension yet; its first records set it.
        dim = spec.dim or (len(records[0].vector) if records else 0)
        if dim > MAX_DIMENSION:
            raise MappingError(
                f"collection {spec.name!r} has {dim} dims; the shared layout keeps the "
                f"vector inside the row and takes at most {MAX_DIMENSION}"
            )
        for r in records:
            if len(r.vector) != dim:
                raise MappingError(
                    f"record {r.id!r}: vector has {len(r.vector)} dims, expected {dim}"
                )
            rid, document, metadata = strip_nul(r.id), strip_nul(r.document), strip_nul(r.metadata)
            rows[rid] = (
                rid,
                np.asarray(r.vector, dtype=np.float32),
                document,
                jsonb(metadata) if metadata else None,
                content_hash(rid, document, metadata),
                vector_hash(r.vector),
            )
        return list(rows.values())

    def _write(self, cid: uuid.UUID, rows: list[tuple], *, overwrite: bool) -> None:
        """Inside the caller's transaction."""
        # The collection row first, the records after: the same order as repair() and as an
        # application that counts its write before making it. Two writers that lock in
        # opposite orders deadlock.
        dim = len(rows[0][1])
        stored = self._conn.execute(
            """UPDATE vector_collections
                  SET write_seq = write_seq + 1, dimension = coalesce(dimension, %s)
                WHERE id = %s RETURNING dimension""",
            (dim, cid),
        ).fetchone()
        if stored and stored[0] != dim:
            # Raised inside the transaction, so the counter goes back too.
            raise MappingError(
                f"the collection holds {stored[0]}-dim vectors, but these records have {dim}"
            )
        self._conn.execute(
            f"""CREATE TEMP TABLE IF NOT EXISTS {_STAGE} (
                  ord int, id text, embedding vector, document text, metadata jsonb,
                  content_hash bytea, vector_hash bytea
                ) ON COMMIT DELETE ROWS"""
        )
        with self._conn.cursor() as cur:
            with cur.copy(f"COPY {_STAGE} FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["int4", "text", "vector", "text", "jsonb", "bytea", "bytea"])
                for ord_, row in enumerate(rows):
                    copy.write_row((ord_, *row))
        conflict = (
            """DO UPDATE SET embedding = EXCLUDED.embedding, document = EXCLUDED.document,
                             metadata = EXCLUDED.metadata, content_hash = EXCLUDED.content_hash,
                             vector_hash = EXCLUDED.vector_hash, updated_at = now()
                 WHERE (vector_records.content_hash, vector_records.vector_hash)
                       IS DISTINCT FROM (EXCLUDED.content_hash, EXCLUDED.vector_hash)"""
            if overwrite
            else "DO NOTHING"
        )
        # ORDER BY ord: seq is handed out in the order the source returned the records.
        self._conn.execute(
            f"""INSERT INTO vector_records
                  (collection_id, id, embedding, document, metadata, content_hash, vector_hash)
                SELECT %s, id, embedding, document, metadata, content_hash, vector_hash
                  FROM {_STAGE} ORDER BY ord
                ON CONFLICT (collection_id, id) {conflict}""",
            (cid,),
        )

    # -- Sink ---------------------------------------------------------------------------------

    def ensure_collection(self, spec: CollectionSpec) -> None:
        if spec.dim > MAX_DIMENSION:
            raise MappingError(
                f"collection {spec.name!r} has {spec.dim} dims; the shared layout keeps the "
                f"vector inside the row and takes at most {MAX_DIMENSION}"
            )
        metadata = self._collection_metadata(spec)
        source_id = self._source_id(spec)
        with self._conn.transaction():
            # The source's own id for the collection may already be in the table.
            holder = self._conn.execute(
                "SELECT org_id, name FROM vector_collections WHERE id = %s FOR UPDATE",
                (source_id,),
            ).fetchone()
            new_id = source_id
            if holder and holder[0] != self.namespace:
                # The same source collection, copied under a second namespace. The id is
                # taken there, so this copy gets one of its own.
                new_id = uuid.uuid5(source_id, self.namespace)
            elif holder and holder[1] != spec.name:
                # Renamed in the source since the last run: the row follows the new name.
                taken = self._conn.execute(
                    "SELECT 1 FROM vector_collections WHERE org_id = %s AND name = %s",
                    (self.namespace, spec.name),
                ).fetchone()
                if taken:
                    raise MappingError(
                        f"{holder[1]!r} of {self.namespace!r} was renamed to {spec.name!r} in "
                        "the source, but the target already has another collection of that "
                        "name"
                    )
                self._conn.execute(
                    "UPDATE vector_collections SET name = %s WHERE id = %s",
                    (spec.name, source_id),
                )
                self._ids.pop(holder[1], None)
            self._conn.execute(
                """INSERT INTO vector_collections (id, org_id, name, metadata, dimension)
                   VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT DO NOTHING""",
                (
                    new_id,
                    self.namespace,
                    spec.name,
                    jsonb(metadata) if metadata else None,
                    spec.dim or None,
                ),
            )
            cid, dimension = self._conn.execute(
                """SELECT id, dimension FROM vector_collections
                    WHERE org_id = %s AND name = %s FOR UPDATE""",
                (self.namespace, spec.name),
            ).fetchone()
            if spec.dim and dimension and dimension != spec.dim:
                raise MappingError(
                    f"collection {spec.name!r} of {self.namespace!r} already holds "
                    f"{dimension}-dim vectors, but the source has {spec.dim}"
                )
            if spec.dim and not dimension:
                self._conn.execute(
                    "UPDATE vector_collections SET dimension = %s WHERE id = %s", (spec.dim, cid)
                )
        self._ids[spec.name] = cid

    def has_collection(self, spec: CollectionSpec) -> bool:
        try:
            self._id(spec)
        except MappingError:
            return False
        return True

    def upsert(self, spec: CollectionSpec, records: list[Record]) -> None:
        if not records:
            return
        rows = self._rows(spec, records)
        with self._conn.transaction():
            self._write(self._id(spec), rows, overwrite=not self.if_absent)

    def write_version(self, spec: CollectionSpec) -> int | None:
        with self._conn.transaction():
            row = self._conn.execute(
                "SELECT write_seq FROM vector_collections WHERE id = %s", (self._id(spec),)
            ).fetchone()
        return row[0] if row else None

    def repair(
        self,
        spec: CollectionSpec,
        records: list[Record],
        delete_ids: list[str],
        expect_version: int | None,
    ) -> bool:
        rows = self._rows(spec, records)
        cid = self._id(spec)
        with self._conn.transaction():
            # The row lock makes other writers of this collection wait until we are done.
            row = self._conn.execute(
                "SELECT write_seq FROM vector_collections WHERE id = %s FOR UPDATE", (cid,)
            ).fetchone()
            if expect_version is not None and (row is None or row[0] != expect_version):
                return False
            if delete_ids:
                self._conn.execute(
                    "DELETE FROM vector_records WHERE collection_id = %s AND id = ANY(%s)",
                    (cid, [strip_nul(i) for i in delete_ids]),
                )
            if rows:
                self._write(cid, rows, overwrite=True)
            elif delete_ids:
                self._conn.execute(
                    "UPDATE vector_collections SET write_seq = write_seq + 1 WHERE id = %s",
                    (cid,),
                )
        return True

    def delete(self, spec: CollectionSpec, ids: list[str]) -> None:
        if ids:
            self.repair(spec, [], ids, None)

    def finalize(self, spec: CollectionSpec) -> None:
        # No index to build. ANALYZE is left to autovacuum: running it on the shared table
        # after each of thousands of collections would take longer than the copy.
        cid = self._id(spec)
        with self._conn.transaction():
            self._conn.execute(
                """INSERT INTO vector_migration_state (collection_id, org_id, copied_at)
                   VALUES (%s, %s, now())
                   ON CONFLICT (collection_id) DO UPDATE SET copied_at = now()""",
                (cid, self.namespace),
            )

    def count(self, spec: CollectionSpec) -> int:
        with self._conn.transaction():
            row = self._conn.execute(
                "SELECT count(*) FROM vector_records WHERE collection_id = %s", (self._id(spec),)
            ).fetchone()
        return int(row[0])

    def fetch(self, spec: CollectionSpec, ids: list[str]) -> list[Record]:
        if not ids:
            return []
        with self._conn.transaction():
            rows = self._conn.execute(
                """SELECT id, embedding, document, metadata FROM vector_records
                    WHERE collection_id = %s AND id = ANY(%s) ORDER BY seq""",
                (self._id(spec), [strip_nul(i) for i in ids]),
            ).fetchall()
        return [
            Record(id=i, vector=_to_list(e), document=d, metadata=m or {}) for i, e, d, m in rows
        ]

    def ids(self, spec: CollectionSpec) -> list[str]:
        with self._conn.transaction():
            rows = self._conn.execute(
                "SELECT id FROM vector_records WHERE collection_id = %s ORDER BY seq",
                (self._id(spec),),
            ).fetchall()
        return [r[0] for r in rows]

    def query(
        self, spec: CollectionSpec, vector: list[float], k: int, *, exact: bool = False
    ) -> list[str]:
        # There is no vector index, so every search is exact.
        with self._conn.transaction():
            rows = self._conn.execute(
                f"""SELECT id FROM vector_records WHERE collection_id = %s
                     ORDER BY embedding {_OPERATOR[spec.metric]} %s::vector, seq LIMIT %s""",
                (self._id(spec), np.asarray(vector, dtype=np.float32), k),
            ).fetchall()
        return [r[0] for r in rows]

    # -- tracking -----------------------------------------------------------------------------

    def record_pass(self, spec: CollectionSpec, source_count: int, sink_count: int, diff: int):
        """Remember a sync pass. A pass that found nothing adds to the run of clean passes;
        any difference starts the run over."""
        with self._conn.transaction():
            self._conn.execute(
                """INSERT INTO vector_migration_state
                     (collection_id, org_id, records_chroma, records_pg, last_pass_at,
                      last_pass_diff, clean_passes)
                   VALUES (%(c)s, %(o)s, %(s)s, %(p)s, now(), %(d)s, %(n)s)
                   ON CONFLICT (collection_id) DO UPDATE SET
                     records_chroma = EXCLUDED.records_chroma,
                     records_pg = EXCLUDED.records_pg,
                     last_pass_at = now(),
                     last_pass_diff = EXCLUDED.last_pass_diff,
                     clean_passes = CASE WHEN EXCLUDED.last_pass_diff = 0
                                         THEN vector_migration_state.clean_passes + 1
                                         ELSE 0 END""",
                {
                    "c": self._id(spec),
                    "o": self.namespace,
                    "s": source_count,
                    "p": sink_count,
                    "d": diff,
                    "n": 1 if diff == 0 else 0,
                },
            )

    def status(self, namespace: str | None = None) -> list[CollectionStatus]:
        """Every collection in the target (of one namespace, or all) and where its copy is."""
        with self._conn.transaction():
            rows = self._conn.execute(
                """SELECT c.org_id, c.name, s.records_chroma, s.records_pg,
                          s.copied_at IS NOT NULL, s.last_pass_diff,
                          coalesce(s.clean_passes, 0), coalesce(s.dirty, false)
                     FROM vector_collections c
                     LEFT JOIN vector_migration_state s ON s.collection_id = c.id
                    WHERE %(ns)s::text IS NULL OR c.org_id = %(ns)s
                    ORDER BY c.org_id, c.name""",
                {"ns": namespace},
            ).fetchall()
        return [CollectionStatus(*row) for row in rows]

    def close(self) -> None:
        self._conn.close()
