# Contributing to vectorferry

Thanks for looking. This file covers how to report a problem, how to run the tests, and how
to add a database.

## Reporting a problem

A report I can act on has:

- the `vf` command you ran, with passwords removed
- what it printed
- the source database and its version (for Chroma: the server version, not the client's)
- the target database and its version, and the pgvector version (`SELECT extversion FROM pg_extension WHERE extname = 'vector'`)

If `vf verify` failed, attach the JSON from `--report`. It lists the first 1,000 record ids
that were missing or different.

A wrong result is worse than a crash in a tool like this. If a copy passed verification
and the data was still wrong, say so in the title.

## Set-up

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
git clone https://github.com/piratedeepak/vectorferry && cd vectorferry
uv sync
uv run pytest                                  # unit tests, no Docker needed
uv run ruff check src tests
uv run ruff format src tests
```

The integration tests run against real servers: Chroma 0.4.24, 0.6.3 and 1.0.20, and
Postgres 16 with pgvector.

```bash
docker compose -f tests/compose.yml up -d
uv run pytest -m integration
docker compose -f tests/compose.yml down -v
```

CI runs both on every pull request.

## How the code is laid out

| Path | What it holds |
|---|---|
| `src/vectorferry/core/` | The record model, the checksum, distance functions, the Parquet format |
| `src/vectorferry/connectors/` | One file per database. `base.py` has the two interfaces |
| `src/vectorferry/engine/` | The copy loop, the sync pass, resume state, progress events |
| `src/vectorferry/verify.py` | The four checks that run after a copy |
| `src/vectorferry/mapping.py` | How a collection lands in pgvector: table name, index, limits |
| `src/vectorferry/cli.py` | The `vf` commands |

## Writing a connector

A database you can read from is a `Source`. One you can write to is a `Sink`. Both are in
`connectors/base.py`. The copy loop and the verification only talk to these two interfaces.

A `Source` has five methods:

```python
class MySource(Source):
    uri: str  # shown to the user and used as the resume key; no password in it

    def list_collections(self) -> list[CollectionSpec]: ...
    def count(self, spec) -> int: ...
    def scan(self, spec, cursor, batch_size) -> Batch: ...  # one page; cursor=None starts
    def fetch(self, spec, ids) -> list[Record]: ...
    def query(self, spec, vector, k) -> list[str]: ...  # ids, nearest first
```

A `Sink` has eight: `target`, `ensure_collection`, `upsert`, `delete`, `finalize`, `count`,
`fetch` and `query`. `connectors/pgvector.py` is the one to read first. For `vf sync` a sink
also needs `ids` and `has_collection`.

Things that have to hold for the engine to stay correct:

- `scan` returns the same records in the same order when called twice with the same cursor
  on data that did not change. Resume depends on it.
- If the database pages by position, a delete moves every later record and the next page
  skips one. Raise `ScanDisturbed` when that happened and the engine reads the collection
  again. `ChromaSource.scan` shows one way to notice.
- `upsert` can be repeated. After a crash the engine writes the last batch again.
- `fetch` returns vectors as the database stores them, without rounding or normalizing.
  Verification re-hashes what comes back.
- `query(..., exact=True)` on a sink goes around the index. Verification uses it as the
  ground truth.
- `CollectionSpec.metric` is the measure the collection was built with. If the database
  reports it in more than one place, read `_metric_of` in `connectors/chroma.py` for the
  kind of trap to look for.

Then register the URI scheme in `connectors/__init__.py`, add the server to
`tests/compose.yml`, and add it to the parametrized tests in `tests/test_integration.py`.
A connector is done when `vf copy` followed by `vf verify` passes for cosine, l2 and inner
product against a real server.

## Pull requests

- One change per pull request.
- Add a test that fails without your change.
- `uv run ruff check src tests` and `uv run ruff format --check src tests` pass.
- Say in the description which server versions you ran the integration tests against.

`main` is protected: changes go in through a pull request, and I merge them.

## Licence

By contributing you agree that your work is released under the Apache-2.0 licence of this
repository.
