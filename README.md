# vectorferry

[![ci](https://github.com/piratedeepak/vectorferry/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/piratedeepak/vectorferry/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)

Move your vectors from ChromaDB to Postgres + pgvector, and **prove they arrived intact**.

Stuck on an old Chroma version because upgrading means a risky backup and restore? Want
your embeddings in the Postgres you already run? `vf` copies every collection, can resume
after a crash, and then checks the result: counts, a checksum of every record, the
similarity measure, and search quality.

```
$ vf copy --from chroma://localhost:8000 --to postgresql://me:pw@localhost/app

docs_cosine ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 60000/60000
copied 1 collection(s) into postgresql://me:***@localhost/app

collection   counts          checksums  similarity measure  index recall@10  source agreement  result
docs_cosine  60000 = 60000   60000 ok   ok (100 queries)    0.996            0.974             OK
```

## Try it in two minutes

You need Docker and [uv](https://docs.astral.sh/uv/). This starts a Chroma and a Postgres
with pgvector on your machine, fills Chroma with 15,000 made-up records, and moves them.

```bash
git clone https://github.com/piratedeepak/vectorferry && cd vectorferry
docker compose -f tests/compose.yml up -d chroma-10 pgvector
uv run python tests/seed.py http://localhost:18100 --n 5000 --dim 64
uv run vf copy --from chroma://localhost:18100 --to postgresql://vf:vf@localhost:15432/vf
```

On a laptop the copy and the verification together take about ten seconds:

```
copied 3 collection(s) into postgresql://vf:***@localhost:15432/vf

collection   counts       checksums  similarity measure  index recall@10  source agreement  result
docs_cosine  5000 = 5000  5000 ok    ok (100 queries)    0.998            0.985             OK
docs_l2      5000 = 5000  5000 ok    ok (100 queries)    0.996            0.983             OK
docs_ip      5000 = 5000  5000 ok    ok (100 queries)    0.994            0.987             OK
```

`docker compose -f tests/compose.yml down -v` removes it all again.

## Works with

| Source | Versions |
|---|---|
| ChromaDB server | 0.4.x, 0.5.x, 0.6.x, 1.x (talks HTTP directly, so the client version never has to match the server) |
| vectorferry snapshot | folders written by `vf export` |

| Target | |
|---|---|
| Postgres + pgvector | any pgvector with HNSW (0.5+) |

Today that is Chroma → pgvector. What comes next is in the [roadmap](#roadmap). Each new
database is one connector file, and [CONTRIBUTING.md](CONTRIBUTING.md) shows how to write
one.

## Install

vectorferry is not on PyPI yet. Install it from GitHub:

```bash
uv tool install git+https://github.com/piratedeepak/vectorferry        # or: pipx install git+https://github.com/piratedeepak/vectorferry
vf --help
```

It needs Python 3.11 or newer.

## Use

```bash
# See what's there and how each collection will land
vf inspect --from chroma://localhost:8000

# Copy (verifies at the end). Re-run the same command after a crash and it resumes.
vf copy --from chroma://localhost:8000 --to postgresql://user:pass@host:5432/db

# Just verify, e.g. in CI. Exits with 1 on any failure; writes a JSON report.
vf verify --from chroma://localhost:8000 --to postgresql://... --report verify.json

# Backup to portable Parquet, restore later (anywhere)
vf export --from chroma://localhost:8000 --out ./backup
vf import --from ./backup --to postgresql://...
```

Useful options: `-c/--collection` (repeatable), `--table-prefix` (default `vf_`),
`--table-map docs=my_docs`, `--pg-schema`, `--batch-size`, `--no-index`, `--restart`.
For Chroma 0.6+ use `--tenant` and `--database`; for auth, set the `VF_CHROMA_TOKEN`
environment variable.

## What lands in Postgres

One table per collection:

```sql
id text PRIMARY KEY, embedding vector(<dim>), document text, metadata jsonb, _vf_hash bigint
```

- **Similarity measure:** Chroma's `hnsw:space` picks the index and operator:
  - `cosine` → `vector_cosine_ops` / `<=>`
  - `l2` → `vector_l2_ops` / `<->`
  - `ip` → `vector_ip_ops` / `<#>`
- **Index settings** (M, ef_construction) are copied from Chroma, so search quality
  carries over. The table comment says which `SET hnsw.ef_search = N` gives your app the
  same quality.
- **More than 2000 dimensions:** indexed as `halfvec`. Over 4000: no index (exact
  search), with a warning.
- **Metadata** becomes `jsonb`, so `WHERE metadata->>'source' = 'faq'` just works.

## How verification works

| Check | Pass rule |
|---|---|
| Counts | equal |
| Checksums | every record's id, vector (float32), document and metadata re-hashed on **both** sides. Nothing is trusted from what was written. |
| Similarity measure | for sample queries, pgvector's *exact* top-k is re-scored with Chroma's measure. It must come back in order, and nothing Chroma returns may be closer. A cosine↔l2 mix-up fails immediately. |
| Index recall | pgvector's HNSW against its own exact search: ≥ `--min-recall` (0.95), or no worse than Chroma's own recall |

Why not just compare Chroma's results with pgvector's? Both are approximate, so the
comparison mixes their errors together. In testing, Chroma 0.4's defaults found only 81%
of the true l2 neighbours. The "source agreement" column shows that number for
information.

## Roadmap

Open an issue if you need one of these, or want to build it. Saying which database and
version you run helps decide the order.

- [ ] pgvector → Chroma, for moving back or for a second copy
- [ ] Chroma → Chroma, to get off 0.4 or 0.5 without a backup and restore
- [ ] Qdrant as a source and as a target
- [ ] `vf sync`: keep the target up to date while the source still takes writes (in review, [#1](https://github.com/piratedeepak/vectorferry/pull/1))
- [ ] A release on PyPI

## Contributing

Bug reports with the command you ran and the versions on both sides are the most useful
thing you can send. Code is welcome too: [CONTRIBUTING.md](CONTRIBUTING.md) has the set-up,
the test stack and a walk through writing a connector.

```bash
uv sync
uv run pytest                                  # unit tests
docker compose -f tests/compose.yml up -d      # Chroma 0.4 / 0.6 / 1.0 + pgvector
uv run pytest -m integration
```

Questions go in [Discussions](https://github.com/piratedeepak/vectorferry/discussions). Security problems go through the
[private report form](https://github.com/piratedeepak/vectorferry/security/advisories/new), see [SECURITY.md](SECURITY.md).

## License

Apache-2.0
