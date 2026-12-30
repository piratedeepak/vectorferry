# Changelog

Notable changes, newest first. Versions follow [semantic versioning](https://semver.org/).

## Unreleased

- `--layout shared`: every collection in one partitioned table with exact search and no
  vector index, for many small collections. `--all-databases` copies every database of a
  Chroma tenant, each under its own namespace.
- `vf sync`: brings the target back in line with a source that still takes writes, and
  counts clean passes per collection. `vf status` shows which collections are moved.
- `vf copy --if-absent`: never overwrites a record the target already has.
- Records are compared by a content checksum plus the vector by value, to three float32
  steps. Chroma returns cosine vectors up to one step off what was written.
- A scan notices when records deleted in Chroma moved its pages, and reads the collection
  again. Before, such a scan could skip a record.
- `VF_CHROMA_TOKEN_HEADER=X-Chroma-Token` for servers that expect that header.
- Floats in metadata that Python prints with an exponent (1e16 and above) keep their type
  in jsonb.
- `vf copy`: Chroma (0.4 to 1.x, over HTTP) to Postgres with pgvector. Resumes after a crash.
- `vf verify`: counts, a checksum of every record, the similarity measure and index recall.
- `vf export` and `vf import`: Parquet snapshots.
- `vf inspect`: what the source holds and how each collection would land.
