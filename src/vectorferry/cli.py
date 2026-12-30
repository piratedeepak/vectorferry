"""`vf`: the vectorferry command line."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from .connectors import open_sink, open_source
from .connectors.base import Sink, Source
from .core.model import CollectionSpec
from .engine.copy import copy_collection
from .engine.events import Event
from .engine.state import State
from .engine.sync import SyncReport, sync_collection
from .mapping import index_plan, table_name
from .snapshot import export_snapshot
from .verify import VerifyReport, verify_collection

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Move and sync data between vector databases, and prove it arrived intact.",
)
console = Console()

From = Annotated[
    str, typer.Option("--from", help="Source: chroma://host:port or a snapshot folder")
]
To = Annotated[str, typer.Option("--to", help="Target: postgresql://user:pass@host:port/db")]
Collections = Annotated[
    list[str] | None,
    typer.Option("--collection", "-c", help="Only these collections (repeatable). Default: all."),
]
Tenant = Annotated[str, typer.Option(help="Chroma tenant (0.6+/1.x)")]
Database = Annotated[str, typer.Option(help="Chroma database (0.6+/1.x)")]
PgSchema = Annotated[str, typer.Option(help="Postgres schema for the tables")]
Prefix = Annotated[str, typer.Option(help="Table name prefix")]
TableMap = Annotated[
    list[str] | None,
    typer.Option("--table-map", help="collection=table to name a table yourself (repeatable)"),
]
Layout = Annotated[
    str,
    typer.Option(
        help='"tables": one table and index per collection. '
        '"shared": one table for every collection, exact search, no vector index.'
    ),
]
Namespace = Annotated[
    str | None,
    typer.Option(help="Shared layout: the namespace to write under. Default: the database name."),
]
AllDatabases = Annotated[
    bool,
    typer.Option(
        "--all-databases",
        help="Every database of the Chroma tenant, each under its own namespace (shared layout).",
    ),
]
StripPrefix = Annotated[
    str,
    typer.Option(
        "--namespace-strip-prefix",
        help="Shared layout: drop this prefix from the database name to get the namespace.",
    ),
]


def _jobs(
    src: str,
    dst: str,
    *,
    tenant: str,
    database: str,
    layout: str = "tables",
    namespace: str | None = None,
    all_databases: bool = False,
    strip_prefix: str = "",
    if_absent: bool = False,
    **sink_kw,
) -> Iterator[tuple[Source, Sink]]:
    """One (source, sink) pair per database to work on. Each source is closed after use."""
    if layout not in ("tables", "shared"):
        raise typer.BadParameter(f'--layout is "tables" or "shared", got {layout!r}')
    if layout != "shared":
        if all_databases:
            raise typer.BadParameter(
                "--all-databases needs --layout shared: with one table per collection, "
                "two databases holding the same collection name would share a table"
            )
        if if_absent or namespace or strip_prefix:
            raise typer.BadParameter(
                "--if-absent, --namespace and --namespace-strip-prefix need --layout shared"
            )
        source = open_source(src, tenant=tenant, database=database)
        sink = open_sink(dst, **sink_kw)
        try:
            yield source, sink
        finally:
            source.close()
            sink.close()
        return
    if all_databases and namespace:
        raise typer.BadParameter("--namespace names one namespace; --all-databases makes many")
    databases = [database]
    if all_databases:
        probe = open_source(src, tenant=tenant, database=database)
        try:
            if not hasattr(probe, "list_databases"):
                raise typer.BadParameter("--all-databases needs a chroma:// source")
            databases = probe.list_databases()
        finally:
            probe.close()
    namespaces = {db: namespace or db.removeprefix(strip_prefix) for db in databases}
    _check_namespaces(namespaces)
    sink = None
    try:
        for db, ns in namespaces.items():
            sink = (
                sink.with_namespace(ns)
                if sink
                else open_sink(dst, layout="shared", namespace=ns, if_absent=if_absent)
            )
            source = open_source(src, tenant=tenant, database=db)
            try:
                yield source, sink
            finally:
                source.close()
    finally:
        if sink:
            sink.close()


def _check_namespaces(namespaces: dict[str, str]) -> None:
    """Two databases under one namespace would merge their collections, and every sync of
    one would delete the other's records as extras."""
    empty = [db for db, ns in namespaces.items() if not ns]
    if empty:
        raise typer.BadParameter(f"database {empty[0]!r} would get an empty namespace")
    by_namespace: dict[str, list[str]] = {}
    for db, ns in namespaces.items():
        by_namespace.setdefault(ns, []).append(db)
    for ns, dbs in by_namespace.items():
        if len(dbs) > 1:
            raise typer.BadParameter(
                f"databases {', '.join(map(repr, dbs))} would all be written under the "
                f"namespace {ns!r}"
            )


def _table_map(items: list[str] | None) -> dict[str, str]:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter(f"--table-map expects collection=table, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _select(source: Source, only: list[str] | None) -> list[CollectionSpec]:
    specs = source.list_collections()
    if only:
        names = {s.name for s in specs}
        unknown = [c for c in only if c not in names]
        if unknown:
            raise typer.BadParameter(f"no such collection(s): {', '.join(unknown)}")
        specs = [s for s in specs if s.name in only]
    return specs


@contextmanager
def _progress(hide_done: bool = False):
    with Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    ) as p:
        tasks: dict[str, int] = {}

        def emit(e: Event) -> None:
            if e.collection not in tasks:
                tasks[e.collection] = p.add_task(e.collection, total=e.total)
            t = tasks[e.collection]
            p.update(t, completed=e.done, total=e.total)
            if hide_done and e.kind == "collection_done":
                # Thousands of finished bars would bury the ones still moving.
                p.update(t, visible=False)
            if e.kind in ("retry", "warning", "error") and e.message:
                p.console.print(f"[yellow]{e.collection}: {e.message}")

        yield emit


@app.command()
def inspect(
    src: From,
    tenant: Tenant = "default_tenant",
    database: Database = "default_database",
    table_prefix: Prefix = "vf_",
) -> None:
    """List the source's collections and how each would land in pgvector."""
    source = open_source(src, tenant=tenant, database=database)
    t = Table(
        title=f"{source.uri}" + (f"  (Chroma API {source.api})" if hasattr(source, "api") else "")
    )
    for col in ("collection", "records", "dims", "metric", "→ table", "→ index", "notes"):
        t.add_column(col)
    for s in source.list_collections():
        plan = index_plan(s)
        t.add_row(
            s.name,
            str(s.count),
            str(s.dim),
            s.metric.value,
            table_name(s.name, table_prefix),
            plan.opclass or "none",
            plan.warning or "",
        )
    console.print(t)


@app.command()
def copy(
    src: From,
    dst: To,
    collection: Collections = None,
    batch_size: Annotated[int, typer.Option(min=1)] = 500,
    state: Annotated[Path, typer.Option(help="Resume state file")] = Path(".vectorferry/state.db"),
    restart: Annotated[bool, typer.Option(help="Ignore saved progress and start over")] = False,
    no_index: Annotated[bool, typer.Option(help="Don't build the HNSW index")] = False,
    verify: Annotated[bool, typer.Option(help="Run `vf verify` after copying")] = True,
    tenant: Tenant = "default_tenant",
    database: Database = "default_database",
    pg_schema: PgSchema = "public",
    table_prefix: Prefix = "vf_",
    table_map: TableMap = None,
    layout: Layout = "tables",
    namespace: Namespace = None,
    all_databases: AllDatabases = False,
    namespace_strip_prefix: StripPrefix = "",
    if_absent: Annotated[
        bool,
        typer.Option(
            "--if-absent",
            help="Shared layout: never overwrite a record the target already has. Use it "
            "when an application is writing to the target while the copy runs.",
        ),
    ] = False,
) -> None:
    """Copy collections from the source into pgvector. Safe to re-run: it resumes."""
    st = State(state)
    failed = False
    for source, sink in _jobs(
        src,
        dst,
        tenant=tenant,
        database=database,
        layout=layout,
        namespace=namespace,
        all_databases=all_databases,
        strip_prefix=namespace_strip_prefix,
        if_absent=if_absent,
        schema=pg_schema,
        table_prefix=table_prefix,
        table_map=_table_map(table_map),
        no_index=no_index,
    ):
        specs = _select(source, collection)
        if layout == "tables":
            for s in specs:
                if w := index_plan(s, no_index=no_index).warning:
                    console.print(f"[yellow]{s.name}: {w}")
        with _progress(hide_done=all_databases) as emit:
            for s in specs:
                copy_collection(
                    source, sink, s, st, batch_size=batch_size, restart=restart, emit=emit
                )
        console.print(f"[green]copied {len(specs)} collection(s) of {source.uri} into {sink.uri}")
        if verify:
            failed |= not _verify(
                source,
                sink,
                specs,
                batch_size=batch_size,
                sample=100,
                k=10,
                min_recall=0.95,
                checksums=True,
                report=None,
                hide_done=all_databases,
            )
    if failed:
        raise typer.Exit(1)


def _verify(
    source, sink, specs, *, batch_size, sample, k, min_recall, checksums, report, hide_done=False
) -> bool:
    """Print the result table and return whether every collection passed."""
    reports: list[VerifyReport] = []
    with _progress(hide_done) as emit:
        for s in specs:
            reports.append(
                verify_collection(
                    source,
                    sink,
                    s,
                    batch_size=batch_size,
                    sample=sample,
                    k=k,
                    min_recall=min_recall,
                    checksums=checksums,
                    emit=emit,
                )
            )
    t = Table(
        title="verify",
        caption="source agreement = how often the source's own ANN "
        "found the true neighbours (info only, not a migration check)",
    )
    for col in (
        "collection",
        "counts",
        "checksums",
        "similarity measure",
        f"index recall@{k}",
        "source agreement",
        "result",
    ):
        t.add_column(col)
    for r in reports:
        counts = (
            f"{r.source_count} = {r.sink_count}"
            if r.counts_ok
            else f"[red]{r.source_count} ≠ {r.sink_count}"
        )
        sums = (
            "skipped"
            if not checksums
            else (
                f"{r.checked} ok"
                if r.checksums_ok
                else f"[red]{r.missing_total} missing, {r.mismatched_total} different"
            )
        )
        if r.index_recall is None:
            measure = rec = agree = "—"
        else:
            measure = (
                f"ok ({r.queries} queries)"
                if r.metric_ok
                else f"[red]{r.metric_violations}/{r.queries} queries disagree"
            )
            rec = f"{r.index_recall:.3f}" if r.recall_ok else f"[red]{r.index_recall:.3f}"
            agree = f"[dim]{r.source_agreement:.3f}"
        if hide_done and r.ok:
            continue
        t.add_row(
            r.collection, counts, sums, measure, rec, agree, "[green]OK" if r.ok else "[red]FAILED"
        )
    if t.row_count:
        console.print(t)
    passed = sum(r.ok for r in reports)
    console.print(f"verify {source.uri}: {passed} of {len(reports)} collection(s) OK")
    if report is not None:
        report.extend(
            {"source": source.uri, **row}
            for row in (
                [
                    {
                        "collection": r.collection,
                        "ok": r.ok,
                        "source_count": r.source_count,
                        "sink_count": r.sink_count,
                        "checked": r.checked,
                        "missing_total": r.missing_total,
                        "mismatched_total": r.mismatched_total,
                        "missing": r.missing,
                        "mismatched": r.mismatched,
                        "queries": r.queries,
                        "metric_violations": r.metric_violations,
                        "index_recall": r.index_recall,
                        "min_recall": r.min_recall,
                        "source_agreement": r.source_agreement,
                    }
                    for r in reports
                ]
            )
        )
    return passed == len(reports)


def _write_report(path: Path | None, rows: list[dict]) -> None:
    """One file for the whole run, also when the run covers many databases."""
    if path:
        path.write_text(json.dumps(rows, indent=2))
        console.print(f"report written to {path}")


@app.command()
def verify(
    src: From,
    dst: To,
    collection: Collections = None,
    sample: Annotated[int, typer.Option(help="Number of sample searches")] = 100,
    k: Annotated[int, typer.Option(help="Neighbours compared per search")] = 10,
    min_recall: Annotated[
        float, typer.Option(help="Fail if the target's index recall@k (vs exact) is below this")
    ] = 0.95,
    checksums: Annotated[bool, typer.Option(help="Compare every record's checksum")] = True,
    batch_size: Annotated[int, typer.Option(min=1)] = 500,
    report: Annotated[Path | None, typer.Option(help="Also write a JSON report here")] = None,
    tenant: Tenant = "default_tenant",
    database: Database = "default_database",
    pg_schema: PgSchema = "public",
    table_prefix: Prefix = "vf_",
    table_map: TableMap = None,
    layout: Layout = "tables",
    namespace: Namespace = None,
    all_databases: AllDatabases = False,
    namespace_strip_prefix: StripPrefix = "",
) -> None:
    """Prove the target matches the source: counts, checksums, search results. Exit 1 if not."""
    rows: list[dict] = []
    failed = False
    for source, sink in _jobs(
        src,
        dst,
        tenant=tenant,
        database=database,
        layout=layout,
        namespace=namespace,
        all_databases=all_databases,
        strip_prefix=namespace_strip_prefix,
        schema=pg_schema,
        table_prefix=table_prefix,
        table_map=_table_map(table_map),
    ):
        failed |= not _verify(
            source,
            sink,
            _select(source, collection),
            batch_size=batch_size,
            sample=sample,
            k=k,
            min_recall=min_recall,
            checksums=checksums,
            report=rows,
            hide_done=all_databases,
        )
    _write_report(report, rows)
    if failed:
        raise typer.Exit(1)


@app.command()
def sync(
    src: From,
    dst: To,
    collection: Collections = None,
    passes: Annotated[
        int, typer.Option(min=1, help="Passes to run. The exit code is about the last one.")
    ] = 1,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report the differences, change nothing")
    ] = False,
    batch_size: Annotated[int, typer.Option(min=1)] = 500,
    report: Annotated[Path | None, typer.Option(help="Also write a JSON report here")] = None,
    tenant: Tenant = "default_tenant",
    database: Database = "default_database",
    pg_schema: PgSchema = "public",
    table_prefix: Prefix = "vf_",
    table_map: TableMap = None,
    layout: Layout = "tables",
    namespace: Namespace = None,
    all_databases: AllDatabases = False,
    namespace_strip_prefix: StripPrefix = "",
) -> None:
    """Make the target equal to the source again: write what is missing or different, delete
    what the source no longer has. Safe while the source takes writes. Exit 1 if the last
    pass still found differences."""
    rows: list[dict] = []
    last: list[tuple[str, SyncReport]] = []
    orphans: list[str] = []
    for n in range(1, passes + 1):
        last, orphans = [], []
        for source, sink in _jobs(
            src,
            dst,
            tenant=tenant,
            database=database,
            layout=layout,
            namespace=namespace,
            all_databases=all_databases,
            strip_prefix=namespace_strip_prefix,
            schema=pg_schema,
            table_prefix=table_prefix,
            table_map=_table_map(table_map),
        ):
            specs = _select(source, collection)
            reports = []
            with _progress(hide_done=all_databases) as emit:
                for s in specs:
                    reports.append(
                        sync_collection(
                            source, sink, s, batch_size=batch_size, repair=not dry_run, emit=emit
                        )
                    )
            if hasattr(sink, "status") and not collection:
                # Dropped in the source, still in the target. Reported, never deleted here.
                names = {s.name for s in specs}
                orphans += [
                    f"{c.namespace}/{c.name}"
                    for c in sink.status(sink.namespace)
                    if c.name not in names
                ]
            rows.extend(
                {"source": source.uri, **row}
                for row in (
                    [
                        {
                            "pass": n,
                            "collection": r.collection,
                            "clean": r.clean,
                            "source_count": r.source_count,
                            "sink_count": r.sink_count,
                            "checked": r.checked,
                            "missing": r.missing,
                            "different": r.different,
                            "extra": r.extra,
                            "repaired": r.repaired,
                            "deleted": r.deleted,
                            "busy": r.busy,
                            "ids": r.ids,
                        }
                        for r in reports
                    ]
                )
            )
            last += [(source.uri, r) for r in reports]
        _sync_table(n, passes, last, orphans, dry_run)
    _write_report(report, rows)
    if orphans or not all(r.clean for _, r in last):
        raise typer.Exit(1)


def _sync_table(n: int, passes: int, rows, orphans: list[str], dry_run: bool) -> None:
    t = Table(title=f"sync pass {n} of {passes}" + (" (dry run)" if dry_run else ""))
    for col in ("source", "collection", "records", "missing", "different", "extra", "result"):
        t.add_column(col)
    for uri, r in rows:
        if r.clean:
            continue
        result = f"[yellow]{r.repaired} written, {r.deleted} deleted"
        if dry_run:
            result = "[yellow]found"
        if r.busy:
            result = f"[red]{r.busy} page(s) kept changing"
        t.add_row(
            uri,
            r.collection,
            str(r.checked),
            str(r.missing),
            str(r.different),
            str(r.extra),
            result,
        )
    if t.row_count:
        console.print(t)
    for name in orphans:
        console.print(f"[red]only in the target, dropped in the source: {name}")
    clean = sum(r.clean for _, r in rows)
    console.print(f"pass {n}: {clean} of {len(rows)} collection(s) clean")


@app.command()
def status(
    dst: To,
    namespace: Namespace = None,
    need: Annotated[int, typer.Option(help="Clean sync passes in a row that count as moved")] = 2,
    all_rows: Annotated[
        bool, typer.Option("--all", help="List every collection, not only the unfinished ones")
    ] = False,
) -> None:
    """Shared layout: where each collection's copy is. Exit 1 until every one is moved."""
    sink = open_sink(dst, layout="shared")
    rows = sink.status(namespace)
    t = Table(title=f"{sink.uri}")
    for col in ("namespace", "collection", "source", "target", "copied", "last diff", "clean"):
        t.add_column(col)
    moved = 0
    for c in rows:
        done = c.copied and c.clean_passes >= need and not c.dirty
        moved += done
        if done and not all_rows:
            continue
        t.add_row(
            c.namespace,
            c.name,
            "-" if c.records_source is None else str(c.records_source),
            "-" if c.records_sink is None else str(c.records_sink),
            "yes" if c.copied else "[yellow]no",
            "-" if c.last_pass_diff is None else str(c.last_pass_diff),
            f"{c.clean_passes}/{need}" + (" [yellow]dirty" if c.dirty else ""),
        )
    if t.row_count:
        console.print(t)
    console.print(f"{moved} of {len(rows)} collection(s) moved")
    if moved != len(rows):
        raise typer.Exit(1)


@app.command()
def export(
    src: From,
    out: Annotated[Path, typer.Option("--out", help="Empty folder to write the snapshot to")],
    collection: Collections = None,
    batch_size: Annotated[int, typer.Option(min=1)] = 500,
    tenant: Tenant = "default_tenant",
    database: Database = "default_database",
) -> None:
    """Write collections to a portable Parquet snapshot (a backup you can keep anywhere)."""
    source = open_source(src, tenant=tenant, database=database)
    with _progress() as emit:
        path = export_snapshot(
            source, out, _select(source, collection), batch_size=batch_size, emit=emit
        )
    console.print(f"[green]snapshot written to {path}")


@app.command("import")
def import_(
    snapshot: Annotated[Path, typer.Option("--from", help="Snapshot folder from `vf export`")],
    dst: To,
    collection: Collections = None,
    batch_size: Annotated[int, typer.Option(min=1)] = 500,
    state: Annotated[Path, typer.Option(help="Resume state file")] = Path(".vectorferry/state.db"),
    restart: bool = False,
    no_index: bool = False,
    pg_schema: PgSchema = "public",
    table_prefix: Prefix = "vf_",
    table_map: TableMap = None,
) -> None:
    """Load a snapshot into pgvector (same as `copy --from <snapshot>`)."""
    copy(
        src=f"snapshot://{snapshot.resolve()}",
        dst=dst,
        collection=collection,
        batch_size=batch_size,
        state=state,
        restart=restart,
        no_index=no_index,
        verify=True,
        tenant="default_tenant",
        database="default_database",
        pg_schema=pg_schema,
        table_prefix=table_prefix,
        table_map=table_map,
    )


if __name__ == "__main__":
    app()
