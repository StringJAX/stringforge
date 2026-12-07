r"""
Mutants: deliberate, in-memory corruptions of what the data layer returns. Each names the checks it must turn to
``FAIL``; ``--self-test`` runs every mutant and verifies that. A mutant never writes to disk.

A mutant that targets "the first file" of a split resolves that file in :meth:`Mutant.setup`, so the same mutant
works on the published data and on the small synthetic dataset of the test suite.
"""

from __future__ import annotations

import fnmatch
import json
import re
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc


class Mutant:
    r"""Base class: every hook returns its input unchanged."""

    name = ""
    targets: tuple[str, ...] = ()
    description = ""

    def setup(self, ctx: Any) -> None:
        r"""Resolve concrete targets (for example the first file of a split) before the run."""

    def rel_paths(self, pattern: str, paths: list[str]) -> list[str]:
        return paths

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        return t

    def schema(self, rel: str, s: pa.Schema) -> pa.Schema:
        return s

    def num_rows(self, rel: str, n: int) -> int:
        return n

    def text(self, rel: str, s: str) -> str:
        return s

    def sha256(self, rel: str, h: str) -> str:
        return h

    def hub_tree(self, tree: list[dict]) -> list[dict]:
        return tree

    def hub_text(self, path: str, s: str) -> str:
        return s


def _first(ctx: Any, pattern: str) -> str | None:
    paths = ctx.data.rel_paths(pattern)
    return paths[0] if paths else None


def _set(t: pa.Table, name: str, values: list) -> pa.Table:
    i = t.schema.get_field_index(name)
    return t.set_column(i, t.schema.field(i), pa.array(values, type=t.schema.field(i).type))


class TdfKsIdShift(Mutant):
    name = "tdf_ks_id_shift"
    targets = ("tdf.ks_id",)
    description = "TDF's ks_id + 1 for every polytope at the lowest h11 present in tdf/polytope (a shifted ks_id)"

    def setup(self, ctx: Any) -> None:
        import pandas as pd

        rels = ctx.data.rel_paths("tdf/polytope/*.parquet")
        h = pd.concat([pd.read_parquet(ctx.data.require(r), columns=["h11"]) for r in rels]).h11
        self.h11 = int(h.min())

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if fnmatch.fnmatch(rel, "tdf/polytope/*.parquet") and "ks_id" in t.column_names and "h11" in t.column_names:
            h = t.column("h11").to_pylist()
            k = t.column("ks_id").to_pylist()
            return _set(t, "ks_id", [x + 1 if hh == self.h11 else x for x, hh in zip(k, h)])
        return t


class TdfDuplicateKey(Mutant):
    name = "tdf_duplicate_key"
    targets = ("tdf.catalogue",)
    description = "one row of tdf/catalog.parquet duplicated (a duplicated key)"

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel == "tdf/catalog.parquet" and t.num_rows:
            return pa.concat_tables([t, t.slice(0, 1)])
        return t


class GvFloatAbove253(Mutant):
    name = "gv_float_above_2_53"
    targets = ("gv.values",)
    description = ("one GV invariant replaced by a float64 above 2^53 (2.0**60, or its decimal string in a string "
                   "column) in the first tdf and the first kklt gv file")

    def setup(self, ctx: Any) -> None:
        self.tdf = _first(ctx, "tdf/gv/h11_*/*.parquet")
        self.kklt = _first(ctx, "kklt/gv/h11_*/*.parquet")

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel not in (self.tdf, self.kklt) or "gv_invariants" not in t.column_names or not t.num_rows:
            return t
        rows = t.column("gv_invariants").to_pylist()
        first = rows[0] or []
        if not first:
            return t
        vt = t.schema.field("gv_invariants").type.value_type
        new = str(int(2.0**60)) if pa.types.is_string(vt) or pa.types.is_large_string(vt) else 2.0**60
        rows[0] = [new] + list(first[1:])
        return _set(t, "gv_invariants", rows)


class NarrowedGlob(Mutant):
    name = "narrowed_glob"
    targets = ("hub.configs",)
    description = "every configs path pattern h11_* narrowed to h11_1* (a narrowed glob)"

    def hub_text(self, path: str, s: str) -> str:
        if path.endswith("README.md"):
            return re.sub(r"(path:\s*\S*?)h11_\*", r"\1h11_1*", s)
        return s


class HubExtraDsStore(Mutant):
    name = "hub_extra_ds_store"
    targets = ("hub.inventory",)
    description = "a cicy/.DS_Store added to the Hub listing"

    def hub_tree(self, tree: list[dict]) -> list[dict]:
        return tree + [{"path": "cicy/.DS_Store", "size": 6148, "lfs_sha256": None, "blob_id": "0" * 40}]


class LocalFileAltered(Mutant):
    name = "local_file_altered"
    targets = ("hub.local_copy",)
    description = "the sha256 of the local tdf/catalog.parquet altered"

    def sha256(self, rel: str, h: str) -> str:
        return ("0" * 64) if rel == "tdf/catalog.parquet" else h


class CardColumnAdded(Mutant):
    name = "card_column_added"
    targets = ("hub.cards",)
    description = "a column added to the schema of tdf/catalog.parquet"

    def schema(self, rel: str, s: pa.Schema) -> pa.Schema:
        if rel == "tdf/catalog.parquet":
            return s.append(pa.field("audit_mutant_column", pa.int64()))
        return s


class ChangelogRemoved(Mutant):
    name = "schema_changelog_removed"
    targets = ("meta.schema_json",)
    description = "the changelog removed from toric/schema.json"

    def _strip(self, s: str) -> str:
        d = json.loads(s)
        d.pop("changelog", None)
        return json.dumps(d)

    def hub_text(self, path: str, s: str) -> str:
        return self._strip(s) if path == "toric/schema.json" else s

    def text(self, rel: str, s: str) -> str:
        return self._strip(s) if rel == "toric/schema.json" else s


class TdfKappaAltered(Mutant):
    name = "tdf_kappa_altered"
    targets = ("tdf.equivalence",)
    description = "kappa of the first model of the first tdf lcs_data file at h11 = 3 altered (one value + 1)"

    def setup(self, ctx: Any) -> None:
        self.rel = _first(ctx, "tdf/lcs_data/h11_3/*.parquet")

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel != self.rel or "intnums_coo_v" not in t.column_names or not t.num_rows:
            return t
        v = t.column("intnums_coo_v").to_pylist()
        v[0] = [v[0][0] + 1] + list(v[0][1:])
        return _set(t, "intnums_coo_v", v)


class TdfRowCopied(Mutant):
    name = "tdf_row_copied"
    targets = ("tdf.repeats",)
    description = "the first row of the first tdf lcs_data file at h11 = 3 copied, with a new triang_id"

    def setup(self, ctx: Any) -> None:
        self.rel = _first(ctx, "tdf/lcs_data/h11_3/*.parquet")

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel != self.rel or "triang_id" not in t.column_names or not t.num_rows:
            return t
        row = t.slice(0, 1)
        new = int(pc.max(t.column("triang_id")).as_py()) + 10**6
        row = _set(row, "triang_id", [new])
        return pa.concat_tables([t, row])


class KkltLinkBroken(Mutant):
    name = "kklt_link_broken"
    targets = ("kklt.links",)
    description = "the first KKLT conifold row linked to a TDF conifold that does not exist"

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel == "kklt/conifold_catalog.parquet" and "tdf_conifold_id" in t.column_names and t.num_rows:
            v = t.column("tdf_conifold_id").to_pylist()
            v[0] = 10**6
            return _set(t, "tdf_conifold_id", v)
        return t


class KkltConifoldDropped(Mutant):
    name = "kklt_conifold_dropped"
    targets = ("kklt.fingerprint",)
    description = "the first row of tdf/conifold_catalog.parquet dropped (the fingerprint must change)"

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel == "tdf/conifold_catalog.parquet" and t.num_rows:
            return t.slice(1)
        return t


class CicyQuinticSwapped(Mutant):
    name = "cicy_quintic_swapped"
    targets = ("cicy.conventions",)
    description = "the quintic's stored h11 and h12 swapped in cicy/catalog.parquet"

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel != "cicy/catalog.parquet" or "cicy_id" not in t.column_names:
            return t
        ids = t.column("cicy_id").to_pylist()
        h11, h12 = t.column("h11").to_pylist(), t.column("h12").to_pylist()
        for i, c in enumerate(ids):
            if c == 7890:
                h11[i], h12[i] = h12[i], h11[i]
        return _set(_set(t, "h11", h11), "h12", h12)


class QuinticGvAltered(Mutant):
    name = "quintic_gv_altered"
    targets = ("gv.quintic",)
    description = "the quintic's stored n_1 + 1"

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if not fnmatch.fnmatch(rel, "cicy/gv/*.parquet") or "cicy_id" not in t.column_names \
                or "gv_invariants" not in t.column_names:
            return t
        ids = t.column("cicy_id").to_pylist()
        if 7890 not in ids:
            return t
        inv = t.column("gv_invariants").to_pylist()
        ch = t.column("gv_charges").to_pylist() if "gv_charges" in t.column_names else None
        for i, c in enumerate(ids):
            if c == 7890 and inv[i]:
                j = next((j for j, q in enumerate(ch[i]) if list(q) == [1]), 0) if ch else 0
                inv[i] = list(inv[i])
                inv[i][j] = inv[i][j] + 1
        return _set(t, "gv_invariants", inv)


def _lowest_bucket(ctx: Any, split: str, need_map: bool = False) -> int | None:
    for h in range(1, 13):
        if need_map and (ctx.settings.ks_id_map is None or not (ctx.settings.ks_id_map / f"h11_{h}.parquet").is_file()):
            continue
        if ctx.data.rel_paths(f"toric/{split}/h11_{h}/**/data-*.parquet"):
            return h
    return None


class ToricPartRowDropped(Mutant):
    name = "toric_part_row_dropped"
    targets = ("toric.manifest",)
    description = "one row fewer in the footer of the first toric polytope part of the lowest bucket"

    def setup(self, ctx: Any) -> None:
        h = _lowest_bucket(ctx, "polytope")
        self.rel = _first(ctx, f"toric/polytope/h11_{h}/**/data-*.parquet") if h else None

    def num_rows(self, rel: str, n: int) -> int:
        return n - 1 if rel == self.rel else n


class ToricDuplicateRow(Mutant):
    name = "toric_duplicate_row"
    targets = ("toric.keys",)
    description = "the last row of the first toric frst/catalog part at h11 = 3 duplicated"

    def setup(self, ctx: Any) -> None:
        self.rel = _first(ctx, "toric/frst/catalog/h11_3/**/data-*.parquet")

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel == self.rel and t.num_rows:
            return pa.concat_tables([t, t.slice(t.num_rows - 1, 1)])
        return t


class ToricKsIdShift(Mutant):
    name = "toric_ks_id_shift"
    targets = ("toric.ks_id",)
    description = "ks_id + 1 for the first polytope of the lowest toric bucket that ks_id_map covers"

    def setup(self, ctx: Any) -> None:
        h = _lowest_bucket(ctx, "polytope", need_map=True)
        self.rel = _first(ctx, f"toric/polytope/h11_{h}/**/data-*.parquet") if h else None

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel == self.rel and "ks_id" in t.column_names and t.num_rows:
            k = t.column("ks_id").to_pylist()
            k[0] += 1
            return _set(t, "ks_id", k)
        return t


class ToricHashAltered(Mutant):
    name = "toric_hash_altered"
    targets = ("toric.hash",)
    description = "polytope_hash of every polytope in the toric polytope parts at h11 = 3 altered"

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if fnmatch.fnmatch(rel, "toric/polytope/h11_3/*") and "polytope_hash" in t.column_names:
            return _set(t, "polytope_hash", ["0" * 64] * t.num_rows)
        return t


class ToricClassCountPlusOne(Mutant):
    name = "toric_class_count_plus_one"
    targets = ("toric.class_counts",)
    description = "n_frst_classes + 1 for the first polytope of the first toric polytope_catalog part at h11 = 3"

    def setup(self, ctx: Any) -> None:
        self.rel = _first(ctx, "toric/polytope_catalog/h11_3/**/data-*.parquet")

    def table(self, rel: str, t: pa.Table) -> pa.Table:
        if rel == self.rel and "n_frst_classes" in t.column_names and t.num_rows:
            v = t.column("n_frst_classes").to_pylist()
            v[0] += 1
            return _set(t, "n_frst_classes", v)
        return t


MUTANTS: dict[str, type[Mutant]] = {
    m.name: m
    for m in (TdfKsIdShift, TdfDuplicateKey, GvFloatAbove253, NarrowedGlob, HubExtraDsStore, LocalFileAltered,
              CardColumnAdded, ChangelogRemoved, TdfKappaAltered, TdfRowCopied, KkltLinkBroken, KkltConifoldDropped,
              CicyQuinticSwapped, QuinticGvAltered, ToricPartRowDropped, ToricDuplicateRow, ToricKsIdShift,
              ToricHashAltered, ToricClassCountPlusOne)
}
