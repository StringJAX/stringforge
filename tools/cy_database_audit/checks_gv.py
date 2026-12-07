r"""
Checks of the Gopakumar–Vafa (GV) invariants in ``tdf``, ``cicy`` and ``kklt``.

``float64`` represents every integer only up to :math:`2^{53}`; above it, only multiples of a power of two. A GV
invariant stored as a double above :math:`2^{53}` may therefore be rounded.

- ``gv.encoding``: the Arrow types of ``gv_invariants`` and ``grading_vector`` in every GV file.
- ``gv.values``: values above :math:`2^{53}` per sub-dataset (all files, or the first file of each bucket with
  ``--gv-scan sample``). For ``kklt``'s decimal strings: whether each is a decimal integer, and how many of those above
  :math:`2^{53}` carry the float signature (:func:`.references.float_signature`).
- ``gv.quintic``: the quintic's stored :math:`n_1, \dots, n_{10}` against the mirror-symmetry reference.
"""

from __future__ import annotations

import collections
import math

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .core import TWO_53, Outcome, Skip, check
from .references import float_signature, quintic_gv

SUBS = {"tdf": "tdf/gv/h11_*/*.parquet", "cicy": "cicy/gv/*.parquet", "kklt": "kklt/gv/h11_*/*.parquet"}


@check("gv.encoding", "GV: Arrow types of the invariants and the grading vector, in every GV file")
def gv_encoding(ctx) -> Outcome:
    out = Outcome()
    types = {}
    floats = {}
    for sub, pat in SUBS.items():
        rels = ctx.data.rel_paths(pat)
        if not rels:
            continue
        c: collections.Counter = collections.Counter()
        for rel in rels:
            s = ctx.data.schema(rel)
            c[tuple(f"{n}:{s.field(n).type}" for n in ("gv_invariants", "grading_vector") if n in s.names)] += 1
        types[sub] = {" | ".join(k): v for k, v in c.items()}
        inv = {k.split(" | ")[0] for k in types[sub]}
        if any("double" in t or "float" in t for t in inv):
            floats[sub] = sorted(inv)
    if not types:
        raise Skip("no GV files in any local root")
    out.facts["types"] = types
    if floats:
        out.issues["gv_stored_as_float"] = floats
    return out


def _bucket_firsts(rels: list[str]) -> list[str]:
    seen, out = set(), []
    for r in rels:
        b = r.rsplit("/", 1)[0]
        if b not in seen:
            seen.add(b)
            out.append(r)
    return out


@check("gv.values", "GV: values above 2^53 (float columns), and kklt's strings (decimal integers; float signature)")
def gv_values(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    sample = ctx.settings.gv_scan == "sample"
    f["scan"] = ctx.settings.gv_scan
    over, not_int = {}, {}
    for sub in ("tdf", "cicy", "kklt"):
        rels = ctx.data.rel_paths(SUBS[sub])
        if not rels:
            continue
        if sample and sub != "cicy":
            rels = _bucket_firsts(rels)
        acc = {"files": len(rels), "values": 0, "above_2_53": 0}
        per_bucket: dict[str, int] = {}
        kinds = set()
        mx = 0.0
        for rel in rels:
            col = pc.list_flatten(ctx.data.table(rel, ["gv_invariants"]).column("gv_invariants"))
            acc["values"] += len(col)
            before = acc["above_2_53"]
            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                kinds.add("decimal string")
                ok = pc.match_substring_regex(col, r"^-?[0-9]+$")
                acc["not_decimal_integer"] = acc.get("not_decimal_integer", 0) + int(
                    pc.sum(pc.invert(ok)).as_py() or 0)
                long = pc.filter(col, pc.greater_equal(pc.utf8_length(col), 16))
                for s in long.to_pylist():
                    if s is None or not s.lstrip("-").isdigit():
                        continue
                    v = abs(int(s))
                    if v > TWO_53:
                        acc["above_2_53"] += 1
                        acc["above_2_53_with_float_signature"] = acc.get("above_2_53_with_float_signature", 0) + \
                            float_signature(v)
                        acc["max_digits"] = max(acc.get("max_digits", 0), len(str(v)))
            else:
                kinds.add(str(col.type))
                v = col.to_numpy(zero_copy_only=False).astype(np.float64)
                if v.size:
                    a = np.abs(v)
                    acc["above_2_53"] += int((a > TWO_53).sum())
                    mx = max(mx, float(a.max()))
                if mx > 0:
                    acc["max_abs_log10"] = round(math.log10(mx), 3)
            if acc["above_2_53"] > before:
                b = rel.rsplit("/", 2)[-2] if sub != "cicy" else "gv"
                per_bucket[b] = per_bucket.get(b, 0) + acc["above_2_53"] - before
        acc["encodings"] = sorted(kinds)
        acc["above_2_53_per_bucket"] = dict(sorted(per_bucket.items()))
        f[sub] = acc
        if acc["above_2_53"] and kinds - {"decimal string"}:
            over[sub] = acc["above_2_53"]
        if acc.get("not_decimal_integer"):
            not_int[sub] = acc["not_decimal_integer"]
    if over:
        iss["values_above_2_53_in_float"] = over
    if not_int:
        iss["gv_not_decimal_integer"] = not_int
    if not (set(f) - {"scan"}):
        raise Skip("no GV files in any local root")
    return out


@check("gv.quintic", "GV: the quintic's stored n_1..n_10 against mirror symmetry")
def gv_quintic(ctx) -> Outcome:
    out = Outcome()
    cat = ctx.data.frame("cicy/catalog.parquet", ["cicy_id", "gv_shard_id", "gv_row_index"])
    q = cat[cat.cicy_id == 7890]
    if q.empty or q.gv_shard_id.isna().all():
        raise Skip("the quintic (cicy_id 7890) has no GV pointer")
    rel = f"cicy/gv/data-{int(q.gv_shard_id.iloc[0]):05d}.parquet"
    t = ctx.data.frame(rel, ["cicy_id", "gv_charges", "gv_invariants"])
    t = t[t.cicy_id == 7890]
    if t.empty:
        raise Skip("the quintic's GV row is missing")
    row = t.iloc[0]
    stored = {int(c[0]): v for c, v in zip(row.gv_charges, row.gv_invariants) if len(c) == 1}
    ref = quintic_gv(10)
    per = {}
    inexact = []
    for d_, nd in ref.items():
        exact = int(nd)
        s = stored.get(d_)
        if s is None:
            per[d_] = {"stored": None}
            inexact.append(d_)
            continue
        if isinstance(s, str):
            st = int(s) if s.lstrip("-").isdigit() else s
        elif isinstance(s, float):
            st = int(s) if s.is_integer() else s
        else:
            st = s
        ok = st == exact
        per[d_] = {"exact": bool(ok), "stored_equals_float64_of_exact": float(exact) == float(s)}
        if not ok:
            inexact.append(d_)
    out.facts["degrees_stored"] = len(stored)
    out.facts["n_d"] = per
    if inexact:
        out.issues["quintic_rounded"] = {"degrees": inexact}
    return out

