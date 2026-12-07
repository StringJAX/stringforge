r"""
Checks of the ``tdf`` sub-dataset (trilayer, double favourable toric hypersurfaces).

- ``tdf.catalogue``: keys, the pointers of the catalogue into its shards (each must reach a row that carries the
  entry's key), conifold counts and ids, and the conifold catalogue's ``conifold_row_index``.
- ``tdf.ks_id``: which Kreuzer–Skarke polytope each TDF polytope is, by content. The vertex set of TDF's
  ``polytope_points`` (extreme points by ``scipy.spatial.ConvexHull``) is looked up among toric's stored
  ``vertices`` at the same h11; no normal form is used. The offset of TDF's ``ks_id`` from toric's is reported.
- ``tdf.ks_id_hash`` (CYTools): the same, by ``sha256(repr(normal_form))`` looked up in ``ks_id_map``.
- ``tdf.equivalence``: TDF models against toric FRST classes on the same polytope, and exact matches of in-basis
  (kappa, c2) at h11 = 2..5, with a basis control that must not match.
- ``tdf.repeats``: rows repeating an earlier row's heights or (kappa, c2) within a polytope.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from .core import Outcome, Skip, check, digest

KEY = ["h11", "ks_id", "triang_id"]


def _tdf_polytopes(ctx, columns: list[str]) -> pd.DataFrame:
    rels = ctx.data.rel_paths("tdf/polytope/*.parquet")
    if not rels:
        raise Skip("tdf/polytope is not in any local root")
    return pd.concat([ctx.data.frame(r, columns) for r in rels], ignore_index=True)


def _shard_num(rel: str) -> int:
    return int(re.search(r"data-(\d+)\.parquet$", rel).group(1))


def _pointer_mismatches(ctx, cat: pd.DataFrame, shard_col: str, row_col: str, split_of, keys: list[str]) -> dict:
    r"""Count catalogue entries whose (shard, row) pointer does not reach a row carrying the entry's key."""
    sub = cat[cat[shard_col].notna() & cat[row_col].notna()].copy()
    sub["_split"] = split_of(sub)
    n = bad = missing = 0
    for (split, sid), g in sub.groupby(["_split", shard_col]):
        rel = f"{split}/data-{int(sid):05d}.parquet"
        if ctx.data.path(rel) is None:
            missing += len(g)
            continue
        t = ctx.data.frame(rel, keys)
        idx = g[row_col].astype("int64").to_numpy()
        inside = idx < len(t)
        rows = t.iloc[idx[inside]].reset_index(drop=True)
        want = g.loc[inside, keys].reset_index(drop=True)
        ok = (rows.astype("int64").to_numpy() == want.astype("int64").to_numpy()).all(axis=1)
        n += len(g)
        bad += int((~ok).sum()) + int((~inside).sum())
    return {"entries": n, "mismatches": bad, "shard_missing": missing}


@check("tdf.catalogue", "TDF: keys, shard pointers, conifold counts and ids")
def tdf_catalogue(ctx) -> Outcome:
    d = ctx.data
    out = Outcome()
    cat = d.frame("tdf/catalog.parquet")
    f, iss = out.facts, out.issues
    f["catalog_rows"] = len(cat)
    f["catalog_columns"] = list(cat.columns)
    f["models_per_h11"] = cat.groupby("h11").size().to_dict()
    f["polytopes_per_h11"] = cat.groupby("h11").ks_id.nunique().to_dict()
    dup = int(cat.duplicated(KEY).sum())
    if dup:
        iss.setdefault("duplicate_key", {})["tdf/catalog (h11, ks_id, triang_id)"] = dup
    f["rows_whose_ks_id_triang_id_occurs_at_another_h11"] = int(cat.duplicated(["ks_id", "triang_id"], keep=False).sum())
    f["ks_id_values_at_two_or_more_h11"] = int((cat.groupby("ks_id").h11.nunique() > 1).sum())
    g = cat.groupby(["h11", "ks_id"]).triang_id.agg(["min", "max", "nunique", "size"])
    f["triang_id_first_values"] = sorted(int(x) for x in set(g["min"]))
    gaps = int(((g["max"] - g["min"] + 1) != g["size"]).sum())
    if gaps:
        iss["triang_id_not_contiguous"] = {"polytopes": gaps}
    f["chi_equals_2_h11_minus_h12"] = bool((cat.chi == 2 * (cat.h11 - cat.h12)).all())

    # the polytope split
    pol = _tdf_polytopes(ctx, ["h11", "ks_id"])
    f["polytope_rows"] = len(pol)
    dp = int(pol.duplicated(["h11", "ks_id"]).sum())
    if dp:
        iss.setdefault("duplicate_key", {})["tdf/polytope (h11, ks_id)"] = dp
    a = set(zip(cat.h11, cat.ks_id))
    b = set(zip(pol.h11, pol.ks_id))
    if a != b:
        iss["catalogue_and_polytope_split_differ"] = {"only_in_catalog": len(a - b), "only_in_polytope": len(b - a)}

    # pointers (each must reach a row that carries the entry's key)
    bad = {}
    for shard_col, row_col, split_of, keys in (
        ("lcs_shard_id", "lcs_row_index", lambda x: "tdf/lcs_data/h11_" + x.h11.astype(int).astype(str), KEY),
        ("gv_shard_id", "gv_row_index", lambda x: "tdf/gv/h11_" + x.h11.astype(int).astype(str), KEY),
        ("polytope_shard_id", "polytope_row_index", lambda x: pd.Series("tdf/polytope", index=x.index),
         ["h11", "ks_id"]),
    ):
        r = _pointer_mismatches(ctx, cat, shard_col, row_col, split_of, keys)
        f[f"pointers_{shard_col}"] = r["entries"]
        if r["mismatches"] or r["shard_missing"]:
            bad[shard_col] = r
    if bad:
        iss["pointer_mismatch"] = bad

    # conifolds
    cc = d.frame("tdf/conifold_catalog.parquet")
    k4 = KEY + ["conifold_id"]
    f["conifold_catalog_rows"] = len(cc)
    dc = int(cc.duplicated(k4).sum())
    if dc:
        iss.setdefault("duplicate_key", {})["tdf/conifold_catalog (h11, ks_id, triang_id, conifold_id)"] = dc
    per = cc.groupby(KEY).size().rename("n")
    j = cat.set_index(KEY).n_conifolds.to_frame().join(per, how="left").fillna(0)
    nm = int((j.n_conifolds != j.n).sum())
    if nm:
        iss["n_conifolds_mismatch"] = {"models": nm}
    gc = cc.groupby(KEY).conifold_id.agg(["min", "max", "size"])
    f["conifold_id_first_values"] = sorted(int(x) for x in set(gc["min"]))
    ncont = int(((gc["max"] - gc["min"] + 1) != gc["size"]).sum())
    if ncont:
        iss["conifold_id_not_contiguous"] = {"models": ncont}

    # conifold shards: where each conifold row actually is
    parts = []
    for rel in d.rel_paths("tdf/conifolds/h11_*/data-*.parquet"):
        s = d.frame(rel, KEY + ["conifold_id"])
        s["shard"] = _shard_num(rel)
        s["pos"] = np.arange(len(s))
        s["nrows"] = len(s)
        parts.append(s)
    if not parts:
        raise Skip("tdf/conifolds is not in any local root")
    sh = pd.concat(parts, ignore_index=True)
    f["conifold_shard_rows"] = len(sh)
    span = sh.groupby(KEY).shard.nunique()
    f["models_whose_conifolds_span_two_or_more_shards"] = int((span > 1).sum())
    f["max_shards_per_model"] = int(span.max())
    jj = cc[k4 + ["conifold_shard_id", "conifold_row_index"]].merge(sh, on=k4, how="left")
    f["conifold_catalog_rows_found_in_a_shard"] = int(jj.shard.notna().sum())
    same_shard = jj.conifold_shard_id == jj.shard
    f["conifold_shard_id_correct"] = int(same_shard.sum())
    eq = int((same_shard & (jj.conifold_row_index == jj.pos)).sum())
    sizes = (sh.groupby(["h11", "shard"]).size().rename("shard_rows").reset_index()
             .rename(columns={"shard": "conifold_shard_id"}))
    cl = cc[["h11", "conifold_shard_id", "conifold_row_index"]].astype("int64").merge(
        sizes, on=["h11", "conifold_shard_id"], how="left")
    oor = (cl.conifold_row_index >= cl.shard_rows.fillna(0)).to_numpy()
    if eq != len(cc):
        iss["conifold_row_index_not_position"] = {
            "rows": len(cc), "equal_to_position": eq, "out_of_range": int(oor.sum()),
            "shards_with_out_of_range": int(cl[oor].drop_duplicates(["h11", "conifold_shard_id"]).shape[0])}
    return out


def _vertex_key(points) -> bytes:
    r"""A digest of the sorted vertex set of the polytope spanned by ``points`` (extreme points by Qhull)."""
    from scipy.spatial import ConvexHull

    p = np.asarray([list(x) for x in points], dtype=np.int64)
    v = p[ConvexHull(p).vertices]
    v = v[np.lexsort(v.T[::-1])]
    return hashlib.blake2b(v.tobytes(), digest_size=16).digest()


def _stored_vertex_key(vertices) -> bytes:
    v = np.asarray([list(x) for x in vertices], dtype=np.int64)
    v = v[np.lexsort(v.T[::-1])]
    return hashlib.blake2b(v.tobytes(), digest_size=16).digest()


def tdf_to_toric(ctx) -> pd.DataFrame:
    r"""
    **Description:**
    TDF's polytopes with the toric ``ks_id`` of the polytope with the same vertex set (``toric_ks_id``, ``<NA>``
    where toric has no polytope at that h11 locally, or none matches). Cached per run.
    """

    def make():
        pol = _tdf_polytopes(ctx, ["h11", "ks_id", "h12", "polytope_points"])
        pol["vkey"] = [_vertex_key(p) for p in pol.polytope_points]
        out = []
        cover = {}
        for h, g in pol.groupby("h11"):
            rels = ctx.data.rel_paths(f"toric/polytope/h11_{int(h)}/**/data-*.parquet")
            cover[int(h)] = bool(rels)
            if not rels:
                out.append(g.assign(toric_ks_id=pd.NA, toric_key_collisions=0))
                continue
            index: dict[bytes, int] = {}
            coll = 0
            for rel in rels:
                t = ctx.data.frame(rel, ["ks_id", "vertices"])
                for k, v in zip(t.ks_id, t.vertices):
                    key = _stored_vertex_key(v)
                    if key in index:
                        coll += 1
                    index.setdefault(key, int(k))
            out.append(g.assign(toric_ks_id=[index.get(k, pd.NA) for k in g.vkey], toric_key_collisions=coll))
        res = pd.concat(out, ignore_index=True).drop(columns=["polytope_points"])
        res.attrs["toric_covered_h11"] = cover
        return res

    return ctx.cached("tdf_to_toric", make)


@check("tdf.ks_id", "TDF: ks_id against content (vertex sets against toric), h12 against ks_id_map, flag-set coverage")
def tdf_ks_id(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    m = tdf_to_toric(ctx)
    cover = m.attrs.get("toric_covered_h11", {})
    per = {}
    off_issue = {}
    pairs = []
    for h, g in m.groupby("h11"):
        h = int(h)
        if not cover.get(h):
            per[h] = {"polytopes": len(g), "toric_present": False}
            continue
        hit = g[g.toric_ks_id.notna()]
        off = (hit.ks_id - hit.toric_ks_id.astype("int64")).astype("int64")
        vc = off.value_counts()
        rec = {"polytopes": len(g), "matched": len(hit), "toric_vertex_set_collisions": int(g.toric_key_collisions.iloc[0])}
        if len(vc) <= 3:
            rec["offsets"] = {int(k): int(v) for k, v in vc.items()}
        else:
            rec["offsets"] = {"distinct": int(len(vc)), "min": int(off.min()), "max": int(off.max()),
                              "zero": int((off == 0).sum())}
        per[h] = rec
        pairs += sorted(zip([h] * len(hit), hit.ks_id.astype(int), hit.toric_ks_id.astype(int)))
        if len(hit) != len(g) or (off != 0).any():
            off_issue[h] = {"polytopes": len(g), "unmatched": len(g) - len(hit), "offset_nonzero": int((off != 0).sum())}
    f["per_h11"] = per
    f["map_digest"] = digest(pairs)
    if off_issue:
        iss["ks_id_not_canonical"] = off_issue

    # h12 of each TDF polytope against ks_id_map at the offsets -1, 0, +1 (the C05 route; no content)
    kmap = ctx.settings.ks_id_map
    if kmap is not None:
        pol = _tdf_polytopes(ctx, ["h11", "ks_id", "h12"])
        agree = {}
        for h, g in pol.groupby("h11"):
            p = kmap / f"h11_{int(h)}.parquet"
            if not p.is_file():
                agree[int(h)] = None
                continue
            mp = pd.read_parquet(p, columns=["ks_id", "h12"]).set_index("ks_id").h12
            agree[int(h)] = {s: int((mp.reindex(g.ks_id.to_numpy() + s).to_numpy() == g.h12.to_numpy()).sum())
                             for s in (-1, 0, 1)}
        f["h12_agrees_with_ks_id_map_at_offset"] = agree

    # the set of TDF polytopes against toric's trilayer & fav_N & fav_M polytopes (by toric's ks_id)
    cov = {}
    for h in range(1, 13):
        rels = ctx.data.rel_paths(f"toric/polytope_catalog/h11_{h}/**/data-*.parquet")
        if not rels:
            continue
        t = pd.concat([ctx.data.frame(r, ["ks_id", "trilayer", "fav_N", "fav_M"]) for r in rels])
        flagged = set(t[t.trilayer & t.fav_N & t.fav_M].ks_id.astype(int))
        mine = set(m[(m.h11 == h) & m.toric_ks_id.notna()].toric_ks_id.astype(int))
        cov[h] = {"toric_flagged": len(flagged), "tdf_polytopes": int((m.h11 == h).sum()),
                  "tdf_not_flagged": len(mine - flagged), "flagged_not_in_tdf": len(flagged - mine)}
    f["coverage_of_toric_flagged_polytopes"] = cov
    return out


@check("tdf.ks_id_hash", "TDF: ks_id against content by normal-form hash in ks_id_map (CYTools)", needs=("cytools",))
def tdf_ks_id_hash(ctx) -> Outcome:
    from cytools import Polytope

    kmap = ctx.settings.ks_id_map
    if kmap is None:
        raise Skip("no ks_id_map given")
    out = Outcome()
    pol = _tdf_polytopes(ctx, ["h11", "ks_id", "polytope_points"])
    per, pairs, bad = {}, [], {}
    for h, g in pol.groupby("h11"):
        p = kmap / f"h11_{int(h)}.parquet"
        if not p.is_file():
            per[int(h)] = {"polytopes": len(g), "ks_id_map_present": False}
            continue
        by_hash = pd.read_parquet(p, columns=["ks_id", "polytope_hash"]).set_index("polytope_hash").ks_id
        canon = []
        for pts in g.polytope_points:
            nf = Polytope(np.asarray([list(x) for x in pts])).normal_form()
            hsh = hashlib.sha256(repr(tuple(tuple(int(x) for x in r) for r in np.asarray(nf))).encode()).hexdigest()
            canon.append(by_hash.get(hsh))
        g = g.assign(canon=canon)
        hit = g[g.canon.notna()]
        off = (hit.ks_id - hit.canon.astype("int64")).astype("int64")
        vc = off.value_counts()
        per[int(h)] = {"polytopes": len(g), "found": len(hit),
                       "offsets": ({int(k): int(v) for k, v in vc.items()} if len(vc) <= 3 else
                                   {"distinct": int(len(vc)), "min": int(off.min()), "max": int(off.max())})}
        pairs += sorted(zip([int(h)] * len(hit), hit.ks_id.astype(int), hit.canon.astype(int)))
        if len(hit) != len(g) or (off != 0).any():
            bad[int(h)] = {"polytopes": len(g), "not_found": len(g) - len(hit), "offset_nonzero": int((off != 0).sum())}
    out.facts["per_h11"] = per
    out.facts["map_digest"] = digest(pairs)
    if bad:
        out.issues["ks_id_not_canonical"] = bad
    return out


def canonical_coo(rows) -> list[tuple[int, int, int, int]]:
    r"""
    **Description:**
    A canonical form of a symmetric tensor in COO form: each index triple sorted ascending, duplicate triples summed,
    zero entries dropped, entries sorted. (The same rule as ``stringforge.toric_normalize``; kept here so that the
    audit does not depend on a private function.)
    """
    agg: dict[tuple[int, int, int], int] = {}
    for i, j, k, v in rows:
        key = tuple(sorted((int(i), int(j), int(k))))
        agg[key] = agg.get(key, 0) + int(v)
    return sorted((a, b, c, w) for (a, b, c), w in agg.items() if w != 0)


def _canon(i, j, k, v, c2) -> bytes:
    r"""Digest of an in-basis (kappa COO, c2) pair, with COO rows sorted lexicographically."""
    coo = np.stack([np.asarray(x, dtype=np.int64) for x in (i, j, k, v)], axis=1)
    coo = coo[np.lexsort(coo.T[::-1])]
    return hashlib.blake2b(coo.tobytes() + b"|" + np.asarray(c2, dtype=np.int64).tobytes(), digest_size=16).digest()


def _toric_in_basis_keys(ctx, h: int, ks_ids: set[int], swap_basis: bool = False) -> dict[int, set[bytes]]:
    r"""{toric ks_id: {digest of canonical in-basis (kappa, c2)}} for the FRST classes of the given polytopes."""
    from stringforge import toric_normalize as nz

    basis = {}
    for rel in ctx.data.rel_paths(f"toric/polytope/h11_{h}/**/data-*.parquet"):
        t = ctx.data.frame(rel, ["ks_id", "cy_basis"], filters=[("ks_id", "in", sorted(ks_ids))])
        basis.update({int(k): list(b) for k, b in zip(t.ks_id, t.cy_basis)})
    out: dict[int, set[bytes]] = {}
    cols = ["ks_id", "intnums_coo_i", "intnums_coo_j", "intnums_coo_k", "intnums_coo_v", "c2"]
    for rel in ctx.data.rel_paths(f"toric/frst/geom/h11_{h}/**/data-*.parquet"):
        t = ctx.data.frame(rel, cols, filters=[("ks_id", "in", sorted(ks_ids))])
        for r in t.itertuples(index=False):
            b = list(basis[int(r.ks_id)])
            if swap_basis:
                b[0], b[1] = b[1], b[0]
            rows, c2 = nz.in_basis_from_stored(
                list(zip(r.intnums_coo_i, r.intnums_coo_j, r.intnums_coo_k, r.intnums_coo_v)), r.c2, b)
            rows = canonical_coo(rows)
            i, j, k, v = zip(*rows) if rows else ((), (), (), ())
            out.setdefault(int(r.ks_id), set()).add(_canon(i, j, k, v, c2))
    return out


@check("tdf.equivalence", "TDF: models against toric FRST classes; exact in-basis (kappa, c2) matches at h11 = 2..5")
def tdf_equivalence(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    m = tdf_to_toric(ctx)
    cat = ctx.data.frame("tdf/catalog.parquet", ["h11", "ks_id", "triang_id"])
    models = cat.groupby(["h11", "ks_id"]).size().rename("models").reset_index()
    j = models.merge(m[["h11", "ks_id", "toric_ks_id"]], on=["h11", "ks_id"], how="left")
    cmp_ = {}
    more = {}
    fewer = {}
    for h, g in j.groupby("h11"):
        h = int(h)
        g = g[g.toric_ks_id.notna()]
        rels = ctx.data.rel_paths(f"toric/polytope_catalog/h11_{h}/**/data-*.parquet")
        if g.empty or not rels:
            continue
        pc_ = pd.concat([ctx.data.frame(r, ["ks_id", "n_frst_classes"]) for r in rels]).set_index("ks_id").n_frst_classes
        cls = pc_.reindex(g.toric_ks_id.astype("int64").to_numpy()).to_numpy()
        mod = g.models.to_numpy()
        cmp_[h] = {"models": int(mod.sum()), "toric_classes": int(np.nansum(cls)),
                   "polytopes_more_models": int((mod > cls).sum()), "polytopes_fewer_models": int((mod < cls).sum()),
                   "polytopes_equal": int((mod == cls).sum())}
        if (mod > cls).any():
            more[h] = {"models": int(mod.sum()), "toric_classes": int(np.nansum(cls)),
                       "polytopes_more_models": int((mod > cls).sum())}
        if (mod < cls).any():
            fewer[h] = {"polytopes_fewer_models": int((mod < cls).sum())}
    f["models_against_toric_classes"] = cmp_
    if more:
        iss["equivalence_differs_from_toric"] = more
    if fewer:
        iss["fewer_models_than_toric_classes"] = fewer

    # exact in-basis (kappa, c2) matches at h11 = 2..5, and a basis control (cy_basis[0] <-> cy_basis[1])
    cols = ["ks_id", "intnums_coo_i", "intnums_coo_j", "intnums_coo_k", "intnums_coo_v", "c2"]
    match = {}
    for h in (2, 3, 4, 5):
        rels = ctx.data.rel_paths(f"tdf/lcs_data/h11_{h}/*.parquet")
        if not rels or not ctx.data.rel_paths(f"toric/frst/geom/h11_{h}/**/data-*.parquet"):
            continue
        mh = m[(m.h11 == h) & m.toric_ks_id.notna()].set_index("ks_id").toric_ks_id.astype("int64")
        want = set(int(x) for x in mh)
        keys = _toric_in_basis_keys(ctx, h, want)
        ctrl = _toric_in_basis_keys(ctx, h, want, swap_basis=True)
        n = hit = hit_ctrl = invariant = 0
        polys_hit = set()
        for rel in rels:
            t = ctx.data.frame(rel, cols)
            for r in t.itertuples(index=False):
                n += 1
                tk = mh.get(int(r.ks_id))
                if tk is None:
                    continue
                rows = canonical_coo(zip(r.intnums_coo_i, r.intnums_coo_j, r.intnums_coo_k, r.intnums_coo_v))
                i, jj, k, v = zip(*rows) if rows else ((), (), (), ())
                key = _canon(i, jj, k, v, r.c2)
                if key in keys.get(int(tk), ()):
                    hit += 1
                    polys_hit.add(int(r.ks_id))
                # the control cannot discriminate a model whose (kappa, c2) is invariant under the swap 0 <-> 1
                sw = {0: 1, 1: 0}
                rows2 = canonical_coo((sw.get(a, a), sw.get(b, b), sw.get(c, c), w) for a, b, c, w in rows)
                c2s = list(r.c2)
                c2s[0], c2s[1] = c2s[1], c2s[0]
                i2, j2, k2, v2 = zip(*rows2) if rows2 else ((), (), (), ())
                if _canon(i2, j2, k2, v2, c2s) == key:
                    invariant += 1
                    continue
                hit_ctrl += key in ctrl.get(int(tk), ())
        match[h] = {"models": n, "exact_match": hit, "polytopes_with_a_match": len(polys_hit),
                    "models_invariant_under_the_basis_swap": invariant,
                    "basis_control_match_among_the_others": hit_ctrl}
        if hit_ctrl >= 0.5 * max(hit, 1):
            iss.setdefault("basis_control_not_discriminating", {})[h] = hit_ctrl
    f["in_basis_exact_match"] = match
    return out


@check("tdf.repeats", "TDF: rows repeating an earlier row's heights or (kappa, c2) within a polytope")
def tdf_repeats(ctx) -> Outcome:
    out = Outcome()
    cols = ["ks_id", "triang_id", "heights", "intnums_coo_i", "intnums_coo_j", "intnums_coo_k", "intnums_coo_v", "c2"]
    per = {}
    tot_h = tot_k = 0
    for h in range(1, 13):
        rels = ctx.data.rel_paths(f"tdf/lcs_data/h11_{h}/*.parquet")
        if not rels:
            continue
        parts = []
        for rel in rels:
            t = ctx.data.frame(rel, cols)
            kh = [hashlib.blake2b(np.asarray(x, dtype=np.float64).tobytes(), digest_size=16).digest()
                  for x in t.heights]
            kk = [_canon(*z) for z in zip(t.intnums_coo_i, t.intnums_coo_j, t.intnums_coo_k, t.intnums_coo_v, t.c2)]
            parts.append(pd.DataFrame({"ks_id": t.ks_id, "triang_id": t.triang_id, "kh": kh, "kk": kk}))
        t = pd.concat(parts, ignore_index=True).sort_values(["ks_id", "triang_id"])
        rh = t.duplicated(["ks_id", "kh"])
        rk = t.duplicated(["ks_id", "kk"])
        per[h] = {"rows": len(t), "same_heights": int(rh.sum()), "same_kappa_c2": int(rk.sum()),
                  "polytopes_with_same_kappa_c2": int(t[rk].ks_id.nunique()),
                  "same_heights_not_same_kappa_c2": int((rh & ~rk).sum())}
        tot_h += int(rh.sum())
        tot_k += int(rk.sum())
    if not per:
        raise Skip("tdf/lcs_data is not in any local root")
    out.facts["per_h11"] = per
    if tot_h or tot_k:
        out.issues["repeated_geometry"] = {"same_kappa_c2": tot_k, "same_heights": tot_h}
    return out
