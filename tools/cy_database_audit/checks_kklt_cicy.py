r"""
Checks of the ``kklt`` index over ``tdf``, and of the ``cicy`` sub-dataset.

- ``kklt.links``: keys of the three KKLT tables; every conifold link resolves in TDF; ``h12`` agrees with TDF;
  ``Q = h11 + h12 + 2``; the ``n_rigids_dual > h12`` cut over KKLT and over all TDF polytopes; ``coni_class_id`` and
  ``coni_id`` numbering; the GV pointers reach rows carrying their key.
- ``kklt.fingerprint``: KKLT's stored fingerprint of TDF (``schema.json``, ``tdf_catalog_sha256``), recomputed with
  ``stringforge.kklt_database._compute_tdf_fingerprint``'s recipe, and whether a change of ``h11`` alone changes it.
- ``cicy.conventions``: coverage of the CICY list; the Hodge convention of the stored columns against the CY's own
  values in ``extra_data``; pointers; the basis and ``c2`` storage; the cone columns.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .core import Outcome, Skip, check

K3 = ["h11", "ks_id", "triang_id"]


def _pointer_check(ctx, cat: pd.DataFrame, shard_col: str, row_col: str, split_of, keys: list[str]) -> dict:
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


@check("kklt.links", "KKLT: keys, links into TDF, Q, the n_rigids_dual cut, class and conifold numbering")
def kklt_links(ctx) -> Outcome:
    d = ctx.data
    out = Outcome()
    f, iss = out.facts, out.issues
    kc = d.frame("kklt/catalog.parquet")
    kcl = d.frame("kklt/conifold_class_catalog.parquet")
    kcf = d.frame("kklt/conifold_catalog.parquet")
    f["rows"] = {"catalog": len(kc), "conifold_class_catalog": len(kcl), "conifold_catalog": len(kcf)}
    f["polytopes_per_h11"] = kc.groupby("h11").size().to_dict()
    f["conifolds_per_h11"] = kcf.groupby("h11").size().to_dict()
    dup = {}
    for name, df, key in (("catalog", kc, ["h11", "ks_id"]),
                          ("conifold_class_catalog", kcl, ["h11", "ks_id", "coni_class_id"]),
                          ("conifold_catalog", kcf, ["h11", "ks_id", "coni_class_id", "coni_id"])):
        n = int(df.duplicated(key).sum())
        if n:
            dup[name] = n
    if dup:
        iss["duplicate_key"] = dup
    tcat = d.frame("tdf/catalog.parquet", ["h11", "ks_id", "h12"])
    tp = tcat.groupby(["h11", "ks_id"]).h12.first()
    kj = kc.set_index(["h11", "ks_id"]).join(tp.rename("tdf_h12"), how="left")
    absent = int(kj.tdf_h12.isna().sum())
    disagree = int(((kj.tdf_h12 != kj.h12) & kj.tdf_h12.notna()).sum())
    if absent or disagree:
        iss["kklt_polytope_not_in_tdf"] = {"absent": absent, "h12_disagrees": disagree}
    tcc = d.frame("tdf/conifold_catalog.parquet", K3 + ["conifold_id"])
    link = kcf.rename(columns={"tdf_conifold_id": "conifold_id"}).set_index(K3 + ["conifold_id"]).index
    ok = link.isin(tcc.set_index(K3 + ["conifold_id"]).index)
    f["conifold_links_resolved"] = int(ok.sum())
    if not ok.all():
        iss["conifold_link_unresolved"] = {"rows": int((~ok).sum())}
    f["tdf_status"] = kcf.tdf_status.value_counts().to_dict()
    lk = kcf[K3 + ["tdf_conifold_id", "coni_class_id"]]
    per_tdf = lk.groupby(K3 + ["tdf_conifold_id"]).agg(n=("coni_class_id", "size"), classes=("coni_class_id", "nunique"))
    f["tdf_conifolds_linked_twice_or_more"] = int((per_tdf.n > 1).sum())
    f["tdf_conifolds_linked_from_two_or_more_classes"] = int((per_tdf.classes > 1).sum())
    f["Q_equals_h11_plus_h12_plus_2"] = int((kc.Q == kc.h11 + kc.h12 + 2).sum())
    f["n_rigids_dual_gt_h12_in_kklt"] = int((kc.n_rigids_dual > kc.h12).sum())
    tpol = pd.concat([d.frame(r, ["h11", "ks_id", "h12", "n_rigids_dual"]) for r in d.rel_paths("tdf/polytope/*.parquet")])
    f["n_rigids_dual_gt_h12_in_tdf"] = {"polytopes": len(tpol), "holds": int((tpol.n_rigids_dual > tpol.h12).sum())}
    g = kcl.groupby(["h11", "ks_id"]).coni_class_id.agg(["min", "max", "nunique"])
    f["coni_class_id_start_above_0"] = int((g["min"] != 0).sum())
    f["coni_class_id_with_gaps"] = int(((g["max"] - g["min"] + 1) != g["nunique"]).sum())
    f["n_coni_classes_equals_class_rows"] = int(
        (kc.set_index(["h11", "ks_id"]).n_coni_classes == kcl.groupby(["h11", "ks_id"]).size()
         .reindex(kc.set_index(["h11", "ks_id"]).index)).sum())
    gi = kcf.groupby(["h11", "ks_id", "coni_class_id"]).coni_id.agg(["min", "max", "size"])
    f["coni_id_contiguous_from_0"] = int(((gi["min"] == 0) & (gi["max"] == gi["size"] - 1)).sum())
    f["classes_with_conifolds"] = len(gi)
    r = _pointer_check(ctx, kcf, "gv_kklt_shard_id", "gv_kklt_row_index",
                       lambda x: "kklt/gv/h11_" + x.h11.astype(int).astype(str),
                       ["ks_id", "coni_class_id", "coni_id", "h11"])
    f["gv_pointers"] = r["entries"]
    if r["mismatches"] or r["shard_missing"]:
        iss["pointer_mismatch"] = r
    return out


def _fingerprint(cat: pd.DataFrame, cf: pd.DataFrame) -> str:
    r"""The recipe of ``stringforge.kklt_database._compute_tdf_fingerprint`` (stringforge 0.1.4)."""
    main = cat[["ks_id", "triang_id"]].sort_values(["ks_id", "triang_id"])
    conf = cf[["ks_id", "triang_id", "conifold_id"]].sort_values(["ks_id", "triang_id", "conifold_id"])
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(main, index=False).values.tobytes())
    h.update(pd.util.hash_pandas_object(conf, index=False).values.tobytes())
    return h.hexdigest()


@check("kklt.fingerprint", "KKLT: its stored TDF fingerprint, recomputed; is it sensitive to h11?")
def kklt_fingerprint(ctx) -> Outcome:
    out = Outcome()
    stored = ctx.data.json("kklt/schema.json").get("tdf_catalog_sha256")
    cat = ctx.data.frame("tdf/catalog.parquet", ["h11", "ks_id", "triang_id"])
    cf = ctx.data.frame("tdf/conifold_catalog.parquet", ["h11", "ks_id", "triang_id", "conifold_id"])
    now = _fingerprint(cat, cf)
    out.facts["stored_equals_recomputed"] = now == stored
    out.info["pandas"] = pd.__version__
    if now != stored:
        out.issues["fingerprint_mismatch"] = {"stored": stored, "recomputed": now}
    moved = cat.copy()
    moved.loc[moved.index[0], "h11"] += 1
    if _fingerprint(moved, cf) == now:
        out.issues["fingerprint_omits_h11"] = {"changing_h11_of_one_row_changes_it": False}
    return out


@check("cicy.conventions", "CICY: coverage, Hodge convention, pointers, basis, c2 and cone columns")
def cicy_conventions(ctx) -> Outcome:
    d = ctx.data
    out = Outcome()
    f, iss = out.facts, out.issues
    cat = d.frame("cicy/catalog.parquet")
    f["catalog_rows"] = len(cat)
    if cat.cicy_id.duplicated().any():
        iss["duplicate_key"] = {"cicy/catalog (cicy_id)": int(cat.cicy_id.duplicated().sum())}
    f["cicy_id_range"] = [int(cat.cicy_id.min()), int(cat.cicy_id.max())]
    f["ids_missing_of_1_to_7890"] = len(set(range(1, 7891)) - set(cat.cicy_id))
    f["rows_with_h11_h12_chi_all_0"] = int(((cat.h11 == 0) & (cat.h12 == 0) & (cat.chi == 0)).sum())
    q = cat[cat.cicy_id == 7890]
    f["quintic_stored_h11_h12_chi"] = (q[["h11", "h12", "chi"]].iloc[0].astype(int).tolist() if len(q) else None)
    f["has_gv_rows"] = int(cat.has_gv.sum())

    rels = d.rel_paths("cicy/lcs_data/*/*.parquet")
    if not rels:
        raise Skip("cicy/lcs_data is not in any local root")
    if d.path("cicy/manifest.json") is not None:  # the published summary against the data
        man = d.json("cicy/manifest.json")
        got = {}
        for r in rels + d.rel_paths("cicy/gv/*.parquet"):
            key = r[len("cicy/"):].rsplit("/", 1)[0]
            got[key] = got.get(key, 0) + d.num_rows(r)
        want = man.get("split_row_counts", {})
        bad = {k: [want.get(k), got.get(k)] for k in sorted(set(want) | set(got)) if want.get(k) != got.get(k)}
        f["manifest_n_models"] = man.get("n_models")
        if bad or man.get("n_models") != len(cat):
            iss["manifest_count_mismatch"] = {"splits": bad, "n_models": [man.get("n_models"), len(cat)]}
    lcs = pd.concat([d.frame(r) for r in rels], ignore_index=True)
    f["lcs_rows"] = len(lcs)
    extra = [json.loads(x) if isinstance(x, str) else None for x in lcs.extra_data]
    f["extra_data_is_json_string"] = int(sum(isinstance(x, str) for x in lcs.extra_data))
    own_h11 = [e.get("h11") if e else None for e in extra]
    own = pd.DataFrame({"cicy_id": lcs.cicy_id,
                        "x_h11": [e.get("h11") if e else None for e in extra],
                        "x_h12": [e.get("h12") if e else None for e in extra]}).merge(
        cat[["cicy_id", "h11", "h12"]], on="cicy_id", how="left")
    swapped = (own.h11 == own.x_h12) & (own.h12 == own.x_h11) & (own.x_h11 != own.x_h12)
    same = (own.h11 == own.x_h11) & (own.h12 == own.x_h12) & (own.x_h11 != own.x_h12)
    f["rows_catalogue_equals_extra_data_swapped"] = int(swapped.sum())
    f["rows_catalogue_equals_extra_data"] = int(same.sum())
    f["rows_h11_equals_h12_in_extra_data"] = int((own.x_h11 == own.x_h12).sum())
    if swapped.any():
        iss["mirror_hodge_convention"] = {"rows": int(swapped.sum()),
                                          "quintic_stored_h11_h12_chi": f["quintic_stored_h11_h12_chi"]}
    f["extra_data_keys"] = sorted({k for e in extra if e for k in e})
    f["extra_data_equivalence_not_minus_1"] = int(sum(1 for e in extra if e and e.get("equivalence", -1) != -1))
    f["extra_data_kahler_favorable_true"] = int(sum(1 for e in extra if e and e.get("Kahler favorable") is True))

    ptr = {}
    for shard_col, row_col, split_of in (
        ("lcs_shard_id", "lcs_row_index", lambda x: "cicy/lcs_data/h11_" + x.h11.astype(int).astype(str)),
        ("gv_shard_id", "gv_row_index", lambda x: pd.Series("cicy/gv", index=x.index)),
    ):
        r = _pointer_check(ctx, cat, shard_col, row_col, split_of, ["cicy_id"])
        f[f"pointers_{shard_col}"] = r["entries"]
        if r["mismatches"] or r["shard_missing"]:
            ptr[shard_col] = r
    if ptr:
        iss["pointer_mismatch"] = ptr

    nulls = {c: int(lcs[c].isna().sum()) for c in ("basis_change", "hyperplanes", "kahler_rays", "kahler_generators",
                                                   "mori_rays", "a_matrix") if c in lcs.columns}
    f["null_rows_per_column"] = nulls
    if nulls.get("basis_change") == len(lcs):
        iss["basis_unrecorded"] = {"rows": len(lcs)}
    # h11(X) from extra_data, which holds X's own Hodge numbers whatever the convention of the stored columns
    short = int(sum(len(c) < h for c, h in zip(lcs.c2, own_h11) if h is not None))
    f["c2_shorter_than_h11_of_X"] = short
    if short:
        iss["c2_shorter_than_h11"] = {"rows": short}

    def is_permuted_identity(m) -> bool:
        a = np.asarray([list(r) for r in m])
        return a.ndim == 2 and a.shape[0] == a.shape[1] and set(np.unique(a)) <= {0, 1} and \
            (a.sum(axis=0) == 1).all() and (a.sum(axis=1) == 1).all()

    for col in ("kahler_generators", "mori_rays"):
        if col in lcs.columns:
            v = lcs[col].dropna()
            f[f"{col}_permuted_identity"] = {"rows": len(v), "permuted_identity": int(sum(map(is_permuted_identity, v)))}
    return out
