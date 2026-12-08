r"""
Checks of the ``toric`` sub-dataset (FRST and vex phases of Kreuzer–Skarke polytopes).

Only the buckets present in a local root are read as data. For buckets present only as Parquet ``_metadata``
sidecars (the Hub's merged footers), row counts and schemas come from the sidecars, and the facts say so.

- ``toric.manifest``: ``manifest.json`` against the data (polytopes per bucket; FRST and vex rows against the sums
  of ``n_frst_classes`` and ``n_vex_classes``).
- ``toric.types``: schema variants of each split across the buckets.
- ``toric.keys``: key uniqueness and ``triang_id`` contiguity, streamed in stored order, and the FRST/vex catalogue's
  pointers into ``geom``.
- ``toric.ks_id``: ``polytope_hash`` → ``ks_id`` through ``ks_id_map``, for every polytope present.
- ``toric.hash`` (CYTools): ``sha256(repr(normal_form))`` recomputed from ``vertices`` on a sample.
- ``toric.class_counts``: polytope and FRST-class counts against arXiv:2310.06820, Tables 1 and 3.
- ``toric.provenance``: ``provenance.json`` (absolute paths; the recorded CYTools revision).
"""

from __future__ import annotations

import collections
import hashlib
import re

import numpy as np
import pandas as pd

from .core import Outcome, Skip, check
from .references import FRST_COUNTS_2310_06820

SPLITS = ("polytope", "polytope_catalog", "polytope_vex_counts", "frst/catalog", "frst/geom", "vex/catalog",
          "vex/geom")
_NUM = re.compile(r"data-(\d+)\.parquet$")


def parts(ctx, split: str, h11: int) -> list[str]:
    r"""Local data parts of one split and bucket (flat and ``cNNN/`` layouts), in part-number order."""
    rels = ctx.data.rel_paths(f"toric/{split}/h11_{h11}/**/data-*.parquet")
    return sorted(rels, key=lambda r: (int(_NUM.search(r).group(1)), r))


def sidecars(ctx, split: str, h11: int) -> list[str]:
    r"""``_metadata`` sidecars of one split and bucket (``_metadata`` and ``_metadata.cNNN``)."""
    return ctx.data.rel_paths(f"toric/{split}/h11_{h11}/_metadata*")


def _rows(ctx, split: str, h11: int) -> tuple[int | None, str]:
    r"""Rows of a split in a bucket: from the local data parts, else from the sidecars; and the source used."""
    p = parts(ctx, split, h11)
    if p:
        return sum(ctx.data.num_rows(r) for r in p), "data"
    s = sidecars(ctx, split, h11)
    if not s:
        return None, "absent"
    chunked = [r for r in s if not r.endswith("/_metadata")]
    use = chunked if chunked else s
    return sum(ctx.data.num_rows(r) for r in use), "sidecar" + ("s .cNNN" if chunked else " _metadata")


def _buckets(ctx) -> list[int]:
    out = set()
    for sp in SPLITS:
        for r in ctx.data.rel_paths(f"toric/{sp}/h11_*/**/*"):
            m = re.match(rf"toric/{sp}/h11_(\d+)/", r)
            if m:
                out.add(int(m.group(1)))
    return sorted(out)


def _sum_col(ctx, split: str, h11: int, col: str) -> int | None:
    p = parts(ctx, split, h11)
    if not p:
        return None
    return int(sum(ctx.data.table(r, [col]).column(col).to_numpy(zero_copy_only=False).sum() for r in p))


@check("toric.manifest", "toric: manifest.json against the data (polytopes, FRST and vex rows)")
def toric_manifest(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    man = ctx.data.json("toric/manifest.json")
    buckets = man.get("buckets", {})
    f["manifest_top_level_keys"] = sorted(man)
    f["manifest_bucket_keys"] = sorted({k for b in buckets.values() for k in b})
    per = {}
    mism = {}
    for name, b in sorted(buckets.items(), key=lambda kv: int(kv[0].split("_")[1])):
        h = int(name.split("_")[1])
        rec = {"manifest_n_polytopes": b.get("n_polytopes"), "complete": b.get("complete")}
        for sp in ("polytope", "polytope_catalog", "frst/catalog", "frst/geom", "vex/catalog", "vex/geom"):
            n, src = _rows(ctx, sp, h)
            rec[sp] = {"rows": n, "source": src}
        rec["sum_n_frst_classes"] = _sum_col(ctx, "polytope_catalog", h, "n_frst_classes")
        rec["sum_n_vex_classes"] = _sum_col(ctx, "polytope_vex_counts", h, "n_vex_classes")
        per[h] = rec
        bad = {}
        for sp in ("polytope", "polytope_catalog"):
            if rec[sp]["rows"] is not None and rec[sp]["rows"] != b.get("n_polytopes"):
                bad[sp] = [rec[sp]["rows"], b.get("n_polytopes")]
        if rec["sum_n_frst_classes"] is not None:
            for sp in ("frst/catalog", "frst/geom"):
                if rec[sp]["rows"] is not None and rec[sp]["rows"] != rec["sum_n_frst_classes"]:
                    bad[sp] = [rec[sp]["rows"], rec["sum_n_frst_classes"]]
        if rec["sum_n_vex_classes"] is not None:
            for sp in ("vex/catalog", "vex/geom"):
                if rec[sp]["rows"] is not None and rec[sp]["rows"] != rec["sum_n_vex_classes"]:
                    bad[sp] = [rec[sp]["rows"], rec["sum_n_vex_classes"]]
        if bad:
            mism[h] = bad
    f["per_h11"] = per
    if mism:
        iss["manifest_or_counts_mismatch"] = mism
    no_hash = sorted(int(k.split("_")[1]) for k, b in buckets.items() if "hash" not in b)
    if no_hash:
        iss["manifest_hash_missing"] = {"h11": no_hash}
    phase_keys = {k for b in buckets.values() for k in b if "phase" in k or "class" in k or "n_frst" in k}
    if not phase_keys:
        iss["manifest_no_phase_counts"] = {"bucket_keys": f["manifest_bucket_keys"]}
    return out


def _signature(schema) -> str:
    return ", ".join(f"{n}:{t}" for n, t in zip(schema.names, schema.types))


@check("toric.types", "toric: schema variants of each split across the buckets")
def toric_types(ctx) -> Outcome:
    out = Outcome()
    variants = {}
    drift = {}
    for sp in SPLITS:
        seen: dict[str, set] = collections.defaultdict(set)
        nfiles: collections.Counter = collections.Counter()
        for h in range(1, 13):
            p = parts(ctx, sp, h)
            if p:
                for r in p:
                    sig = _signature(ctx.data.schema(r))
                    seen[sig].add(h)
                    nfiles[sig] += 1
            else:
                for r in sidecars(ctx, sp, h):
                    sig = _signature(ctx.data.schema(r))
                    seen[sig].add(f"{h} (sidecar)")
        if seen:
            variants[sp] = [{"columns": s, "h11": sorted(v, key=lambda x: (int(str(x).split()[0]), str(x))),
                             "local_files": nfiles[s]} for s, v in sorted(seen.items())]
            if len(seen) > 1:
                drift[sp] = len(seen)
    if not variants:
        raise Skip("no toric split in any local root")
    out.facts["variants"] = variants
    if drift:
        out.issues["type_drift"] = drift
    return out


@check("toric.keys", "toric: keys unique and triang_id contiguous (streamed), catalogue pointers into geom")
def toric_keys(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    per = {}
    bad = collections.defaultdict(dict)
    for h in range(1, 13):
        rec = {}
        for sp in ("polytope", "polytope_catalog"):
            p = parts(ctx, sp, h)
            if not p:
                continue
            ks, wrong_h11, breaks, last = [], 0, 0, None
            for r in p:
                t = ctx.data.table(r, ["h11", "ks_id"])
                k = t.column("ks_id").to_numpy()
                wrong_h11 += int((t.column("h11").to_numpy() != h).sum())
                if len(k):
                    breaks += int(last is not None and k[0] <= last) + int((np.diff(k) <= 0).sum())
                    last = int(k[-1])
                ks.append(k)
            k = np.concatenate(ks) if ks else np.array([], dtype=np.int64)
            u = np.unique(k)
            rec[sp] = {"rows": len(k), "distinct_ks_id": len(u), "ks_id_min": int(u[0]) if len(u) else None,
                       "ks_id_max": int(u[-1]) if len(u) else None, "order_breaks_between_or_in_parts": breaks}
            if len(u) != len(k) or wrong_h11 or (len(u) and (u[0] != 0 or u[-1] != len(u) - 1)):
                bad[h][sp] = {"rows": len(k), "distinct_ks_id": len(u), "wrong_h11": wrong_h11,
                              "ks_id_range": [int(u[0]), int(u[-1])] if len(u) else None}
        for mode, ncol, cnt_split in (("frst", "n_frst_classes", "polytope_catalog"),
                                       ("vex", "n_vex_classes", "polytope_vex_counts")):
            cp = parts(ctx, f"{mode}/catalog", h)
            if not cp:
                continue
            cnt = pd.concat([ctx.data.frame(r, ["ks_id", ncol]) for r in parts(ctx, cnt_split, h)]) \
                .set_index("ks_id")[ncol] if parts(ctx, cnt_split, h) else None
            geom_cache: dict[int, pd.DataFrame] = {}
            last = (-1, -1)
            n = nonincr = noncontig = ptr_bad = wrong_h11 = 0
            per_poly: dict[int, int] = collections.Counter()
            run_starts: list[np.ndarray] = []
            prev_ks, prev_t = -1, -1
            for r in cp:
                t = ctx.data.frame(r, ["h11", "ks_id", "triang_id", "geom_shard_id", "geom_row_index"])
                wrong_h11 += int((t.h11 != h).sum())
                ks = t.ks_id.to_numpy()
                tr = t.triang_id.to_numpy()
                key = ks.astype(np.int64) * (1 << 31) + tr.astype(np.int64)
                seq = np.concatenate([[last[0] * (1 << 31) + last[1]], key])
                nonincr += int((np.diff(seq) <= 0).sum())
                # triang_id contiguous from 0 within each ks_id, across file boundaries
                pk = np.concatenate([[prev_ks], ks])
                pt = np.concatenate([[prev_t], tr])
                new_poly = pk[1:] != pk[:-1]
                expect = np.where(new_poly, 0, pt[:-1] + 1)
                noncontig += int((tr != expect).sum())
                run_starts.append(ks[new_poly])
                for k_, c_ in zip(*np.unique(ks, return_counts=True)):
                    per_poly[int(k_)] += int(c_)
                prev_ks, prev_t = int(ks[-1]), int(tr[-1])
                last = (int(ks[-1]), int(tr[-1]))
                n += len(t)
                # pointers into geom: the row reached must carry the same (h11, ks_id, triang_id)
                for sid, g in t.groupby("geom_shard_id"):
                    sid = int(sid)
                    if sid not in geom_cache:
                        rel = next((x for x in parts(ctx, f"{mode}/geom", h) if int(_NUM.search(x).group(1)) == sid),
                                   None)
                        geom_cache.clear()
                        geom_cache[sid] = (ctx.data.frame(rel, ["h11", "ks_id", "triang_id"]) if rel else None)
                    gt = geom_cache[sid]
                    if gt is None:
                        ptr_bad += len(g)
                        continue
                    idx = g.geom_row_index.to_numpy()
                    inside = idx < len(gt)
                    rows = gt.iloc[idx[inside]]
                    ok = (rows.ks_id.to_numpy() == g.ks_id.to_numpy()[inside]) & \
                         (rows.triang_id.to_numpy() == g.triang_id.to_numpy()[inside]) & \
                         (rows.h11.to_numpy() == h)
                    ptr_bad += int((~ok).sum()) + int((~inside).sum())
            cnt_bad = None
            if cnt is not None:
                got = pd.Series(per_poly)
                want = cnt[cnt > 0]
                cnt_bad = int((got.reindex(want.index).fillna(0) != want).sum()) + int((~got.index.isin(want.index)).sum())
            # keys are unique iff every polytope's rows form one run triang_id = 0, 1, ..., n - 1
            starts = np.concatenate(run_starts) if run_starts else np.array([], dtype=np.int64)
            _, cnts = np.unique(starts, return_counts=True)
            split_runs = int((cnts > 1).sum())
            rec[f"{mode}/catalog"] = {"rows": n, "order_breaks_between_or_in_parts": nonincr,
                                      "triang_id_not_contiguous": noncontig, "polytopes_in_two_or_more_runs": split_runs,
                                      "geom_pointer_mismatches": ptr_bad,
                                      "polytopes_whose_rows_differ_from_" + ncol: cnt_bad}
            if noncontig or split_runs or ptr_bad or cnt_bad or wrong_h11:
                bad[h][f"{mode}/catalog"] = {"triang_id_not_contiguous": noncontig,
                                             "polytopes_in_two_or_more_runs": split_runs,
                                             "geom_pointer_mismatches": ptr_bad, "count_mismatch_polytopes": cnt_bad,
                                             "wrong_h11": wrong_h11}
        if rec:
            per[h] = rec
    if not per:
        raise Skip("no toric data parts in any local root")
    f["per_h11"] = per
    if bad:
        iss["key_or_pointer_defect"] = dict(bad)
    return out


@check("toric.ks_id", "toric: polytope_hash -> ks_id through ks_id_map, for every polytope present")
def toric_ks_id(ctx) -> Outcome:
    kmap = ctx.settings.ks_id_map
    if kmap is None:
        raise Skip("no ks_id_map given")
    out = Outcome()
    per, bad, missing_map = {}, {}, []
    for h in range(1, 13):
        p = parts(ctx, "polytope", h)
        if not p:
            continue
        t = pd.concat([ctx.data.frame(r, ["ks_id", "polytope_hash"]) for r in p], ignore_index=True)
        mp = kmap / f"h11_{h}.parquet"
        if not mp.is_file():
            per[h] = {"polytopes": len(t), "ks_id_map_present": False}
            missing_map.append(h)
            continue
        m = pd.read_parquet(mp, columns=["polytope_hash", "ks_id"]).rename(columns={"ks_id": "map_ks_id"})
        j = t.merge(m, on="polytope_hash", how="left")
        found = int(j.map_ks_id.notna().sum())
        equal = int((j.map_ks_id == j.ks_id).sum())
        per[h] = {"polytopes": len(t), "ks_id_map_rows": len(m), "found": found, "equal": equal,
                  "hash_unique_in_map": bool(not m.polytope_hash.duplicated().any())}
        if equal != len(t):
            bad[h] = {"polytopes": len(t), "not_found": len(t) - found, "different": found - equal}
    if not per:
        raise Skip("no toric polytope split in any local root")
    out.facts["per_h11"] = per
    out.facts["h11_not_local"] = [h for h in range(1, 13) if h not in per]
    if bad:
        out.issues["ks_id_mismatch"] = bad
    if missing_map:
        out.issues["ks_id_map_missing"] = {"h11": missing_map}
    return out


@check("toric.hash", "toric: polytope_hash recomputed from vertices on a sample (CYTools)", needs=("cytools",))
def toric_hash(ctx) -> Outcome:
    from cytools import Polytope

    out = Outcome()
    rng = np.random.default_rng(ctx.settings.seed)
    per, bad = {}, {}
    for h in range(1, 13):
        p = parts(ctx, "polytope", h)
        if not p:
            continue
        rel = p[int(rng.integers(len(p)))]
        t = ctx.data.frame(rel, ["ks_id", "polytope_hash", "vertices"])
        take = t.iloc[sorted(rng.choice(len(t), size=min(10, len(t)), replace=False))]
        eq = 0
        for r in take.itertuples(index=False):
            nf = Polytope(np.asarray([list(v) for v in r.vertices])).normal_form()
            hsh = hashlib.sha256(repr(tuple(tuple(int(x) for x in row) for row in np.asarray(nf))).encode()).hexdigest()
            eq += hsh == r.polytope_hash
        per[h] = {"sampled": len(take), "equal": eq}
        if eq != len(take):
            bad[h] = {"sampled": len(take), "different": len(take) - eq}
    out.facts["per_h11"] = per
    out.info["seed"] = ctx.settings.seed
    if bad:
        out.issues["hash_mismatch"] = bad
    return out


@check("toric.class_counts", "toric: polytope and FRST-class counts against arXiv:2310.06820 (Tables 1, 3)")
def toric_class_counts(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    ref1 = FRST_COUNTS_2310_06820["table_1"]
    ref3 = FRST_COUNTS_2310_06820["table_3"]
    diff = {}
    for h in sorted(set(ref1) | set(ref3)):
        p = parts(ctx, "polytope_catalog", h)
        if not p:
            continue
        t = pd.concat([ctx.data.frame(r, ["fav_N", "fav_M", "n_frst_classes"]) for r in p])
        rec = {}
        for flag in ("fav_N", "fav_M"):
            fav, non = t[t[flag]], t[~t[flag]]
            rec[flag] = {"polytopes": [len(fav), len(non)],
                         "frst_classes": [int(fav.n_frst_classes.sum()), int(non.n_frst_classes.sum())]}
        f[h] = rec
        d = rec["fav_N"]
        if h in ref1:
            want = {"polytopes": list(ref1[h]["polytopes"]), "frst_classes": list(ref1[h]["frst_classes"])}
            if d != want:
                diff[h] = {"fav_N": d, "arXiv:2310.06820 Table 1": want}
        else:
            got = {"polytopes": d["polytopes"][0], "frst_classes": d["frst_classes"][0]}
            if got != ref3[h]:
                diff[h] = {"fav_N favourable": got, "arXiv:2310.06820 Table 3": ref3[h]}
    if not f:
        raise Skip("no toric polytope_catalog at h11 = 1..7 in any local root")
    if diff:
        iss["class_counts_differ_from_2310_06820"] = diff
    return out


_ABS = re.compile(r"^(/|~/|[A-Za-z]:[\\/])")  # an absolute path (POSIX, home-relative or Windows)


@check("toric.provenance", "toric: provenance.json (absolute paths; the recorded CYTools revision)")
def toric_provenance(ctx) -> Outcome:
    out = Outcome()
    prov = ctx.data.json("toric/provenance.json")
    out.facts["keys"] = sorted(prov)
    paths = sorted(k for k, v in prov.items() if isinstance(v, str) and _ABS.match(v))
    if paths:
        out.issues["provenance_local_paths"] = {"keys": paths}
    if prov.get("cytools_git_sha") is None and not any("wheel" in k for k in prov):
        out.issues["cytools_revision_unrecorded"] = {"cytools_version": prov.get("cytools_version")}
    return out

