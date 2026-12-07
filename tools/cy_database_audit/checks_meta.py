r"""
Checks of metadata shared by the sub-datasets.

- ``schema.variants``: the Parquet schema of every local file of ``tdf``, ``cicy`` and ``kklt``, grouped per split;
  more than one variant in a split is type drift.
- ``meta.schema_json``: each sub-dataset's ``schema.json`` on the Hub (per-sub-dataset version and changelog; ASCII;
  whether the toric changelog asserts the mechanism behind the ambient vex phases).
"""

from __future__ import annotations

import collections
import json
import re

from .core import Outcome, Skip, check

SPLIT_PATTERNS = {
    "tdf/catalog": "tdf/catalog.parquet",
    "tdf/conifold_catalog": "tdf/conifold_catalog.parquet",
    "tdf/polytope": "tdf/polytope/*.parquet",
    "tdf/lcs_data": "tdf/lcs_data/h11_*/*.parquet",
    "tdf/gv": "tdf/gv/h11_*/*.parquet",
    "tdf/conifolds": "tdf/conifolds/h11_*/*.parquet",
    "cicy/catalog": "cicy/catalog.parquet",
    "cicy/lcs_data": "cicy/lcs_data/h11_*/*.parquet",
    "cicy/gv": "cicy/gv/*.parquet",
    "kklt/catalog": "kklt/catalog.parquet",
    "kklt/conifold_class_catalog": "kklt/conifold_class_catalog.parquet",
    "kklt/conifold_catalog": "kklt/conifold_catalog.parquet",
    "kklt/gv": "kklt/gv/h11_*/*.parquet",
}


def split_schemas(ctx, pattern: str) -> dict[str, list[str]]:
    r"""{signature: [relative paths]} over the local files matching ``pattern`` (cached per run)."""

    def make():
        out: dict[str, list[str]] = collections.defaultdict(list)
        for rel in ctx.data.rel_paths(pattern):
            s = ctx.data.schema(rel)
            out[", ".join(f"{n}:{t}" for n, t in zip(s.names, s.types))].append(rel)
        return dict(out)

    return ctx.cached(f"schemas:{pattern}", make)


@check("schema.variants", "tdf, cicy, kklt: Parquet schema variants per split (type drift; all-null columns)")
def schema_variants(ctx) -> Outcome:
    out = Outcome()
    variants, drift = {}, {}
    for split, pat in SPLIT_PATTERNS.items():
        v = split_schemas(ctx, pat)
        if not v:
            continue
        variants[split] = [{"columns": sig, "files": len(rels)} for sig, rels in sorted(v.items())]
        if len(v) > 1:
            cols: dict[str, set] = collections.defaultdict(set)
            for sig in v:
                for item in sig.split(", "):
                    name, _, typ = item.partition(":")
                    cols[name].add(typ)
            drift[split] = {c: sorted(t) for c, t in sorted(cols.items()) if len(t) > 1}
    if not variants:
        raise Skip("no tdf, cicy or kklt files in any local root")
    out.facts["variants"] = variants
    if drift:
        out.issues["type_drift"] = drift
    return out


_CP1252_UNDEFINED = {0x81, 0x8D, 0x8F, 0x90, 0x9D}


@check("meta.schema_json", "schema.json on the Hub: versions, changelogs, ASCII, the toric mechanism text",
       needs=("hub",))
def meta_schema_json(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    no_log, non_ascii = [], {}
    for sub in ("tdf", "cicy", "kklt", "toric"):
        raw = ctx.hub.raw(f"{sub}/schema.json")
        if raw is None:
            f[sub] = None
            continue
        txt = ctx.hub.text(f"{sub}/schema.json")
        doc = json.loads(txt)
        f[sub] = {"keys": sorted(doc), "schema_version": doc.get("schema_version"),
                  "changelog_entries": sorted(doc["changelog"]) if isinstance(doc.get("changelog"), dict)
                  else (len(doc["changelog"]) if isinstance(doc.get("changelog"), list) else None),
                  "bytes": len(raw)}
        if "changelog" not in doc:
            no_log.append(sub)
        na = [c for c in raw.decode("utf-8") if ord(c) > 127]
        if na:
            bad = sorted({c for c in na if _CP1252_UNDEFINED & set(c.encode("utf-8"))})
            non_ascii[sub] = {"non_ascii_characters": len(na), "distinct": len(set(na)),
                              "breaking_cp1252_decoding": bad}
        if sub == "toric":
            log = json.dumps(doc.get("changelog", ""))
            if re.search(r"star[- ]crossing", log, flags=re.I):
                iss["toric_changelog_asserts_mechanism"] = {"text_contains": "star-crossing"}
    if no_log:
        iss["no_changelog"] = {"sub_datasets": no_log}
    if non_ascii:
        iss["schema_json_not_ascii"] = non_ascii
    return out
