"""Tests of the cy-database audit in ``tools/`` (not part of the installed package).

The audit runs on a small synthetic dataset with the published layout, built in a temporary folder, and against a
fake Hub that serves the same files. Clean data must pass; every mutant must turn its checks to FAIL; the
mirror-symmetry reference for the quintic must reproduce Candelas et al. (1991).
"""

import fnmatch
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

from cy_database_audit import core, references  # noqa: E402
from cy_database_audit.checks_hub import parse_tables, parse_toric_bullets  # noqa: E402
from cy_database_audit.checks_kklt_cicy import _fingerprint  # noqa: E402
from cy_database_audit.mutants import MUTANTS  # noqa: E402

# Candelas, de la Ossa, Green, Parkes, Nucl. Phys. B 359 (1991) 21
CDGP = [2875, 609250, 317206375, 242467530000, 229305888887625, 248249742118022000, 295091050570845659250]


# ------------------------------------------------------------------------------------------------------------------
# references
# ------------------------------------------------------------------------------------------------------------------

def test_quintic_reference_reproduces_cdgp_and_is_integral():
    n = references.quintic_gv(12)
    assert [int(n[d]) for d in range(1, 8)] == CDGP
    assert all(v.denominator == 1 for v in n.values())


def test_quintic_reference_mutants_fail():
    # kappa is a linear factor, and every quintic n_d is divisible by 5: kappa = 6 stays integral but leaves CDGP
    assert int(references.quintic_gv(1, kappa=6)[1]) != CDGP[0]
    src = Path(references.__file__).read_text()
    for old, new in (("Fraction(-(5**5))", "Fraction(-(5**5 - 1))"),
                     ("g = [a[m] * 5 * (harm", "g = [a[m] * 4 * (harm")):
        assert src.count(old) == 1
        ns: dict = {}
        exec(compile(src.replace(old, new), "mutant", "exec"), ns)
        assert any(v.denominator != 1 for v in ns["quintic_gv"](6).values())


def test_float_signature():
    assert references.float_signature(2**60)                      # representable
    assert references.float_signature(248249742118022000)          # a float64 printed with 17 digits
    assert not references.float_signature(295091050570845659250)   # the exact n7
    assert references.float_signature(int(float(295091050570845659250)))


# ------------------------------------------------------------------------------------------------------------------
# a synthetic dataset
# ------------------------------------------------------------------------------------------------------------------

E = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
P1 = E + [[-1, -1, -1, -1]]                      # a simplex
P2 = E + [[-x for x in v] for v in E]            # the cross-polytope
KAPPA = {"a": ([(0, 0, 0, 1), (0, 1, 2, 2), (1, 1, 1, 3)], [10, 20, 30]),
         "b": ([(0, 0, 0, 4), (0, 1, 2, 5), (2, 2, 2, 6)], [11, 21, 31]),
         "c": ([(0, 0, 1, 7), (1, 2, 2, 8)], [12, 22, 32])}
TORIC = [(0, 0, "a"), (0, 1, "b"), (1, 0, "c")]  # (ks_id, triang_id, kappa) of the FRST classes at h11 = 3
LIST_I64 = pa.list_(pa.int64())
LL_I64 = pa.list_(pa.list_(pa.int64()))


def _w(root: Path, rel: str, cols: dict, schema: dict | None = None):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: pa.array(v, type=(schema or {}).get(k)) for k, v in cols.items()}
    pq.write_table(pa.table(arrays), p)


def _coo(name):
    rows, c2 = KAPPA[name]
    i, j, k, v = (list(x) for x in zip(*rows))
    return i, j, k, v, c2


def build(root: Path, offset: int = 0) -> Path:
    """The synthetic dataset; TDF's ks_id is toric's + ``offset``."""
    ksmap = root / "ks_id_map"
    _w(root, "ks_id_map/h11_3.parquet", {"ks_id": [0, 1], "polytope_hash": ["h0", "h1"], "h12": [50, 60]})
    # toric, h11 = 3
    _w(root, "toric/polytope/h11_3/data-00000.parquet",
       {"h11": [3, 3], "ks_id": [0, 1], "polytope_hash": ["h0", "h1"], "vertices": [P1, P2],
        "glsm_charge_matrix": [[[1]], [[1]]], "cy_basis": [[0, 1, 2], [0, 1, 2]], "n_components": [[1], [1]]},
       {"vertices": LL_I64, "glsm_charge_matrix": LL_I64, "cy_basis": pa.list_(pa.int16()),
        "n_components": pa.list_(pa.int16())})
    _w(root, "toric/polytope_catalog/h11_3/data-00000.parquet",
       {"h11": [3, 3], "ks_id": [0, 1], "h12": [50, 60], "polytope_hash": ["h0", "h1"], "fav_N": [True, True],
        "fav_M": [True, True], "trilayer": [True, True], "n_rigids": [0, 0], "n_rigids_dual": [60, 70],
        "n_frsts": [2, 1], "n_ntfe_frsts": [2, 1], "n_frst_classes": [2, 1], "oob_dim": [7, 7],
        "basis_dim": [3, 3]}, {"oob_dim": pa.int16()})
    _w(root, "toric/frst/catalog/h11_3/data-00000.parquet",
       {"h11": [3] * 3, "ks_id": [k for k, _, _ in TORIC], "triang_id": [t for _, t, _ in TORIC],
        "h12": [50, 50, 60], "fav_N": [True] * 3, "fav_M": [True] * 3, "trilayer": [True] * 3,
        "wall_hash": [bytes([n]) * 32 for n in range(3)], "geom_shard_id": [0] * 3, "geom_row_index": [0, 1, 2]})
    geo = [_coo(n) for _, _, n in TORIC]
    _w(root, "toric/frst/geom/h11_3/data-00000.parquet",
       {"h11": [3] * 3, "ks_id": [k for k, _, _ in TORIC], "triang_id": [t for _, t, _ in TORIC],
        "heights": [[0.0, 1.0]] * 3, "intnums_coo_i": [g[0] for g in geo], "intnums_coo_j": [g[1] for g in geo],
        "intnums_coo_k": [g[2] for g in geo], "intnums_coo_v": [g[3] for g in geo], "c2": [g[4] for g in geo],
        "c2_origin": [0] * 3},
       {"h11": pa.int16(), "triang_id": pa.int32(), "intnums_coo_i": pa.list_(pa.int16()),
        "intnums_coo_j": pa.list_(pa.int16()), "intnums_coo_k": pa.list_(pa.int16()), "c2": pa.list_(pa.int32())})
    (root / "toric/manifest.json").write_text(json.dumps(
        {"buckets": {"h11_3": {"hash": "x", "complete": True, "has_vex": False, "n_polytopes": 2,
                               "n_frst_classes": 3}}}))
    (root / "toric/provenance.json").write_text(json.dumps({"cytools_version": "1.4.12", "cytools_git_sha": "abc"}))
    (root / "toric/schema.json").write_text(json.dumps({"schema_version": 3, "changelog": {"3": "phases"}}))

    # tdf, h11 = 3: polytopes P1 and P2 with ks_id = toric's + offset; models (P1, 0, a), (P1, 1, b), (P2, 0, c)
    k1, k2 = 0 + offset, 1 + offset
    models = [(k1, 0, "a"), (k1, 1, "b"), (k2, 0, "c")]
    _w(root, "tdf/polytope/data-00000.parquet",
       {"ks_id": [k1, k2], "h11": [3, 3], "h12": [50, 60], "polytope_points": [P1 + [[0, 0, 0, 0]], P2 + [[0, 0, 0, 0]]],
        "glsm_charge_matrix": [[[1]], [[1]]], "fav_N": [True, True], "fav_M": [True, True],
        "trilayer": [True, True], "n_rigids_dual": [60, 70]},
       {"polytope_points": LL_I64, "glsm_charge_matrix": LL_I64})
    g = [_coo(n) for _, _, n in models]
    _w(root, "tdf/lcs_data/h11_3/data-00000.parquet",
       {"ks_id": [m[0] for m in models], "triang_id": [m[1] for m in models], "h11": [3] * 3, "h12": [50, 50, 60],
        "chi": [-94, -94, -114], "heights": [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]],
        "intnums_coo_i": [x[0] for x in g], "intnums_coo_j": [x[1] for x in g], "intnums_coo_k": [x[2] for x in g],
        "intnums_coo_v": [x[3] for x in g], "c2": [x[4] for x in g]},
       {"intnums_coo_i": LIST_I64, "intnums_coo_j": LIST_I64, "intnums_coo_k": LIST_I64, "intnums_coo_v": LIST_I64,
        "c2": LIST_I64})
    _w(root, "tdf/gv/h11_3/data-00000.parquet",
       {"ks_id": [m[0] for m in models], "triang_id": [m[1] for m in models], "h11": [3] * 3, "h12": [50, 50, 60],
        "gv_charges": [[[1, 0, 0]]] * 3, "gv_invariants": [["3"], ["5"], ["7"]]},
       {"gv_charges": LL_I64, "gv_invariants": pa.list_(pa.string())})
    _w(root, "tdf/conifolds/h11_3/data-00000.parquet",
       {"ks_id": [k1], "triang_id": [0], "h11": [3], "h12": [50], "conifold_id": [0]})
    _w(root, "tdf/catalog.parquet",
       {"ks_id": [m[0] for m in models], "triang_id": [m[1] for m in models], "h11": [3] * 3, "h12": [50, 50, 60],
        "chi": [-94, -94, -114], "lcs_shard_id": [0] * 3, "lcs_row_index": [0, 1, 2], "gv_shard_id": [0] * 3,
        "gv_row_index": [0, 1, 2], "has_gv": [True] * 3, "n_conifolds": [1, 0, 0],
        "conifold_shard_id": [0, None, None], "polytope_shard_id": [0] * 3, "polytope_row_index": [0, 0, 1]},
       {"conifold_shard_id": pa.int64()})
    _w(root, "tdf/conifold_catalog.parquet",
       {"h11": [3], "ks_id": [k1], "triang_id": [0], "conifold_id": [0], "conifold_shard_id": [0],
        "conifold_row_index": [0]})
    (root / "tdf/schema.json").write_text(json.dumps({"schema_version": 1, "changelog": {"1": "first"}}))

    # kklt over P1
    _w(root, "kklt/catalog.parquet", {"ks_id": [k1], "h11": [3], "h12": [50], "chi": [-94], "n_rigids_dual": [60],
                                       "Q": [55], "n_coni_classes": [1]})
    _w(root, "kklt/conifold_class_catalog.parquet", {"ks_id": [k1], "coni_class_id": [0], "h11": [3], "h12": [50],
                                                     "n_conifolds_in_class": [1]})
    _w(root, "kklt/conifold_catalog.parquet",
       {"ks_id": [k1], "coni_class_id": [0], "coni_id": [0], "h11": [3], "h12": [50], "triang_id": [0],
        "tdf_conifold_id": [0], "tdf_status": ["ok"], "gv_kklt_shard_id": [0], "gv_kklt_row_index": [0]})
    _w(root, "kklt/gv/h11_3/data-00000.parquet",
       {"ks_id": [k1], "coni_class_id": [0], "coni_id": [0], "h11": [3], "h12": [50], "gv_charges": [[[1, 0, 0]]],
        "gv_invariants": [["3"]]}, {"gv_charges": LL_I64, "gv_invariants": pa.list_(pa.string())})
    import pandas as pd

    fp = _fingerprint(pd.read_parquet(root / "tdf/catalog.parquet"), pd.read_parquet(root / "tdf/conifold_catalog.parquet"))
    (root / "kklt/schema.json").write_text(json.dumps({"schema_version": 1, "tdf_catalog_sha256": fp,
                                                       "changelog": {"1": "first"}}))

    # cicy: the quintic, in X's own Hodge convention, with exact GV invariants as decimal strings
    _w(root, "cicy/catalog.parquet",
       {"cicy_id": [7890], "h11": [1], "h12": [101], "chi": [-200], "lcs_shard_id": [0], "lcs_row_index": [0],
        "gv_shard_id": [0], "gv_row_index": [0], "has_gv": [True]})
    _w(root, "cicy/lcs_data/h11_1/data-00000.parquet",
       {"cicy_id": [7890], "h11": [1], "h12": [101], "chi": [-200], "intnums_coo_i": [[0]], "intnums_coo_j": [[0]],
        "intnums_coo_k": [[0]], "intnums_coo_v": [[5]], "c2": [[50.0]], "basis_change": [[[1]]],
        "kahler_generators": [[[1]]], "mori_rays": [[[1]]],
        "extra_data": [json.dumps({"h11": 1, "h12": 101, "Kahler favorable": True})]},
       {"basis_change": LL_I64, "kahler_generators": LL_I64, "mori_rays": LL_I64})
    q = references.quintic_gv(10)
    _w(root, "cicy/gv/data-00000.parquet",
       {"cicy_id": [7890], "h11": [1], "h12": [101], "gv_charges": [[[d] for d in range(1, 11)]],
        "gv_invariants": [[str(int(q[d])) for d in range(1, 11)]]},
       {"gv_charges": LL_I64, "gv_invariants": pa.list_(pa.string())})
    (root / "cicy/schema.json").write_text(json.dumps({"schema_version": 1, "changelog": {"1": "first"}}))

    # cards
    (root / "README.md").write_text(
        "---\nlicense: gpl-3.0\nconfigs:\n  - config_name: toric_frst_catalog\n    data_files:\n      - split: train\n"
        "        path: toric/frst/catalog/h11_*/**/data-*.parquet\n---\n\n# cy-database\n\n"
        "`toric/` holds **3** FRST phases over 2 polytopes, plus **0** VEX phases.\n")
    (root / "tdf/README.md").write_text(
        "# TDF\n\n## Catalogue schema\n\n| Column | Type | Description |\n|---|---|---|\n"
        "| `ks_id`, `triang_id`, `h11`, `h12`, `chi` | `int64` | keys |\n"
        "| `lcs_shard_id`, `lcs_row_index`, `gv_shard_id`, `gv_row_index`, `n_conifolds`, `polytope_shard_id`, "
        "`polytope_row_index` | `int64` | pointers |\n| `conifold_shard_id` | `Int64` (nullable) | x |\n"
        "| `has_gv` | `bool` | x |\n")
    for sub in ("cicy", "kklt", "toric"):
        (root / f"{sub}/README.md").write_text(f"# {sub}\n")
    return ksmap


class FakeHub:
    """Serves the synthetic dataset the way :class:`core.Hub` serves the Hub."""

    def __init__(self, root: Path, mutant=None):
        self.root, self.mutant, self.sha = root, mutant, "f" * 40
        self.last_modified = "2026-01-01"

    def tree(self):
        out = []
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root).as_posix()
            if not p.is_file() or rel.startswith("ks_id_map/"):
                continue
            b = p.read_bytes()
            lfs = p.suffix == ".parquet"
            out.append({"path": rel, "size": len(b), "lfs_sha256": hashlib.sha256(b).hexdigest() if lfs else None,
                        "blob_id": None if lfs else hashlib.sha1(b"blob %d\x00" % len(b) + b).hexdigest()})
        return self.mutant.hub_tree(out) if self.mutant else out

    def text(self, path):
        p = self.root / path
        if not p.is_file():
            return None
        s = p.read_text(encoding="utf-8")
        return self.mutant.hub_text(path, s) if self.mutant else s

    def raw(self, path):
        p = self.root / path
        return p.read_bytes() if p.is_file() else None

    def glob(self, pattern):
        rx = re.escape(pattern).replace(r"\*\*/", "(?:.*/)?").replace(r"\*", "[^/]*")
        return sorted(e["path"] for e in self.tree() if re.fullmatch(rx, e["path"]))

    def tags_at_revision(self):
        return ["v-test"]


@pytest.fixture
def fake_hub(monkeypatch):
    holder = {}

    def hub(self):
        if "root" not in holder:
            raise core.Skip("offline")
        return FakeHub(holder["root"], self.mutant)

    monkeypatch.setattr(core.Context, "hub", property(hub))
    return holder


def _settings(root: Path, ksmap: Path) -> core.Settings:
    return core.Settings(roots=[root], ks_id_map=ksmap, offline=False, use_cytools=False)


def _run(root, ksmap, ids=None, expectations=None, mutant=None):
    ids = ids or [c for c, chk in core.CHECKS.items() if "cytools" not in chk.needs]
    return core.run(_settings(root, ksmap), ids, expectations or {"checks": {}}, log=lambda s: None, mutant=mutant)


def _status(rep):
    return {r["id"]: r["status"] for r in rep["records"]}


def test_clean_dataset_passes(tmp_path, fake_hub):
    ksmap = build(tmp_path, offset=0)
    fake_hub["root"] = tmp_path
    rep = _run(tmp_path, ksmap)
    st = _status(rep)
    errors = {r["id"]: r.get("error") or r.get("differences") for r in rep["records"] if r["status"] != "PASS"}
    # clean data have three expected findings: the KKLT fingerprint recipe omits h11 by construction; the synthetic
    # h11 = 3 bucket (2 polytopes) is not the paper's (244); the synthetic cards are minimal
    assert {k for k, v in st.items() if v != "PASS"} == {"kklt.fingerprint", "toric.class_counts", "hub.cards"}, \
        errors
    rec = {r["id"]: r for r in rep["records"]}
    cards = rec["hub.cards"]["issues"]
    assert set(cards) == {"card_columns"}
    assert "tdf/catalog.parquet" not in cards["card_columns"]["tdf/README.md"]   # its table matches the data
    assert cards["card_columns"]["tdf/README.md"]["tdf/gv/h11_*/*.parquet"] == "no column table"
    assert rec["hub.cards"]["facts"]["toric_counts_on_cards"]["README.md"] == {"frst_phases": 3, "polytopes": 2,
                                                                                "vex_phases": 0}
    assert set(rec["kklt.fingerprint"]["issues"]) == {"fingerprint_omits_h11"}
    assert rec["tdf.ks_id"]["facts"]["per_h11"]["3"]["offsets"] == {"0": 2}
    assert rec["tdf.equivalence"]["facts"]["in_basis_exact_match"]["3"]["exact_match"] == 3
    assert rec["tdf.equivalence"]["facts"]["in_basis_exact_match"]["3"]["basis_control_match_among_the_others"] == 0
    assert rec["tdf.equivalence"]["facts"]["in_basis_exact_match"]["3"]["models_invariant_under_the_basis_swap"] == 0
    assert rec["gv.quintic"]["facts"]["n_d"]["10"]["exact"] is True
    cc = rec["toric.class_counts"]["issues"]["class_counts_differ_from_2310_06820"]["3"]
    assert cc["fav_N"] == {"polytopes": [2, 0], "frst_classes": [3, 0]}
    assert cc["arXiv:2310.06820 Table 1"] == {"polytopes": [243, 1], "frst_classes": [274, 1]}


def test_shifted_ks_id_is_reported(tmp_path, fake_hub):
    ksmap = build(tmp_path, offset=1)
    rep = _run(tmp_path, ksmap, ids=["tdf.ks_id"])
    r = rep["records"][0]
    assert r["status"] == "FAIL"
    assert r["facts"]["per_h11"]["3"]["offsets"] == {"1": 2}
    assert r["issues"]["ks_id_not_canonical"]["3"]["offset_nonzero"] == 2


def test_pinned_expectations_pass_and_every_mutant_fails(tmp_path, fake_hub):
    ksmap = build(tmp_path, offset=1)  # the published state: a known issue, pinned
    fake_hub["root"] = tmp_path
    first = _run(tmp_path, ksmap)
    exp = {"checks": {r["id"]: {"facts": r["facts"], "issues": r["issues"]} for r in first["records"]
                      if "facts" in r}}
    again = _status(_run(tmp_path, ksmap, expectations=exp))
    assert set(again.values()) <= {"PASS", "KNOWN"}, again
    assert again["tdf.ks_id"] == "KNOWN"
    missed = {}
    for name, cls in MUTANTS.items():
        ids = [t for t in cls.targets if "cytools" not in core.CHECKS[t].needs]
        if not ids:
            continue
        rep = _run(tmp_path, ksmap, ids=ids, expectations=exp, mutant=cls())
        st = _status(rep)
        if any(s != "FAIL" for s in st.values()):
            missed[name] = st
    assert not missed, missed


def test_card_parsers():
    card = ("## Catalogue schema\n\n| Column | Type | Description |\n|---|---|---|\n"
            "| `ks_id`, `h11` | `int64` | keys |\n| `gv_shard_id` | `Int64` (nullable) | x |\n"
            "| `kahler_generators` | see *Known issues* | x |\n\n### `extra/`\n\n| Column | Description |\n|---|---|\n"
            "| `chi` | x |\n| ... | more |\n")
    t = parse_tables(card)
    assert t[0] == ("Catalogue schema", {"ks_id": "int64", "h11": "int64", "gv_shard_id": "int64",
                                          "kahler_generators": None})
    assert t[1] == ("`extra/`", {"chi": None})
    toric = ("### Schemas\n\n- **`{mode}/geom/`** (per phase): `h11, ks_id, triang_id, heights:list<float>` "
             "(**verbatim**), `intnums_coo_{i,j,k}:list<int16>` + `intnums_coo_v:list<int64>`, `c2:list<int32>` "
             "(length `oob_dim`; \\(h^{1,1}+4\\)).\n- **`{mode}/catalog/`** (thin): `h11, ks_id`. `polytope_hash` is "
             "**not** stored; `phase_id` is derived.\n- **`polytope/`** (shared): `h11, ks_id`\n\nBucketed by h11.\n")
    b = parse_toric_bullets(toric)
    assert set(b) == {"{mode}/geom/", "{mode}/catalog/", "polytope/"}
    assert set(b["{mode}/geom/"]) == {"h11", "ks_id", "triang_id", "heights", "intnums_coo_i", "intnums_coo_j",
                                      "intnums_coo_k", "intnums_coo_v", "c2"}   # not the remark's `oob_dim`
    assert set(b["{mode}/catalog/"]) == {"h11", "ks_id"}                       # not the prose's `polytope_hash`


def test_tools_are_not_part_of_the_installed_package():
    from setuptools import find_packages

    pkgs = find_packages(where=str(REPO), include=["stringforge", "stringforge.*"])
    assert pkgs and all(p == "stringforge" or p.startswith("stringforge.") for p in pkgs)
    assert not any("cy_database_audit" in p for p in pkgs)


def test_compare_statuses():
    out = core.Outcome(facts={"n": 1}, issues={"x": {"k": 2}})
    assert core.compare(out, None)[0] == "FAIL"
    assert core.compare(out, {"facts": {"n": 1}, "issues": {"x": {"k": 2}}}) == ("KNOWN", [])
    assert core.compare(out, {"facts": {"n": 2}, "issues": {"x": {"k": 2}}})[0] == "FAIL"
    assert core.compare(core.Outcome(facts={"n": 1}), {"facts": {"n": 1}, "issues": {"x": {}}})[0] == "FAIL"
    assert core.compare(core.Outcome(facts={1: 1}), {"facts": {"1": 1}}) == ("PASS", [])  # keys normalised


def test_fnmatch_used_for_internals():
    from cy_database_audit.checks_hub import INTERNALS

    assert INTERNALS.search("tdf/.DS_Store") and INTERNALS.search("tdf/manifest.json")
    assert not INTERNALS.search("toric/manifest.json")
    assert fnmatch.fnmatch("data-00001.parquet", "data-*.parquet")
