"""Regression tests for the reader defects found in the cy-database audit of 2026-11-26 and its reviews.

1. **CICY query swap.** ``LCSDatabase.query`` / ``query_conifolds`` / ``info`` swapped ``h11`` and
   ``h12`` unconditionally, although the ``cicy`` catalogue already stores the mirror convention
   (``h11`` = h21(X)).  ``LCSDatabase(dataset="cicy").query(h12=1)`` therefore filtered on
   h21(X) = 1 and returned no rows, although five CICYs (the quintic among them) have h11(X) = 1.
2. **Silently skipped filters.** ``query(D3_tadpole_max=...)`` was skipped when the catalogue had no
   ``D3_tadpole`` column (the published ``tdf`` catalogue has none), and likewise the conifold filters
   on ``cicy`` (no ``n_conifolds``).  ``KKLTDatabase.query`` dropped all five such filters by design.
   The result was then not restricted by that filter.  They now raise ``ValueError``.
3. **Unchecked row pointers.** ``load`` took shard rows by the catalogue's ``(shard_id, row_index)``
   without checking that the row belongs to the requested model.  A catalogue and shards from
   different revisions could return another model's geometry.  ``CatalogMismatchError`` now.
4. **Ambiguous TDF lookups.** ``KKLTDatabase.load`` and ``LCSDatabase.load_from_conifold_row`` looked up
   the TDF model by ``(ks_id, triang_id)`` alone, which is ambiguous across h11 (84 of the 54,039 KKLT
   conifolds; 5,903 of the 3,934,640 TDF conifold-catalogue rows).
5. **Conifolds across two shards.** ``load(include_conifolds=...)`` and ``KKLTDatabase.load_dataframes``
   read only the catalogue's ``conifold_shard_id``, but the conifold rows of 2,022 published tdf models
   continue in the next shard, so those conifolds could not be loaded.  The next shard is now read when
   needed; shards that disagree with ``n_conifolds`` raise ``CatalogMismatchError``, and a shard missing
   from an offline cache raises ``FileNotFoundError``.
6. **``include_conifolds="all"``** built its trees before ``maximum_degree`` was set, so ``lcs_tree``
   failed on ``None > 0``.

The stub tests never touch the network; the data-backed tests (at the end) skip without the local build.
"""

import math
import os

import pandas as pd
import pytest

from stringforge.cy_io import CatalogMismatchError, CYDatabase, _check_row_key
from stringforge.lcs_database import LCSDatabase


def _with_catalog(db, rows, monkeypatch):
    """Give *db* an in-memory catalogue and stop it from fetching one."""
    db._catalog = pd.DataFrame(rows)
    monkeypatch.setattr(db, "_ensure_catalog", lambda: None)
    return db


# Stored cicy rows are in the MIRROR convention: h11 = h21(X), h12 = h11(X), chi = -chi(X).
_CICY_ROWS = [
    {"cicy_id": 7890, "h11": 101, "h12": 1, "chi": 200, "has_gv": True},    # the quintic
    {"cicy_id": 103, "h11": 18, "h12": 14, "chi": 8, "has_gv": False},
    # A row whose STORED h11 is 1 (h21(X) = 1): the unconditional swap selected it for h12=1.
    {"cicy_id": 9999, "h11": 1, "h12": 5, "chi": -8, "has_gv": False},
]


# ---------------------------------------------------------------------------- #
# 1. the cicy query swap
# ---------------------------------------------------------------------------- #
def test_cicy_query_filters_the_mirror_h12_without_swapping(tmp_path, monkeypatch):
    db = _with_catalog(LCSDatabase(dataset="cicy", cache_dir=str(tmp_path), offline=True),
                       _CICY_ROWS, monkeypatch)
    out = db.query(h12=1)
    assert list(out["cicy_id"]) == [7890], "h12=1 (mirror) must select h11(X)=1, i.e. the quintic"
    assert (int(out.iloc[0]["h11"]), int(out.iloc[0]["h12"])) == (101, 1), "columns must not be relabelled"
    assert "chi" not in out.columns


def test_cicy_query_h11_selects_the_stored_h11(tmp_path, monkeypatch):
    db = _with_catalog(LCSDatabase(dataset="cicy", cache_dir=str(tmp_path), offline=True),
                       _CICY_ROWS, monkeypatch)
    assert list(db.query(h11=101)["cicy_id"]) == [7890]


def test_cicy_info_reports_the_stored_ranges_as_mirror_ranges(tmp_path, monkeypatch, capsys):
    db = _with_catalog(LCSDatabase(dataset="cicy", cache_dir=str(tmp_path), offline=True),
                       _CICY_ROWS, monkeypatch)
    db.info()
    text = capsys.readouterr().out
    assert "h11 range    : 1 – 101" in text, text
    assert "h12 range    : 1 – 14" in text, text


def test_tdf_info_still_swaps(tmp_path, monkeypatch, capsys):
    rows = [{"ks_id": 10, "triang_id": 0, "h11": 2, "h12": 272, "chi": -540, "has_gv": True,
             "n_conifolds": 1}]
    db = _with_catalog(LCSDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True), rows,
                       monkeypatch)
    db.info()
    text = capsys.readouterr().out
    assert "h11 range    : 272 – 272" in text and "h12 range    : 2 – 2" in text, text


def _with_conifold_catalog(db, rows, monkeypatch):
    """Give *db* an in-memory conifold catalogue and stop it from fetching one."""
    db._conifold_catalog = pd.DataFrame(rows)
    monkeypatch.setattr(db, "_ensure_conifold_catalog", lambda: None)
    return db


def test_tdf_query_conifolds_swaps_filters_and_columns(tmp_path, monkeypatch):
    """tdf stores the catalogue convention: mirror h12=2 is catalogue h11=2, and the columns are relabelled."""
    rows = [{"ks_id": 10, "triang_id": 0, "conifold_id": 0, "h11": 2, "h12": 272, "chi": -540, "ncf": 2},
            {"ks_id": 11, "triang_id": 0, "conifold_id": 0, "h11": 272, "h12": 2, "chi": 540, "ncf": 2}]
    db = _with_conifold_catalog(LCSDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True), rows,
                                monkeypatch)
    out = db.query_conifolds(h12=2)
    assert list(out["ks_id"]) == [10]
    assert (int(out.iloc[0]["h11"]), int(out.iloc[0]["h12"])) == (272, 2)
    assert "chi" not in out.columns


def test_cicy_query_conifolds_does_not_swap(tmp_path, monkeypatch):
    rows = [{"cicy_id": 7890, "conifold_id": 0, "h11": 101, "h12": 1, "chi": 200, "ncf": 2},
            {"cicy_id": 9999, "conifold_id": 0, "h11": 1, "h12": 5, "chi": -8, "ncf": 2}]
    db = _with_conifold_catalog(LCSDatabase(dataset="cicy", cache_dir=str(tmp_path), offline=True), rows,
                                monkeypatch)
    out = db.query_conifolds(h12=1)
    assert list(out["cicy_id"]) == [7890]
    assert (int(out.iloc[0]["h11"]), int(out.iloc[0]["h12"])) == (101, 1)


# ---------------------------------------------------------------------------- #
# 2. filters that cannot be applied
# ---------------------------------------------------------------------------- #
_TDF_ROWS = [
    {"ks_id": 10, "triang_id": 0, "h11": 2, "h12": 272, "chi": -540, "has_gv": True, "n_conifolds": 3},
    {"ks_id": 11, "triang_id": 0, "h11": 3, "h12": 111, "chi": -216, "has_gv": False, "n_conifolds": 0},
]


def test_d3_tadpole_max_raises_on_a_catalogue_without_the_column(tmp_path, monkeypatch):
    db = _with_catalog(CYDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True), _TDF_ROWS,
                       monkeypatch)
    with pytest.raises(ValueError, match="D3_tadpole"):
        db.query(D3_tadpole_max=48)


def test_d3_tadpole_max_still_filters_when_the_column_exists(tmp_path, monkeypatch):
    rows = [dict(r, D3_tadpole=d) for r, d in zip(_TDF_ROWS, (10, 100))]
    db = _with_catalog(CYDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True), rows,
                       monkeypatch)
    assert list(db.query(D3_tadpole_max=48)["ks_id"]) == [10]


@pytest.mark.parametrize("kwargs", [{"has_conifolds": True}, {"has_conifolds": False},
                                    {"n_conifolds_min": 1}, {"n_conifolds_max": 0}])
def test_conifold_filters_raise_on_a_catalogue_without_n_conifolds(tmp_path, monkeypatch, kwargs):
    db = _with_catalog(CYDatabase(dataset="cicy", cache_dir=str(tmp_path), offline=True), _CICY_ROWS,
                       monkeypatch)
    with pytest.raises(ValueError, match="n_conifolds"):
        db.query(**kwargs)


def test_has_gv_raises_on_a_catalogue_without_the_column(tmp_path, monkeypatch):
    rows = [{k: v for k, v in r.items() if k != "has_gv"} for r in _TDF_ROWS]
    db = _with_catalog(CYDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True), rows,
                       monkeypatch)
    with pytest.raises(ValueError, match="has_gv"):
        db.query(has_gv=True)


def test_applicable_filters_are_unchanged(tmp_path, monkeypatch):
    db = _with_catalog(CYDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True), _TDF_ROWS,
                       monkeypatch)
    assert list(db.query(has_conifolds=True)["ks_id"]) == [10]
    assert list(db.query(has_gv=False)["ks_id"]) == [11]
    assert list(db.query(n_conifolds_min=1, n_conifolds_max=3)["ks_id"]) == [10]
    assert len(db.query()) == 2


def test_lcs_query_passes_the_error_through(tmp_path, monkeypatch):
    db = _with_catalog(LCSDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True), _TDF_ROWS,
                       monkeypatch)
    with pytest.raises(ValueError, match="D3_tadpole"):
        db.query(h12=2, has_conifolds=True, D3_tadpole_max=48)   # the old tutorial call


def test_sample_goes_through_query_and_raises(tmp_path, monkeypatch):
    """``sample`` filters through ``query``, so a named filter without its column raises there too."""
    db = _with_catalog(LCSDatabase(dataset="cicy", cache_dir=str(tmp_path), offline=True), _CICY_ROWS,
                       monkeypatch)
    with pytest.raises(ValueError, match="n_conifolds"):
        db.sample(n=1, has_conifolds=True)


@pytest.mark.parametrize("name, value", [("has_conifolds", True), ("n_conifolds_min", 1),
                                         ("n_conifolds_max", 2), ("has_gv", True),
                                         ("D3_tadpole_max", 48)])
def test_kklt_query_raises_for_the_filters_it_cannot_apply(tmp_path, monkeypatch, name, value):
    db = LCSDatabase("kklt", cache_dir=str(tmp_path), offline=True)
    monkeypatch.setattr(db, "query_polytopes", lambda **kw: pd.DataFrame([{"ks_id": 1, "h11": 3}]))
    with pytest.raises(ValueError, match=name):
        db.query(**{name: value})


def test_kklt_query_still_forwards_the_supported_filters(tmp_path, monkeypatch):
    db = LCSDatabase("kklt", cache_dir=str(tmp_path), offline=True)
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return pd.DataFrame([{"ks_id": 1, "h11": 3}])

    monkeypatch.setattr(db, "query_polytopes", fake)
    out = db.query(h11=95, Q_min=100, has_gv=None)
    assert len(out) == 1
    assert seen == {"h11": 95, "h12": None, "Q_min": 100}


@pytest.mark.parametrize("name, col", [("Q_min", "Q"), ("Q_max", "Q"),
                                       ("n_rigids_dual_min", "n_rigids_dual"),
                                       ("n_coni_classes_min", "n_coni_classes"),
                                       ("n_coni_classes_max", "n_coni_classes")])
def test_kklt_query_polytopes_raises_for_a_missing_column(tmp_path, monkeypatch, name, col):
    full = {"ks_id": 1, "h11": 3, "h12": 99, "Q": 104, "n_rigids_dual": 120, "n_coni_classes": 1}
    db = LCSDatabase("kklt", cache_dir=str(tmp_path), offline=True)
    db._catalog = pd.DataFrame([{k: v for k, v in full.items() if k != col}])
    monkeypatch.setattr(db, "_ensure_catalog", lambda: None)
    with pytest.raises(ValueError, match=f"`{name}`.*'{col}'"):
        db.query_polytopes(**{name: 5})
    db._catalog = pd.DataFrame([full])                       # with the column it filters
    assert isinstance(db.query_polytopes(**{name: 5}), pd.DataFrame)


# ---------------------------------------------------------------------------- #
# 3. row keys
# ---------------------------------------------------------------------------- #
def test_check_row_key_accepts_the_right_row():
    row = pd.Series({"ks_id": 10, "triang_id": 0, "h11": 2, "c2": [1, 2]})
    _check_row_key(row, {"ks_id": 10, "triang_id": 0, "h11": 2}, "here")
    _check_row_key(row, {"ks_id": 10, "triang_id": None}, "here")     # None is not checked
    _check_row_key({"cicy_id": 7890, "h11": 101}, {"cicy_id": 7890}, "here")   # a plain mapping


@pytest.mark.parametrize("row, pattern", [({"cicy_id": 7884, "h11": 101}, r"cicy_id=7884 \(expected 7890\)"),
                                          ({"h11": 101}, "lacks the key column")])
def test_check_row_key_refuses_a_plain_mapping_of_another_model(row, pattern):
    with pytest.raises(CatalogMismatchError, match=pattern):
        _check_row_key(row, {"cicy_id": 7890}, "here")


@pytest.mark.parametrize("missing", ["ks_id", "triang_id"])
def test_check_row_key_refuses_a_row_without_a_key_column(missing):
    """In an ``lcs_data/h11_N`` shard every row has h11 = N, so h11 alone cannot tell rows apart."""
    row = pd.Series({k: v for k, v in {"ks_id": 10, "triang_id": 0, "h11": 2, "c2": [1]}.items()
                     if k != missing})
    with pytest.raises(CatalogMismatchError, match=f"lacks the key column.*{missing}"):
        _check_row_key(row, {"ks_id": 10, "triang_id": 0, "h11": 2}, "here")


@pytest.mark.parametrize("bad", [{"ks_id": 11}, {"triang_id": 1}, {"h11": 3}])
def test_check_row_key_refuses_another_models_row(bad):
    row = pd.Series({"ks_id": 10, "triang_id": 0, "h11": 2})
    expected = {"ks_id": 10, "triang_id": 0, "h11": 2, **bad}
    with pytest.raises(CatalogMismatchError, match=next(iter(bad))):
        _check_row_key(row, expected, "lcs_data/h11_2 shard 0 row 0")


def test_check_row_key_treats_a_missing_value_as_a_mismatch():
    row = pd.Series({"ks_id": math.nan, "h11": 2})
    with pytest.raises(CatalogMismatchError):
        _check_row_key(row, {"ks_id": 10, "h11": 2}, "here")


@pytest.mark.parametrize("stored, want", [(10.9, 10), ("10", 10), (True, 1)])
def test_check_row_key_refuses_non_integral_stored_values(stored, want):
    """A bool is not a key, even where it equals the expected value as a number (True == 1)."""
    with pytest.raises(CatalogMismatchError):
        _check_row_key(pd.Series({"ks_id": stored, "h11": 2}), {"ks_id": want, "h11": 2}, "here")


def test_check_row_key_accepts_an_integral_float():
    _check_row_key(pd.Series({"ks_id": 10.0, "h11": 2}), {"ks_id": 10, "h11": 2}, "here")


def test_check_row_key_refuses_a_row_without_any_key_column():
    with pytest.raises(CatalogMismatchError, match="lacks the key column"):
        _check_row_key(pd.Series({"c2": [1]}), {"ks_id": 11, "h11": 3}, "here")


def test_check_row_key_skips_missing_expected_values():
    row = pd.Series({"ks_id": 10, "h11": 2})
    _check_row_key(row, {"ks_id": 10, "h11": pd.NA, "triang_id": math.nan}, "here")
    with pytest.raises(CatalogMismatchError, match="no key value"):
        _check_row_key(row, {"ks_id": None, "h11": pd.NA}, "here")   # nothing left to compare


@pytest.mark.parametrize("want", [10.5, "10"])
def test_check_row_key_refuses_a_non_integral_expected_value(want):
    """A corrupt catalogue key must not be skipped silently."""
    with pytest.raises(CatalogMismatchError, match="ks_id"):
        _check_row_key(pd.Series({"ks_id": 10, "h11": 2}), {"ks_id": want, "h11": 2}, "here")


@pytest.mark.parametrize("dataset, entry, shard_row", [
    ("tdf", {"ks_id": 10, "triang_id": 0, "h11": 2, "h12": 272, "chi": -540},
     {"ks_id": 11, "triang_id": 0, "h11": 2, "h12": 272}),
    ("cicy", {"cicy_id": 7890, "h11": 101, "h12": 1, "chi": 200},
     {"cicy_id": 7884, "h11": 101, "h12": 1}),
])
def test_load_refuses_a_row_of_another_model(tmp_path, monkeypatch, dataset, entry, shard_row):
    """The catalogue points at row 0, but row 0 belongs to another model (a stale cache)."""
    entry = dict(entry, lcs_shard_id=0, lcs_row_index=0, has_gv=False, n_conifolds=0)
    db = _with_catalog(LCSDatabase(dataset=dataset, cache_dir=str(tmp_path), offline=True), [entry],
                       monkeypatch)
    monkeypatch.setattr(db, "_fetch_shard", lambda split, shard_id: pd.DataFrame([shard_row]))
    key = {"ks_id": 10, "triang_id": 0} if dataset == "tdf" else {"cicy_id": 7890}
    with pytest.raises(CatalogMismatchError, match="does not belong.*" + next(iter(shard_row))):
        db.load(**key)


_TDF_ENTRY = {"ks_id": 10, "triang_id": 0, "h11": 2, "h12": 272, "chi": -540,
              "lcs_shard_id": 0, "lcs_row_index": 0, "gv_shard_id": 0, "gv_row_index": 0,
              "has_gv": True, "n_conifolds": 0, "polytope_shard_id": 0, "polytope_row_index": 0}


def _write(root, dataset, split, rows, shard=0):
    d = os.path.join(root, dataset, split)
    os.makedirs(d, exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(d, f"data-{shard:05d}.parquet"))


def _tdf_on_disk(root, cache_mode, *, lcs=None, gv=None, poly=None, entry=None, conifolds=None):
    """A tiny tdf cache on disk (one row per split), so the real _fetch_shard/_fetch_row paths run.

    *lcs*, *gv* and *poly* override columns of the model's row in that split (e.g. ``{"ks_id": 11}``
    makes it another model's row); *entry* overrides catalogue columns; *conifolds* is a list of
    conifold shards, each a list of rows.
    """
    _write(root, "tdf", "lcs_data/h11_2",
           [{"ks_id": 10, "triang_id": 0, "h11": 2, "h12": 272, **(lcs or {})}])
    _write(root, "tdf", "gv/h11_2", [{"ks_id": 10, "triang_id": 0, "h11": 2, "h12": 272,
                                      "gv_charges": [[1, 0]], "gv_invariants": [3.0], **(gv or {})}])
    _write(root, "tdf", "polytope", [{"ks_id": 10, "h11": 2, "h12": 272,
                                      "polytope_points": [[0, 0, 0, 0]], **(poly or {})}])
    for shard, rows in enumerate(conifolds or []):
        _write(root, "tdf", "conifolds/h11_2", rows, shard)
    db = LCSDatabase(dataset="tdf", cache_dir=str(root), offline=True, cache_mode=cache_mode)
    db._catalog = pd.DataFrame([{**_TDF_ENTRY, **(entry or {})}])
    db._ensure_catalog = lambda: None
    db._check_cache_size = lambda: None
    return db


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
@pytest.mark.parametrize("bad, split", [
    ({"lcs": {"ks_id": 11}}, "lcs_data"), ({"lcs": {"triang_id": 1}}, "lcs_data"),
    ({"lcs": {"h11": 3}}, "lcs_data"),
    ({"gv": {"ks_id": 11}}, "gv/"), ({"gv": {"triang_id": 1}}, "gv/"), ({"gv": {"h11": 3}}, "gv/"),
    ({"poly": {"ks_id": 11}}, "polytope"), ({"poly": {"h11": 3}}, "polytope"),
])
def test_each_load_site_refuses_a_row_of_another_model(tmp_path, cache_mode, bad, split):
    db = _tdf_on_disk(tmp_path, cache_mode, **bad)
    (col, val), = next(iter(bad.values())).items()
    with pytest.raises(CatalogMismatchError, match=rf"{split}.*{col}={val} \(expected"):
        db.load(ks_id=10, triang_id=0, include_gv=True, include_polytope=True)


def _spy_row_checks(monkeypatch, module):
    seen = []
    real = module._check_row_key
    monkeypatch.setattr(module, "_check_row_key",
                        lambda row, expected, where: (seen.append(where), real(row, expected, where)))
    return seen


def _load_ignoring_tree_errors(db, **kw):
    """Run load; building an lcs_tree from the stub rows may fail after the row checks have run."""
    try:
        db.load(**kw)
    except CatalogMismatchError:
        raise
    except Exception:
        pass


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
def test_matching_rows_pass_every_load_site(tmp_path, monkeypatch, cache_mode):
    """All three checks run and accept the right rows; what load does afterwards is not tested here."""
    import stringforge.lcs_database as lcs_mod

    seen = _spy_row_checks(monkeypatch, lcs_mod)
    db = _tdf_on_disk(tmp_path, cache_mode)
    _load_ignoring_tree_errors(db, ks_id=10, triang_id=0, include_gv=True, include_polytope=True)
    assert [w.split(" ")[0] for w in seen] == ["lcs_data/h11_2", "polytope", "gv/h11_2"], seen


_CICY_ENTRY = {"cicy_id": 7890, "h11": 101, "h12": 1, "chi": 200, "lcs_shard_id": 0, "lcs_row_index": 0,
               "gv_shard_id": 0, "gv_row_index": 0, "has_gv": True}


def _cicy_on_disk(root, cache_mode, *, lcs_id=7890, gv_id=7890):
    """A tiny cicy cache on disk: lcs_data bucketed by the stored h11, gv flat (as published)."""
    _write(root, "cicy", "lcs_data/h11_101", [{"cicy_id": lcs_id, "h11": 101, "h12": 1}])
    _write(root, "cicy", "gv", [{"cicy_id": gv_id, "gv_charges": [[1]], "gv_invariants": [2875.0]}])
    db = LCSDatabase(dataset="cicy", cache_dir=str(root), offline=True, cache_mode=cache_mode)
    db._catalog = pd.DataFrame([_CICY_ENTRY])
    db._ensure_catalog = lambda: None
    db._check_cache_size = lambda: None
    return db


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
def test_cicy_matching_rows_pass_both_load_sites(tmp_path, monkeypatch, cache_mode):
    """The cicy key is cicy_id: a matching lcs and gv row must be accepted (not only a wrong one refused)."""
    import stringforge.lcs_database as lcs_mod

    seen = _spy_row_checks(monkeypatch, lcs_mod)
    _load_ignoring_tree_errors(_cicy_on_disk(tmp_path, cache_mode), cicy_id=7890, include_gv=True)
    assert [w.split(" ")[0] for w in seen] == ["lcs_data/h11_101", "gv"], seen


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
@pytest.mark.parametrize("bad, split", [({"lcs_id": 7884}, "lcs_data"), ({"gv_id": 7884}, "gv shard")])
def test_cicy_load_sites_refuse_a_row_of_another_model(tmp_path, cache_mode, bad, split):
    db = _cicy_on_disk(tmp_path, cache_mode, **bad)
    with pytest.raises(CatalogMismatchError, match=f"{split}.*cicy_id=7884"):
        db.load(cicy_id=7890, include_gv=True)


@pytest.mark.parametrize("poly, ok", [(None, True), ({"ks_id": 11}, False), ({"h11": 3}, False)])
def test_get_polytope_checks_its_row(tmp_path, monkeypatch, poly, ok):
    _tdf_on_disk(tmp_path, "persistent", poly=poly)          # writes the shards
    db = CYDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True)
    db._catalog = pd.DataFrame([_TDF_ENTRY])
    monkeypatch.setattr(db, "_ensure_catalog", lambda: None)
    if ok:
        assert db.get_polytope(ks_id=10, h11=2)["polytope_points"].shape == (1, 4)
    else:
        with pytest.raises(CatalogMismatchError, match="polytope"):
            db.get_polytope(ks_id=10, h11=2)


def test_load_from_conifold_row_passes_the_hodge_numbers(tmp_path, monkeypatch):
    """``(ks_id, triang_id)`` is ambiguous across h11; the conifold row's (mirror) Hodge numbers fix it."""
    db = LCSDatabase(dataset="tdf", cache_dir=str(tmp_path), offline=True)
    seen = {}
    monkeypatch.setattr(db, "load", lambda **kw: seen.update(kw))
    db.load_from_conifold_row(pd.Series({"ks_id": 185665, "triang_id": 0, "conifold_id": 0,
                                         "h11": 99, "h12": 11}))
    assert (seen["h11"], seen["h12"]) == (99, 11)


@pytest.mark.parametrize("include_gv", [False, True])
def test_kklt_load_passes_the_linked_hodge_numbers_to_tdf(tmp_path, monkeypatch, include_gv):
    from stringforge.kklt_database import KKLTDatabase

    db = LCSDatabase("kklt", cache_dir=str(tmp_path), offline=True)
    link = {"ks_id": 185665, "triang_id": 0, "tdf_conifold_id": 0,
            "h11_mirror": 99, "h12_mirror": 11, "h11_cat": 11, "h12_cat": 99}
    monkeypatch.setattr(db, "_resolve_kklt_to_tdf", lambda *a, **k: link)
    monkeypatch.setattr(db, "_effective_gv_source", lambda *a, **k: "kklt")
    monkeypatch.setattr(db, "_fetch_kklt_gv", lambda *a, **k: None)
    seen = {}

    class _FakeTDF:
        def load(self, **kw):
            seen.update(kw)
            return object()

    monkeypatch.setattr(KKLTDatabase, "tdf", property(lambda self: _FakeTDF()))
    db.load(h11=99, ks_id=185665, coni_class_id=1, coni_id=0, include_gv=include_gv)
    assert (seen["h11"], seen["h12"]) == (99, 11)


def _kklt_on_disk(root, monkeypatch, cache_mode, gv_source, *, kklt_gv=None, **tdf_bad):
    """A tiny KKLT cache on disk wrapping the tdf stub, so the real KKLT loaders read real parquet."""
    from stringforge.kklt_database import KKLTDatabase

    tdf = _tdf_on_disk(root, cache_mode, **tdf_bad)
    _write(root, "kklt", "gv/h11_2", [{"ks_id": 10, "coni_class_id": 0, "coni_id": 0, "h11": 2, "h12": 272,
                                       "gv_charges": [[1, 0]], "gv_invariants": ["3"], **(kklt_gv or {})}])
    kk = LCSDatabase("kklt", cache_dir=str(root), offline=True, cache_mode=cache_mode)
    link = {"ks_id": 10, "triang_id": 0, "tdf_conifold_id": 0,
            "h11_mirror": 272, "h12_mirror": 2, "h11_cat": 2, "h12_cat": 272}
    cf_row = pd.Series({"ks_id": 10, "coni_class_id": 0, "coni_id": 0, "h11": 2, "h12": 272,
                        "triang_id": 0, "gv_kklt_shard_id": 0, "gv_kklt_row_index": 0})
    kk._catalog = pd.DataFrame([{"ks_id": 10, "h11": 2, "h12": 272}])
    kk._class_catalog = pd.DataFrame(columns=["ks_id", "coni_class_id", "h11", "h12"])
    for name, fn in (("_resolve_kklt_to_tdf", lambda *a, **k: link),
                     ("_resolve_kklt_row", lambda *a, **k: cf_row),
                     ("_effective_gv_source", lambda *a, **k: gv_source),
                     ("_ensure_catalog", lambda: None), ("_ensure_class_catalog", lambda: None),
                     ("_check_cache_size", lambda: None)):
        monkeypatch.setattr(kk, name, fn)
    monkeypatch.setattr(KKLTDatabase, "tdf", property(lambda self: tdf))
    return kk


_KKLT_KEY = dict(h11=272, ks_id=10, coni_class_id=0, coni_id=0, h12=2)


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
@pytest.mark.parametrize("gv_source, bad, where", [
    ("kklt", {"kklt_gv": {"ks_id": 11}}, "kklt gv/"),          # the KKLT gv shard
    ("kklt", {"kklt_gv": {"coni_class_id": 1}}, "kklt gv/"),
    ("kklt", {"kklt_gv": {"coni_id": 1}}, "kklt gv/"),
    ("kklt", {"kklt_gv": {"h11": 3}}, "kklt gv/"),
    ("tdf", {"gv": {"ks_id": 11}}, "tdf gv/"),                 # the TDF gv shard (gv_source="tdf")
    ("tdf", {"gv": {"triang_id": 1}}, "tdf gv/"),
    ("kklt", {"lcs": {"ks_id": 11}}, "tdf lcs_data"),          # the TDF lcs row
    ("kklt", {"lcs": {"triang_id": 1}}, "tdf lcs_data"),
    ("kklt", {"poly": {"ks_id": 11}}, "tdf polytope"),         # the TDF polytope row
])
def test_kklt_load_dataframes_refuses_a_row_of_another_model(tmp_path, monkeypatch, cache_mode,
                                                             gv_source, bad, where):
    kk = _kklt_on_disk(tmp_path, monkeypatch, cache_mode, gv_source, **bad)
    (col, val), = next(iter(bad.values())).items()
    with pytest.raises(CatalogMismatchError, match=rf"{where}.*{col}={val} \(expected"):
        kk.load_dataframes(**_KKLT_KEY, include_gv=True, include_conifold=False, include_polytope=True)


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
@pytest.mark.parametrize("gv_source", ["kklt", "tdf"])
def test_kklt_load_dataframes_accepts_the_right_rows(tmp_path, monkeypatch, cache_mode, gv_source):
    kk = _kklt_on_disk(tmp_path, monkeypatch, cache_mode, gv_source)
    out = kk.load_dataframes(**_KKLT_KEY, include_gv=True, include_conifold=False, include_polytope=True)
    assert int(out["lcs"]["ks_id"]) == 10 and int(out["polytope"]["ks_id"]) == 10
    assert int(out["gv"]["ks_id"]) == 10 and out["gv_source"] == gv_source


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
@pytest.mark.parametrize("kklt_gv, ok", [(None, True), ({"ks_id": 11}, False), ({"coni_class_id": 1}, False),
                                         ({"coni_id": 1}, False), ({"h11": 3}, False)])
def test_kklt_fetch_gv_checks_its_row(tmp_path, monkeypatch, cache_mode, kklt_gv, ok):
    """The default path of KKLTDatabase.load(include_gv=True) when a KKLT gv pointer exists."""
    kk = _kklt_on_disk(tmp_path, monkeypatch, cache_mode, "kklt", kklt_gv=kklt_gv)
    if ok:
        assert kk._fetch_kklt_gv(272, 10, 0, 0, h12=2) is not None
    else:
        with pytest.raises(CatalogMismatchError, match=f"kklt gv/.*{next(iter(kklt_gv))}="):
            kk._fetch_kklt_gv(272, 10, 0, 0, h12=2)


# ---------------------------------------------------------------------------- #
# 5./6. conifolds across two shards, and include_conifolds="all"
# ---------------------------------------------------------------------------- #
def _cf(ks_id, conifold_id, curve):
    return {"ks_id": ks_id, "triang_id": 0, "h11": 2, "conifold_id": conifold_id, "ncf": 2,
            "conifold_curve": [curve, 0]}


# Model 10 has three conifolds: 0 and 1 at the end of shard 0, 2 at the start of shard 1.
# A sibling triangulation of model 10 (triang_id=1) shares shard 0; its row must never be selected.
_SPAN = [[_cf(9, 0, 7), _cf(10, 0, 1), {**_cf(10, 0, 9), "triang_id": 1}, _cf(10, 1, 2)],
         [_cf(10, 2, 3), _cf(12, 0, 8)]]


@pytest.fixture
def tree_kwargs(monkeypatch):
    """Let lcs_tree.from_dict return its kwargs, so the stub rows need no real geometry."""
    lcs = pytest.importorskip("jaxvacua.lcs")
    monkeypatch.setattr(lcs.lcs_tree, "from_dict", lambda kw: dict(kw))


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
def test_conifolds_continuing_in_the_next_shard_are_loaded(tmp_path, cache_mode, tree_kwargs):
    def db():      # a fresh stub per load: cache_mode="none" deletes the shards it has read
        return _tdf_on_disk(tmp_path, cache_mode, entry={"n_conifolds": 3, "conifold_shard_id": 0},
                            conifolds=_SPAN)

    kw = db().load(ks_id=10, triang_id=0, include_conifolds=True, conifold_id=2, conifold_basis=False)
    assert list(kw["conifold_curve"]) == [3, 0] and kw["limit"] == "coniLCS"
    trees = db().load(ks_id=10, triang_id=0, include_conifolds="all", conifold_basis=False)
    assert [list(t["conifold_curve"]) for t in trees] == [[1, 0], [2, 0], [3, 0]]


@pytest.mark.parametrize("maximum_degree, want", [(None, 0), (4, 4)])
def test_include_conifolds_all_passes_maximum_degree(tmp_path, tree_kwargs, maximum_degree, want):
    """The "all" trees were built before ``maximum_degree`` was set, so lcs_tree got None."""
    db = _tdf_on_disk(tmp_path, "persistent", entry={"n_conifolds": 3, "conifold_shard_id": 0},
                      conifolds=_SPAN)
    trees = db.load(ks_id=10, triang_id=0, include_conifolds="all", conifold_basis=False,
                    maximum_degree=maximum_degree)
    assert [t["maximum_degree"] for t in trees] == [want] * 3


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
@pytest.mark.parametrize("n_conifolds, shards", [
    (4, _SPAN + [[_cf(13, 0, 9)]]),                # one conifold fewer than the catalogue lists
    (1, _SPAN),                                    # one more in the catalogue's shard
    (2, [[_cf(9, 0, 7)], [_cf(10, 0, 1), _cf(10, 1, 2)]]),   # none in the catalogue's shard
])
def test_a_conifold_count_other_than_the_catalogue_raises(tmp_path, cache_mode, tree_kwargs,
                                                          n_conifolds, shards):
    """The shards read disagree with the catalogue: a mixed-revision cache."""
    db = _tdf_on_disk(tmp_path, cache_mode, entry={"n_conifolds": n_conifolds, "conifold_shard_id": 0},
                      conifolds=shards)
    with pytest.raises(CatalogMismatchError, match=f"lists {n_conifolds} conifold"):
        db.load(ks_id=10, triang_id=0, include_conifolds="all", conifold_basis=False)


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
def test_a_conifold_in_the_first_shard_needs_no_next_shard(tmp_path, cache_mode, tree_kwargs):
    """An offline cache holding only the catalogue shard: conifold 0 (the default) and 1 load, as in 0.1.3.

    Conifold 2 and "all" need the next shard, which is not cached: that is a ``FileNotFoundError``
    (a missing file), not a ``CatalogMismatchError`` (a disagreement between files that were read).
    """
    def db():      # a fresh stub per load: cache_mode="none" deletes the shards it has read
        return _tdf_on_disk(tmp_path, cache_mode, entry={"n_conifolds": 3, "conifold_shard_id": 0},
                            conifolds=_SPAN[:1])

    kw = db().load(ks_id=10, triang_id=0, include_conifolds=True, conifold_basis=False)
    assert list(kw["conifold_curve"]) == [1, 0]
    kw = db().load(ks_id=10, triang_id=0, include_conifolds=True, conifold_id=1, conifold_basis=False)
    assert list(kw["conifold_curve"]) == [2, 0]
    for request in ({"include_conifolds": True, "conifold_id": 2}, {"include_conifolds": "all"}):
        with pytest.raises(FileNotFoundError, match="data-00001"):
            db().load(ks_id=10, triang_id=0, conifold_basis=False, **request)


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
def test_an_absent_conifold_id_is_a_key_error(tmp_path, cache_mode, tree_kwargs):
    """All rows read and the requested conifold is not among them: the caller's KeyError, not a mismatch."""
    db = _tdf_on_disk(tmp_path, cache_mode, entry={"n_conifolds": 2, "conifold_shard_id": 0},
                      conifolds=[[_cf(10, 0, 1), _cf(10, 1, 2)]])
    with pytest.raises(KeyError, match="conifold_id=5 not found"):
        db.load(ks_id=10, triang_id=0, include_conifolds=True, conifold_id=5, conifold_basis=False)


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
def test_a_missing_first_conifold_shard_raises_its_own_error(tmp_path, cache_mode, tree_kwargs):
    db = _tdf_on_disk(tmp_path, cache_mode, entry={"n_conifolds": 2, "conifold_shard_id": 0})
    with pytest.raises(FileNotFoundError, match="conifolds/h11_2/data-00000"):
        db.load(ks_id=10, triang_id=0, include_conifolds=True, conifold_basis=False)


@pytest.mark.parametrize("cache_mode", ["persistent", "none"])
def test_kklt_load_dataframes_returns_conifolds_across_shards(tmp_path, monkeypatch, cache_mode):
    """``load_dataframes`` read only the catalogue shard and lost the conifolds stored in the next one."""
    kk = _kklt_on_disk(tmp_path, monkeypatch, cache_mode, "kklt",
                       entry={"n_conifolds": 3, "conifold_shard_id": 0}, conifolds=_SPAN)
    out = kk.load_dataframes(**_KKLT_KEY, include_gv=False, include_conifold=True)
    assert list(out["conifold"]["conifold_id"]) == [0, 1, 2]


# ---------------------------------------------------------------------------- #
# data-backed (skip without the local build)
# ---------------------------------------------------------------------------- #
_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                      "private", "database", "cy-database")


def _local_db(dataset):
    if not os.path.isfile(os.path.join(_LOCAL, dataset, "catalog.parquet")):
        pytest.skip(f"local {dataset} build not present")
    return LCSDatabase(dataset=dataset, cache_dir=_LOCAL, offline=True)


def test_real_cicy_catalogue_query_returns_the_quintic():
    out = _local_db("cicy").query(h12=1)
    assert 7890 in set(out["cicy_id"])
    assert len(out) == 5 and set(out["h12"]) == {1}


def test_real_tdf_catalogue_refuses_d3_tadpole_max():
    with pytest.raises(ValueError, match="D3_tadpole"):
        _local_db("tdf").query(D3_tadpole_max=48)


def test_real_tdf_conifolds_across_two_shards():
    """tdf ks_id=4217, triang_id=2 (catalogue h11=5, h12=93): conifolds 0, 1 in shard 1 and 2 in shard 2.

    The reference is the conifold catalogue, which lists all three; 0.1.3 could not load conifold 2.
    """
    pytest.importorskip("jaxvacua")
    db = _local_db("tdf")
    ref = db.query_conifolds(h11=93, h12=5)
    ref = sorted(ref[(ref.ks_id == 4217) & (ref.triang_id == 2)]["conifold_id"])
    assert ref == [0, 1, 2]
    trees = db.load(ks_id=4217, triang_id=2, h11=93, h12=5, include_conifolds="all")
    assert len(trees) == len(ref)
    assert all(int(t.h11) == 93 and int(t.h12) == 5 for t in trees)
    tree = db.load(ks_id=4217, triang_id=2, h11=93, h12=5, include_conifolds=True, conifold_id=2)
    assert int(tree.h12) == 5


def _local_kklt():
    from stringforge.kklt_database import KKLTDatabase

    if not os.path.isfile(os.path.join(_LOCAL, "kklt", "conifold_catalog.parquet")):
        pytest.skip("local kklt build not present")
    return KKLTDatabase.from_local(os.path.join(_LOCAL, "kklt"), tdf_db=_local_db("tdf"))


def test_real_kklt_load_dataframes_passes_every_row_check(monkeypatch):
    """One KKLT model whose TDF key (ks_id=185665, triang_id=0) exists at two values of h11."""
    import stringforge.kklt_database as kklt_mod

    seen = _spy_row_checks(monkeypatch, kklt_mod)
    out = _local_kklt().load_dataframes(h11=99, ks_id=185665, coni_class_id=1, coni_id=0, h12=11,
                                        include_gv=True, include_polytope=True)
    assert (int(out["lcs"]["ks_id"]), int(out["lcs"]["h11"])) == (185665, 11)
    assert any(w.startswith("tdf lcs_data") for w in seen) and any("polytope" in w for w in seen)
    assert any("gv/" in w for w in seen), seen


def test_real_kklt_load_dataframes_refuses_a_stale_tdf_shard(monkeypatch):
    db = _local_kklt()
    tdf = db.tdf
    real = tdf._fetch_shard

    def stale(split, shard_id):
        df = real(split, shard_id)
        return df.assign(ks_id=df["ks_id"] + 1) if split.startswith("lcs_data") else df

    monkeypatch.setattr(tdf, "_fetch_shard", stale)
    with pytest.raises(CatalogMismatchError, match="lcs_data"):
        db.load_dataframes(h11=99, ks_id=185665, coni_class_id=1, coni_id=0, h12=11, include_gv=False)


def test_real_kklt_load_of_an_ambiguous_tdf_key():
    """Raised "Multiple models match" before: (185665, 0) exists at h11 = 9 and 11 in tdf."""
    pytest.importorskip("jaxvacua")
    tree = _local_kklt().load(h11=99, ks_id=185665, coni_class_id=1, coni_id=0, h12=11)
    assert (int(tree.h11), int(tree.h12)) == (99, 11)
