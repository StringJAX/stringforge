# Changelog

## [Unreleased]

## 0.1.4 - 2026-11-27

### Added
- `CatalogMismatchError` (in `stringforge.cy_io`, also importable as `stringforge.CatalogMismatchError`).
  - It is raised when a row read from a shard does not belong to the catalogue entry that points to it, or when the
    conifold shards read disagree with the catalogue's count.
  - Both usually mean that a local cache mixes two revisions of the database, or that a local build is
    inconsistent. A shard that is simply missing from an offline cache raises `FileNotFoundError`, as before.
  - See Fixed.

### Fixed
- **`LCSDatabase(dataset="cicy").query` filtered on the wrong Hodge number.**
  - `query`, `query_conifolds` and `info` swapped `h11` and `h12` unconditionally. The `cicy` catalogue already
    stores the mirror convention (`h11` = h²¹(X)), and `load` has been exempted since 0.1.2.
  - So `query(h12=1)` returned no rows, although five CICYs, among them the quintic (`cicy_id=7890`), have
    h¹¹(X) = 1.
  - All three methods now follow `_NO_H_SWAP_DATASETS`, as `load` does. For `cicy` the returned `h11`/`h12` columns
    now equal `CICYDatabase.query`'s. `tdf` is unchanged. The methods that filter through `query` (`sample`, and
    `load_batch`, `load_model_batch` and `iter_model_batch` with filter keywords) return the corrected rows too.
- **Loads check the key of the rows they read by pointer.** `LCSDatabase.load`, `CYDatabase.get_polytope` and the
  `KKLTDatabase` loaders read shard rows by the catalogue's `(shard_id, row_index)` pointers.
  - Each such row (lcs_data, gv, polytope, and the KKLT gv shards) must now carry the whole key of its catalogue
    entry: `(h11, ks_id, triang_id)` for `tdf`, `cicy_id` for `cicy`, `(h11, ks_id)` for a polytope and
    `(h11, ks_id, coni_class_id, coni_id)` for a KKLT gv row. A row that lacks a key column, or holds another
    value, raises `CatalogMismatchError`.
  - Before, a cached catalogue from another revision than its shards could return another model's geometry without
    an error. Every published row carries its key, so no published row is refused.
  - Not checked: rows of the `extra` split (not part of the published dataset) and `ToricCYDatabase.load`.
- **Conifolds stored across two shards can be loaded.** `LCSDatabase.load(include_conifolds=...)` and
  `KKLTDatabase.load_dataframes(include_conifold=True)` read only the model's catalogue `conifold_shard_id`.
  - The conifold rows of 2,022 published `tdf` models continue in the next shard.
  - So 5,638 of the 3,934,640 conifolds could not be loaded: `conifold_id=k` raised `KeyError`.
  - Among them are the TDF conifolds of 53 of the 54,039 KKLT conifolds, so `KKLTDatabase.load` raised `KeyError`
    for those.
  - `load_dataframes` returned an incomplete `"conifold"` frame for 118 KKLT conifolds.
  - Both now read the next shard when it is needed: for `include_conifolds="all"` and `load_dataframes`, until the
    catalogue's `n_conifolds` rows are found; for a single conifold, only if it is not in the catalogue shard.
  - If the shards read hold more rows than `n_conifolds`, none, or too few, `CatalogMismatchError` is raised. A
    needed shard that cannot be fetched raises the fetch error, as for any shard (`FileNotFoundError` if it is
    missing from an offline cache).
- **`load(include_conifolds="all")` failed for every model with conifolds.** Its trees were built before
  `maximum_degree` was set, so `lcs_tree` failed on `None > 0` in the coniLCS limit. It now returns one tree per
  conifold.
- **KKLT and conifold loads no longer fail on an ambiguous TDF key.** `KKLTDatabase.load` and
  `LCSDatabase.load_from_conifold_row` looked up the TDF model by `(ks_id, triang_id)` alone. That pair is unique
  only within one h¹¹, so "Multiple models match" was raised for 84 of the 54,039 KKLT conifolds (`load`) and for
  5,903 of the 3,934,640 TDF conifold-catalogue rows (`load_from_conifold_row`). Both now pass the Hodge numbers,
  in the mirror convention.
- **Docstrings.**
  - `CYDatabase._lookup` and `LCSDatabase.load` gave TDF's primary key as `(h11, h12, ks_id, triang_id)`; it is
    `(h11, ks_id, triang_id)`.
  - `get_polytope` said a repeated `(h11, ks_id)` is possible; it is unique.
  - The `CICYDatabase` example used `query(h11=1)`, which matches no row; it is `query(h12=1)`.
  - `load_from_conifold_row` now states that the row's Hodge numbers are read, in the mirror convention.
  - Docstrings in three modules (`toric_db`, `toric_normalize`, `cy_phase`) no longer name a private build path,
    repository or tool.
  - The API reference lists the exceptions of `stringforge.cy_io`.

### Changed
- **In the methods listed below, a named query filter whose catalogue column is absent now raises `ValueError`.**
  In 0.1.3 and earlier it was skipped silently, so the result was not restricted by it (the other filters still
  applied). `KKLTDatabase.query_classes` and `query_conifolds` are unchanged.
  - `CYDatabase.query`, `LCSDatabase.query` and `query_models`: `D3_tadpole_max` needs a `D3_tadpole` column, which
    the published `tdf` catalogue does not have. `has_conifolds` and `n_conifolds_min`/`_max` need `n_conifolds`,
    which `cicy` does not have. `has_gv` needs `has_gv`.
  - The same holds for every method that filters through `LCSDatabase.query`: `sample`, and `load_batch`,
    `load_model_batch` and `iter_model_batch` with filter keywords. For example,
    `LCSDatabase(dataset="cicy").sample(n=5, has_conifolds=True)` now raises.
  - `KKLTDatabase.query_polytopes`: `Q_min`/`Q_max` need `Q`; `n_rigids_dual_min` needs `n_rigids_dual`;
    `n_coni_classes_min`/`_max` need `n_coni_classes`. The published KKLT catalogue has all three.
  - `KKLTDatabase.query` dropped `has_conifolds`, `has_gv`, `D3_tadpole_max` and `n_conifolds_min`/`_max` by design.
    It now raises for them.
  - An unknown column passed as a keyword filter still only warns and is skipped, as before.
  - The tutorial `database_interface.ipynb` no longer passes `D3_tadpole_max`.
  - **Callers that passed one of these filters to a catalogue without its column must drop it.**
- The release workflow `.github/workflows/release.yml` is rewritten. The old one never published a release:
  every run (`v0.1.0` to `v0.1.3`) failed at authentication (see 0.1.3), and every version on PyPI was
  uploaded by hand. The new one, shared by the StringJAX packages, publishes through Trusted Publishing (no
  API token): pushing a tag `vX.Y.Z` builds the sdist and wheel, runs `twine check --strict`, refuses a tag
  that differs from the built version, and publishes. Run by hand, it builds and checks without publishing.

## 0.1.3 - 2026-10-28

(Tagged `v0.1.3` and uploaded to PyPI by hand on 2026-10-28; the `v0.1.3` run of `release.yml` failed at
authentication like the earlier ones.)

Packaging metadata only; no code change. The first PyPI release since 0.1.1: it carries the changes
listed under 0.1.2, which was tagged (`v0.1.2`, `1349f16`) but never reached PyPI.

### Changed
- Licence: **GPL-3.0-or-later** in `setup.py`, `CITATION.cff` and the README, matching the source
  headers ("or (at your option) any later version") and the rest of the StringJAX family. 0.1.0–0.1.2
  declared GPL-3.0-only. Classifiers "GNU General Public License v3 or later (GPLv3+)" and Python 3.13
  (tested in CI) added.
- The dependency on `jaxpolylog` is dropped: stringforge never imports it. It still arrives through
  `jaxvacua`, which requires `jaxpolylog>=0.4.0` from 0.1.3 on.

### Release notes
- 0.1.2 is not on PyPI: the tag-triggered workflow `release.yml` failed in its "Publish to PyPI" step for
  `v0.1.0`, `v0.1.1` and `v0.1.2` (GitHub Actions runs of 2026-06-11 and 2026-10-15), each time at
  authentication, before any upload. For `v0.1.0` and `v0.1.1` the workflow used PyPI Trusted Publishing
  and PyPI had no matching publisher (`invalid-publisher`); for `v0.1.2` it passed
  `secrets.PYPI_API_TOKEN`, which was empty, so the action fell back to Trusted Publishing without the
  `id-token: write` permission. 0.1.0 and 0.1.1 were uploaded by hand. A tag push publishes only once the
  secret is set or a Trusted Publisher is configured.

## 0.1.2 - 2026-10-15

### Added

- Non-favorable toric geometry is now served over the full `H^(1,1)(X)` basis for **all FRST phases** and for **16,618 of 34,079** non-favorable `vex` phases. The remaining **17,461 vex phases keep the inherited (ambient) truncation** and are flagged `covers_full_h11 = False`; see the following entry. For `fav_N=False` polytopes a prime toric divisor interior to a 2-face of Δ* with genus `g` splits into `g+1` irreducible components on X (arXiv:1712.04946), so `h11(X) > h11(V)`; previously only the inherited (ambient) part was stored and `full_intersection_numbers()` raised. The `toric` sub-dataset now stores κ and c₂ over the **unfolded** divisor list in the *same* format as the favorable case, with two new `polytope` columns: `cy_basis` (the `h11`-dimensional slicing basis, replacing `glsm_basis`) and `n_components` (per prime toric divisor). `ToricCYPhase.glsm_basis` remains available as the derived ambient prefix `cy_basis[:basis_dim]`, which is what indexes the rows of `glsm_charge_matrix`. Toric `schema_version` 2 -> 3.
- `ToricCYPhase.covers_full_h11` now reports, per phase, whether the stored geometry spans all of `H^(1,1)(X)`, determined from the geometry itself (`len(c2) == sum(n_components)`) rather than from the shared per-polytope catalogue columns. FRST phases are unfolded throughout; vex phases are unfolded only where the components of a reducible divisor are disjoint (16,618 of 34,079 non-favorable vex phases). For the remainder the split's premise measurably fails -- it requires `chi(O_D) = g+1`, which forces the components to be `g+1` pairwise-disjoint smooth rational surfaces -- so the faithful ambient truncation is kept rather than fabricating geometry. Why the premise fails in those phases is an open question.
- `ToricCYDatabase` (`stringforge.toric_db`) -- reader for the `toric` sub-dataset of `cy-database`: Calabi-Yau phases from triangulations of the 4d reflexive polytopes, in two modes. `frst` holds FRST classes (`cy()`-equivalence classes of fine, regular, star triangulations; arXiv:2310.06820) for `h11 = 1...12`; `vex` holds vex classes (Wall classes of not-necessarily-fine star triangulations; arXiv:2512.14817) for `h11 = 2...7`. The catalogue is **sharded per `h11`** rather than a single `catalog.parquet`, so the FRST layer's >10^8 phases stay queryable: point lookups are O(1) via a per-`h11` `ks_id` index, and attribute queries stream one shard with `pyarrow` filter pushdown. Access is **local only** (`from_local`); lazy download of the sharded layout is not yet implemented.
- `CYPhase` and `ToricCYPhase` (`stringforge.cy_phase`) -- per-phase geometry objects. `CYPhase` is the construction-independent base, carrying exactly the Wall data `(h11, h21, kappa, c2)` that fixes the diffeomorphism type (Wall, *Invent. Math.* **1** (1966) 355); `ToricCYPhase` adds the polytope layer, the out-of-basis/in-basis machinery, and lazy CYTools bridges. Stored geometry is served without importing CYTools; `CYPhase.from_database` dispatches on the database's sub-dataset.
- `CICYPhase` (`stringforge.cy_phase`) -- wraps a row of the `cicy` sub-dataset as a `CYPhase`. It undoes that sub-dataset's mirror convention (its `h11` column is h^{2,1}(X) and its `chi` column is -chi(X)) so `h11`/`h12`/`euler_characteristic` agree with `ToricCYPhase`, and sets `basis_is_complete` from the Kähler-favourable flag -- verified over all 7,406 rows to be exactly the `len(c2) == h11(X)` condition and exactly the catalogue's `has_gv`. The 22 degenerate *product* entries, which record `h11 = h12 = 0` as a placeholder, are rejected with an explanatory error. `wall_hash` is deliberately **not** exposed: `basis_change` is `NULL` in every row and the configuration matrix was never ingested, so no basis identification exists and a CICY `wall_hash` would be uncomparable.
- `stringforge.toric_normalize` -- the geometry-normalisation and identifier/hash definitions for the toric sub-dataset (`TORIC_SCHEMA_VERSION`, in-basis conversion, `wall_hash`), shared by the builder and the reader so there is one source of truth.

### Fixed

- `ToricCYPhase.to_dense()` returned a tensor one index too large for a phase whose geometry was not unfolded, padding it with a meaningless zero slice, because `oob_dim` is stored once per *polytope* in the shared catalogue and records the unfolded length. `oob_dim` is now derived from the stored geometry whenever that geometry is ambient, so it always agrees with `len(second_chern_class(in_basis=False))`.
- `CYDatabase.from_local` mis-resolved a path pointing *at* a sub-dataset directory whose layout has no monolithic `catalog.parquet`: the step-up guard keyed on that file alone, so `from_local(".../toric")` silently returned `.../toric/toric` and created that directory. The guard now also accepts `schema.json`.
- `LCSDatabase.load(cicy_id=...)` dimensioned the intersection-number tensor by the post-mirror-swap `h12`, which is correct for `tdf` but not for `cicy` -- whose catalogue is already in mirror convention. The quintic came back with a `(101, 101, 101)` tensor alongside a length-1 `c2`. The swap is now applied per sub-dataset, and `chi` follows the Hodge numbers.
- `LCSDatabase` hard-coded the `gv/h11_{N}/` GV layout, so `load(cicy_id=..., include_gv=True)` raised `FileNotFoundError` for `cicy`, whose `gv/` split is flat by design. Two further layers of the same failure are fixed: an absent GV family is now reported as `None` instead of a dict of `None`s (which defeated the downstream presence check), and GV truncation tolerates `None`.
- `LCSDatabase.load` passed a zero Kähler-moduli count straight through to `jaxvacua`, which built an empty (0, 0, 0) intersection tensor and then indexed into it, surfacing a bare `IndexError`. The `cicy` list's 22 degenerate *product* entries hit exactly this. The condition is now caught with a message naming the cause; the pre-existing zero-Hodge-number warning is kept for the cases that remain loadable.
- The toric `_check_schema` was a no-op that accepted **any** `schema.json` version, including a future incompatible one; it now validates against `TORIC_SCHEMA_VERSION` and raises `SchemaVersionError` on a mismatch, warning only when the file is absent or unversioned.

## 0.1.1 - 2026-06-11

### Changed
- Dependency floors: `jaxvacua>=0.1.1` and `jaxpolylog>=0.3.0` (previously unpinned).
- `release.yml` publishes with `skip-existing: true`, meant to let a tag pushed after a manual upload pass
  over the existing files. (The `v0.1.1` run still failed, earlier, at authentication; see 0.1.3.)

## 0.1.0 - 2026-05-25

(Prepared 2026-05-25; tagged `v0.1.0` and uploaded to PyPI on 2026-06-11.)

Initial public-release preparation for StringForge.

### Added

- Shared Calabi-Yau database interfaces for TDF/Kreuzer-Skarke and CICY data.
- `LCSDatabase` bridge from catalogue rows to JAXVacua `lcs_tree` and `FluxVacuaFinder` objects.
- Vacua-vault persistence, validation, designation, retraction, fetch, and curation helpers.
- Advanced `KKLTDatabase` interface for a curated conifold-class indexed TDF subset.
- `stringforge.vulcan` -- cluster-side production vacuum-forging subpackage: worker-side parquet staging, head-node batched HuggingFace commits with an advisory 90-commit/hour rolling-window budget (10-commit margin below HF's 100/hour cap), `VulcanReader` query API, deterministic geometry-disjoint `VulcanMLView` train/val/test splits, and a `python -m stringforge.vulcan {status,sync}` CLI.
- Sphinx documentation with grouped tutorials, API reference pages, and package-boundary explanations.

### Release notes

- KahlerJAX and JAXiverse are described only as planned ecosystem packages; they are not installed or imported by StringForge.
- KKLT documentation is public but advanced and should not be treated as the default first-user workflow.
- Physics calculations remain delegated to JAXVacua and future sibling packages.
