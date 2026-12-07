# `tools/`

Maintenance tools for the Hugging Face dataset [`aschachner/cy-database`](https://huggingface.co/datasets/aschachner/cy-database).
They live in the repository but are **not part of the installed `stringforge` package**: `pip install stringforge`
does not ship them, and nothing in `stringforge` imports them.

## `audit_cy_database.py`: a read-only audit of `cy-database`

The audit checks that the sub-datasets (`tdf`, `cicy`, `kklt` and `toric`) agree with their own stated conventions,
with each other, with their cards, and with independent references. It reads local copies of the data and metadata
from the Hub, and writes nothing but its report.

### Requirements
- `stringforge`'s dependencies (`numpy`, `pandas`, `pyarrow`, `huggingface_hub`), `scipy` and `pyyaml`.
- [CYTools](https://cy.tools) (optional; written against 1.4.12), for the two checks marked `[needs cytools]`.

### Usage
```bash
# list the checks and the mutants
python tools/audit_cy_database.py --list

# every check against local copies and the Hub at one revision, compared with that revision's expectations
python tools/audit_cy_database.py \
    --root /path/to/local/cy-database \
    --ks-id-map /path/to/ks_id_map \
    --revision <branch, tag or commit> \
    --expect expectations.yaml \
    --out audit_report

# show that every mutant turns its checks red
python tools/audit_cy_database.py --root ... --ks-id-map ... --expect expectations.yaml --self-test --out audit_selftest
```

- **`--root`** (repeatable): a local directory that mirrors the repository layout (`tdf/`, `cicy/`, `kklt/`,
  `toric/`). For each file the first root holding it is used. Data present on the Hub but in no root are not
  read. Where a toric bucket exists only as its Parquet `_metadata` sidecars, row counts and schemas come from the
  sidecars, and the report says so.
- **`--ks-id-map`:** a directory of `h11_<N>.parquet` files mapping `polytope_hash` to the Kreuzer–Skarke emission
  index `ks_id`.
- **Hub access:** the revision is resolved to one commit. `--offline` skips the four checks that need the Hub.
- **`--gv-scan sample`** reads only the first GV file of each bucket.

### Results
Each check measures:
- **facts:** exact counts, types and digests;
- **issues:** deviations from a stated convention, each under a name, with its measured extent.

An expectations file (YAML, one per data revision) pins both. A check is then:
- **`PASS`:** as pinned, and no issue;
- **`KNOWN`:** as pinned, and exactly the pinned issues;
- **`FAIL`:** anything else: a new issue, a pinned issue that is gone, a changed fact, or an error;
- **`SKIP`:** its inputs are absent (the reason is given).

Without an expectations entry, a check passes only if it finds no issue. The exit code is 0 if no check failed, 1 if
one did, and 2 on a usage error.

`--draft-expectations FILE` writes the measured facts and issues as a draft. Review every entry before using it as
an expectations file.

### Mutants
A mutant alters, in memory, what the audit reads: for example a shifted `ks_id`, a duplicated key, a GV invariant
stored as a `float64` above 2⁵³, or a narrowed `configs:` glob. Each mutant names the checks that must fail under it.
`--mutant NAME` applies one; `--self-test` applies each in turn and reports any that its checks do not catch.

### References used
- **The quintic's GV invariants n₁–n₁₀:** computed exactly from the mirror map and the Yukawa coupling (Candelas, de
  la Ossa, Green, Parkes, Nucl. Phys. B 359 (1991) 21). The tests check n₁–n₇ against that paper, and integrality
  up to n₁₂.
- **Polytope and FRST-class counts:** arXiv:2310.06820, Table 1 (h¹¹ = 1–5) and Table 3 (h¹¹ = 6, 7, favourable
  polytopes).
- **`ks_id`:** `ks_id_map`, built from the Kreuzer–Skarke list in emission order; and, without any normal form, the
  vertex sets of the polytopes.

### Tests
`tests/test_tools_audit_cy_database.py` builds a small synthetic dataset with the published layout and a fake Hub.
It checks that:
- clean data pass;
- a shifted `ks_id` is reported;
- pinned expectations pass;
- every mutant fails its checks;
- the references reproduce the literature.
