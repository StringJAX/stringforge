#!/usr/bin/env python
r"""
Read-only audit of the Hugging Face dataset ``cy-database``.

Examples::

    # every check, against local copies and the Hub at a tag, comparing with that revision's expectations
    python tools/audit_cy_database.py --root /data/cy-database --ks-id-map /data/ks_id_map \
        --revision 2026-11-26-pre-consistency \
        --expect tools/cy_database_audit/expectations/2026-11-26-pre-consistency.yaml --out audit_report

    # show that each mutant turns its checks red
    python tools/audit_cy_database.py --root ... --self-test --out audit_selftest

The exit code is 0 when every check passed or found exactly its expected issues, 1 when any check failed, and 2 on a
usage error. See ``tools/README.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cy_database_audit import core  # noqa: E402
from cy_database_audit.mutants import MUTANTS  # noqa: E402


def _parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", default=[], type=Path,
                    help="a local directory that mirrors the Hub layout; repeat for several (the first wins)")
    ap.add_argument("--ks-id-map", type=Path, help="directory of h11_<N>.parquet (polytope_hash -> ks_id)")
    ap.add_argument("--repo", default=core.DEFAULT_REPO)
    ap.add_argument("--revision", default="main", help="branch, tag or commit on the Hub")
    ap.add_argument("--offline", action="store_true", help="skip the checks that need the Hub")
    ap.add_argument("--cytools", action="store_true", help="run the checks that need CYTools")
    ap.add_argument("--gv-scan", choices=("full", "sample"), default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hash-local", action="store_true", help="do not hash the local files against the Hub")
    ap.add_argument("--card-source", action="append", default=[], metavar="PATH_IN_REPO=FILE",
                    help="compare the card at PATH_IN_REPO with a local source file (repeatable)")
    ap.add_argument("--checks", default="", help="comma-separated check ids (default: all)")
    ap.add_argument("--list", action="store_true", help="list the checks and mutants, then exit")
    ap.add_argument("--expect", type=Path, help="expectations file (YAML) of the audited revision")
    ap.add_argument("--mutant", choices=sorted(MUTANTS), help="apply one mutant (its checks must fail)")
    ap.add_argument("--self-test", action="store_true", help="run every mutant and require FAIL in its checks")
    ap.add_argument("--draft-expectations", type=Path,
                    help="write the measured facts and issues as a draft expectations file (never overwrites)")
    ap.add_argument("--out", type=Path, help="directory for report.json (created; must not hold a report)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = _parse(argv)
    if a.list:
        for c in core.CHECKS.values():
            print(f"{c.id:22s} {c.title}" + (f"  [needs {', '.join(c.needs)}]" if c.needs else ""))
        print()
        for name, m in sorted(MUTANTS.items()):
            print(f"mutant {name:28s} -> {', '.join(m.targets)}: {m.description}")
        return 0
    if not a.root:
        print("at least one --root is required", file=sys.stderr)
        return 2
    ids = [c for c in a.checks.split(",") if c] or list(core.CHECKS)
    unknown = [c for c in ids if c not in core.CHECKS]
    if unknown:
        print(f"unknown checks: {unknown}", file=sys.stderr)
        return 2
    if a.out is not None:
        if (a.out / "report.json").exists():
            print(f"{a.out}/report.json exists; choose a new --out", file=sys.stderr)
            return 2
        a.out.mkdir(parents=True, exist_ok=True)
    sources = {}
    for item in a.card_source:
        k, _, v = item.partition("=")
        sources[k] = Path(v)
    settings = core.Settings(roots=a.root, ks_id_map=a.ks_id_map, repo=a.repo, revision=a.revision,
                             offline=a.offline, use_cytools=a.cytools, gv_scan=a.gv_scan, seed=a.seed,
                             card_sources=sources, hash_local=not a.no_hash_local)
    expectations = core.load_expectations(a.expect)
    print(f"# versions: {json.dumps(core.env_versions())}", flush=True)

    if a.self_test:
        results = []
        for name, cls in sorted(MUTANTS.items()):
            targets = [t for t in cls.targets if t in ids]
            if not targets:
                continue
            settings.mutant = name
            print(f"# mutant {name}: {cls.description}", flush=True)
            rep = core.run(settings, targets, expectations, mutant=cls())
            got = {r["id"]: r["status"] for r in rep["records"]}
            ok = all(s == "FAIL" for s in got.values())
            skipped = all(s == "SKIP" for s in got.values())
            verdict = "caught" if ok else ("not run (skipped)" if skipped else "NOT CAUGHT")
            print(f"# mutant {name}: {verdict} {got}", flush=True)
            results.append({"mutant": name, "targets": got, "verdict": verdict, "records": rep["records"]})
        settings.mutant = None
        if a.out is not None:
            (a.out / "report.json").write_text(json.dumps({"self_test": results}, indent=1))
        caught = sum(r["verdict"] == "caught" for r in results)
        missed = [r["mutant"] for r in results if r["verdict"] == "NOT CAUGHT"]
        print(f"# self-test: {caught} of {len(results)} mutants caught; not caught: {missed}; "
              f"skipped: {[r['mutant'] for r in results if r['verdict'].startswith('not run')]}")
        return 1 if missed else 0

    mutant = MUTANTS[a.mutant]() if a.mutant else None
    settings.mutant = a.mutant
    rep = core.run(settings, ids, expectations, mutant=mutant)
    print(f"# summary: {rep['summary']}; peak RSS {rep['peak_rss_bytes'] / 2**30:.2f} GiB; "
          f"Hub commit {rep['hub_commit']}")
    if a.out is not None:
        (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    if a.draft_expectations is not None:
        if a.draft_expectations.exists():
            print(f"{a.draft_expectations} exists; not overwritten", file=sys.stderr)
            return 2
        import yaml

        draft = {"revision": rep["hub_commit"], "requested_revision": a.revision,
                 "note": "DRAFT written by --draft-expectations; review every entry before use",
                 "checks": {r["id"]: {"facts": r.get("facts", {}), "issues": r.get("issues", {})}
                            for r in rep["records"] if r["status"] in ("PASS", "KNOWN", "FAIL") and "facts" in r}}
        a.draft_expectations.write_text(yaml.safe_dump(draft, sort_keys=False, width=120), encoding="utf-8")
    return 1 if rep["summary"].get("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
