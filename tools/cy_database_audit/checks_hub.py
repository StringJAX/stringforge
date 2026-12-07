r"""
Checks of the repository on the Hub, at the audited revision.

- ``hub.inventory``: files, folders, published internals (``.DS_Store``; ``tdf/manifest.json``, the build's
  ledger, which no reader opens), the recommended file count, and tags at the revision.
- ``hub.local_copy``: every local file against the Hub (LFS sha256, or the git blob id for files kept in git).
- ``hub.configs``: the ``configs:`` of the cards' YAML front matter. Only the root card's are in effect. Each path
  pattern is globbed with ``HfFileSystem.glob`` at the revision and compared with every data part under the
  pattern's fixed prefix.
- ``hub.cards``: a card per sub-dataset; the column tables against the Parquet schemas; inline ``$...$``; the toric
  counts against the data; optionally each card against a local source file.
"""

from __future__ import annotations

import collections
import fnmatch
import re

import yaml

from .core import Outcome, Skip, check

INTERNALS = re.compile(r"(^|/)\.DS_Store$|^tdf/manifest\.json$")  # Finder files; the TDF build ledger (170 MB)
RECOMMENDED_MAX_FILES = 100_000
CARDS = ("README.md", "tdf/README.md", "cicy/README.md", "kklt/README.md", "toric/README.md")


@check("hub.inventory", "Hub: files, published internals, file count, tags at the revision", needs=("hub",))
def hub_inventory(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    tree = ctx.hub.tree()
    f["commit"] = ctx.hub.sha
    f["files"] = len(tree)
    f["bytes"] = sum(e["size"] for e in tree)
    per_dir = collections.Counter(e["path"].rsplit("/", 1)[0] if "/" in e["path"] else "" for e in tree)
    d, n = per_dir.most_common(1)[0]
    f["max_files_in_one_folder"] = {"folder": d, "files": n}
    f["root_files"] = sorted(e["path"] for e in tree if "/" not in e["path"])
    f["files_per_top_level_folder"] = dict(sorted(collections.Counter(
        e["path"].split("/", 1)[0] for e in tree if "/" in e["path"]).items()))
    internals = sorted(e["path"] for e in tree if INTERNALS.search(e["path"]))
    if internals:
        iss["published_internals"] = {"paths": internals}
    if len(tree) > RECOMMENDED_MAX_FILES:
        iss["file_count_over_recommended"] = {"files": len(tree), "recommended_max": RECOMMENDED_MAX_FILES}
    tags = ctx.hub.tags_at_revision()
    f["tags_at_revision"] = tags
    if not tags:
        iss["revision_untagged"] = {"commit": ctx.hub.sha}
    return out


@check("hub.local_copy", "Hub: every local file against the Hub's checksum", needs=("hub",))
def hub_local_copy(ctx) -> Outcome:
    if not ctx.settings.hash_local:
        raise Skip("--no-hash-local")
    out = Outcome()
    per: dict[str, dict] = collections.defaultdict(lambda: {"hub_files": 0, "local": 0, "equal": 0})
    differ = []
    hub_paths = set()
    for e in ctx.hub.tree():
        top = e["path"].split("/", 1)[0] if "/" in e["path"] else "(root)"
        hub_paths.add(e["path"])
        if e["path"].endswith(".DS_Store"):  # Finder files: reported by hub.inventory, not compared
            continue
        per[top]["hub_files"] += 1
        if ctx.data.path(e["path"]) is None:
            continue
        per[top]["local"] += 1
        got = ctx.data.sha256(e["path"]) if e["lfs_sha256"] else ctx.data.git_blob_sha1(e["path"])
        want = e["lfs_sha256"] or e["blob_id"]
        if got == want:
            per[top]["equal"] += 1
        else:
            differ.append(e["path"])
    out.facts["per_top_level_folder"] = dict(sorted(per.items()))
    if differ:
        out.issues["local_differs_from_hub"] = {"paths": sorted(differ)}
    only_local = collections.Counter()
    for top in ("tdf", "cicy", "kklt", "toric"):
        for rel in ctx.data.rel_paths(f"{top}/**/*"):
            if rel not in hub_paths:
                only_local[top] += 1
    out.info["local_files_not_on_the_hub"] = dict(only_local)
    return out


def front_matter(text: str | None) -> dict:
    r"""The YAML front matter of a card (``{}`` if none)."""
    if not text or not text.startswith("---"):
        return {}
    parts = text.split("\n---", 1)
    if len(parts) < 2:
        return {}
    return yaml.safe_load(parts[0][3:]) or {}


def _fixed_prefix(pattern: str) -> tuple[str, str]:
    r"""The folder prefix before the first segment with a wildcard, and the last segment."""
    segs = pattern.split("/")
    fixed = []
    for s in segs[:-1]:
        if any(ch in s for ch in "*?["):
            break
        fixed.append(s)
    return "/".join(fixed), segs[-1]


@check("hub.configs", "Hub: configs in the cards' front matter; glob coverage of every pattern", needs=("hub",))
def hub_configs(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    tree = [e["path"] for e in ctx.hub.tree()]
    found, outside, incomplete = {}, {}, {}
    for card in CARDS:
        fm = front_matter(ctx.hub.text(card))
        cfgs = fm.get("configs") or []
        if not cfgs:
            continue
        rec = {}
        for c in cfgs:
            name = c.get("config_name")
            for df in c.get("data_files", []) or []:
                paths = df.get("path") if isinstance(df, dict) else df
                for pat in ([paths] if isinstance(paths, str) else list(paths or [])):
                    matched = len(ctx.hub.glob(pat))
                    prefix, last = _fixed_prefix(pat)
                    if not any(ch in pat for ch in "*?["):
                        intended = int(pat in tree)
                    else:
                        intended = sum(1 for p in tree if p.startswith(prefix + "/")
                                       and fnmatch.fnmatch(p.rsplit("/", 1)[-1], last))
                    split = df.get("split") if isinstance(df, dict) else None
                    rec[f"{name}/{split}: {pat}"] = {"matched": matched, "parts_under_prefix": intended}
                    if matched != intended:
                        incomplete.setdefault(card, {})[f"{name}/{split}: {pat}"] = \
                            {"matched": matched, "parts_under_prefix": intended}
        found[card] = rec
        if card != "README.md":
            outside[card] = sorted({c.get("config_name") for c in cfgs})
    f["configs"] = found
    if "README.md" not in found:
        iss["no_root_configs"] = {"cards_with_configs": sorted(found)}
    if outside:
        iss["configs_not_in_root"] = outside
    if incomplete:
        iss["configs_incomplete"] = incomplete
    return out


# ---------------------------------------------------------------------------------------------------------------
# cards
# ---------------------------------------------------------------------------------------------------------------

# heading (regular expression) -> the split the table below it describes, per card
CARD_SPLITS = {
    "tdf/README.md": [(r"catalogue schema", ["tdf/catalog.parquet"]),
                      (r"`lcs_data/", ["tdf/lcs_data/h11_*/*.parquet"]),
                      (r"`gv/", ["tdf/gv/h11_*/*.parquet"]),
                      (r"`conifolds/", ["tdf/conifolds/h11_*/*.parquet"]),
                      (r"`polytope/`", ["tdf/polytope/*.parquet"]),
                      (r"`extra/`", ["tdf/extra/**/*.parquet"])],
    "cicy/README.md": [(r"catalogue schema", ["cicy/catalog.parquet"]),
                       (r"`lcs_data/", ["cicy/lcs_data/h11_*/*.parquet"]),
                       (r"`gv/`", ["cicy/gv/*.parquet"])],
}
# toric: bullets "- **`<split>/`** ...: `col, col:type, ...`" under a "Schemas" heading
TORIC_BULLETS = {"polytope_catalog/": ["polytope_catalog"], "polytope_vex_counts/": ["polytope_vex_counts"],
                 "{mode}/catalog/": ["frst/catalog", "vex/catalog"], "{mode}/geom/": ["frst/geom", "vex/geom"],
                 "polytope/": ["polytope"]}
# card splits that are documented elsewhere on purpose need no table: none so far
_TICK = re.compile(r"`([^`]+)`")


def _norm_type(t: str) -> str:
    t = t.strip().strip("`").replace("element: ", "")
    t = re.sub(r"\s*\(nullable\)", "", t)
    return {"Int64": "int64"}.get(t, t)


def _expand(name: str) -> list[str]:
    m = re.match(r"^(.*)\{([^}]*)\}(.*)$", name)
    if not m:
        return [name]
    return [m.group(1) + x.strip() + m.group(3) for x in m.group(2).split(",")]


def parse_tables(text: str) -> list[tuple[str, dict[str, str | None]]]:
    r"""(heading, {column: stated type or None}) for every column table of a card (``| Column | ...``)."""
    out = []
    heading = ""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading = ln.lstrip("#").strip()
        if re.match(r"^\|\s*Column\s*\|", ln):
            head = [c.strip().lower() for c in ln.strip().strip("|").split("|")]
            ti = head.index("type") if "type" in head else None
            cols: dict[str, str | None] = {}
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                typ = cells[ti] if ti is not None and ti < len(cells) else None
                if typ is not None and not _TICK.search(typ):
                    typ = None  # e.g. "see Known issues": no type stated
                for name in _TICK.findall(cells[0]):
                    if name.strip() in ("...", "…"):
                        continue
                    for n in _expand(name.strip()):
                        cols[n] = _norm_type(_TICK.search(typ).group(1)) if typ else None
                i += 1
            out.append((heading, cols))
            continue
        i += 1
    return out


def parse_toric_bullets(text: str) -> dict[str, dict[str, str | None]]:
    r"""{bullet split: {column: stated type or None}} from a toric card's "Schemas" bullets."""
    out: dict[str, dict[str, str | None]] = {}
    m0 = re.search(r"^#+\s*Schemas\s*$", text, flags=re.M)
    if not m0:
        return out
    rest = text[m0.end():]
    end = re.search(r"^(#|Bucketed)", rest, flags=re.M)  # the next heading, or the paragraph after the bullets
    block = rest[:end.start()] if end else rest
    for it in re.split(r"\n- ", "\n" + block):
        m = re.match(r"\*\*`([^`]+)`\*\*", it.strip())
        if not m:
            continue
        body = it.strip()[m.end():]
        body = body.split(":", 1)[1] if ":" in body.split("`", 1)[0] else body  # after "(shared, per polytope):"
        prev = None
        while prev != body:  # drop parenthesised remarks, innermost first
            prev, body = body, re.sub(r"\([^()]*\)", "", body)
        body = re.split(r"\.(?:\s|$)", body, maxsplit=1)[0]  # the first sentence lists the columns
        cols: dict[str, str | None] = {}
        for tok in _TICK.findall(body):
            for piece in re.split(r",\s*(?![^{]*\})", tok):
                piece = piece.strip()
                if not piece or " " in piece or piece.startswith(("ks_id →", ".hex")):
                    continue
                name, _, typ = piece.partition(":")
                if not re.match(r"^[A-Za-z_][\w{},]*$", name):
                    continue
                for n in _expand(name):
                    cols[n] = typ or None
        out[m.group(1)] = cols
    return out


def _data_columns(ctx, pattern: str) -> dict[str, set[str]] | None:
    rels = ctx.data.rel_paths(pattern)
    if not rels:
        return None
    sigs: dict[str, set[str]] = collections.defaultdict(set)
    for rel in rels if len(rels) <= 400 else rels[:: max(1, len(rels) // 400)]:
        s = ctx.data.schema(rel)
        for n, t in zip(s.names, s.types):
            sigs[n].add(_norm_type(str(t)))
    return sigs


def _compare(card_cols: dict[str, str | None], data: dict[str, set[str]] | None) -> dict:
    if data is None:
        return {"split_absent": True, "card_columns": len(card_cols)}
    res = {}
    miss_data = sorted(set(card_cols) - set(data))
    miss_card = sorted(set(data) - set(card_cols))
    typ = {c: [t, sorted(data[c])] for c, t in card_cols.items() if t and c in data and t not in data[c]}
    if miss_data:
        res["on_card_not_in_data"] = miss_data
    if miss_card:
        res["in_data_not_on_card"] = miss_card
    if typ:
        res["type_differs"] = typ
    return res


@check("hub.cards", "Hub: a card per sub-dataset; column tables against the schemas; inline $; toric counts",
       needs=("hub",))
def hub_cards(ctx) -> Outcome:
    out = Outcome()
    f, iss = out.facts, out.issues
    texts = {c: ctx.hub.text(c) for c in CARDS}
    tops = sorted({e["path"].split("/", 1)[0] for e in ctx.hub.tree() if "/" in e["path"]})
    missing = [t for t in tops if texts.get(f"{t}/README.md") is None]
    f["cards_present"] = sorted(c for c, t in texts.items() if t is not None)
    if missing:
        iss["card_missing"] = {"folders": missing}

    inline = re.compile(r"(?<![\\$])\$[^$\n]+\$(?!\$)")
    dollars = {c: sum(bool(inline.search(ln)) for ln in t.splitlines()) for c, t in texts.items() if t}
    f["inline_dollar_lines"] = dollars
    if any(dollars.values()):
        iss["card_inline_dollar"] = {c: n for c, n in dollars.items() if n}

    cols_issue = {}
    for card, mapping in CARD_SPLITS.items():
        t = texts.get(card)
        if not t:
            continue
        seen_splits = set()
        for heading, cols in parse_tables(t):
            target = next((pats for rx, pats in mapping if re.search(rx, heading, flags=re.I)), None)
            if target is None:
                cols_issue.setdefault(card, {})[f"table under '{heading}'"] = "no split mapped"
                continue
            for pat in target:
                seen_splits.add(pat)
                r = _compare(cols, _data_columns(ctx, pat))
                if r:
                    cols_issue.setdefault(card, {})[pat] = r
        sub = card.split("/")[0]
        for pat in sorted({p for p in _split_patterns(sub)} - seen_splits):
            if ctx.data.rel_paths(pat):
                cols_issue.setdefault(card, {})[pat] = "no column table"
    t = texts.get("toric/README.md")
    if t:
        bullets = parse_toric_bullets(t)
        f["toric_schema_bullets"] = sorted(bullets)
        for b, splits in TORIC_BULLETS.items():
            if b not in bullets:
                cols_issue.setdefault("toric/README.md", {})[b] = "no schema bullet"
                continue
            for sp in splits:
                data = _data_columns(ctx, f"toric/{sp}/h11_*/**/data-*.parquet")
                card_cols = {k: None for k in bullets[b]}  # the bullets' types are informal: names only
                r = _compare(card_cols, data)
                if r:
                    cols_issue.setdefault("toric/README.md", {})[sp] = r
    if cols_issue:
        iss["card_columns"] = cols_issue

    counts = _toric_counts(ctx, texts)
    f["toric_counts_on_cards"] = counts["facts"]
    if counts["issues"]:
        iss["card_counts"] = counts["issues"]

    if ctx.settings.card_sources:
        differ = {}
        for card, src in sorted(ctx.settings.card_sources.items()):
            hub_t = texts.get(card) if card in texts else ctx.hub.text(card)
            loc = src.read_text(encoding="utf-8") if src.is_file() else None
            if hub_t != loc:
                a, b = (hub_t or "").splitlines(), (loc or "").splitlines()
                differ[card] = {"hub_lines": len(a), "source_lines": len(b),
                                "lines_only_on_hub": len(set(a) - set(b)), "lines_only_in_source": len(set(b) - set(a))}
        f["card_sources_compared"] = sorted(ctx.settings.card_sources)
        if differ:
            iss["card_differs_from_source"] = differ
    return out


def _split_patterns(sub: str) -> list[str]:
    from .checks_meta import SPLIT_PATTERNS

    return [p for k, p in SPLIT_PATTERNS.items() if k.startswith(sub + "/")]


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def _toric_counts(ctx, texts: dict) -> dict:
    r"""The toric counts stated on the umbrella and toric cards, against the data (local parts or sidecars)."""
    from .checks_toric import _rows

    facts, issues = {}, {}
    data = {}
    for h in range(1, 13):
        p, _ = _rows(ctx, "polytope", h)
        fr, _ = _rows(ctx, "frst/catalog", h)
        vx, _ = _rows(ctx, "vex/catalog", h)
        data[h] = (p, fr, vx)
    tot_p = sum(v[0] or 0 for v in data.values())
    tot_f = sum(v[1] or 0 for v in data.values())
    tot_v = sum(v[2] or 0 for v in data.values())
    vex_poly = 0
    from .checks_toric import parts as _parts

    for h in range(1, 13):
        for r in _parts(ctx, "polytope_vex_counts", h):
            vex_poly += ctx.data.num_rows(r)
    facts["data"] = {"polytopes": tot_p, "frst_phases": tot_f, "vex_phases": tot_v, "vex_polytopes": vex_poly}
    um = texts.get("README.md") or ""
    m = re.search(r"\*\*([\d,]+)\*\*\s+FRST phases over ([\d,]+) polytopes", um)
    v = re.search(r"\*\*([\d,]+)\*\*\s+VEX phases(?: over ([\d,]+) polytopes)?", um)
    card = {}
    if m:
        card["frst_phases"], card["polytopes"] = _num(m.group(1)), _num(m.group(2))
    if v:
        card["vex_phases"] = _num(v.group(1))
        if v.group(2):
            card["vex_polytopes"] = _num(v.group(2))
    facts["README.md"] = card
    bad = {k: [card[k], facts["data"][k]] for k in card if card[k] != facts["data"][k]}
    if bad:
        issues["README.md"] = bad
    tt = texts.get("toric/README.md") or ""
    rows = {}
    for ln in tt.splitlines():
        mm = re.match(r"^\|\s*(\d+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,—–-]+)\s*\|", ln)
        if mm:
            rows[int(mm.group(1))] = (_num(mm.group(2)), _num(mm.group(3)),
                                      _num(mm.group(4)) if re.search(r"\d", mm.group(4)) else None)
    facts["toric/README.md"] = {h: list(r) for h, r in sorted(rows.items())}
    tb = {}
    for h, (p, fr, vx) in rows.items():
        dp, dfr, dvx = data.get(h, (None, None, None))
        for name, a, b in (("polytopes", p, dp), ("frst_phases", fr, dfr), ("vex_phases", vx, dvx or None)):
            if b is not None and a != b:
                tb[f"h11={h} {name}"] = [a, b]
    if tb:
        issues["toric/README.md"] = tb
    return {"facts": facts, "issues": issues}
