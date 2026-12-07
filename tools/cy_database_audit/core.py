r"""
Core of the ``cy-database`` audit: settings, data access, checks, expectations and the report.

The audit is **read-only**. It reads local copies of the dataset (one or more *roots*, each a directory that mirrors
the layout of the Hugging Face repository) and metadata from the Hub, and it writes nothing but its report.

**Results.** Every check returns an :class:`Outcome` with three parts:

- ``facts``: exact values it measured (counts, types, digests);
- ``issues``: deviations from the dataset's own stated conventions, one entry per *slug*, each with a fingerprint
  (the exact measured extent of the deviation);
- ``info``: values that are reported but never compared (timings, sample sizes).

An *expectations file* (YAML) pins, for one data revision, the facts and the known issues of every check. The status
of a check is then

- ``PASS``: facts as pinned, and no issue;
- ``KNOWN``: facts as pinned, and exactly the pinned issues;
- ``FAIL``: anything else (a new issue, a pinned issue no longer found, or a changed fact), or an error;
- ``SKIP``: the inputs are absent (the reason is reported).

Without an expectations entry a check passes only if it finds no issue. **Mutants** (:mod:`.mutants`) alter what the
data layer returns, in memory, so that one can show that a check fails when the data are wrong.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_REPO = "aschachner/cy-database"
TWO_53 = 2**53


class Skip(Exception):
    r"""Raised by a check whose inputs are absent. The message is the reason."""


@dataclasses.dataclass
class Settings:
    r"""
    **Description:**
    What the audit reads and how.

    Args:
        roots (list[Path]): Local directories that mirror the Hub layout (``tdf/``, ``cicy/``, ``kklt/``,
            ``toric/``). For each relative path the first root holding it is used.
        ks_id_map (Path | None): Directory of ``h11_<N>.parquet`` files mapping ``polytope_hash`` to the
            Kreuzer–Skarke emission index ``ks_id``.
        repo (str): Hub repository id of the dataset.
        revision (str): Branch, tag or commit to audit on the Hub. It is resolved to a commit once.
        offline (bool): Skip every check that needs the Hub.
        use_cytools (bool): Run the checks that need CYTools.
        gv_scan (str): ``"full"`` (every GV file) or ``"sample"`` (the first file of each bucket).
        seed (int): Seed of every random sample.
        mutant (str | None): Name of a mutant to apply (see :mod:`.mutants`).
        card_sources (dict[str, Path]): Optional map from a card's path in the repository (``"README.md"``,
            ``"tdf/README.md"``, ...) to a local source file it should equal.
        hash_local (bool): Compare every local file with the Hub's checksum (``hub.local_copy``).
    """

    roots: list[Path]
    ks_id_map: Path | None = None
    repo: str = DEFAULT_REPO
    revision: str = "main"
    offline: bool = False
    use_cytools: bool = False
    gv_scan: str = "full"
    seed: int = 0
    mutant: str | None = None
    card_sources: dict[str, Path] = dataclasses.field(default_factory=dict)
    hash_local: bool = True


@dataclasses.dataclass
class Outcome:
    r"""The result of one check: compared ``facts`` and ``issues``, and uncompared ``info``."""

    facts: dict = dataclasses.field(default_factory=dict)
    issues: dict = dataclasses.field(default_factory=dict)
    info: dict = dataclasses.field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------------
# data access
# ----------------------------------------------------------------------------------------------------------------


class Data:
    r"""
    **Description:**
    Read access to the local roots. Every read passes through the active mutant, so a mutant can alter what a check
    sees without touching a file.

    Args:
        roots (Iterable[Path]): Local roots, in order of precedence.
        mutant (Mutant | None): The active mutant, or ``None``.
    """

    def __init__(self, roots: Iterable[Path], mutant: Any = None):
        self.roots = [Path(r) for r in roots]
        self.mutant = mutant
        self._glob_cache: dict[str, list[str]] = {}

    def rel_paths(self, pattern: str) -> list[str]:
        r"""
        **Description:**
        Relative paths of the files matching ``pattern`` in any root (``pathlib`` glob syntax, ``**`` allowed),
        sorted. A path present in several roots is listed once.
        """
        if pattern not in self._glob_cache:
            seen: dict[str, Path] = {}
            for root in self.roots:
                for p in root.glob(pattern):
                    if p.is_file():
                        seen.setdefault(p.relative_to(root).as_posix(), p)
            self._glob_cache[pattern] = sorted(seen)
        out = list(self._glob_cache[pattern])
        if self.mutant is not None:
            out = self.mutant.rel_paths(pattern, out)
        return out

    def path(self, rel: str) -> Path | None:
        r"""The local file for ``rel`` (the first root holding it), or ``None``."""
        for root in self.roots:
            p = root / rel
            if p.is_file():
                return p
        return None

    def require(self, rel: str) -> Path:
        r"""The local file for ``rel``; raises :class:`Skip` if no root holds it."""
        p = self.path(rel)
        if p is None:
            raise Skip(f"{rel} is not in any local root")
        return p

    def table(self, rel: str, columns: list[str] | None = None, filters: Any = None) -> pa.Table:
        r"""A Parquet file (or the listed columns of it, optionally filtered) as an Arrow table."""
        t = pq.read_table(self.require(rel), columns=columns, filters=filters)
        if self.mutant is not None:
            t = self.mutant.table(rel, t)
        return t

    def frame(self, rel: str, columns: list[str] | None = None, filters: Any = None):
        r"""A Parquet file as a pandas DataFrame (through :meth:`table`)."""
        return self.table(rel, columns, filters).to_pandas()

    def sha256(self, rel: str) -> str:
        r"""The sha256 of a local file, streamed in 8 MiB blocks."""
        h = hashlib.sha256()
        with open(self.require(rel), "rb") as fh:
            for block in iter(lambda: fh.read(8 << 20), b""):
                h.update(block)
        out = h.hexdigest()
        if self.mutant is not None:
            out = self.mutant.sha256(rel, out)
        return out

    def git_blob_sha1(self, rel: str) -> str:
        r"""The git blob id of a local file (``sha1("blob <size>\\0" + content)``), for files the Hub keeps in git."""
        b = self.require(rel).read_bytes()
        out = hashlib.sha1(b"blob %d\x00" % len(b) + b).hexdigest()
        if self.mutant is not None:
            out = self.mutant.sha256(rel, out)
        return out

    def schema(self, rel: str) -> pa.Schema:
        r"""The Arrow schema in a Parquet file's footer."""
        s = pq.ParquetFile(self.require(rel)).schema_arrow
        if self.mutant is not None:
            s = self.mutant.schema(rel, s)
        return s

    def num_rows(self, rel: str) -> int:
        r"""The row count in a Parquet file's footer (or in a ``_metadata`` sidecar)."""
        n = pq.read_metadata(self.require(rel)).num_rows
        if self.mutant is not None:
            n = self.mutant.num_rows(rel, n)
        return n

    def text(self, rel: str) -> str:
        r"""A text file, decoded as UTF-8."""
        s = self.require(rel).read_text(encoding="utf-8")
        if self.mutant is not None:
            s = self.mutant.text(rel, s)
        return s

    def json(self, rel: str) -> Any:
        r"""A JSON file."""
        return json.loads(self.text(rel))


class Hub:
    r"""
    **Description:**
    Read access to the dataset on the Hugging Face Hub, at one revision. The revision is resolved to a commit with
    ``HfApi.dataset_info`` (for a tag, ``list_repo_refs`` reports the tag object, not the commit). Nothing is
    downloaded to disk: small files are read into memory.

    Args:
        repo (str): Repository id.
        revision (str): Branch, tag or commit.
        mutant (Mutant | None): The active mutant, or ``None``.
    """

    def __init__(self, repo: str, revision: str, mutant: Any = None):
        from huggingface_hub import HfApi, HfFileSystem

        self.repo = repo
        self.revision = revision
        self.mutant = mutant
        self.api = HfApi()
        self.fs = HfFileSystem()
        info = self.api.dataset_info(repo, revision=revision)
        self.sha: str = info.sha
        self.last_modified = str(info.last_modified)
        self._tree: list[dict] | None = None

    def tree(self) -> list[dict]:
        r"""Every file at the revision: ``{"path", "size", "lfs_sha256", "blob_id"}``."""
        if self._tree is None:
            out = []
            for e in self.api.list_repo_tree(self.repo, repo_type="dataset", revision=self.sha, recursive=True):
                if getattr(e, "size", None) is None:  # a folder
                    continue
                lfs = getattr(e, "lfs", None)
                out.append({"path": e.path, "size": int(e.size), "lfs_sha256": lfs.sha256 if lfs else None,
                            "blob_id": getattr(e, "blob_id", None)})
            self._tree = sorted(out, key=lambda d: d["path"])
        tree = list(self._tree)
        if self.mutant is not None:
            tree = self.mutant.hub_tree(tree)
        return tree

    def text(self, path: str) -> str | None:
        r"""A text file at the revision, or ``None`` if it does not exist."""
        try:
            b = self.fs.cat_file(f"datasets/{self.repo}@{self.sha}/{path}")
        except FileNotFoundError:
            return None
        s = b.decode("utf-8")
        if self.mutant is not None:
            s = self.mutant.hub_text(path, s)
        return s

    def raw(self, path: str) -> bytes | None:
        r"""A file's bytes at the revision, or ``None`` if it does not exist (for encoding checks)."""
        try:
            return self.fs.cat_file(f"datasets/{self.repo}@{self.sha}/{path}")
        except FileNotFoundError:
            return None

    def glob(self, pattern: str) -> list[str]:
        r"""``HfFileSystem.glob`` at the revision; the paths are returned relative to the repository root."""
        prefix = f"datasets/{self.repo}@{self.sha}/"
        return sorted(p[len(prefix):] if p.startswith(prefix) else p.split("/", 3)[-1]
                      for p in self.fs.glob(prefix + pattern))

    def tags_at_revision(self) -> list[str]:
        r"""Names of the tags that resolve to the audited commit."""
        refs = self.api.list_repo_refs(self.repo, repo_type="dataset")
        out = []
        for t in refs.tags:
            if self.api.dataset_info(self.repo, revision=t.name).sha == self.sha:
                out.append(t.name)
        return sorted(out)


# ----------------------------------------------------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Check:
    r"""A registered check: its id, a one-line title, the function and what it needs (``"hub"``, ``"cytools"``)."""

    id: str
    title: str
    fn: Callable[["Context"], Outcome]
    needs: tuple[str, ...] = ()


CHECKS: dict[str, Check] = {}


def check(id: str, title: str, needs: tuple[str, ...] = ()) -> Callable:
    r"""Decorator registering a check function ``fn(ctx) -> Outcome``."""

    def deco(fn: Callable[["Context"], Outcome]) -> Callable[["Context"], Outcome]:
        if id in CHECKS:
            raise ValueError(f"check {id!r} registered twice")
        CHECKS[id] = Check(id, title, fn, tuple(needs))
        return fn

    return deco


class Context:
    r"""
    **Description:**
    What a check receives: the settings, the data layer, the Hub (created on first use) and a cache shared between
    checks of one run (for intermediate results such as the TDF → toric polytope map).
    """

    def __init__(self, settings: Settings, mutant: Any = None):
        self.settings = settings
        self.mutant = mutant
        self.data = Data(settings.roots, mutant)
        self._hub: Hub | None = None
        self.cache: dict[str, Any] = {}

    @property
    def hub(self) -> Hub:
        r"""The Hub at the audited revision; raises :class:`Skip` when offline."""
        if self.settings.offline:
            raise Skip("offline")
        if self._hub is None:
            self._hub = Hub(self.settings.repo, self.settings.revision, self.mutant)
        return self._hub

    def cached(self, key: str, make: Callable[[], Any]) -> Any:
        r"""``self.cache[key]``, computed by ``make()`` on first use."""
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]


# ----------------------------------------------------------------------------------------------------------------
# comparison with the expectations
# ----------------------------------------------------------------------------------------------------------------


def _default(o: Any) -> Any:
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    if isinstance(o, (set, frozenset, tuple)):
        return sorted(o) if isinstance(o, (set, frozenset)) else list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON-serialisable: {type(o).__name__}")


def normalise(x: Any) -> Any:
    r"""A JSON round trip (dictionary keys become strings, tuples lists, numpy scalars Python numbers)."""
    return json.loads(json.dumps(x, sort_keys=True, default=_default))


def _diff(got: Any, want: Any, path: str = "") -> list[str]:
    r"""Human-readable differences between two normalised JSON values."""
    if isinstance(got, dict) and isinstance(want, dict):
        out = []
        for k in sorted(set(got) | set(want)):
            p = f"{path}.{k}" if path else k
            if k not in want:
                out.append(f"{p}: new {json.dumps(got[k])[:200]}")
            elif k not in got:
                out.append(f"{p}: missing (expected {json.dumps(want[k])[:200]})")
            else:
                out += _diff(got[k], want[k], p)
        return out
    if got != want:
        return [f"{path}: {json.dumps(got)[:200]} (expected {json.dumps(want)[:200]})"]
    return []


def compare(outcome: Outcome, expected: dict | None) -> tuple[str, list[str]]:
    r"""
    **Description:**
    The status of a check (``PASS``, ``KNOWN`` or ``FAIL``) and the differences behind a ``FAIL``.

    Args:
        outcome (Outcome): What the check measured.
        expected (dict | None): The check's entry in the expectations file (keys ``facts`` and ``issues``), or
            ``None`` if the file has none.

    Returns:
        tuple[str, list[str]]: The status and the list of differences.
    """
    facts, issues = normalise(outcome.facts), normalise(outcome.issues)
    if expected is None:
        if issues:
            return "FAIL", [f"issue (no expectation pinned): {k}" for k in sorted(issues)]
        return "PASS", []
    want_facts = normalise(expected.get("facts", {}))
    want_issues = normalise(expected.get("issues", {}))
    diffs = [f"facts.{d}" for d in _diff(facts, want_facts)] + [f"issues.{d}" for d in _diff(issues, want_issues)]
    if diffs:
        return "FAIL", diffs
    return ("KNOWN" if issues else "PASS"), []


def load_expectations(path: Path | None) -> dict:
    r"""The expectations file (YAML) as ``{"revision": ..., "checks": {id: {"facts", "issues"}}}``."""
    if path is None:
        return {"checks": {}}
    import yaml

    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    doc.setdefault("checks", {})
    return doc


# ----------------------------------------------------------------------------------------------------------------
# running
# ----------------------------------------------------------------------------------------------------------------


def peak_rss_bytes() -> int:
    r"""Peak resident set size of this process (``ru_maxrss`` is in bytes on macOS and in KiB on Linux)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def run(settings: Settings, check_ids: list[str], expectations: dict, log: Callable[[str], None] = print,
        mutant: Any = None) -> dict:
    r"""
    **Description:**
    Run the selected checks and compare each with the expectations.

    Args:
        settings (Settings): What to read.
        check_ids (list[str]): The checks to run, in order.
        expectations (dict): As returned by :func:`load_expectations`.
        log (Callable[[str], None]): Where progress lines go.
        mutant (Mutant | None): The active mutant, or ``None``.

    Returns:
        dict: The report (settings, one record per check, and a summary).
    """
    ctx = Context(settings, mutant)
    if mutant is not None:
        mutant.setup(ctx)
    exp = expectations.get("checks", {})
    records = []
    for cid in check_ids:
        chk = CHECKS[cid]
        t0 = time.time()
        rec: dict[str, Any] = {"id": cid, "title": chk.title}
        if "cytools" in chk.needs and not settings.use_cytools:
            rec.update(status="SKIP", reason="needs CYTools (--cytools)")
        elif "hub" in chk.needs and settings.offline:
            rec.update(status="SKIP", reason="needs the Hub (offline)")
        else:
            try:
                out = chk.fn(ctx)
                status, diffs = compare(out, exp.get(cid))
                rec.update(status=status, facts=normalise(out.facts), issues=normalise(out.issues),
                           info=normalise(out.info), differences=diffs)
            except Skip as e:
                rec.update(status="SKIP", reason=str(e))
            except Exception as e:  # an error is a failure, reported with its traceback
                rec.update(status="FAIL", error=f"{type(e).__name__}: {e}",
                           traceback=traceback.format_exc(limit=8))
        rec["seconds"] = round(time.time() - t0, 1)
        rec["peak_rss_bytes"] = peak_rss_bytes()
        records.append(rec)
        line = f"{rec['status']:5s} {cid:22s} {rec['seconds']:8.1f} s"
        if rec.get("issues"):
            line += "  issues: " + ", ".join(sorted(rec["issues"]))
        if rec.get("reason"):
            line += f"  ({rec['reason']})"
        if rec.get("error"):
            line += f"  ERROR {rec['error'][:300]}"
        log(line)
        for d in rec.get("differences", [])[:40]:
            log(f"      {d}")
    counts: dict[str, int] = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    hub_sha = ctx._hub.sha if ctx._hub is not None else None
    return {
        "tool": "cy-database audit",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "settings": normalise(dataclasses.asdict(settings)),
        "hub_commit": hub_sha,
        "expectations_revision": expectations.get("revision"),
        "mutant": settings.mutant,
        "records": records,
        "summary": counts,
        "peak_rss_bytes": peak_rss_bytes(),
    }


def digest(items: Iterable[Any]) -> str:
    r"""A sha256 over the JSON form of an iterable (an exact, order-sensitive fingerprint of a long list)."""
    h = hashlib.sha256()
    for x in items:
        h.update(json.dumps(x, default=_default, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def iter_batches(data: Data, rels: list[str], columns: list[str]) -> Iterator[tuple[str, pa.Table]]:
    r"""Each file of ``rels`` as a table of ``columns``, one at a time (memory-bounded scans)."""
    for rel in rels:
        yield rel, data.table(rel, columns)


def env_versions() -> dict:
    r"""Versions of the libraries the checks use."""
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "pyarrow", "huggingface_hub", "scipy", "cytools"):
        try:
            from importlib import metadata

            out[mod] = metadata.version(mod)
        except Exception:
            out[mod] = None
    out["pid"] = os.getpid()
    return out
