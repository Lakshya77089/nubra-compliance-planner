"""Document registry: which documents exist, how authoritative they are, and what is in force.

The registry is hand-curated in config/documents.yaml. Only 16 documents exist, and
"which circular replaced which" is a legal judgement that is unreliable to auto-detect,
so we write it down once and let retrieval and verification read it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY = ROOT / "config" / "documents.yaml"
QUOTE_MATCH = 88  # same threshold as the citation verifier


@dataclass(frozen=True)
class Amendment:
    """One clause-level change, anchored by quotes on both sides (not by clause numbers,
    which chunking cannot always recover).

    target_*: where the amended text is in this document (page None for Word documents).
    by_*:     where the amending document says it (doc id, page, quote).
    basis:    explicit (the amending text names the change) | derived (follows from
              comparing documents) | inferred (an interpretation). Only explicit amendments
              are active: linked in retrieval and shown to the drafting model. The others
              are kept on record for human review and never reach the model.
    """
    clause: str               # human label only, e.g. "7(b)", "Criterion 6"
    target_page: int | None
    target_quote: str
    by: str
    by_page: int | None
    by_quote: str
    basis: str = "explicit"
    note: str = ""

    @property
    def active(self) -> bool:
        return self.basis == "explicit"


@dataclass(frozen=True)
class DocMeta:
    id: str
    file: str
    sha256: str
    title: str
    issuer: str
    date: str
    kind: str
    authority_rank: int
    status: str  # in_force | superseded | partially_amended
    superseded_by: str | None = None
    supersedes: tuple[str, ...] = ()
    supersedes_parts_of: tuple[str, ...] = ()
    amendments: tuple[Amendment, ...] = ()
    page_range: tuple[int, int] | None = None
    strip_footnotes: bool = False
    clause_name: str = "Para"
    notes: str = ""

    @property
    def is_superseded(self) -> bool:
        return self.status == "superseded"

    def tag(self) -> str:
        """Short label shown to the LLM next to every chunk of this document."""
        status = self.status.upper().replace("_", " ")
        if self.superseded_by:
            status += f" by {self.superseded_by}"
        return f"{self.id} | {self.issuer} {self.kind} | {self.date} | {status}"


@dataclass
class Registry:
    as_of: str
    docs: dict[str, DocMeta] = field(default_factory=dict)

    def by_file(self, filename: str) -> DocMeta | None:
        return next((d for d in self.docs.values() if d.file == filename), None)

    def get(self, doc_id: str) -> DocMeta:
        return self.docs[doc_id]

    def amendments_for(self, doc_id: str, page: int | None, text: str) -> list[Amendment]:
        """Active amendments whose target quote is in this text (on the stated page)."""
        from planner.textmatch import quote_score
        return [a for a in self.docs[doc_id].amendments
                if a.active and (a.target_page is None or a.target_page == page)
                and quote_score(a.target_quote, text) >= QUOTE_MATCH]


def _load(path: Path) -> Registry:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    reg = Registry(as_of=str(raw.get("as_of", "")))
    for d in raw["documents"]:
        meta = DocMeta(
            id=str(d["id"]),
            file=d["file"],
            sha256=d["sha256"],
            title=d["title"],
            issuer=d["issuer"],
            date=str(d["date"]),
            kind=d["kind"],
            authority_rank=int(d["authority_rank"]),
            status=d["status"],
            superseded_by=d.get("superseded_by"),
            supersedes=tuple(d.get("supersedes", [])),
            supersedes_parts_of=tuple(d.get("supersedes_parts_of", [])),
            amendments=tuple(Amendment(
                clause=str(a.get("clause", "")),
                target_page=a["target"].get("page"), target_quote=a["target"]["quote"],
                by=str(a["by"]["doc"]), by_page=a["by"].get("page"), by_quote=a["by"]["quote"],
                basis=a.get("basis", "explicit"), note=a.get("note", ""))
                for a in d.get("amendments", [])),
            page_range=tuple(d["page_range"]) if d.get("page_range") else None,
            strip_footnotes=bool(d.get("strip_footnotes", False)),
            clause_name=d.get("clause_name", "Para"),
            notes=d.get("notes", ""),
        )
        reg.docs[meta.id] = meta
    return reg


@lru_cache(maxsize=4)
def load_registry(path: str | None = None) -> Registry:
    return _load(Path(path) if path else DEFAULT_REGISTRY)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_files(raw_dir: Path, registry: Registry) -> list[Path]:
    """File validation: every registered doc must exist with the expected checksum,
    and no unregistered file may be ingested (we answer only from the given documents)."""
    errors, paths = [], []
    present = {p.name for p in raw_dir.iterdir() if p.is_file()}
    for meta in registry.docs.values():
        p = raw_dir / meta.file
        if not p.exists():
            errors.append(f"missing: {meta.file}")
            continue
        actual = sha256_of(p)
        if actual != meta.sha256:
            errors.append(f"checksum mismatch: {meta.file}")
            continue
        paths.append(p)
    unknown = present - {m.file for m in registry.docs.values()}
    if unknown:
        errors.append(f"unregistered files: {sorted(unknown)}")
    if errors:
        raise ValueError("document validation failed: " + "; ".join(errors))
    return paths
