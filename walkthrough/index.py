from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> list[str]:
    """Tokenize mixed English words and Chinese characters + bigrams for bilingual search."""
    raw = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = list(raw)
    # Add Chinese character bigrams so multi-char Chinese terms ("常磐森林", "尼比道馆") rank sharply
    for i in range(len(raw) - 1):
        if len(raw[i]) == 1 and len(raw[i + 1]) == 1 and "\u4e00" <= raw[i] <= "\u9fff" and "\u4e00" <= raw[i + 1] <= "\u9fff":
            tokens.append(raw[i] + raw[i + 1])
    return tokens


@dataclass(slots=True)
class WalkthroughSection:
    section_id: str
    doc_id: str
    title: str
    heading_level: int
    content: str
    tokens: list[str] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "chars": len(self.content),
        }


@dataclass(slots=True)
class WalkthroughDocument:
    doc_id: str
    title: str
    path: Path
    raw_markdown: str
    sections: list[WalkthroughSection]


@dataclass(slots=True)
class WalkthroughSearchHit:
    section_id: str
    doc_id: str
    title: str
    score: float
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "score": round(self.score, 4),
            "excerpt": self.excerpt,
        }


class WalkthroughIndex:
    """In-memory BM25-style Markdown knowledge library supporting search, section reads, live editing, and runtime injection."""

    def __init__(
        self,
        guides_dir: str | Path,
        extra_dirs: list[str | Path] | None = None,
    ) -> None:
        self.guides_dir = Path(guides_dir)
        self.extra_dirs: list[Path] = [Path(d) for d in (extra_dirs or [])]
        self.documents: dict[str, WalkthroughDocument] = {}
        self.sections: dict[str, WalkthroughSection] = {}
        self._injected_docs: dict[str, tuple[str, str]] = {}
        self._doc_freq: dict[str, int] = {}
        self._avg_len: float = 1.0
        self.reload()

    def reload(self) -> None:
        self.documents.clear()
        self.sections.clear()
        self._doc_freq.clear()

        dirs_to_scan: list[Path] = [self.guides_dir, *self.extra_dirs]
        for scan_dir in dirs_to_scan:
            if not scan_dir.exists():
                continue
            for md_path in sorted(scan_dir.glob("*.md")):
                doc = self._parse_file(md_path)
                self.documents[doc.doc_id] = doc
                for sec in doc.sections:
                    self.sections[sec.section_id] = sec

        for doc_id, (title, raw_markdown) in self._injected_docs.items():
            doc = self._parse_markdown(
                doc_id=doc_id,
                raw=raw_markdown,
                path=Path(f"<injected>/{doc_id}.md"),
                fallback_title=title,
            )
            self.documents[doc.doc_id] = doc
            for sec in doc.sections:
                self.sections[sec.section_id] = sec

        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        self._doc_freq.clear()
        total_len = 0
        for sec in self.sections.values():
            total_len += len(sec.tokens)
            for tok in set(sec.tokens):
                self._doc_freq[tok] = self._doc_freq.get(tok, 0) + 1
        self._avg_len = max(1.0, total_len / max(1, len(self.sections)))

    def _parse_file(self, md_path: Path) -> WalkthroughDocument:
        raw = md_path.read_text(encoding="utf-8")
        return self._parse_markdown(doc_id=md_path.stem, raw=raw, path=md_path)

    def _parse_markdown(
        self,
        doc_id: str,
        raw: str,
        path: Path,
        fallback_title: str | None = None,
    ) -> WalkthroughDocument:
        lines = raw.splitlines()

        doc_title = fallback_title or doc_id
        for line in lines:
            if line.startswith("# "):
                doc_title = line[2:].strip()
                break

        sections: list[WalkthroughSection] = []
        cur_title = doc_title
        cur_level = 1
        cur_lines: list[str] = []
        sec_idx = 0

        def _flush() -> None:
            nonlocal sec_idx
            body = "\n".join(cur_lines).strip()
            if not body:
                return
            sec_idx += 1
            slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", cur_title.lower()).strip("_")[:36]
            section_id = f"{doc_id}#{sec_idx:02d}_{slug}" if slug else f"{doc_id}#{sec_idx:02d}"
            full_text = f"{'#' * cur_level} {cur_title}\n{body}"
            tokens = _tokenize(f"{cur_title} {cur_title} {body}")
            sections.append(
                WalkthroughSection(
                    section_id=section_id,
                    doc_id=doc_id,
                    title=cur_title,
                    heading_level=cur_level,
                    content=full_text,
                    tokens=tokens,
                )
            )

        for line in lines:
            m = re.match(r"^(#{1,3})\s+(.+)$", line)
            if m:
                _flush()
                cur_level = len(m.group(1))
                cur_title = m.group(2).strip()
                cur_lines = []
            else:
                cur_lines.append(line)
        _flush()

        if not sections:
            sections.append(
                WalkthroughSection(
                    section_id=f"{doc_id}#01",
                    doc_id=doc_id,
                    title=doc_title,
                    heading_level=1,
                    content=raw.strip(),
                    tokens=_tokenize(raw),
                )
            )

        return WalkthroughDocument(
            doc_id=doc_id,
            title=doc_title,
            path=path,
            raw_markdown=raw,
            sections=sections,
        )

    def inject_document(
        self,
        doc_id: str,
        title: str,
        markdown: str,
        persist: bool = False,
    ) -> WalkthroughDocument:
        """Dynamically inject a reference guide or user note into the BM25 index at runtime."""
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", doc_id.strip()).strip("_")
        if not safe_id:
            raise ValueError("Invalid doc_id")
        clean_title = (title or safe_id).strip()
        body = markdown.strip()
        if not body.startswith("# "):
            body = f"# {clean_title}\n\n{body}"

        if persist:
            self.guides_dir.mkdir(parents=True, exist_ok=True)
            target = self.guides_dir / f"{safe_id}.md"
            target.write_text(body + "\n", encoding="utf-8")
            self._injected_docs.pop(safe_id, None)
            self.reload()
            return self.documents[safe_id]

        self._injected_docs[safe_id] = (clean_title, body)
        self.reload()
        return self.documents[safe_id]

    def list_documents(self) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "path": str(doc.path),
                "sections": [sec.to_summary() for sec in doc.sections],
            }
            for doc in self.documents.values()
        ]

    def get_table_of_contents(self) -> str:
        lines: list[str] = []
        for doc in self.documents.values():
            lines.append(f"- Chapter `{doc.doc_id}`: {doc.title}")
            for sec in doc.sections:
                lines.append(f"  - `{sec.section_id}`: {sec.title}")
        return "\n".join(lines) if lines else "(No walkthrough files loaded)"

    def get_document_markdown(self, doc_id: str) -> str:
        if doc_id in self.documents:
            return self.documents[doc_id].raw_markdown
        # Support prefix or partial chapter match (e.g. "01" -> "01_pallet_town_start")
        for key, doc in self.documents.items():
            if key.startswith(doc_id) or doc_id in key:
                return doc.raw_markdown
        # Fallback to first document
        if self.documents:
            first = next(iter(self.documents.values()))
            return first.raw_markdown
        return ""

    def save_document_markdown(self, doc_id: str, markdown_content: str) -> WalkthroughDocument:
        """Persist edits from the Web Studio walkthrough editor and re-index immediately."""
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", doc_id)
        if not safe_id:
            raise ValueError("Invalid doc_id")
        self.guides_dir.mkdir(parents=True, exist_ok=True)
        target = self.documents[safe_id].path if safe_id in self.documents else self.guides_dir / f"{safe_id}.md"
        target.write_text(markdown_content, encoding="utf-8")
        self.reload()
        return self.documents[safe_id]

    def search_walkthrough(self, query: str, top_k: int = 3) -> list[WalkthroughSearchHit]:
        """Search walkthrough sections using BM25 over bilingual English + Chinese tokens."""
        q_tokens = _tokenize(query)
        if not q_tokens or not self.sections:
            return []

        n_docs = len(self.sections)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, WalkthroughSection]] = []

        for sec in self.sections.values():
            if not sec.tokens:
                continue
            tf: dict[str, int] = {}
            for tok in sec.tokens:
                tf[tok] = tf.get(tok, 0) + 1
            dl = len(sec.tokens)
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                df = self._doc_freq.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * dl / self._avg_len)
                score += idf * (freq * (k1 + 1.0)) / denom
            # Bonus for exact substring match in title or body
            ql = query.strip().lower()
            if ql and ql in sec.title.lower():
                score += 4.0
            elif ql and ql in sec.content.lower():
                score += 1.5
            if score > 0.0:
                scored.append((score, sec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[WalkthroughSearchHit] = []
        for score, sec in scored[: max(1, min(top_k, 10))]:
            excerpt = sec.content[:320].replace("\n", " ").strip()
            if len(sec.content) > 320:
                excerpt += "..."
            hits.append(
                WalkthroughSearchHit(
                    section_id=sec.section_id,
                    doc_id=sec.doc_id,
                    title=sec.title,
                    score=score,
                    excerpt=excerpt,
                )
            )
        return hits

    def read_walkthrough_section(self, section_id: str) -> str:
        """Read the full Markdown text of a specific section (or full chapter if doc_id is passed)."""
        if section_id in self.sections:
            return self.sections[section_id].content
        if section_id in self.documents:
            return self.documents[section_id].raw_markdown
        # Fuzzy prefix match
        for sid, sec in self.sections.items():
            if sid.startswith(section_id) or section_id.lower() in sid.lower():
                return sec.content
        return f"Section `{section_id}` not found. Available sections:\n{self.get_table_of_contents()}"
