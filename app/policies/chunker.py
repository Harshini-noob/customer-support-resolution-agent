from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.core.config import settings
from app.policies.extractor import ExtractedPolicyDocument
from app.core.exceptions import ValidationError

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_token_count(text: str) -> int:
    """Estimate token count deterministically using word and punctuation units.

    This is an approximation (not an exact model-specific BPE count).
    """
    return len(_TOKEN_RE.findall(text))


@dataclass(frozen=True)
class ChunkConfig:
    """Configurable parameters for structure-aware policy chunking."""

    max_tokens: int = settings.POLICY_CHUNK_MAX_TOKENS
    overlap_tokens: int = settings.POLICY_CHUNK_OVERLAP_TOKENS

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValidationError("max_tokens must be at least 1.")
        if self.overlap_tokens < 0:
            raise ValidationError("overlap_tokens must be non-negative.")
        if self.overlap_tokens >= self.max_tokens:
            raise ValidationError("overlap_tokens must be less than max_tokens.")


@dataclass(frozen=True)
class GeneratedChunk:
    """Deterministic chunk produced from an extracted policy document."""

    chunk_index: int
    content: str
    token_count: int
    metadata_json: dict[str, Any]


@dataclass(frozen=True)
class _SectionBlock:
    section_title: str
    heading_path: list[str]
    body_text: str


def _split_into_sections(markdown_body: str, default_title: str) -> list[_SectionBlock]:
    lines = markdown_body.splitlines()
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    sections: list[_SectionBlock] = []

    def flush_section() -> None:
        text = "\n".join(current_lines).strip()
        if not text:
            return
        if heading_stack:
            path = [h[1] for h in heading_stack]
            title = path[-1]
        else:
            path = [default_title]
            title = default_title
        sections.append(
            _SectionBlock(
                section_title=title,
                heading_path=path,
                body_text=text,
            )
        )

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            flush_section()
            current_lines = []
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
        else:
            current_lines.append(line)

    flush_section()
    return sections


def _split_oversized_unit(unit: str, max_tokens: int) -> list[str]:
    if estimate_token_count(unit) <= max_tokens:
        return [unit]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit) if s.strip()]
    if len(sentences) > 1:
        parts: list[str] = []
        current: list[str] = []
        for sent in sentences:
            candidate = " ".join([*current, sent]).strip()
            if current and estimate_token_count(candidate) > max_tokens:
                parts.append(" ".join(current))
                current = [sent]
            elif estimate_token_count(sent) > max_tokens:
                if current:
                    parts.append(" ".join(current))
                    current = []
                parts.extend(_split_by_words(sent, max_tokens))
            else:
                current.append(sent)
        if current:
            parts.append(" ".join(current))
        return parts

    return _split_by_words(unit, max_tokens)


def _split_by_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and estimate_token_count(candidate) > max_tokens:
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _tail_overlap_units(units: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens <= 0 or not units:
        return []
    selected: list[str] = []
    running = 0
    for unit in reversed(units):
        unit_tokens = estimate_token_count(unit)
        if selected and running + unit_tokens > overlap_tokens:
            break
        if not selected and unit_tokens > overlap_tokens:
            # Take trailing words up to overlap_tokens
            words = unit.split()
            tail: list[str] = []
            for w in reversed(words):
                cand = " ".join([w, *tail])
                if tail and estimate_token_count(cand) > overlap_tokens:
                    break
                tail.insert(0, w)
            if tail:
                selected.insert(0, " ".join(tail))
            break
        selected.insert(0, unit)
        running += unit_tokens
    return selected


def chunk_policy_document(
    extracted: ExtractedPolicyDocument,
    *,
    config: ChunkConfig | None = None,
) -> list[GeneratedChunk]:
    """Split an extracted policy document into deterministic, structure-aware chunks."""
    cfg = config or ChunkConfig()
    sections = _split_into_sections(extracted.body, extracted.metadata.title)
    if not sections:
        raise ValidationError("Policy document produced no chunkable sections.")

    generated: list[GeneratedChunk] = []
    chunk_idx = 0

    for section in sections:
        heading_prefix = f"## {section.section_title}"
        prefix_tokens = estimate_token_count(heading_prefix)
        body_budget = max(1, cfg.max_tokens - prefix_tokens - 1)

        raw_paragraphs = [
            p.strip() for p in re.split(r"\n\s*\n", section.body_text) if p.strip()
        ]
        units: list[str] = []
        for para in raw_paragraphs:
            units.extend(_split_oversized_unit(para, body_budget))

        current_units: list[str] = []
        for unit in units:
            candidate_body = "\n\n".join([*current_units, unit]).strip()
            if current_units and estimate_token_count(candidate_body) > body_budget:
                chunk_text = f"{heading_prefix}\n\n" + "\n\n".join(current_units)
                generated.append(
                    GeneratedChunk(
                        chunk_index=chunk_idx,
                        content=chunk_text,
                        token_count=estimate_token_count(chunk_text),
                        metadata_json={
                            "policy_id": extracted.metadata.policy_id,
                            "title": extracted.metadata.title,
                            "category": extracted.metadata.category.value,
                            "version": extracted.metadata.version,
                            "section": section.section_title,
                            "heading_path": section.heading_path,
                            "token_count_method": "estimated_word_punct",
                        },
                    )
                )
                chunk_idx += 1
                overlap = _tail_overlap_units(current_units, cfg.overlap_tokens)
                current_units = [*overlap, unit] if overlap else [unit]
            else:
                current_units.append(unit)

        if current_units:
            chunk_text = f"{heading_prefix}\n\n" + "\n\n".join(current_units)
            generated.append(
                GeneratedChunk(
                    chunk_index=chunk_idx,
                    content=chunk_text,
                    token_count=estimate_token_count(chunk_text),
                    metadata_json={
                        "policy_id": extracted.metadata.policy_id,
                        "title": extracted.metadata.title,
                        "category": extracted.metadata.category.value,
                        "version": extracted.metadata.version,
                        "section": section.section_title,
                        "heading_path": section.heading_path,
                        "token_count_method": "estimated_word_punct",
                    },
                )
            )
            chunk_idx += 1

    return generated
