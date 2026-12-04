from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError as PydanticValidationError

from app.schemas.policy import PolicyDocumentMetadata
from app.core.exceptions import ValidationError

_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


@dataclass(frozen=True)
class ExtractedPolicyDocument:
    """Validated Markdown policy document separated into metadata and body."""

    metadata: PolicyDocumentMetadata
    body: str
    raw_content: str
    content_hash: str


def compute_sha256(content: str) -> str:
    """Compute a deterministic SHA-256 hex digest for normalized UTF-8 text."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_policy_document(file_path: Path | str) -> ExtractedPolicyDocument:
    """Read, parse, and validate a Markdown policy file with YAML frontmatter."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ValidationError(f"Policy source file not found: {path.as_posix()}")

    raw_text = path.read_text(encoding="utf-8")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        raise ValidationError(f"Policy file is empty: {path.as_posix()}")

    match = _FRONTMATTER_RE.match(normalized)
    if match is None:
        raise ValidationError(
            f"Policy file is missing valid YAML frontmatter: {path.as_posix()}"
        )

    frontmatter_raw, body_raw = match.group(1), match.group(2)
    body = body_raw.strip()
    if not body:
        raise ValidationError(
            f"Policy file has empty Markdown body: {path.as_posix()}"
        )

    try:
        parsed_yaml = yaml.safe_load(frontmatter_raw)
    except yaml.YAMLError as exc:
        raise ValidationError(
            f"Malformed YAML frontmatter in {path.as_posix()}."
        ) from exc

    if not isinstance(parsed_yaml, dict):
        raise ValidationError(
            f"YAML frontmatter must be a mapping in {path.as_posix()}."
        )

    content_hash = compute_sha256(normalized)
    payload = {
        **parsed_yaml,
        "source_path": path.as_posix(),
        "content_hash": content_hash,
    }

    try:
        metadata = PolicyDocumentMetadata.model_validate(payload)
    except PydanticValidationError as exc:
        raise ValidationError(
            f"Invalid policy metadata in {path.as_posix()}: {exc.errors()[0]['msg']}"
        ) from exc

    return ExtractedPolicyDocument(
        metadata=metadata,
        body=body,
        raw_content=normalized,
        content_hash=content_hash,
    )
