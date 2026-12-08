"""Validate JOSS paper metadata, required sections, word count, citations, and figures."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

PAPER_DIR = Path(__file__).resolve().parents[1]
PAPER_MD = PAPER_DIR / "paper.md"
PAPER_BIB = PAPER_DIR / "paper.bib"

REQUIRED_SECTIONS = [
    "# Summary",
    "# Statement of need",
    "# State of the field",
    "# Software design",
    "# Research impact statement",
    "# AI usage disclosure",
    "# Acknowledgements",
    "# References",
]

PLACEHOLDERS = ("TODO", "TBD", "XXXX", "0000-0000")


def _strip_frontmatter(text: str) -> tuple[dict[str, object], str]:
    if not text.startswith("---\n"):
        raise ValueError("paper.md must start with YAML frontmatter '---'")
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        raise ValueError("paper.md YAML frontmatter closing '---' not found")
    meta = yaml.safe_load(parts[0][4:])
    if not isinstance(meta, dict):
        raise ValueError("paper.md frontmatter must parse as a mapping")
    return meta, parts[1]


def _prose_word_count(body: str) -> tuple[int, int]:
    """Return (prose_words_excluding_code_tables, total_body_words_before_refs)."""
    before_refs = body.split("\n# References", 1)[0]
    total_words = len(re.findall(r"\S+", before_refs))

    lines: list[str] = []
    in_code = False
    for line in before_refs.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if stripped.startswith("|") or re.match(r"^!\[.*\]\(.*\)", stripped):
            continue
        if stripped.startswith("#"):
            continue
        lines.append(line)
    prose_text = "\n".join(lines)
    prose_words = len(re.findall(r"\b[\w'-]+\b", prose_text))
    return prose_words, total_words


def check_paper() -> list[str]:
    """Run structural, citation, word-count, and asset checks on ``paper/paper.md``."""
    errors: list[str] = []
    if not PAPER_MD.exists():
        return [f"Missing {PAPER_MD}"]
    if not PAPER_BIB.exists():
        return [f"Missing {PAPER_BIB}"]

    raw_md = PAPER_MD.read_text(encoding="utf-8")
    raw_bib = PAPER_BIB.read_text(encoding="utf-8")

    meta, body = _strip_frontmatter(raw_md)

    for key in ("title", "tags", "authors", "affiliations", "date", "bibliography"):
        if key not in meta or not meta[key]:
            errors.append(f"Missing frontmatter key: {key}")

    if meta.get("bibliography") != "paper.bib":
        errors.append(f"Expected bibliography: paper.bib, found {meta.get('bibliography')!r}")

    authors = meta.get("authors")
    if isinstance(authors, list) and authors:
        for idx, author in enumerate(authors):
            if not isinstance(author, dict):
                errors.append(f"Author entry {idx} is not a mapping")
                continue
            orcid = str(author.get("orcid", ""))
            if not re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcid):
                errors.append(f"Invalid ORCID in author {idx}: {orcid!r}")
    else:
        errors.append("Frontmatter must declare at least one author")

    affiliations = meta.get("affiliations")
    if not isinstance(affiliations, list) or not any(
        isinstance(a, dict) and str(a.get("ror", "")) == "05v62cm79" for a in affiliations
    ):
        errors.append("Expected University of Reading ROR 05v62cm79 in affiliations")

    positions: list[int] = []
    for heading in REQUIRED_SECTIONS:
        match = re.search(rf"(?m)^{re.escape(heading)}\s*$", body)
        if match is None:
            errors.append(f"Missing required JOSS section: {heading}")
        else:
            positions.append(match.start())
    if len(positions) == len(REQUIRED_SECTIONS) and positions != sorted(positions):
        errors.append("Required JOSS sections are out of order")

    for token in PLACEHOLDERS:
        if token in raw_md or token in raw_bib:
            errors.append(f"Placeholder token {token!r} found in paper sources")

    prose_words, total_words = _prose_word_count(body)
    if not (750 <= prose_words <= 1750):
        errors.append(
            f"Prose word count {prose_words} is outside JOSS guideline range [750, 1750]"
        )

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", raw_bib))
    # Strip fenced code blocks so Python decorators inside snippets do not count as citations.
    body_no_code = re.sub(r"```.*?```", "", body, flags=re.DOTALL)
    # Match Pandoc citation keys such as @hurst1951 or [@hurst1951; @peng1994]
    cite_keys = set(re.findall(r"(?<![A-Za-z0-9_.])@([A-Za-z][A-Za-z0-9_:-]*)", body_no_code))
    missing_bib = sorted(cite_keys - bib_keys)
    unused_bib = sorted(bib_keys - cite_keys)
    if missing_bib:
        errors.append(f"Citations missing from paper.bib: {missing_bib}")
    if unused_bib:
        errors.append(f"Unused entries in paper.bib: {unused_bib}")

    images = re.findall(r"!\[[^\]]*\]\(([^)\s]+)", body)
    if not images:
        errors.append("Expected at least one figure linked in paper.md")
    for img in images:
        target = (PAPER_DIR / img).resolve()
        if not target.exists() or target.stat().st_size == 0:
            errors.append(f"Missing or empty figure asset: {img} ({target})")

    print(
        f"JOSS paper metrics: prose_words={prose_words}, total_body_words={total_words}, "
        f"citations={len(cite_keys)}/{len(bib_keys)}, figures={len(images)}"
    )
    return errors


if __name__ == "__main__":
    errs = check_paper()
    for err in errs:
        print(f"ERROR: {err}", file=sys.stderr)
    if errs:
        raise SystemExit(1)
    print("JOSS paper validation passed.")
