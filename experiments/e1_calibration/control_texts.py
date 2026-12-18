"""Load authentic public-domain historical Latin and 14th-c. Italian control corpora.

STRICT POLICY:
- NEVER fabricate or synthesize Latin/Italian prose from memory.
- Every control text is loaded strictly from corpus/controls/ with verified SHA256
  against corpus/manifest.json and minimum >= 5,000 tokens.
- If a required file is missing, raises ControlCorpusMissingError cleanly.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.json"
CONTROLS_DIR = REPO_ROOT / "corpus" / "controls"
CANONICAL_PATH = REPO_ROOT / "data" / "processed" / "canonical.json"

MIN_CONTROL_TOKENS = 5000


class ControlCorpusMissingError(FileNotFoundError):
    """Raised when authentic downloaded control texts are absent (manual_control_required)."""


@dataclass(frozen=True)
class HistoricalControl:
    name: str
    language: str
    source_url: str
    path: Path
    sha256: str
    tokens: tuple[str, ...]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_historical_word(word: str) -> str:
    """Fold accents to plain ASCII lowercase letters for uniform cryptographic pipelines."""
    nfd = unicodedata.normalize("NFD", word)
    ascii_only = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z]", "", ascii_only.lower())


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not manifest_path.exists():
        raise ControlCorpusMissingError(
            f"corpus/manifest.json missing ({manifest_path}). Run prep/fetch_corpus.py first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_control_corpus(
    control_key: str,
    *,
    manifest_path: Path = MANIFEST_PATH,
    min_tokens: int = MIN_CONTROL_TOKENS,
) -> HistoricalControl:
    """Load an authentic public-domain historical control text and verify its SHA256."""
    manifest = load_manifest(manifest_path)
    hc = manifest.get("historical_controls", {})
    if control_key not in hc:
        raise ControlCorpusMissingError(
            f"Control {control_key!r} not registered in {manifest_path} (status: manual_control_required)."
        )
    entry = hc[control_key]
    if entry.get("status") != "downloaded":
        raise ControlCorpusMissingError(
            f"Control {control_key!r} has status={entry.get('status')!r} (manual_control_required)."
        )
    target = REPO_ROOT / entry["target_path"]
    if not target.exists():
        raise ControlCorpusMissingError(f"Control file missing on disk: {target}")

    actual_sha = sha256_file(target)
    expected_sha = entry.get("sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"SHA256 mismatch for {target}: expected {expected_sha}, actual {actual_sha}"
        )

    raw_text = target.read_text(encoding="utf-8")
    norm_tokens = tuple(
        t for w in raw_text.split() if (t := normalize_historical_word(w))
    )
    if len(norm_tokens) < min_tokens:
        raise ValueError(
            f"Control {control_key!r} has only {len(norm_tokens)} normalized tokens (< {min_tokens})"
        )
    return HistoricalControl(
        name=control_key,
        language=str(entry.get("language", "unknown")),
        source_url=str(entry.get("source_url", "")),
        path=target,
        sha256=actual_sha,
        tokens=norm_tokens,
    )


def wrap_tokens_into_lines(
    tokens: list[str],
    *,
    seed: int,
    min_line_len: int = 8,
    max_line_len: int = 10,
) -> list[list[str]]:
    """Deterministically wrap a flat token stream into manuscript-like lines (8-10 tokens/line)."""
    rng = random.Random(seed)
    lines: list[list[str]] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        width = rng.randint(min_line_len, max_line_len)
        rem = n - idx
        if rem < min_line_len and lines:
            # Keep short trailing tail attached only if < 3 tokens so every line supports INIT/BODY/FINAL
            if rem < 3:
                lines[-1].extend(tokens[idx:])
                break
            lines.append(tokens[idx:])
            break
        lines.append(tokens[idx : idx + width])
        idx += width
    return lines


def load_voynich_reference_lines(
    n_match: int = 6000,
    *,
    canonical_path: Path = CANONICAL_PATH,
    currier: str = "B",
) -> tuple[list[list[str]], str]:
    """Load an exact N_match slice of clean running-text lines from canonical.json."""
    data = json.loads(canonical_path.read_text(encoding="utf-8"))
    source_sha = str(data["source_sha256"])

    # Group tokens by line_seq preserving original manuscript line boundaries
    lines_map: dict[int, list[str]] = {}
    line_order: list[int] = []
    for tok in data["tokens"]:
        if tok["currier"] != currier or not tok["is_running_text"] or tok["has_illegible"]:
            continue
        lseq = int(tok["line_seq"])
        if lseq not in lines_map:
            lines_map[lseq] = []
            line_order.append(lseq)
        lines_map[lseq].append(str(tok["token"]))

    selected_lines: list[list[str]] = []
    total = 0
    for lseq in line_order:
        line = lines_map[lseq]
        if len(line) < 3:
            continue
        if total + len(line) > n_match:
            need = n_match - total
            if need >= 3:
                selected_lines.append(line[:need])
                total += need
            elif need > 0 and selected_lines:
                selected_lines[-1].extend(line[:need])
                total += need
            break
        selected_lines.append(line)
        total += len(line)
        if total == n_match:
            break

    if total != n_match:
        raise ValueError(f"Could not assemble exact N_match={n_match} Voynich tokens (got {total})")
    return selected_lines, source_sha
