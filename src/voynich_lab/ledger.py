"""Hard evidence ledger enforcing script-backed claims, raw stdout artifacts,
(k+1)/(N+1) permutation p-value bounds, and Benjamini-Hochberg FDR correction.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable, Sequence

from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER_PATH = REPO_ROOT / "claims" / "ledger.csv"
DEFAULT_RAW_STDOUT_DIR = REPO_ROOT / "reports" / "raw_stdout"

LEDGER_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "experiment",
    "metric_name",
    "value",
    "ci_or_p",
    "q_bh_fdr",
    "script_path",
    "seed",
    "raw_stdout_path",
    "corpus_sha256",
)

FORBIDDEN_TERMS: tuple[str, ...] = (
    "STRUCTURAL_CLOSURE_ACHIEVED",
    "proven with certainty",
)

# Rejects p = 0, p=0.0, p = 0.0000, or bare 0.0000 as a p-value string.
_ZERO_P_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:\s*$|[;,\)\s])"),
    re.compile(r"^\s*0+\.0{2,}\s*$"),
    re.compile(r"^\s*0(?:\.0+)?\s*$"),
)


def perm_p_bound(k: int, n_perms: int) -> tuple[float, str]:
    """Compute conservative (k + 1) / (N + 1) permutation p-value bound.

    Never returns 0 or formats as 'p = 0.0000'.
    """
    if n_perms <= 0:
        raise ValueError(f"n_perms must be positive, got {n_perms}")
    if k < 0 or k > n_perms:
        raise ValueError(f"k must satisfy 0 <= k <= n_perms, got k={k}, n_perms={n_perms}")
    p_val = (k + 1) / (n_perms + 1)
    if k == 0:
        label = f"p < 1/{n_perms + 1} ({p_val:.6g})"
    else:
        label = f"p = {p_val:.6g} (k={k}/{n_perms})"
    return p_val, label


def format_exact_p(p_val: float, floor_n: int = 1000) -> tuple[float, str]:
    """Safely format an analytic p-value without ever emitting p = 0.0000."""
    if p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"p_val must lie in [0, 1], got {p_val}")
    min_bound = 1.0 / (floor_n + 1)
    if p_val == 0.0 or p_val < 1e-300:
        return min_bound, f"p < 1/{floor_n + 1} ({min_bound:.6g})"
    if p_val < 1e-4:
        return p_val, f"p = {p_val:.3e}"
    return p_val, f"p = {p_val:.4f}"


def validate_p_string(ci_or_p: str) -> None:
    """Reject forbidden zero p-value formatting such as 'p = 0.0000'."""
    text = str(ci_or_p).strip()
    if not text:
        raise ValueError("ci_or_p must not be empty")
    for pattern in _ZERO_P_PATTERNS:
        if pattern.search(text):
            raise ValueError(
                f"Forbidden zero p-value formatting detected in {ci_or_p!r}. "
                "Use (k+1)/(N+1) bounds such as 'p < 1/1001'."
            )
    # Also catch scientific-notation zero like 'p = 0.0e+00'
    if re.search(r"(?i)\bp\s*=\s*0+(?:\.0+)?e[+-]?\d+", text):
        raise ValueError(
            f"Forbidden zero scientific p-value detected in {ci_or_p!r}."
        )


def validate_no_forbidden_language(*fields: str) -> None:
    """Block uncalibrated certainty phrasing forbidden by SKILL.md."""
    for field in fields:
        lower = str(field).lower()
        for term in FORBIDDEN_TERMS:
            if term.lower() in lower:
                raise ValueError(f"Forbidden language {term!r} found in ledger field: {field!r}")


def apply_bh_fdr(p_values: Sequence[float], alpha: float = 0.05) -> tuple[list[bool], list[float]]:
    """Apply Benjamini-Hochberg FDR adjustment using statsmodels."""
    if not p_values:
        return [], []
    for p in p_values:
        if p <= 0.0 or p > 1.0:
            raise ValueError(f"BH-FDR requires strictly positive p in (0, 1], got {p}")
    reject, q_vals, _, _ = multipletests(list(p_values), alpha=alpha, method="fdr_bh")
    return [bool(r) for r in reject], [float(q) for q in q_vals]


def init_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH, overwrite: bool = False) -> Path:
    """Ensure claims/ledger.csv exists with the canonical 10-column header."""
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not ledger_path.exists() or ledger_path.stat().st_size == 0:
        with ledger_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(LEDGER_COLUMNS)
    else:
        with ledger_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
        if header != list(LEDGER_COLUMNS):
            raise ValueError(
                f"Existing ledger header {header} does not match canonical {list(LEDGER_COLUMNS)}"
            )
    return ledger_path


def write_stdout_artifact(
    filename: str,
    content: str,
    raw_stdout_dir: Path = DEFAULT_RAW_STDOUT_DIR,
) -> Path:
    """Persist raw stdout output under reports/raw_stdout/ and verify non-empty write."""
    if not content or not content.strip():
        raise ValueError("Raw stdout artifact content must be non-empty")
    safe_name = Path(filename).name
    if safe_name != filename:
        raise ValueError(f"filename must be a basename inside reports/raw_stdout/: got {filename!r}")
    raw_stdout_dir = Path(raw_stdout_dir)
    raw_stdout_dir.mkdir(parents=True, exist_ok=True)
    target = raw_stdout_dir / safe_name
    target.write_text(content, encoding="utf-8")
    if not target.exists() or target.stat().st_size == 0:
        raise IOError(f"Failed to persist raw stdout artifact at {target}")
    return target


def _normalize_stdout_path(raw_stdout_path: str | Path, raw_stdout_dir: Path) -> str:
    raw_stdout_dir_resolved = Path(raw_stdout_dir).resolve()
    candidate = Path(raw_stdout_path)
    if not candidate.is_absolute():
        candidate = (REPO_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if not candidate.exists() or candidate.stat().st_size == 0:
        raise FileNotFoundError(
            f"Raw stdout artifact does not exist or is empty: {candidate}"
        )
    try:
        candidate.relative_to(raw_stdout_dir_resolved)
    except ValueError as exc:
        raise ValueError(
            f"raw_stdout_path ({candidate}) must live inside {raw_stdout_dir_resolved}"
        ) from exc
    try:
        return candidate.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return candidate.as_posix()


def append_claim(
    *,
    claim_id: str,
    experiment: str,
    metric_name: str,
    value: str | float | int,
    ci_or_p: str,
    script_path: str,
    seed: str | int,
    raw_stdout_path: str | Path,
    corpus_sha256: str,
    q_bh_fdr: str | float = "NA",
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    raw_stdout_dir: Path = DEFAULT_RAW_STDOUT_DIR,
) -> dict[str, str]:
    """Validate and append a single script-backed claim row to claims/ledger.csv."""
    init_ledger(ledger_path, overwrite=False)
    validate_p_string(str(ci_or_p))
    if str(q_bh_fdr).strip() not in ("", "NA", "N/A"):
        validate_p_string(f"p = {q_bh_fdr}" if not str(q_bh_fdr).lower().startswith("q") else str(q_bh_fdr))
    validate_no_forbidden_language(claim_id, experiment, metric_name, str(value), str(ci_or_p))

    norm_stdout = _normalize_stdout_path(raw_stdout_path, raw_stdout_dir)
    if not str(corpus_sha256).strip():
        raise ValueError("corpus_sha256 must be a non-empty SHA256 digest or provenance hash")
    if not str(script_path).strip():
        raise ValueError("script_path must be non-empty")

    row = {
        "claim_id": str(claim_id).strip(),
        "experiment": str(experiment).strip(),
        "metric_name": str(metric_name).strip(),
        "value": str(value).strip(),
        "ci_or_p": str(ci_or_p).strip(),
        "q_bh_fdr": str(q_bh_fdr).strip() if str(q_bh_fdr).strip() else "NA",
        "script_path": str(script_path).replace("\\", "/").strip(),
        "seed": str(seed).strip(),
        "raw_stdout_path": norm_stdout,
        "corpus_sha256": str(corpus_sha256).strip(),
    }

    with Path(ledger_path).open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        writer.writerow(row)
    return row


def append_claims_batch(
    rows: Iterable[dict[str, object]],
    *,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    raw_stdout_dir: Path = DEFAULT_RAW_STDOUT_DIR,
) -> list[dict[str, str]]:
    """Append multiple validated claim rows sequentially."""
    written: list[dict[str, str]] = []
    for item in rows:
        written.append(
            append_claim(
                claim_id=str(item["claim_id"]),
                experiment=str(item["experiment"]),
                metric_name=str(item["metric_name"]),
                value=item["value"],  # type: ignore[arg-type]
                ci_or_p=str(item["ci_or_p"]),
                q_bh_fdr=item.get("q_bh_fdr", "NA"),  # type: ignore[arg-type]
                script_path=str(item["script_path"]),
                seed=item["seed"],  # type: ignore[arg-type]
                raw_stdout_path=item["raw_stdout_path"],  # type: ignore[arg-type]
                corpus_sha256=str(item["corpus_sha256"]),
                ledger_path=ledger_path,
                raw_stdout_dir=raw_stdout_dir,
            )
        )
    return written


def read_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> list[dict[str, str]]:
    """Read all claim rows from claims/ledger.csv."""
    if not Path(ledger_path).exists():
        return []
    with Path(ledger_path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
