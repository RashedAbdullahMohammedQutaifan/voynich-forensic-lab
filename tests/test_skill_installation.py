"""Verify proper workspace-level installation and valid YAML frontmatter of SKILL.md."""

from __future__ import annotations

from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_PATH = REPO_ROOT / ".agents" / "skills" / "voynich-adversarial-solver" / "SKILL.md"
OLD_ROOT_SKILL = REPO_ROOT / "voynich_adversarial_solver_skill.md"


def _extract_frontmatter(md_text: str) -> tuple[dict, str]:
    lines = md_text.splitlines()
    assert lines[0].strip() == "---", "SKILL.md must begin with YAML frontmatter delimiter '---'"
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    assert end_idx is not None, "Closing YAML frontmatter delimiter '---' not found"
    fm_text = "\n".join(lines[1:end_idx])
    parsed = yaml.safe_load(fm_text)
    body = "\n".join(lines[end_idx + 1 :])
    return parsed, body


def test_skill_installed_at_workspace_path_without_root_duplicate() -> None:
    assert SKILL_PATH.exists(), f"Missing workspace skill file: {SKILL_PATH}"
    assert not OLD_ROOT_SKILL.exists(), f"Duplicate root skill file still exists: {OLD_ROOT_SKILL}"


def test_skill_yaml_frontmatter_valid_and_complete() -> None:
    text = SKILL_PATH.read_text(encoding="utf-8")
    fm, body = _extract_frontmatter(text)
    assert isinstance(fm, dict)
    assert fm.get("name") == "voynich-adversarial-solver"
    desc = fm.get("description", "")
    assert isinstance(desc, str) and len(desc.strip()) > 40
    assert "Agent A: Breaker" in desc
    assert "Agent B: Executioner" in desc
    # Verify forensic rules and aligned corpus paths remain intact
    assert "corpus/ZL3b-n.txt" in body
    assert "corpus/v101.txt" in body
    assert "data/raw/ZL3b-n.txt" not in body
    assert "UNVERIFIED_POWER" in body
    assert "claims/ledger.csv" in body
