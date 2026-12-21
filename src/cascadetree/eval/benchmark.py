"""Phase 0 benchmark runner, shortcut ablation, and Go/No-Go gate evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

from cascadetree.eval.active_learning import ActiveLearningPoint
from cascadetree.eval.metrics import Stage1BudgetMetrics
from cascadetree.eval.splits import SplitAssignment, assert_no_video_leakage

_GATE_EPS = 1e-12
_TARGET_BUDGET = 150


@dataclass
class ShortcutAblationResult:
    """Result of subject-masking red-team shortcut ablation."""

    baseline_macro_f1: float
    masked_macro_f1: float
    f1_drop: float
    shortcut_flagged: bool
    min_required_drop: float = 0.15

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "baseline_macro_f1": float(self.baseline_macro_f1),
            "masked_macro_f1": float(self.masked_macro_f1),
            "f1_drop": float(self.f1_drop),
            "shortcut_flagged": bool(self.shortcut_flagged),
            "min_required_drop": float(self.min_required_drop),
        }


def compute_shortcut_delta(
    baseline_macro_f1: float,
    masked_macro_f1: float,
    min_required_drop: float = 0.15,
) -> ShortcutAblationResult:
    """Flag potential background-shortcut reliance if masking drops F1 too little."""
    f1_drop = float(baseline_macro_f1 - masked_macro_f1)
    shortcut_flagged = bool(f1_drop < min_required_drop - _GATE_EPS)
    return ShortcutAblationResult(
        baseline_macro_f1=float(baseline_macro_f1),
        masked_macro_f1=float(masked_macro_f1),
        f1_drop=f1_drop,
        shortcut_flagged=shortcut_flagged,
        min_required_drop=float(min_required_drop),
    )


@dataclass
class Phase0GateReport:
    """Evaluation of all four Phase 0 Go/No-Go gates (Spec Section 4)."""

    stage1_recall_passed: bool
    cascade_advantage_passed: bool
    latency_cost_passed: bool
    shortcut_and_generality_passed: bool
    all_passed: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, bool | list[str]]:
        return {
            "stage1_recall_passed": bool(self.stage1_recall_passed),
            "cascade_advantage_passed": bool(self.cascade_advantage_passed),
            "latency_cost_passed": bool(self.latency_cost_passed),
            "shortcut_and_generality_passed": bool(self.shortcut_and_generality_passed),
            "all_passed": bool(self.all_passed),
            "reasons": list(self.reasons),
        }


def evaluate_phase0_gates(
    stage1_recall: float,
    flat_f1_150: float,
    hard_f1_150: float,
    soft_f1_150: float,
    cascade_latency_ms: float,
    vlm_latency_ms: float,
    cascade_cost_usd: float,
    vlm_cost_usd: float,
    shortcut: ShortcutAblationResult,
    non_football_passed: bool,
) -> Phase0GateReport:
    """Evaluate Section 4 Phase 0 Go/No-Go gates."""
    reasons: list[str] = []

    stage1_recall_passed = bool(stage1_recall >= 0.90 - _GATE_EPS)
    if not stage1_recall_passed:
        reasons.append(
            f"Gate 1 failed: stage1_recall={stage1_recall:.4f} < 0.90"
        )

    cascade_advantage_passed = bool(
        soft_f1_150 > flat_f1_150 and soft_f1_150 > hard_f1_150
    )
    if not cascade_advantage_passed:
        reasons.append(
            f"Gate 2 failed: soft_f1_150={soft_f1_150:.4f} must strictly beat "
            f"flat_f1_150={flat_f1_150:.4f} and hard_f1_150={hard_f1_150:.4f}"
        )

    latency_ratio = vlm_latency_ms / max(cascade_latency_ms, 1e-9)
    latency_ok = latency_ratio >= 10.0 - _GATE_EPS
    if cascade_cost_usd == 0.0:
        cost_ok = True
        cost_desc = "cascade_cost_usd=0.0"
    else:
        cost_ratio = vlm_cost_usd / cascade_cost_usd
        cost_ok = cost_ratio >= 10.0 - _GATE_EPS
        cost_desc = f"cost_ratio={cost_ratio:.2f}x"
    latency_cost_passed = bool(latency_ok and cost_ok)
    if not latency_cost_passed:
        reasons.append(
            f"Gate 3 failed: latency_ratio={latency_ratio:.2f}x, {cost_desc} (require >= 10x)"
        )

    shortcut_and_generality_passed = bool(
        (not shortcut.shortcut_flagged) and bool(non_football_passed)
    )
    if not shortcut_and_generality_passed:
        details: list[str] = []
        if shortcut.shortcut_flagged:
            details.append(
                f"shortcut_flagged=True (f1_drop={shortcut.f1_drop:.4f} < "
                f"{shortcut.min_required_drop:.4f})"
            )
        if not non_football_passed:
            details.append("non_football_passed=False")
        reasons.append("Gate 4 failed: " + ", ".join(details))

    all_passed = (
        stage1_recall_passed
        and cascade_advantage_passed
        and latency_cost_passed
        and shortcut_and_generality_passed
    )
    return Phase0GateReport(
        stage1_recall_passed=stage1_recall_passed,
        cascade_advantage_passed=cascade_advantage_passed,
        latency_cost_passed=latency_cost_passed,
        shortcut_and_generality_passed=shortcut_and_generality_passed,
        all_passed=all_passed,
        reasons=reasons,
    )


def _get_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _extract_f1_at_budget(
    mode_curves: dict[str, list[ActiveLearningPoint]],
    mode: str,
    budget: int = _TARGET_BUDGET,
) -> float:
    if mode not in mode_curves:
        raise ValueError(f"Missing mode {mode!r} in mode_curves")
    for point in mode_curves[mode]:
        if int(point.budget) == budget:
            return float(point.macro_f1)
    raise ValueError(f"Missing budget={budget} point for mode {mode!r} in mode_curves")


def run_phase0_benchmark(
    run_id: str,
    output_dir: Path,
    split: SplitAssignment,
    encoder_id: str,
    tree_config_text: str,
    seed: int,
    stage1_metrics: Stage1BudgetMetrics,
    mode_curves: dict[str, list[ActiveLearningPoint]],
    latency_and_cost: dict[str, float],
    shortcut: ShortcutAblationResult,
    non_football_result: dict,
) -> dict:
    """Validate leakage, evaluate Phase 0 gates, and write a deterministic JSON report."""
    assert_no_video_leakage(split)

    git_sha = _get_git_sha()
    tree_config_sha256 = hashlib.sha256(tree_config_text.encode("utf-8")).hexdigest()

    flat_f1_150 = _extract_f1_at_budget(mode_curves, "flat", _TARGET_BUDGET)
    hard_f1_150 = _extract_f1_at_budget(mode_curves, "hard", _TARGET_BUDGET)
    soft_f1_150 = _extract_f1_at_budget(mode_curves, "soft", _TARGET_BUDGET)

    gates = evaluate_phase0_gates(
        stage1_recall=stage1_metrics.recall,
        flat_f1_150=flat_f1_150,
        hard_f1_150=hard_f1_150,
        soft_f1_150=soft_f1_150,
        cascade_latency_ms=float(latency_and_cost["cascade_latency_ms"]),
        vlm_latency_ms=float(latency_and_cost["vlm_latency_ms"]),
        cascade_cost_usd=float(latency_and_cost["cascade_cost_usd"]),
        vlm_cost_usd=float(latency_and_cost["vlm_cost_usd"]),
        shortcut=shortcut,
        non_football_passed=bool(non_football_result.get("passed", False)),
    )

    report: dict = {
        "run_id": str(run_id),
        "git_sha": git_sha,
        "encoder_id": str(encoder_id),
        "tree_config_sha256": tree_config_sha256,
        "seed": int(seed),
        "split": split.to_dict(),
        "stage1_metrics": stage1_metrics.to_dict(),
        "mode_curves": {
            mode: [point.to_dict() for point in points]
            for mode, points in sorted(mode_curves.items())
        },
        "latency_and_cost": {
            k: float(v) for k, v in sorted(latency_and_cost.items())
        },
        "shortcut_ablation": shortcut.to_dict(),
        "non_football_result": dict(non_football_result),
        "gates": gates.to_dict(),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.json"
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
