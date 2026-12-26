"""Zero-LLM human-benchmark validation, drift & escalation engine.

Computes:
- Average absolute error (MAE) vs. human benchmark (rating units + % of scale)
- Spearman rank correlation (rho) across concepts + explicit #1 rank-flip detection
- Jensen-Shannon divergence (distance) between synthetic PMF & human distribution
- Zero-selection bin count (variance collapse check)
- 95% confidence margin of error for the active cohort size (e.g., ±21.9 pp at N=20)
- Green / Amber / Red escalation recommendation telling researchers when real people are needed
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from src.config import DEFAULT_BENCHMARK_CSV


def margin_of_error_pp(sample_size: int) -> float:
    """95% CI Wald margin of error (percentage points) at p = 0.5."""
    if sample_size <= 0:
        return 100.0
    return round(1.96 * math.sqrt(0.25 / sample_size) * 100.0, 1)


def load_human_benchmark(csv_path: Path | str | None = None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path else DEFAULT_BENCHMARK_CSV
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def validate_question_against_benchmark(
    question_id: str,
    concept_summaries: list[dict[str, Any]],
    sample_size: int,
    benchmark_df: pd.DataFrame | None = None,
    scale_min: int = 1,
    scale_max: int = 5,
) -> dict[str, Any]:
    """Compare synthetic concept averages & PMFs against matched human benchmarks."""
    moe = margin_of_error_pp(sample_size)
    zero_sel_total = 0
    for c in concept_summaries:
        hist = c.get("rating_histogram") or {}
        if hist:
            zero_sel_total += sum(1 for v in hist.values() if v == 0)

    if benchmark_df is None or benchmark_df.empty:
        status = "amber" if sample_size < 50 else "green"
        return {
            "question_id": question_id,
            "benchmark_matched": False,
            "mae_rating": None,
            "mae_pct_points": None,
            "spearman_rho": None,
            "rank_flip": False,
            "synthetic_winner": concept_summaries[0]["concept_name"] if concept_summaries else None,
            "human_winner": None,
            "avg_js_divergence": None,
            "zero_selection_bins": zero_sel_total,
            "sample_size": sample_size,
            "margin_of_error_pp": moe,
            "escalation_status": status,
            "escalation_reason": (
                f"No matched human benchmark row found for {question_id}. "
                f"Cohort N={sample_size} (±{moe} pp 95% MoE) — directional screening only; "
                "run a real Gen Z check before final investment."
            ),
        }

    q_df = benchmark_df[benchmark_df["question_id"].astype(str) == str(question_id)]
    if q_df.empty:
        return validate_question_against_benchmark(
            question_id=question_id,
            concept_summaries=concept_summaries,
            sample_size=sample_size,
            benchmark_df=pd.DataFrame(),
            scale_min=scale_min,
            scale_max=scale_max,
        )

    matched_syn: list[float] = []
    matched_hum: list[float] = []
    matched_names: list[str] = []
    js_values: list[float] = []
    scale_span = max(1.0, float(scale_max - scale_min))

    for c in concept_summaries:
        cid = str(c["concept_id"])
        cname = str(c["concept_name"])
        row = q_df[q_df["concept_id"].astype(str) == cid]
        if row.empty:
            continue
        r = row.iloc[0]
        syn_val = c.get("avg_rating")
        hum_val = r.get("human_avg_rating")
        if syn_val is None or pd.isna(hum_val):
            continue
        matched_syn.append(float(syn_val))
        matched_hum.append(float(hum_val))
        matched_names.append(cname)

        # Optional JS divergence if human 5-bin PMF columns exist
        p_cols = ["p1", "p2", "p3", "p4", "p5"]
        syn_pmf = c.get("avg_pmf")
        if syn_pmf and len(syn_pmf) == 5 and all(col in q_df.columns for col in p_cols):
            hum_pmf = np.array([float(r[col]) for col in p_cols], dtype=np.float64)
            s_pmf = np.asarray(syn_pmf, dtype=np.float64)
            if hum_pmf.sum() > 0 and s_pmf.sum() > 0:
                hum_pmf = hum_pmf / hum_pmf.sum()
                s_pmf = s_pmf / s_pmf.sum()
                js_values.append(float(jensenshannon(s_pmf, hum_pmf)))

    if not matched_syn:
        return validate_question_against_benchmark(
            question_id=question_id,
            concept_summaries=concept_summaries,
            sample_size=sample_size,
            benchmark_df=pd.DataFrame(),
            scale_min=scale_min,
            scale_max=scale_max,
        )

    mae = float(np.mean(np.abs(np.asarray(matched_syn) - np.asarray(matched_hum))))
    mae_pp = (mae / scale_span) * 100.0

    syn_winner = matched_names[int(np.argmax(matched_syn))]
    hum_winner = matched_names[int(np.argmax(matched_hum))]
    rank_flip = syn_winner != hum_winner

    rho: float | None = None
    if len(matched_syn) >= 3:
        res = spearmanr(matched_syn, matched_hum)
        if not np.isnan(res.statistic):
            rho = round(float(res.statistic), 2)
    elif len(matched_syn) == 2:
        rho = 1.0 if (matched_syn[0] - matched_syn[1]) * (matched_hum[0] - matched_hum[1]) >= 0 else -1.0

    avg_js = round(float(np.mean(js_values)), 3) if js_values else None

    # Escalation gate rules
    reasons: list[str] = []
    if rank_flip:
        status = "red"
        reasons.append(f"Rank flip: synthetic picked '{syn_winner}' #1 vs. human benchmark '{hum_winner}'")
    elif mae_pp >= 15.0:
        status = "red"
        reasons.append(f"High distribution error ({mae_pp:.1f} pp MAE >= 15 pp threshold)")
    elif mae_pp >= 10.0 or sample_size < 50 or zero_sel_total > 0:
        status = "amber"
        if mae_pp >= 10.0:
            reasons.append(f"Moderate drift ({mae_pp:.1f} pp MAE)")
        if sample_size < 50:
            reasons.append(f"Small cohort N={sample_size} (±{moe} pp 95% MoE)")
        if zero_sel_total > 0:
            reasons.append(f"{zero_sel_total} rating bin(s) had zero picks")
    else:
        status = "green"
        reasons.append("Directional concept ranking and magnitude align within threshold.")

    return {
        "question_id": question_id,
        "benchmark_matched": True,
        "mae_rating": round(mae, 2),
        "mae_pct_points": round(mae_pp, 1),
        "spearman_rho": rho,
        "rank_flip": rank_flip,
        "synthetic_winner": syn_winner,
        "human_winner": hum_winner,
        "avg_js_divergence": avg_js,
        "zero_selection_bins": zero_sel_total,
        "sample_size": sample_size,
        "margin_of_error_pp": moe,
        "escalation_status": status,
        "escalation_reason": " | ".join(reasons),
    }
