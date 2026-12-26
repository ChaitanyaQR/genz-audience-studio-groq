"""Offline unit tests for 200-row 152-col dummy Merkury CSV, loader, SSR & validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_PERSONAS_CSV
from src.persona_loader import filter_personas, get_filter_options, load_personas
from src.ssr_scorer import (
    SSRScorer,
    cosine_similarities,
    expected_score_from_pmf,
    extract_top_themes,
    offline_lexical_rating,
    offline_lexical_sentiment,
    similarity_to_pmf,
)
from src.validation_engine import load_human_benchmark, validate_question_against_benchmark


def main() -> None:
    # 1) Raw 200-row x 152-col CSV check
    raw_df = pd.read_csv(DEFAULT_PERSONAS_CSV)
    assert raw_df.shape == (200, 152), f"Expected (200, 152), got {raw_df.shape}"
    assert raw_df["AGE"].between(18, 27).all(), "All ages must be Gen Z (18-27)"
    print(f"PASS raw CSV: {DEFAULT_PERSONAS_CSV.name} shape={raw_df.shape}")

    # 2) Persona loader check across all 200 rows
    personas = load_personas(DEFAULT_PERSONAS_CSV, limit=200)
    assert len(personas) == 200, f"Expected 200 personas, got {len(personas)}"
    assert personas[0].display_label == "Persona 1" and personas[-1].display_label == "Persona 200"
    assert personas[0].source_type == "merkury_local"
    assert "retailer_tier_scores" in personas[0].household_context
    assert "PROPENSITY_TO_BUY_RITE_AID" not in str(personas[0].model_dump())
    opts = get_filter_options(personas)
    assert opts["total_personas"] == 200
    fem = filter_personas(personas, {"gender": "Female"})
    print(f"PASS persona_loader: 200 anonymous personas, segments={opts['segment_tag']}, female={len(fem)}")

    # 3) Zero-OpenAI SSR scorer checks
    anchors = np.eye(5)
    sims_pos = cosine_similarities(np.array([0.0, 0.0, 0.1, 0.4, 0.9]), anchors)
    pmf = similarity_to_pmf(sims_pos, temperature=0.15)
    assert abs(sum(pmf) - 1.0) < 1e-3
    exp_r = expected_score_from_pmf(pmf, 1, 5)
    assert exp_r > 4.0
    scorer = SSRScorer(backend="lexical")
    s_ratings, s_cost = scorer.score_rating_batch(["Love this clean sustainable value tee, definitely buy it!"])
    assert s_cost == 0.0 and s_ratings[0][0] > 3.5
    s_sent, s_scost = scorer.score_sentiment_batch(["Overpriced and generic, would skip and avoid."])
    assert s_scost == 0.0 and s_sent[0][0] == "negative"
    themes = extract_top_themes(["sustainable cotton feels quality", "quality cotton value matters"])
    assert any(t["theme"] == "quality" for t in themes)
    print(f"PASS ssr_scorer (zero-OpenAI): PMF sum={sum(pmf):.4f}, expected={exp_r}, sent={s_sent[0][0]}")

    # 4) Human benchmark validation checks
    bench = load_human_benchmark()
    assert not bench.empty
    val = validate_question_against_benchmark(
        question_id="q1",
        concept_summaries=[
            {"concept_id": "c1", "concept_name": "Eco Tee", "avg_rating": 3.7, "rating_histogram": {"1": 0, "2": 2, "3": 6, "4": 9, "5": 3}, "avg_pmf": [0.05, 0.10, 0.25, 0.40, 0.20]},
            {"concept_id": "c2", "concept_name": "Value Pack", "avg_rating": 3.9, "rating_histogram": {"1": 1, "2": 1, "3": 5, "4": 8, "5": 5}, "avg_pmf": [0.05, 0.08, 0.22, 0.40, 0.25]},
            {"concept_id": "c3", "concept_name": "Artisan Hoodie", "avg_rating": 2.6, "rating_histogram": {"1": 4, "2": 6, "3": 6, "4": 3, "5": 1}, "avg_pmf": [0.22, 0.28, 0.28, 0.15, 0.07]},
        ],
        sample_size=200,
        benchmark_df=bench,
    )
    assert val["benchmark_matched"] is True
    print(f"PASS validation_engine: MAE={val['mae_rating']} ({val['mae_pct_points']} pp), rho={val['spearman_rho']}, MoE=±{val['margin_of_error_pp']} pp, status={val['escalation_status']}")
    print("\nALL offline 200-row Groq pipeline tests PASSED.")


if __name__ == "__main__":
    main()
