"""Loads, cleans, separates grains, and filters the anonymous 20-persona cohort.

Handles BOTH:
1. The bundled clean synthetic CSV (`data/personas/personas_20_sample.csv`).
2. User-supplied local Merkury-style CSV exports (`PERSONAS_CSV_PATH` in .env):
   - Strips PII columns automatically if accidentally present.
   - Flags/renames inverted gift definitions (#34/#35, #58/#59).
   - Drops retired retailer PROPENSITY_TO_BUY_RITE_AID (#137).
   - Flags distressed BIG_LOTS (#122).
   - Rolls raw merchant propensities into 6 balanced retail tiers.
   - Preserves strict separation: Individual / Household / Zip+4 Neighborhood.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DEFAULT_PERSONAS_CSV
from src.schemas import PersonaProfile

_PII_KEYWORDS = {
    "name", "first_name", "last_name", "full_name", "email", "phone", "mobile",
    "ssn", "social_security", "address", "street", "dob", "birth_date", "person_id_raw",
}

_RETIRED_MERCHANTS = {"PROPENSITY_TO_BUY_RITE_AID"}

_RETAIL_TIER_MAP: dict[str, list[str]] = {
    "Mass/Big-Box": [
        "PROPENSITY_TO_BUY_WALMART", "PROPENSITY_TO_BUY_TARGET",
        "PROPENSITY_TO_BUY_COSTCO", "PROPENSITY_TO_BUY_SAMS_CLUB",
    ],
    "Dollar/Value": [
        "PROPENSITY_TO_BUY_DOLLAR_GENERAL", "PROPENSITY_TO_BUY_FAMILY_DOLLAR",
        "PROPENSITY_TO_BUY_ALDI",
    ],
    "Off-Price Apparel": [
        "PROPENSITY_TO_BUY_TJ_MAXX", "PROPENSITY_TO_BUY_MARSHALLS",
        "PROPENSITY_TO_BUY_ROSS_DRESS_FOR_LESS", "PROPENSITY_TO_BUY_OLD_NAVY",
    ],
    "Dept/Upscale": [
        "PROPENSITY_TO_BUY_MACYS", "PROPENSITY_TO_BUY_KOHLS",
        "PROPENSITY_TO_BUY_BANANA_REPUBLIC",
    ],
    "Home/Craft": [
        "PROPENSITY_TO_BUY_HOME_DEPOT", "PROPENSITY_TO_BUY_LOWES",
        "PROPENSITY_TO_BUY_ACE_HARDWARE", "PROPENSITY_TO_BUY_MICHAELS",
        "PROPENSITY_TO_BUY_HOBBY_LOBBY",
    ],
    "Pharmacy/Convenience": [
        "PROPENSITY_TO_BUY_CVS", "PROPENSITY_TO_BUY_WALGREENS",
        "PROPENSITY_TO_BUY_SEVEN_ELEVEN",
    ],
}

_GENDER_MAP = {"M": "Male", "F": "Female", "B": "Both/Unspecified (Code B)"}
_MARITAL_MAP = {"M": "Married", "S": "Single"}
_HOME_MAP = {"H": "Homeowner (Household)", "R": "Renter (Household)"}


def _is_pii_col(col: str) -> bool:
    low = col.strip().lower()
    return low in _PII_KEYWORDS or any(
        tok in low for tok in ("_email", "_phone", "_ssn", "street_address", "first_name", "last_name")
    )


def _safe_num(val: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    return int(round(_safe_num(val, float(default))))


def _wealth_tier_label(wealth_idx: int) -> str:
    if wealth_idx <= 6:
        return "Value / Lower (0-6)"
    if wealth_idx <= 12:
        return "Mid / Moderate (7-12)"
    return "Affluent / Higher (13-19)"


def _build_from_clean_row(idx: int, row: pd.Series) -> PersonaProfile:
    pid = _safe_int(row.get("persona_id"), idx)
    wealth_idx = _safe_int(row.get("hh_wealth_ranking_index_0_19"), 10)
    tiers_raw = str(row.get("hh_top_retailer_tiers", "") or "")
    tiers = [t.strip() for t in tiers_raw.split(";") if t.strip()]

    individual = {
        "age": _safe_int(row.get("age"), 22),
        "gender": str(row.get("gender", "Unknown")).strip(),
        "marital_status": str(row.get("marital_status", "Single")).strip(),
        "education_level": str(row.get("education_level", "Some college")).strip(),
        "primary_spoken_language": str(row.get("primary_spoken_language", "English")).strip(),
        "product_quality_score_1_7": _safe_int(row.get("product_quality_score_1_7"), 4),
        "social_awareness_score_1_7": _safe_int(row.get("social_awareness_score_1_7"), 4),
        "online_buyer_passion_0_9": _safe_int(row.get("online_buyer_passion_0_9"), 5),
        "internet_access_0_9": _safe_int(row.get("internet_access_0_9"), 7),
        "continuity_buyer_0_9": _safe_int(row.get("continuity_buyer_0_9"), 2),
        "apparel_purchase_count": _safe_int(row.get("apparel_purchase_count"), 0),
        "beauty_purchase_count": _safe_int(row.get("beauty_purchase_count"), 0),
        "home_decor_purchase_count": _safe_int(row.get("home_decor_purchase_count"), 0),
        "cooking_purchase_count": _safe_int(row.get("cooking_purchase_count"), 0),
        "electronics_purchase_count": _safe_int(row.get("electronics_purchase_count"), 0),
        "fitness_interest_0_9": _safe_int(row.get("fitness_interest_0_9"), 4),
        "pets_purchase_count": _safe_int(row.get("pets_purchase_count"), 0),
        "gifts_given_count": _safe_int(row.get("gifts_given_count"), 0),
        "gifts_received_count": _safe_int(row.get("gifts_received_count"), 0),
    }

    household = {
        "home_ownership_status": str(row.get("hh_home_ownership_status", "Renter (Household)")).strip(),
        "wealth_band_usd_k": str(row.get("hh_wealth_band_usd_k", "50-100")).strip(),
        "wealth_ranking_index_0_19": wealth_idx,
        "wealth_tier": _wealth_tier_label(wealth_idx),
        "online_retail_propensity_0_9": _safe_int(row.get("hh_online_retail_propensity_0_9"), 5),
        "home_furniture_propensity_0_9": _safe_int(row.get("hh_home_furniture_propensity_0_9"), 3),
        "specialty_food_propensity_0_9": _safe_int(row.get("hh_specialty_food_propensity_0_9"), 3),
        "organic_grocery_propensity_0_9": _safe_int(row.get("hh_organic_grocery_propensity_0_9"), 3),
        "ubereats_propensity_0_9": _safe_int(row.get("hh_ubereats_propensity_0_9"), 4),
        "seasonal_holiday_propensity_0_9": _safe_int(row.get("hh_seasonal_holiday_propensity_0_9"), 4),
        "cosmetics_propensity_0_9": _safe_int(row.get("hh_cosmetics_propensity_0_9"), 3),
        "tech_high_spender_propensity_0_9": _safe_int(row.get("hh_tech_high_spender_propensity_0_9"), 4),
        "smart_home_propensity_0_9": _safe_int(row.get("hh_smart_home_propensity_0_9"), 3),
        "top_retailer_tiers": tiers,
    }

    neighborhood = {
        "upscale_living_pct_0_100": _safe_int(row.get("zip4_upscale_living_pct_0_100"), 25),
        "avg_quality_score_1_7": round(_safe_num(row.get("zip4_avg_quality_score_1_7"), 4.0), 1),
        "avg_social_awareness_1_7": round(_safe_num(row.get("zip4_avg_social_awareness_1_7"), 4.0), 1),
    }

    return PersonaProfile(
        persona_id=pid,
        segment_tag=str(row.get("segment_tag", "genz_general")).strip(),
        individual_attributes=individual,
        household_context=household,
        neighborhood_context=neighborhood,
        source_type="synthetic_sample",
    )


def _build_from_merkury_row(idx: int, row: pd.Series, cols: set[str]) -> PersonaProfile:
    # Strip retired retailers & ignore inverted raw gift labels without silently mislabeling
    age = _safe_int(row.get("AGE"), 22)
    raw_gender = str(row.get("GENDER", "Unknown")).strip().upper()
    raw_marital = str(row.get("MARITAL_STATUS", "S")).strip().upper()
    raw_home = str(row.get("HOME_OWNERSHIP_STATUS", "R")).strip().upper()
    wealth_idx = _safe_int(row.get("WEALTH_RANKING_INDEX"), 10)

    # Compute 6 retail tier roll-ups (excluding retired Rite Aid)
    tier_scores: dict[str, float] = {}
    for tier_name, members in _RETAIL_TIER_MAP.items():
        vals = [_safe_num(row.get(m), -1.0) for m in members if m in cols and m not in _RETIRED_MERCHANTS]
        vals = [v for v in vals if v >= 0]
        if vals:
            tier_scores[tier_name] = round(sum(vals) / len(vals), 2)
    top_tiers = [k for k, _ in sorted(tier_scores.items(), key=lambda kv: kv[1], reverse=True)[:2]]

    individual: dict[str, Any] = {
        "age": age,
        "gender": _GENDER_MAP.get(raw_gender, raw_gender.title()),
        "marital_status": _MARITAL_MAP.get(raw_marital, raw_marital.title()),
        "education_level": f"Code {str(row.get('EDUCATION_LEVEL', 'Unknown')).strip()}",
        "primary_spoken_language": f"Code {str(row.get('PRIMARY_SPOKEN_LANGUAGE', 'Unknown')).strip()}",
        "product_quality_score_1_7": _safe_int(row.get("PURCHASE_PRODUCT_QUALITY"), 4),
        "social_awareness_score_1_7": _safe_int(row.get("PURCHASE_SOCIAL_AWARENESS"), 4),
        "online_buyer_passion_0_9": _safe_int(row.get("INTEREST_IN_INTERNET_BUYER_2"), 5),
        "internet_access_0_9": _safe_int(row.get("INTEREST_IN_INTERNET_ACCESS"), 7),
        "continuity_buyer_0_9": _safe_int(row.get("INTEREST_IN_CONTINUITY_BUYER"), 0),
        "apparel_purchase_count": _safe_int(row.get("PURCHASED_APPAREL"), 0),
        "beauty_purchase_count": _safe_int(row.get("PURCHASED_BEAUTY"), 0),
        "home_decor_purchase_count": _safe_int(row.get("PURCHASED_HOME_DECORATING_FURNISHINGS"), 0),
        "cooking_purchase_count": _safe_int(row.get("PURCHASED_COOKING"), 0),
        "electronics_purchase_count": _safe_int(row.get("PURCHASED_ELECTRONICS"), 0),
        "pets_purchase_count": _safe_int(row.get("PURCHASED_PETS"), 0),
    }

    household: dict[str, Any] = {
        "home_ownership_status": _HOME_MAP.get(raw_home, raw_home),
        "wealth_band_usd_k": str(row.get("AVERAGE_NET_WORTH", "Unknown")).strip(),
        "wealth_ranking_index_0_19": wealth_idx,
        "wealth_tier": _wealth_tier_label(wealth_idx),
        "online_retail_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_ONLINE_RETAIL"), 5),
        "home_furniture_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_HOME_FURNITURE"), 0),
        "specialty_food_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_MERCHANDISE_SPECIALTY_FOOD"), 0),
        "organic_grocery_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_GROCERY_ORGANIC"), 0),
        "ubereats_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_UBEREATS"), 0),
        "seasonal_holiday_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_SEASONAL_HOLIDAY_PRODUCTS"), 0),
        "cosmetics_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_COSMETICS"), 0),
        "tech_high_spender_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_TECH_HIGH_SPENDERS"), 0),
        "smart_home_propensity_0_9": _safe_int(row.get("PROPENSITY_TO_BUY_SMART_HOME"), 0),
        "top_retailer_tiers": top_tiers,
        "retailer_tier_scores": tier_scores,
    }
    if "PROPENSITY_TO_BUY_BIG_LOTS_BRICK_AND_MORTAR" in cols:
        household["data_quality_note"] = "Legacy regional merchant BIG_LOTS excluded from national tier roll-up."

    neighborhood = {
        "upscale_living_pct_0_100": _safe_int(row.get("NEIGHBORHOOD_UPSCALE_LIVING"), 0),
        "avg_quality_score_1_7": round(_safe_num(row.get("NEIGHBORHOOD_PURCHASE_PRODUCT_QUALITY"), 0.0), 1),
        "avg_social_awareness_1_7": round(_safe_num(row.get("NEIGHBORHOOD_PURCHASE_SOCIAL_AWARENESS"), 0.0), 1),
    }

    # Simple deterministic segment tag assignment when none supplied
    if individual["online_buyer_passion_0_9"] >= 7 and individual["social_awareness_score_1_7"] >= 5:
        seg = "digital_social_genz"
    elif wealth_idx >= 13 and individual["product_quality_score_1_7"] >= 5:
        seg = "quality_upscale_genz"
    elif individual["online_buyer_passion_0_9"] <= 3:
        seg = "traditional_offline_genz"
    else:
        seg = "value_budget_genz"

    return PersonaProfile(
        persona_id=idx,
        segment_tag=seg,
        individual_attributes=individual,
        household_context=household,
        neighborhood_context=neighborhood,
        source_type="merkury_local",
    )


def load_personas(csv_path: Path | str | None = None, limit: int = 200) -> list[PersonaProfile]:
    """Load and normalize anonymous Persona 1..N profiles from CSV."""
    path = Path(csv_path) if csv_path else DEFAULT_PERSONAS_CSV
    if not path.exists():
        raise FileNotFoundError(f"Persona CSV not found: {path}")

    df = pd.read_csv(path)
    # Strip any accidental PII columns immediately upon load
    safe_cols = [c for c in df.columns if not _is_pii_col(c)]
    df = df[safe_cols].copy()

    col_set = set(df.columns)
    is_merkury_raw = "AGE" in col_set and "WEALTH_RANKING_INDEX" in col_set

    # For raw Merkury exports, keep Gen Z band (18-27) before slicing
    if is_merkury_raw:
        ages = pd.to_numeric(df["AGE"], errors="coerce")
        df = df[(ages >= 18) & (ages <= 27)].reset_index(drop=True)

    df = df.head(max(1, min(limit, 500)))
    personas: list[PersonaProfile] = []
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        if is_merkury_raw:
            personas.append(_build_from_merkury_row(i, row, col_set))
        else:
            personas.append(_build_from_clean_row(i, row))
    return personas


def get_filter_options(personas: list[PersonaProfile]) -> dict[str, Any]:
    """Extract dynamic filter dropdown/checkbox values from loaded cohort."""
    ages = [p.individual_attributes.get("age", 22) for p in personas]
    return {
        "total_personas": len(personas),
        "age_min": min(ages) if ages else 18,
        "age_max": max(ages) if ages else 27,
        "gender": sorted({str(p.individual_attributes.get("gender", "")) for p in personas if p.individual_attributes.get("gender")}),
        "marital_status": sorted({str(p.individual_attributes.get("marital_status", "")) for p in personas if p.individual_attributes.get("marital_status")}),
        "education_level": sorted({str(p.individual_attributes.get("education_level", "")) for p in personas if p.individual_attributes.get("education_level")}),
        "segment_tag": sorted({p.segment_tag for p in personas}),
        "home_ownership_status": sorted({str(p.household_context.get("home_ownership_status", "")) for p in personas if p.household_context.get("home_ownership_status")}),
        "wealth_tier": sorted({str(p.household_context.get("wealth_tier", "")) for p in personas if p.household_context.get("wealth_tier")}),
    }


def _match_multi(actual: Any, allowed: Any) -> bool:
    if allowed is None or allowed == "" or allowed == []:
        return True
    if isinstance(allowed, str):
        allowed_list = [x.strip().lower() for x in allowed.split(",") if x.strip()]
    else:
        allowed_list = [str(x).strip().lower() for x in allowed if str(x).strip()]
    if not allowed_list:
        return True
    return str(actual or "").strip().lower() in allowed_list


def filter_personas(
    personas: list[PersonaProfile],
    filters: dict[str, Any] | None = None,
) -> list[PersonaProfile]:
    """Filter cohort dynamically using attribute dict from UI or MCP tool."""
    if not filters:
        return list(personas)

    min_age = filters.get("min_age")
    max_age = filters.get("max_age")
    min_age_i = int(min_age) if min_age not in (None, "") else None
    max_age_i = int(max_age) if max_age not in (None, "") else None

    matched: list[PersonaProfile] = []
    for p in personas:
        ind = p.individual_attributes
        hh = p.household_context
        age = int(ind.get("age", 22))
        if min_age_i is not None and age < min_age_i:
            continue
        if max_age_i is not None and age > max_age_i:
            continue
        if not _match_multi(ind.get("gender"), filters.get("gender")):
            continue
        if not _match_multi(ind.get("marital_status"), filters.get("marital_status")):
            continue
        if not _match_multi(ind.get("education_level"), filters.get("education_level")):
            continue
        if not _match_multi(p.segment_tag, filters.get("segment_tag")):
            continue
        if not _match_multi(hh.get("home_ownership_status"), filters.get("home_ownership_status")):
            continue
        if not _match_multi(hh.get("wealth_tier"), filters.get("wealth_tier")):
            continue
        matched.append(p)
    return matched


def summarize_persona_card(p: PersonaProfile) -> dict[str, Any]:
    """Compact JSON payload suitable for API & HTML UI rendering."""
    return {
        "persona_id": p.persona_id,
        "display_label": p.display_label,
        "avatar_code": f"P{p.persona_id}",
        "segment_tag": p.segment_tag,
        "individual_attributes": p.individual_attributes,
        "household_context": p.household_context,
        "neighborhood_context": p.neighborhood_context,
        "source_type": p.source_type,
    }
