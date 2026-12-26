"""Pydantic v2 contracts enforcing anonymous personas, grain separation & synthetic labels."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PersonaProfile(BaseModel):
    """One cleaned audience row (1 row = 1 anonymous grounded persona)."""

    model_config = ConfigDict(extra="forbid")

    persona_id: int = Field(ge=1)
    segment_tag: str = Field(min_length=1)
    individual_attributes: dict[str, Any]
    household_context: dict[str, Any]
    neighborhood_context: dict[str, Any] = Field(default_factory=dict)
    source_type: Literal["synthetic_sample", "merkury_local"] = "synthetic_sample"

    @property
    def display_label(self) -> str:
        return f"Persona {self.persona_id}"

    def to_prompt_payload(self) -> dict[str, Any]:
        return {
            "persona_label": self.display_label,
            "segment_tag": self.segment_tag,
            "individual_attributes": self.individual_attributes,
            "household_context": self.household_context,
            "neighborhood_context": self.neighborhood_context,
        }


class ConceptInput(BaseModel):
    """One concept card submitted by a researcher (image is mandatory)."""

    model_config = ConfigDict(extra="forbid")

    concept_id: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    image_detail: Literal["low", "high"] = "low"


class QuestionInput(BaseModel):
    """Supported v1 question types: rating_scale and open_text."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    question_type: Literal["rating_scale", "open_text"]
    scale_min: int | None = None
    scale_max: int | None = None

    @model_validator(mode="after")
    def validate_scale(self) -> "QuestionInput":
        if self.question_type == "rating_scale":
            if self.scale_min is None:
                self.scale_min = 1
            if self.scale_max is None:
                self.scale_max = 5
            if self.scale_min >= self.scale_max:
                raise ValueError("scale_min must be less than scale_max")
        else:
            self.scale_min = None
            self.scale_max = None
        return self


class PersonaQuestionAnswer(BaseModel):
    """Stored answer for (test_id, concept_id, persona_id, question_id)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    test_id: str
    persona_id: int = Field(ge=1)
    concept_id: str
    question_id: str
    response_text: str
    ssr_expected_rating: float | None = None
    ssr_pmf: list[float] | None = None
    sentiment: Literal["positive", "neutral", "negative"] | None = None
    sentiment_scores: dict[str, float] | None = None
    is_synthetic: Literal[True] = True
    review_status: Literal[
        "pending_researcher_review", "accepted", "rejected"
    ] = "pending_researcher_review"
    model_deployment: str = "demo-simulation"
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReviewSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["accept", "reject"]
    comment: str = Field(min_length=2, max_length=2000)
    reviewer_email: str = Field(min_length=3)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    persona_id: int = Field(ge=1)
    message: str = Field(min_length=1, max_length=1500)
