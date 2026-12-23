import json
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

from saddle.llm.factory import structured_output_for_model

ConflictClassification = Literal["no_conflict", "contradiction", "duplicate", "overlap"]


class ConflictReport(BaseModel):
    classification: ConflictClassification = Field(
        description=(
            "Required classification: 'contradiction', 'duplicate', 'overlap', or 'no_conflict'."
        )
    )
    conflicting_policy_ids: list[str] = Field(
        default_factory=list,
        description="Exact policy_id values from existing_active_policies that conflict.",
    )
    summary: str = Field(
        min_length=1,
        description="Clear explanation of whether and how the candidate conflicts.",
    )
    details: list[str] = Field(
        default_factory=list,
        description="Specific rule-by-rule comparison points.",
    )


class PolicyConflictDetector:
    """Detects contradictions, duplicates, or overlaps against active namespace policies."""

    def __init__(self, model: Model) -> None:
        self._model = model

    async def analyze(
        self,
        *,
        namespace: str,
        candidate_title: str,
        candidate_content: str,
        similar_policies: list[dict[str, Any]],
    ) -> ConflictReport:
        if not similar_policies:
            return ConflictReport(
                classification="no_conflict",
                conflicting_policy_ids=[],
                summary="No semantically similar active policies found.",
                details=[],
            )

        agent: Agent[None, ConflictReport] = Agent(
            model=self._model,
            output_type=structured_output_for_model(self._model, ConflictReport),
            instructions=(
                "You are Saddle's Policy Conflict Detector. Compare the incoming policy document "
                "against existing active policies in the same namespace. Classify as:\n"
                "- 'contradiction': rules directly disagree (e.g., different monetary thresholds)\n"
                "- 'duplicate': substantially identical policy already exists\n"
                "- 'overlap': partially overlapping scope with ambiguous precedence\n"
                "- 'no_conflict': compatible and distinct.\n"
                "Include the exact conflicting policy IDs from the provided candidates."
            ),
        )
        prompt = json.dumps(
            {
                "namespace": namespace,
                "candidate": {"title": candidate_title, "content": candidate_content},
                "existing_active_policies": similar_policies,
            },
            ensure_ascii=False,
        )
        result = await agent.run(prompt)
        return result.output
