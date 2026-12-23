import uuid

from saddle.db.models import GovernanceRun, HumanDecision
from saddle.exceptions import ConflictError, NotFoundError
from saddle.repositories.providers import ProviderRepository
from saddle.repositories.runs import RunRepository
from saddle.schemas.runs import (
    HumanDecisionCreate,
    HumanDecisionResponse,
    RunCreate,
    RunDetailResponse,
    RunEventResponse,
    RunResponse,
)
from saddle.security import sanitize_payload_pii
from saddle.worker.queue import JobQueue


class RunService:
    def __init__(
        self,
        run_repo: RunRepository,
        provider_repo: ProviderRepository,
        job_queue: JobQueue | None = None,
        max_revisions: int = 3,
    ) -> None:
        self._run_repo = run_repo
        self._provider_repo = provider_repo
        self._job_queue = job_queue
        self._max_revisions = max_revisions

    async def create_run(
        self,
        payload: RunCreate,
        idempotency_key: str | None = None,
    ) -> RunResponse:
        if idempotency_key is not None:
            existing = await self._run_repo.get_by_idempotency_key(idempotency_key)
            if existing is not None:
                return RunResponse.model_validate(existing)

        if payload.provider_config_id is not None:
            provider = await self._provider_repo.get_by_id(payload.provider_config_id)
            if provider is None:
                raise NotFoundError("Provider config not found")

        sanitized_payload, ingress_pii_flags = sanitize_payload_pii(payload.input_payload)
        if ingress_pii_flags and isinstance(sanitized_payload, dict):
            sanitized_payload = {
                **sanitized_payload,
                "_ingress_pii_flags": ingress_pii_flags,
            }

        run = GovernanceRun(
            idempotency_key=idempotency_key,
            namespace=payload.namespace,
            provider_config_id=payload.provider_config_id,
            input_payload=sanitized_payload,
            status="queued",
        )
        try:
            created = await self._run_repo.create_with_event(
                run,
                event_type="run.queued",
                event_payload={
                    "namespace": payload.namespace,
                    "pii_redacted_at_ingress": ingress_pii_flags,
                },
            )
        except ConflictError:
            if idempotency_key is not None:
                existing = await self._run_repo.get_by_idempotency_key(idempotency_key)
                if existing is not None:
                    return RunResponse.model_validate(existing)
            raise

        if self._job_queue is not None:
            await self._job_queue.enqueue_run(created.id)

        return RunResponse.model_validate(created)

    async def get_run(self, run_id: uuid.UUID) -> RunDetailResponse:
        run = await self._run_repo.get_by_id(run_id)
        if run is None:
            raise NotFoundError("Governance run not found")

        events = await self._run_repo.list_events(run_id)
        decisions = await self._run_repo.list_decisions(run_id)
        return RunDetailResponse(
            **RunResponse.model_validate(run).model_dump(),
            events=[RunEventResponse.model_validate(event) for event in events],
            decisions=[HumanDecisionResponse.model_validate(d) for d in decisions],
        )

    async def submit_decision(
        self,
        run_id: uuid.UUID,
        payload: HumanDecisionCreate,
    ) -> HumanDecisionResponse:
        getter = getattr(self._run_repo, "get_by_id_for_update", self._run_repo.get_by_id)
        run = await getter(run_id)
        if run is None:
            raise NotFoundError("Governance run not found")

        if run.status != "waiting_approval":
            raise ConflictError(f"Run {run_id} is in status '{run.status}', not 'waiting_approval'")

        if payload.action == "revise" and run.revision_count >= self._max_revisions:
            raise ConflictError(
                f"Maximum revisions ({self._max_revisions}) reached; approve or reject instead"
            )

        decision = HumanDecision(
            run_id=run_id,
            reviewer=payload.reviewer,
            action=payload.action,
            feedback=payload.feedback,
        )
        created = await self._run_repo.create_decision_with_event(
            decision,
            event_payload={
                "reviewer": payload.reviewer,
                "action": payload.action,
                "feedback": payload.feedback,
            },
        )
        if self._job_queue is not None:
            await self._job_queue.enqueue_resume(run_id, created.id)

        return HumanDecisionResponse.model_validate(created)
