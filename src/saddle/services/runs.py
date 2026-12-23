import uuid

from saddle.db.models import GovernanceRun
from saddle.exceptions import ConflictError, NotFoundError
from saddle.repositories.providers import ProviderRepository
from saddle.repositories.runs import RunRepository
from saddle.schemas.runs import RunCreate, RunDetailResponse, RunEventResponse, RunResponse
from saddle.worker.queue import JobQueue


class RunService:
    def __init__(
        self,
        run_repo: RunRepository,
        provider_repo: ProviderRepository,
        job_queue: JobQueue | None = None,
    ) -> None:
        self._run_repo = run_repo
        self._provider_repo = provider_repo
        self._job_queue = job_queue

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

        run = GovernanceRun(
            idempotency_key=idempotency_key,
            namespace=payload.namespace,
            provider_config_id=payload.provider_config_id,
            input_payload=payload.input_payload,
            status="queued",
        )
        try:
            created = await self._run_repo.create_with_event(
                run,
                event_type="run.queued",
                event_payload={"namespace": payload.namespace},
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
        return RunDetailResponse(
            **RunResponse.model_validate(run).model_dump(),
            events=[RunEventResponse.model_validate(event) for event in events],
        )
