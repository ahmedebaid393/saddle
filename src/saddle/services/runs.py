import uuid

from saddle.db.models import GovernanceRun, HumanDecision
from saddle.exceptions import ConflictError, NotFoundError, RateLimitExceededError
from saddle.infra.ratelimit import RateLimiter
from saddle.repositories.budgets import BudgetLedger
from saddle.repositories.profiles import PolicyProfileRepository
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
        profile_repo: PolicyProfileRepository | None = None,
        rate_limiter: RateLimiter | None = None,
        budget_ledger: BudgetLedger | None = None,
        default_estimated_cost_usd: float = 0.05,
        budget_reservation_ttl_seconds: int = 900,
    ) -> None:
        self._run_repo = run_repo
        self._provider_repo = provider_repo
        self._job_queue = job_queue
        self._max_revisions = max_revisions
        self._profile_repo = profile_repo
        self._rate_limiter = rate_limiter
        self._budget_ledger = budget_ledger
        self._default_estimated_cost_usd = default_estimated_cost_usd
        self._budget_reservation_ttl_seconds = budget_reservation_ttl_seconds

    async def _get_by_idempotency(self, key: str, tenant_id: str) -> GovernanceRun | None:
        try:
            return await self._run_repo.get_by_idempotency_key(key, tenant_id=tenant_id)
        except TypeError:
            return await self._run_repo.get_by_idempotency_key(key)

    async def _get_run_scoped(
        self, run_id: uuid.UUID, tenant_id: str, *, for_update: bool = False
    ) -> GovernanceRun | None:
        getter = (
            getattr(self._run_repo, "get_by_id_for_update", self._run_repo.get_by_id)
            if for_update
            else self._run_repo.get_by_id
        )
        try:
            return await getter(run_id, tenant_id=tenant_id)
        except TypeError:
            return await getter(run_id)

    async def create_run(
        self,
        payload: RunCreate,
        idempotency_key: str | None = None,
        *,
        tenant_id: str = "default",
    ) -> RunResponse:
        if idempotency_key is not None:
            existing = await self._get_by_idempotency(idempotency_key, tenant_id)
            if existing is not None:
                return RunResponse.model_validate(existing)

        profile = None
        if self._profile_repo is not None:
            profile = await self._profile_repo.get_by_namespace(
                payload.namespace, tenant_id=tenant_id
            )

        if self._rate_limiter is not None:
            rpm_limit = profile.rate_limit_rpm if profile is not None else 60
            await self._rate_limiter.check_rate_limit(
                tenant_id=tenant_id,
                namespace=payload.namespace,
                limit_rpm=rpm_limit,
            )

        estimated_cost = (
            payload.estimated_cost_usd
            if payload.estimated_cost_usd is not None
            else self._default_estimated_cost_usd
        )
        if (
            self._budget_ledger is None
            and profile is not None
            and profile.monthly_budget_usd is not None
        ):
            spend_getter = getattr(self._run_repo, "get_monthly_spend_usd", None)
            if spend_getter is not None:
                spent = await spend_getter(tenant_id=tenant_id, namespace=payload.namespace)
                if spent + estimated_cost > profile.monthly_budget_usd + 1e-9:
                    raise RateLimitExceededError(
                        f"Monthly budget (${profile.monthly_budget_usd:.2f}) would be exceeded "
                        f"for tenant '{tenant_id}' namespace '{payload.namespace}' "
                        f"(current=${spent:.4f}, estimated=${estimated_cost:.4f})"
                    )

        if payload.provider_config_id is not None:
            try:
                provider = await self._provider_repo.get_by_id(
                    payload.provider_config_id, tenant_id=tenant_id
                )
            except TypeError:
                provider = await self._provider_repo.get_by_id(payload.provider_config_id)
            if provider is None:
                raise NotFoundError("Provider config not found")

        sanitized_payload, ingress_pii_flags = sanitize_payload_pii(payload.input_payload)
        if isinstance(sanitized_payload, dict):
            extras: dict[str, object] = {}
            if ingress_pii_flags:
                extras["_ingress_pii_flags"] = ingress_pii_flags
            if payload.execution_mode == "advisory":
                extras["_execution_mode"] = "advisory"
            if extras:
                sanitized_payload = {**sanitized_payload, **extras}

        run = GovernanceRun(
            tenant_id=tenant_id,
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
                existing = await self._get_by_idempotency(idempotency_key, tenant_id)
                if existing is not None:
                    return RunResponse.model_validate(existing)
            raise

        if (
            self._budget_ledger is not None
            and profile is not None
            and profile.monthly_budget_usd is not None
        ):
            try:
                await self._budget_ledger.reserve_for_run(
                    tenant_id=tenant_id,
                    namespace=payload.namespace,
                    run_id=created.id,
                    estimated_usd=estimated_cost,
                    monthly_budget_usd=profile.monthly_budget_usd,
                    ttl_seconds=self._budget_reservation_ttl_seconds,
                )
            except RateLimitExceededError:
                delete_fn = getattr(self._run_repo, "delete", None)
                if delete_fn is not None:
                    await delete_fn(created)
                raise

        if self._job_queue is not None:
            await self._job_queue.enqueue_run(created.id)

        return RunResponse.model_validate(created)

    async def list_runs(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[RunResponse]:
        rows = await self._run_repo.list_runs(
            tenant_id=tenant_id,
            namespace=namespace,
            status=status,
            limit=limit,
        )
        return [RunResponse.model_validate(row) for row in rows]

    async def get_run(self, run_id: uuid.UUID, *, tenant_id: str = "default") -> RunDetailResponse:
        run = await self._get_run_scoped(run_id, tenant_id)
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
        *,
        tenant_id: str = "default",
        reviewer_override: str | None = None,
    ) -> HumanDecisionResponse:
        run = await self._get_run_scoped(run_id, tenant_id, for_update=True)
        if run is None:
            raise NotFoundError("Governance run not found")

        if run.status != "waiting_approval":
            raise ConflictError(f"Run {run_id} is in status '{run.status}', not 'waiting_approval'")

        if payload.action == "revise" and run.revision_count >= self._max_revisions:
            raise ConflictError(
                f"Maximum revisions ({self._max_revisions}) reached; approve or reject instead"
            )

        reviewer_name = reviewer_override or payload.reviewer
        decision = HumanDecision(
            run_id=run_id,
            reviewer=reviewer_name,
            action=payload.action,
            feedback=payload.feedback,
        )
        created = await self._run_repo.create_decision_with_event(
            decision,
            event_payload={
                "reviewer": reviewer_name,
                "action": payload.action,
                "feedback": payload.feedback,
            },
        )
        if self._job_queue is not None:
            await self._job_queue.enqueue_resume(run_id, created.id)

        return HumanDecisionResponse.model_validate(created)
