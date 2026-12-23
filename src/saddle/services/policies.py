import asyncio
import uuid
from typing import Any

from pydantic_ai.models import Model

from saddle.config import Settings
from saddle.db.models import PolicyDocument
from saddle.exceptions import ConflictError, NotFoundError
from saddle.infra.aws import AWSClientAdapter
from saddle.llm import build_model, resolve_provider_config
from saddle.llm.resolver import ProviderConfigStore
from saddle.rag import (
    ConflictReport,
    EmbeddingProvider,
    PolicyConflictDetector,
    aembed_texts,
    chunk_text,
)
from saddle.repositories.policies import PolicyRepository
from saddle.schemas.policies import PolicyIngestRequest, PolicyResolveRequest, PolicyResponse

CONFLICT_SIMILARITY_THRESHOLD = 0.45


class PolicyService:
    """Manages policy ingestion, S3 archival, semantic+LLM conflict detection, and resolution."""

    def __init__(
        self,
        *,
        policy_repo: PolicyRepository,
        provider_store: ProviderConfigStore,
        embedder: EmbeddingProvider,
        settings: Settings,
        aws_adapter: AWSClientAdapter | None = None,
        conflict_model_override: Model | None = None,
        similarity_threshold: float = CONFLICT_SIMILARITY_THRESHOLD,
        encryption_key: str | None = None,
    ) -> None:
        self._policy_repo = policy_repo
        self._provider_store = provider_store
        self._embedder = embedder
        self._settings = settings
        self._aws = aws_adapter or AWSClientAdapter(settings)
        self._conflict_model_override = conflict_model_override
        self._similarity_threshold = similarity_threshold
        self._encryption_key = encryption_key

    async def _get_conflict_model(
        self,
        provider_config_id: uuid.UUID | None,
        *,
        tenant_id: str = "default",
    ) -> Model:
        if self._conflict_model_override is not None:
            return self._conflict_model_override
        resolved = await resolve_provider_config(
            self._provider_store,
            self._settings,
            provider_config_id=provider_config_id,
            tenant_id=tenant_id,
            encryption_key=self._encryption_key,
        )
        return build_model(resolved)

    async def ingest(
        self,
        payload: PolicyIngestRequest,
        *,
        tenant_id: str = "default",
    ) -> tuple[PolicyResponse, bool]:
        chunks = chunk_text(payload.content)
        embeddings = await aembed_texts(self._embedder, chunks)

        doc_id = uuid.uuid4()
        s3_key = await self._aws.upload_bytes(
            f"policies/{tenant_id}/{payload.namespace}/{doc_id}.md",
            payload.content.encode("utf-8"),
            content_type="text/markdown",
        )

        # Find semantically similar active policies across all chunks of the candidate document
        candidate_matches: dict[str, dict[str, Any]] = {}
        for vec in embeddings:
            try:
                matches = await self._policy_repo.search_active_chunks(
                    payload.namespace, vec, limit=5, tenant_id=tenant_id
                )
            except TypeError:
                matches = await self._policy_repo.search_active_chunks(
                    payload.namespace, vec, limit=5
                )
            for match in matches:
                if float(match.get("similarity", 0.0)) < self._similarity_threshold:
                    continue
                pid = str(match["policy_id"])
                existing = candidate_matches.get(pid)
                if existing is None or match["similarity"] > existing["similarity"]:
                    candidate_matches[pid] = match

        status = "active"
        conflict_report_dict: dict[str, Any] | None = None
        is_conflict = False

        if candidate_matches:
            model = await self._get_conflict_model(payload.provider_config_id, tenant_id=tenant_id)
            detector = PolicyConflictDetector(model)
            async with asyncio.timeout(60.0):
                report: ConflictReport = await detector.analyze(
                    namespace=payload.namespace,
                    candidate_title=payload.title,
                    candidate_content=payload.content,
                    similar_policies=list(candidate_matches.values()),
                )
            if report.classification != "no_conflict":
                is_conflict = True
                status = "conflict_pending"
                if not report.conflicting_policy_ids:
                    report.conflicting_policy_ids = list(candidate_matches.keys())
                conflict_report_dict = report.model_dump()

        document = PolicyDocument(
            id=doc_id,
            tenant_id=tenant_id,
            namespace=payload.namespace,
            title=payload.title,
            content=payload.content,
            doc_metadata=payload.metadata,
            status=status,
            conflict_report=conflict_report_dict,
            s3_key=s3_key,
        )
        created = await self._policy_repo.create_document_with_chunks(
            document,
            list(zip(chunks, embeddings, strict=True)),
        )
        return PolicyResponse.model_validate(created), is_conflict

    async def list_policies(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
        status: str | None = None,
    ) -> list[PolicyResponse]:
        try:
            docs = await self._policy_repo.list_documents(
                tenant_id=tenant_id, namespace=namespace, status=status
            )
        except TypeError:
            docs = await self._policy_repo.list_documents(namespace=namespace, status=status)
        return [PolicyResponse.model_validate(doc) for doc in docs]

    async def resolve(
        self,
        policy_id: uuid.UUID,
        payload: PolicyResolveRequest,
        *,
        tenant_id: str = "default",
    ) -> PolicyResponse:
        try:
            doc = await self._policy_repo.get_by_id(policy_id, tenant_id=tenant_id)
        except TypeError:
            doc = await self._policy_repo.get_by_id(policy_id)
        if doc is None:
            raise NotFoundError("Policy document not found")

        if doc.status != "conflict_pending":
            raise ConflictError(
                f"Policy {policy_id} is in status '{doc.status}', not 'conflict_pending'"
            )

        if payload.action == "ignore":
            try:
                updated = await self._policy_repo.resolve_conflict(
                    policy_id, new_status="rejected", tenant_id=tenant_id
                )
            except TypeError:
                updated = await self._policy_repo.resolve_conflict(policy_id, new_status="rejected")
            return PolicyResponse.model_validate(updated)

        if payload.action == "keep_both":
            try:
                updated = await self._policy_repo.resolve_conflict(
                    policy_id, new_status="active", tenant_id=tenant_id
                )
            except TypeError:
                updated = await self._policy_repo.resolve_conflict(policy_id, new_status="active")
            return PolicyResponse.model_validate(updated)

        # action == "replace": soft-archive conflicting active policies as superseded
        supersede_ids: list[uuid.UUID] = []
        if payload.target_policy_ids:
            supersede_ids = list(payload.target_policy_ids)
        elif doc.conflict_report:
            for raw_id in doc.conflict_report.get("conflicting_policy_ids", []):
                try:
                    supersede_ids.append(uuid.UUID(str(raw_id)))
                except ValueError:
                    continue

        try:
            updated = await self._policy_repo.resolve_conflict(
                policy_id,
                new_status="active",
                supersede_ids=supersede_ids,
                tenant_id=tenant_id,
            )
        except TypeError:
            updated = await self._policy_repo.resolve_conflict(
                policy_id,
                new_status="active",
                supersede_ids=supersede_ids,
            )
        return PolicyResponse.model_validate(updated)
