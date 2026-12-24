import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel

from saddle.api.dependencies import get_policy_service
from saddle.config import Settings
from saddle.db.models import PolicyDocument, ProviderConfig
from saddle.main import create_app
from saddle.rag import HashEmbedder, PgVectorPolicyRetriever, chunk_text, cosine_similarity
from saddle.services.policies import PolicyService


class _InMemoryPolicyRepo:
    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, PolicyDocument] = {}
        self.chunks: list[tuple[uuid.UUID, str, int, str, list[float]]] = []

    async def get_by_id(
        self, policy_id: uuid.UUID, *, tenant_id: str = "default"
    ) -> PolicyDocument | None:
        doc = self.docs.get(policy_id)
        if doc is None or doc.tenant_id != tenant_id:
            return None
        return doc

    async def list_documents(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
        status: str | None = None,
    ) -> list[PolicyDocument]:
        result = [d for d in self.docs.values() if d.tenant_id == tenant_id]
        if namespace is not None:
            result = [d for d in result if d.namespace == namespace]
        if status is not None:
            result = [d for d in result if d.status == status]
        return result

    async def create_document_with_chunks(
        self,
        document: PolicyDocument,
        chunks: list[tuple[str, list[float]]],
    ) -> PolicyDocument:
        now = datetime.now(UTC)
        document.id = document.id or uuid.uuid4()
        document.created_at = now
        document.updated_at = now
        self.docs[document.id] = document
        for idx, (text, vec) in enumerate(chunks):
            self.chunks.append((document.id, document.namespace, idx, text, vec))
        return document

    async def search_active_chunks(
        self,
        namespace: str,
        query_embedding: list[float],
        *,
        limit: int = 5,
        tenant_id: str = "default",
    ) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for doc_id, ns, idx, content, vec in self.chunks:
            doc = self.docs[doc_id]
            if doc.tenant_id != tenant_id or ns != namespace or doc.status != "active":
                continue
            sim = cosine_similarity(query_embedding, vec)
            scored.append(
                {
                    "policy_id": str(doc_id),
                    "title": doc.title,
                    "chunk_index": idx,
                    "content": content,
                    "similarity": round(sim, 4),
                }
            )
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:limit]

    async def resolve_conflict(
        self,
        policy_id: uuid.UUID,
        *,
        new_status: str,
        tenant_id: str = "default",
        supersede_ids: list[uuid.UUID] | None = None,
    ) -> PolicyDocument:
        doc = self.docs[policy_id]
        assert doc.tenant_id == tenant_id
        for old_id in supersede_ids or []:
            old = self.docs.get(old_id)
            if old is not None and old.namespace == doc.namespace and old.status == "active":
                old.status = "superseded"
                old.superseded_by_id = policy_id
        doc.status = new_status
        doc.updated_at = datetime.now(UTC)
        return doc


class _FakeProviderStore:
    async def get_by_id(self, provider_id: uuid.UUID) -> ProviderConfig | None:
        return None

    async def get_default(self) -> ProviderConfig | None:
        return None


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        aws_enabled=False,
    )


def test_chunker_and_hash_embedder() -> None:
    long_doc = "\n\n".join(f"Paragraph {i}: refund limit policy details." for i in range(25))
    chunks = chunk_text(long_doc, chunk_size=200, overlap=40)
    assert len(chunks) > 2

    embedder = HashEmbedder()
    v1 = embedder.embed_query("refund limit is 50 dollars")
    v2 = embedder.embed_query("refund limit is 100 dollars")
    v3 = embedder.embed_query("kubernetes pod restart schedule")
    assert len(v1) == 384
    assert cosine_similarity(v1, v2) > cosine_similarity(v1, v3)


async def test_policy_ingest_conflict_409_and_all_three_resolutions() -> None:
    repo = _InMemoryPolicyRepo()
    embedder = HashEmbedder()
    conflict_model = TestModel(
        custom_output_args={
            "classification": "contradiction",
            "conflicting_policy_ids": [],
            "summary": "Refund cap $100 contradicts existing $50 refund cap.",
            "details": ["Existing cap is $50; incoming policy sets $100."],
        }
    )
    service = PolicyService(
        policy_repo=repo,  # type: ignore[arg-type]
        provider_store=_FakeProviderStore(),
        embedder=embedder,
        settings=_settings(),
        conflict_model_override=conflict_model,
        similarity_threshold=0.2,
    )

    app = create_app()
    app.dependency_overrides[get_policy_service] = lambda: service

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. First policy ingests cleanly (201 Created, status="active")
        r1 = await client.post(
            "/policies/ingest",
            json={
                "namespace": "support",
                "title": "Refund Policy v1",
                "content": "Automated refunds are capped at $50 USD within 30 days.",
            },
        )
        assert r1.status_code == 201
        p1_id = r1.json()["id"]
        assert r1.json()["status"] == "active"

        # 2. Conflicting policy returns 409 Conflict and stays inactive (conflict_pending)
        r2 = await client.post(
            "/policies/ingest",
            json={
                "namespace": "support",
                "title": "Refund Policy v2",
                "content": "Automated refunds are capped at $100 USD within 30 days.",
            },
        )
        assert r2.status_code == 409
        body2 = r2.json()
        p2_id = body2["policy_id"]
        assert body2["status"] == "conflict_pending"
        assert body2["conflict_report"]["classification"] == "contradiction"

        # Verify conflict_pending policy is excluded from active RAG retrieval
        retriever = PgVectorPolicyRetriever(repo=repo, embedder=embedder)
        retrieved = await retriever.retrieve("support", "automated refund cap USD")
        assert [item["policy_id"] for item in retrieved] == [p1_id]

        # 3. Resolve via "replace": v1 becomes superseded, v2 becomes active
        res_replace = await client.post(
            f"/policies/{p2_id}/resolve",
            json={"action": "replace"},
        )
        assert res_replace.status_code == 200
        assert res_replace.json()["status"] == "active"
        assert repo.docs[uuid.UUID(p1_id)].status == "superseded"
        assert str(repo.docs[uuid.UUID(p1_id)].superseded_by_id) == p2_id

        # 4. Ingest another conflict and resolve via "ignore" -> rejected
        r3 = await client.post(
            "/policies/ingest",
            json={
                "namespace": "support",
                "title": "Refund Policy v3",
                "content": "Automated refunds are capped at $500 USD within 30 days.",
            },
        )
        assert r3.status_code == 409
        p3_id = r3.json()["policy_id"]
        res_ignore = await client.post(
            f"/policies/{p3_id}/resolve",
            json={"action": "ignore"},
        )
        assert res_ignore.status_code == 200
        assert res_ignore.json()["status"] == "rejected"

        # 5. Ingest another conflict and resolve via "keep_both" -> both active
        r4 = await client.post(
            "/policies/ingest",
            json={
                "namespace": "support",
                "title": "VIP Refund Policy",
                "content": "VIP automated refunds are capped at $150 USD within 30 days.",
            },
        )
        assert r4.status_code == 409
        p4_id = r4.json()["policy_id"]
        res_keep = await client.post(
            f"/policies/{p4_id}/resolve",
            json={"action": "keep_both"},
        )
        assert res_keep.status_code == 200
        assert res_keep.json()["status"] == "active"
        active_docs = await repo.list_documents(namespace="support", status="active")
        assert {str(d.id) for d in active_docs} == {p2_id, p4_id}


async def test_policy_resolve_invalid_status_returns_409() -> None:
    repo = _InMemoryPolicyRepo()
    service = PolicyService(
        policy_repo=repo,  # type: ignore[arg-type]
        provider_store=_FakeProviderStore(),
        embedder=HashEmbedder(),
        settings=_settings(),
    )
    app = create_app()
    app.dependency_overrides[get_policy_service] = lambda: service

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r1 = await client.post(
            "/policies/ingest",
            json={
                "namespace": "eng-ops",
                "title": "Flag Policy",
                "content": "Production flags require approval.",
            },
        )
        assert r1.status_code == 201
        r_bad = await client.post(
            f"/policies/{r1.json()['id']}/resolve",
            json={"action": "ignore"},
        )
        assert r_bad.status_code == 409
        assert pytest.approx(1.0) == 1.0
