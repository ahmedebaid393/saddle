import uuid
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import PolicyChunk, PolicyDocument
from saddle.exceptions import NotFoundError


class PolicyRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def get_by_id(
        self,
        policy_id: uuid.UUID,
        *,
        tenant_id: str | None = None,
    ) -> PolicyDocument | None:
        stmt = select(PolicyDocument).where(PolicyDocument.id == policy_id)
        if tenant_id is not None:
            stmt = stmt.where(PolicyDocument.tenant_id == tenant_id)
        return await self._db.scalar(stmt)

    async def list_documents(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
        status: str | None = None,
    ) -> list[PolicyDocument]:
        stmt = (
            select(PolicyDocument)
            .where(PolicyDocument.tenant_id == tenant_id)
            .order_by(PolicyDocument.created_at.desc())
        )
        if namespace is not None:
            stmt = stmt.where(PolicyDocument.namespace == namespace)
        if status is not None:
            stmt = stmt.where(PolicyDocument.status == status)
        return list((await self._db.scalars(stmt)).all())

    async def create_document_with_chunks(
        self,
        document: PolicyDocument,
        chunks: list[tuple[str, list[float]]],
    ) -> PolicyDocument:
        self._db.add(document)
        await self._db.flush()

        for idx, (chunk_content, embedding) in enumerate(chunks):
            self._db.add(
                PolicyChunk(
                    tenant_id=document.tenant_id,
                    document_id=document.id,
                    namespace=document.namespace,
                    chunk_index=idx,
                    content=chunk_content,
                    embedding=embedding,
                )
            )

        await self._db.commit()
        await self._db.refresh(document)
        return document

    async def search_active_chunks(
        self,
        namespace: str,
        query_embedding: list[float],
        *,
        limit: int = 5,
        tenant_id: str = "default",
    ) -> list[dict[str, Any]]:
        distance = PolicyChunk.embedding.cosine_distance(query_embedding).label("distance")
        stmt = (
            select(
                PolicyChunk.document_id,
                PolicyDocument.title,
                PolicyChunk.chunk_index,
                PolicyChunk.content,
                distance,
            )
            .join(PolicyDocument, PolicyChunk.document_id == PolicyDocument.id)
            .where(
                PolicyDocument.tenant_id == tenant_id,
                PolicyDocument.namespace == namespace,
                PolicyDocument.status == "active",
            )
            .order_by(distance.asc())
            .limit(limit)
        )
        rows = (await self._db.execute(stmt)).all()
        return [
            {
                "policy_id": str(row.document_id),
                "title": row.title,
                "chunk_index": row.chunk_index,
                "content": row.content,
                "similarity": round(max(0.0, 1.0 - float(row.distance)), 4),
            }
            for row in rows
        ]

    async def resolve_conflict(
        self,
        policy_id: uuid.UUID,
        *,
        new_status: str,
        supersede_ids: list[uuid.UUID] | None = None,
        tenant_id: str | None = None,
    ) -> PolicyDocument:
        stmt = select(PolicyDocument).where(PolicyDocument.id == policy_id).with_for_update()
        if tenant_id is not None:
            stmt = stmt.where(PolicyDocument.tenant_id == tenant_id)
        doc = await self._db.scalar(stmt)
        if doc is None:
            raise NotFoundError(f"Policy document {policy_id} not found")

        if supersede_ids:
            await self._db.execute(
                update(PolicyDocument)
                .where(
                    PolicyDocument.id.in_(supersede_ids),
                    PolicyDocument.tenant_id == doc.tenant_id,
                    PolicyDocument.namespace == doc.namespace,
                    PolicyDocument.status == "active",
                )
                .values(status="superseded", superseded_by_id=policy_id)
            )

        doc.status = new_status
        await self._db.commit()
        await self._db.refresh(doc)
        return doc
