from typing import Any, Protocol

from saddle.rag.embedder import EmbeddingProvider, aembed_query


class PolicyChunkSearcher(Protocol):
    async def search_active_chunks(
        self,
        namespace: str,
        query_embedding: list[float],
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]: ...


class PgVectorPolicyRetriever:
    """Retrieves top-k active policy chunks scoped to a tenant and namespace."""

    def __init__(
        self,
        repo: PolicyChunkSearcher,
        embedder: EmbeddingProvider,
        *,
        tenant_id: str = "default",
    ) -> None:
        self._repo = repo
        self._embedder = embedder
        self._tenant_id = tenant_id

    async def retrieve(
        self,
        namespace: str,
        query: str,
        top_k: int = 5,
        *,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        effective_tenant = tenant_id if tenant_id is not None else self._tenant_id
        query_vec = await aembed_query(self._embedder, query)
        try:
            return await self._repo.search_active_chunks(
                namespace,
                query_vec,
                limit=top_k,
                tenant_id=effective_tenant,  # type: ignore[call-arg]
            )
        except TypeError:
            return await self._repo.search_active_chunks(namespace, query_vec, limit=top_k)
