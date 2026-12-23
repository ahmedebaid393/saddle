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
    """Retrieves top-k active policy chunks scoped to a namespace."""

    def __init__(self, repo: PolicyChunkSearcher, embedder: EmbeddingProvider) -> None:
        self._repo = repo
        self._embedder = embedder

    async def retrieve(
        self,
        namespace: str,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        query_vec = await aembed_query(self._embedder, query)
        return await self._repo.search_active_chunks(namespace, query_vec, limit=top_k)
