"""Milvus 向量检索：DashScope Embedding + pymilvus 直连 + Rerank 精排。"""

from __future__ import annotations

from typing import Any

from agno.knowledge.embedder.openai import OpenAIEmbedder
from pymilvus import MilvusClient

from rag_minimal import config
from rag_minimal.retrieval.reranker import DashScopeReranker


class MilvusRetriever:
    def __init__(self) -> None:
        self.embedder = OpenAIEmbedder(
            id="text-embedding-v4",
            dimensions=2048,
            api_key=config.DASHSCOPE_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            client_params={"timeout": 120.0, "max_retries": 3},
        )
        self.client = MilvusClient(
            uri="http://121.37.229.249:19530",
            db_name="rag",
        )
        self.reranker = DashScopeReranker()
        self.client.use_database("rag")

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        vector = self.embedder.get_embedding(query)
        results = self.client.search(
            collection_name="zhishikuceshifuzifenduan_20251030103505",
            data=[vector],
            anns_field="embedding",
            limit=10,
            output_fields=["content", "file_name", "pc_type"],
            search_params={"metric_type": "COSINE", "params": {"nprobe": 16}},
        )
        #创建存放粗排的list
        hits: list[dict[str, Any]] = []
        #遍历结果将内容、文件名、类型、分数添加到hits中
        for hit in results[0]:
            entity = hit.get("entity", {})
            hits.append(
                {
                    "content": entity.get("content", "").strip(),
                    "file_name": entity.get("file_name", ""),
                    "pc_type": entity.get("pc_type", ""),
                    "score": hit.get("distance"),
                }
            )
        #精排数量
        final_k =  3
        #精排筛选
        rerank_results = self.reranker.rerank(
            query, [h["content"] for h in hits], top_n=final_k
        )
        #精排结果
        reranked: list[dict[str, Any]] = []
        for item in rerank_results:
            idx = item.get("index", 0)
            hit = hits[idx].copy()
            hit["rerank_score"] = float(item.get("relevance_score", 0))
            reranked.append(hit)

        return reranked or hits[:final_k]
