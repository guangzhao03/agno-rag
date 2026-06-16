
from __future__ import annotations

from typing import Any

from openai import OpenAI

from rag_minimal import config


class DashScopeReranker:
    def __init__(self) -> None:
        #初始化精排reranker客户端
        self._client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-api/v1",
            timeout=120.0,
            max_retries=3
        )

    #定义精排reranker的方法
    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[dict[str, Any]]:
        data = self._client.post(
            "/reranks",
            body={
                "model": "qwen3-rerank",
                "query": query[:4096],
                "documents": [doc[:4096] for doc in documents],
                "top_n": top_n or 3,
                "instruct": (
                    "Given a web search query, retrieve relevant passages that answer the query."
                ),
            },
            cast_to=object,#转换为对象
        )
        return data.get("results") or data.get("output", {}).get("results", [])#返回精排结果
