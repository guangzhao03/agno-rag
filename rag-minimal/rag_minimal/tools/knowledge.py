

from __future__ import annotations

import json
from typing import Any

from agno.tools import Toolkit

from rag_minimal.retrieval.milvus import MilvusRetriever


class KnowledgeCore:


    def __init__(self, retriever: MilvusRetriever | None = None) -> None:
        self.retriever = retriever or MilvusRetriever()

    def search(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        hits = self.retriever.search(query, top_k=top_k or 5)
        items = [
            {
                "content": hit["content"],
                "source": hit.get("file_name", ""),
                "score": hit.get("rerank_score", hit.get("score")),
            }
            for hit in hits
        ]
        sources = list(dict.fromkeys(item["source"] for item in items if item["source"]))
        return {"items": items, "sources": sources, "empty": not items}


class KnowledgeToolkit(Toolkit):
   

    def __init__(self, core: KnowledgeCore | None = None, **kwargs: Any) -> None:
        self.core = core or KnowledgeCore()
        super().__init__(
            name="knowledge",
            tools=[self.search_knowledge_base],
            instructions=(
                "业务事实类问题（网址、密码、流程、模板等）请先调用 search_knowledge_base；"
                "寒暄、告别、追问上一轮对话、与知识库无关的问题不必调用。"
                "检索 query 可补全指代与缺失实体，便于向量匹配。"
            ),
            add_instructions=True,
            **kwargs,
        )

    def search_knowledge_base(self, query: str) -> str:
        """Search the Milvus knowledge base for passages relevant to a query.

        Args:
            query: Search query. Expand vague or follow-up questions with missing entities when needed.

        Returns:
            JSON string with shape:
            {"items": [{"content": str, "source": str, "score": float|null}], "sources": [str], "empty": bool}
        """
        result = self.core.search(query)
        return json.dumps(result, ensure_ascii=False)
