"""Agno Agent 工厂：DashScope LLM + 知识库 Toolkit + MySQL 会话。"""

from agno.agent import Agent
from agno.models.dashscope import DashScope
from agno.tools.reasoning import ReasoningTools

from rag_minimal import config
from rag_minimal.db import create_mysql_db
from rag_minimal.tools.knowledge import KnowledgeToolkit


def create_agent() -> Agent:
    return Agent(
        name="RAG 客服",
        id="rag-customer-service",
        model=DashScope(
            id="qwen-flash-2025-07-28",
            api_key=config.DASHSCOPE_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.1,
            timeout=120.0,
            max_retries=3
        ),
        tools=[
            KnowledgeToolkit(),
            ReasoningTools(
                enable_think=True,#是否启用思考
                enable_analyze=True,#是否启用分析
                add_instructions=True,#是否添加提示词
            ),
        ],
        db=create_mysql_db(),#数据库
        add_history_to_context=True,
        num_history_runs=10,#历史轮数
        max_tool_calls_from_history=20,#最大工具调用历史
        reasoning=False,#是否启用推理
        reasoning_min_steps=1,#最小推理步骤
        reasoning_max_steps=5,#最大推理步骤
        markdown=True,#是否启用markdown
        debug_mode = True,#是否启用调试
        debug_level= 2,#调试级别
        tool_call_limit=10,#工具调用限制
        instructions=(
            "你是专业客服助手，语气自然、简洁、友好。"
            "遇到业务事实类问题（网址、密码、操作流程、回复模板等），请先调用 search_knowledge_base 检索，"
            "并仅依据返回内容回答；若无相关内容，请明确告知，不要编造。"
            "寒暄、感谢、告别或与知识库无关的一般问题，不必检索，直接回答。"
            "若用户追问此前对话，请结合上下文中已有的历史消息自然回答，不必检索。"
            "不要向用户提及工具、知识库、系统或记忆等内部说法。"
            "用户询问曾投诉或提到过的对象时，请汇总全部相关项，不要只回答最近一条。"
        ),
    )
