"""AgentOS 入口：python agentos.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agno.os import AgentOS

from rag_minimal.agent import create_agent

agent = create_agent()
agent_os = AgentOS(
    id="rag-customer-service-os",
    name="RAG 客服系统",
    agents=[agent],
    db=agent.db,
)
app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(app=app, host="localhost", port=7777)
