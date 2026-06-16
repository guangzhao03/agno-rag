

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag_minimal.agent import create_agent

if __name__ == "__main__":
    #创建agent
    agent = create_agent()
    #创建会话id
    session_id = str(uuid.uuid4())

    while True:
        user_input = input("你: ").strip()
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if not user_input:
            continue
        agent.print_response(user_input, session_id=session_id, stream=True)
        print()
