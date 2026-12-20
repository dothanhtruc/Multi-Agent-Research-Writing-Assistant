"""M3 — Agents: Planner, Writer, Critic, Editor (mỗi agent chạy độc lập, một input → một output).

    from agents import Planner, Writer, Critic, Editor
    planner = Planner(llm, logger)          # llm = core.get_llm(cfg), logger = core.AgentLogger(...)
    plan = planner.run(query)               # Query → Plan
    draft = Writer(llm, logger).run(query, passages)                    # → Draft (round 0)
    critique = Critic(llm, logger).run(query, passages, draft)          # → Critique
    draft = Editor(llm, logger).run(query, passages, draft, critique)   # → Draft (round + 1)

Writer, Critic và Editor phải nhận cùng một danh sách passages, cùng thứ tự (số trích dẫn [k]).

Prompt template (tiếng Việt) nằm ở src/agents/prompts/*.txt, code chỉ render.
Quy ước trích dẫn [k] và câu từ chối cố định: agents/common.py.
"""

from agents.common import REFUSAL_TEXT, is_refusal, parse_citations
from agents.critic import Critic
from agents.editor import Editor
from agents.planner import Planner
from agents.prompts import PromptTemplate, load_template
from agents.writer import Writer

__all__ = [
    "Planner", "Writer", "Critic", "Editor",
    "REFUSAL_TEXT", "is_refusal", "parse_citations",
    "PromptTemplate", "load_template",
]
