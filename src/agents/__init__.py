"""M3 — Agents: Planner, Writer, Critic, Editor (mỗi agent chạy độc lập, một input → một output).

    from agents import Planner, Writer, Critic, Editor
    planner = Planner(llm, logger)          # llm = core.get_llm(cfg), logger = core.AgentLogger(...)
    plan = planner.run(query)               # Query → Plan

Prompt template (tiếng Việt) nằm ở src/agents/prompts/*.txt, code chỉ render.
Quy ước trích dẫn [k] và câu từ chối cố định: agents/common.py.
"""

from agents.common import REFUSAL_TEXT, is_refusal, parse_citations
from agents.critic import Critic
from agents.planner import Planner
from agents.prompts import PromptTemplate, load_template
from agents.writer import Writer

__all__ = [
    "Planner", "Writer", "Critic",
    "REFUSAL_TEXT", "is_refusal", "parse_citations",
    "PromptTemplate", "load_template",
]
