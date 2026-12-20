import pytest

from agents.base import BaseAgent
from agents.prompts import PromptTemplate
from core.llm import FakeLLM
from core.schemas import Passage

TPL = PromptTemplate.parse("""# name: demo
# version: 1
# vars: question, passages
[system]
Hệ thống.
[user]
$passages

Hỏi: $question
""")


class _Demo(BaseAgent):
    name = "writer"  # dùng tham số của writer trong config

    def run(self, question, passages):
        with self._logged(input={"question": question}, query_id="q") as step:
            prompt, shown = self.fit_and_render(TPL, passages, step.meta, question=question)
            step.output = self.generate(TPL, prompt, step.meta, format={"type": "object"})
        return step.output


def test_params_from_config_and_overrides(cfg):
    a = _Demo(FakeLLM(), cfg=cfg)
    assert a.params == {"temperature": 0.2, "max_tokens": 512, "num_ctx": 4096, "seed": 42}
    b = _Demo(FakeLLM(), cfg=cfg, params={"temperature": 0.7, "top_p": 0.5})
    assert b.params["temperature"] == 0.7 and b.params["top_p"] == 0.5


def test_generate_passes_system_and_records_meta(cfg, logger, logged):
    llm = FakeLLM(responses=["ok"])
    agent = _Demo(llm, logger=logger, cfg=cfg)
    out = agent.run("Hà Nội?", [Passage(id="a", text="Hà Nội là thủ đô.", source="t")])
    assert out == "ok"
    prompt, params = llm.calls[0]
    assert prompt == "[1] Hà Nội là thủ đô.\n\nHỏi: Hà Nội?"
    assert params["system"] == "Hệ thống."
    assert params["format"] == {"type": "object"} and params["seed"] == 42
    rec = logged(logger, "writer", "template", "prompt", "params", "llm", "raw_output", "budget")
    assert rec["meta"]["template"]["name"] == "demo"
    assert rec["meta"]["params"]["format"] == "json_schema"
    assert rec["meta"]["prompt"]["user"] == prompt
    assert agent.last_meta["raw_output"] == "ok"


def test_budget_cuts_passages_to_fit_num_ctx(cfg):
    llm = FakeLLM(responses=["ok"])
    agent = _Demo(llm, cfg=cfg, params={"num_ctx": 1024, "max_tokens": 512})
    ps = [Passage(id=f"p{i}", text="Một câu tiếng Việt khá dài để lấp ngân sách. " * 20, source="t") for i in range(5)]
    agent.run("Hỏi?", ps)
    b = agent.last_meta["budget"]
    assert b["n_passages_in"] == 5 and b["n_passages_shown"] < 5
    assert b["over_budget"] is False
    assert b["prompt_tokens_est"] + 512 <= 1024


def test_llm_error_is_logged_and_reraised(cfg, logger):
    def boom(prompt, params):
        raise RuntimeError("mất kết nối")

    agent = _Demo(FakeLLM(fn=boom), logger=logger, cfg=cfg)
    with pytest.raises(RuntimeError):
        agent.run("x", [])
    (rec,) = logger.read()
    assert rec["error"] == "RuntimeError: mất kết nối"
    assert rec["meta"]["template"]["name"] == "demo"  # meta ghi tới lúc lỗi vẫn được giữ
