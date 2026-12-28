"""Ma trận cấu hình của M6 (docs/design-decisions.md mục 10). Mọi cấu hình là config mặc định + --set, không sửa
configs/default.yaml.

Model (mục 9.8):
- D = qwen2.5:3b-instruct-q4_K_M   model chính (config mặc định, ai cũng `ollama pull` được)
- L = qwen2.5-3b-llamacpp:q4_K_M   bản gốc qua cùng quy trình GGUF với F → mốc "trước fine-tune"
- F = qwen2.5-3b-vialpaca:q4_K_M   bản fine-tune LoRA trên vi-alpaca (M5)

Chế độ ngữ cảnh: retrieved = Planner + retriever thật (đúng như hệ thống chạy thật); given = ngữ cảnh cho sẵn của
bộ eval (tách lỗi truy xuất khỏi lỗi sinh); closedbook = không tài liệu (eval/closedbook.py).

P1 chạy 2 lượt (đo độ dao động giữa các lượt), P2 và P3 chạy 1 lượt.

M6B_RUNS là các phương án của M6b (mục 11.2), tách khỏi RUNS: chỉ chạy khi gọi đúng tên bằng --runs, không chạy được
trên test (dev_only), và không xuất hiện trong bảng M6/M6a. M6C_RUNS (mục 11.3) cũng vậy: ba model, cùng cấu hình M6b.
- R = qwen2.5-3b-ragsft:q4_K_M      bản fine-tune LoRA trên dữ liệu dạng RAG (M6c)
- R2 = qwen2.5-3b-ragsft2:q4_K_M    như R, dữ liệu bản 2 (mục 11.4)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml

MODEL_D = "qwen2.5:3b-instruct-q4_K_M"
MODEL_L = "qwen2.5-3b-llamacpp:q4_K_M"
MODEL_F = "qwen2.5-3b-vialpaca:q4_K_M"
MODEL_R = "qwen2.5-3b-ragsft:q4_K_M"
MODEL_R2 = "qwen2.5-3b-ragsft2:q4_K_M"
MODEL_LABELS = {MODEL_D: "D (gốc, Ollama)", MODEL_L: "L (gốc, llama.cpp)", MODEL_F: "F (fine-tune)",
                MODEL_R: "R (fine-tune RAG)", MODEL_R2: "R2 (fine-tune RAG, dữ liệu bản 2)"}


@dataclass(frozen=True)
class RunSpec:
    name: str
    priority: int
    model: str
    mode: str                                   # given | retrieved | closedbook
    overrides: dict[str, Any] = field(default_factory=dict)
    reps: int = 1
    description: str = ""
    dev_only: bool = False                      # chỉ dùng để chọn phương án: cấm chạy trên bộ test

    def set_args(self) -> list[str]:
        """Danh sách KHOÁ=GIÁ_TRỊ cho --set (model luôn ghi rõ, kể cả khi trùng config mặc định)."""
        items = {"llm.model": self.model, **self.overrides}
        return [f"{k}={_yaml_scalar(v)}" for k, v in items.items()]


def _yaml_scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def parse_set(items: list[str] | None) -> dict[str, Any]:
    """["pipeline.max_rounds=0"] → {"pipeline": {"max_rounds": 0}} (giá trị đọc bằng YAML), như run_pipeline.py."""
    out: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set cần dạng khoá.con=giá_trị, nhận {item!r}")
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


NO_PIPELINE = {"pipeline.use_planner": False, "pipeline.max_rounds": 0}

RUNS: tuple[RunSpec, ...] = (
    # ---- P1: câu hỏi chính (2 lượt)
    RunSpec("full", 1, MODEL_D, "retrieved", reps=2,
            description="hệ thống đầy đủ: Planner → Retriever → Writer → Critic ⇄ Editor"),
    RunSpec("rag1", 1, MODEL_D, "retrieved", dict(NO_PIPELINE), reps=2,
            description="không pipeline: truy xuất bằng câu hỏi gốc + Writer (RAG một bước)"),
    RunSpec("full-given", 1, MODEL_D, "given", reps=2,
            description="hệ thống đầy đủ, ngữ cảnh cho sẵn (Writer → Critic ⇄ Editor)"),
    RunSpec("rag1-given", 1, MODEL_D, "given", {"pipeline.max_rounds": 0}, reps=2,
            description="không pipeline, ngữ cảnh cho sẵn: chỉ Writer"),
    RunSpec("base-given", 1, MODEL_L, "given", reps=2,
            description="trước fine-tune (L), hệ thống đầy đủ, ngữ cảnh cho sẵn"),
    RunSpec("ft-given", 1, MODEL_F, "given", reps=2,
            description="sau fine-tune (F), hệ thống đầy đủ, ngữ cảnh cho sẵn"),
    # ---- P2: ablation (1 lượt)
    RunSpec("base", 2, MODEL_L, "retrieved", description="trước fine-tune (L), hệ thống đầy đủ, retriever thật"),
    RunSpec("ft", 2, MODEL_F, "retrieved", description="sau fine-tune (F), hệ thống đầy đủ, retriever thật"),
    RunSpec("noplanner", 2, MODEL_D, "retrieved", {"pipeline.use_planner": False},
            description="bỏ Planner, giữ vòng Critic–Editor"),
    RunSpec("rounds1-given", 2, MODEL_D, "given", {"pipeline.max_rounds": 1}, description="tối đa 1 vòng Critic–Editor"),
    RunSpec("rounds3-given", 2, MODEL_D, "given", {"pipeline.max_rounds": 3}, description="tối đa 3 vòng Critic–Editor"),
    RunSpec("gate-given", 2, MODEL_D, "given", {"pipeline.answerability_check": True},
            description="bật cổng 'trả lời được không' (mục 8.12)"),
    # ---- P3: không tài liệu
    RunSpec("closedbook", 3, MODEL_D, "closedbook",
            description="không tài liệu: model trả lời bằng kiến thức của nó (chỉ nhóm chống nhiễu và tích hợp)"),
)

# ---------------------------------------------------------------- M6b (docs mục 11.2)

M6B_LONG_OUTPUT = {"agents.writer.max_tokens": 768}  # prompt bỏ mức 150 từ
M6B_TOP8 = {"retriever.top_k": 8, "agents.max_passage_tokens": 2400}


def _variant(name: str, description: str, overrides: dict[str, Any], modes: tuple[str, ...] = ("retrieved", "given"),
             ) -> list[RunSpec]:
    """Một phương án = tối đa hai run: <tên> (retrieved) và <tên>-given."""
    return [RunSpec(name if m == "retrieved" else f"{name}-given", 4, MODEL_D, m, {**NO_PIPELINE, **overrides},
                    description=description, dev_only=True) for m in modes]


M6B_RUNS: tuple[RunSpec, ...] = (
    *_variant("v0", "mốc: chỉ Writer, prompt v4 (như rag1), chạy lại cùng đợt", {}),
    *_variant("v1", "writer_v5: trả lời đủ ý, bỏ mức 150 từ",
              {"agents.writer.template": "writer_v5", **M6B_LONG_OUTPUT}),
    *_variant("v2", "writer_v6: kiểm đúng đối tượng, từ chối đúng câu cố định",
              {"agents.writer.template": "writer_v6"}),
    *_variant("v3", "writer_v7: v1 + v2", {"agents.writer.template": "writer_v7", **M6B_LONG_OUTPUT}),
    *_variant("v4", "writer_v8: v3 + hai ví dụ mẫu từ train",
              {"agents.writer.template": "writer_v8", **M6B_LONG_OUTPUT}),
    # V1–V4 đều bị loại (chống nhiễu giảm quá 3 điểm) nên các bước sau dùng prompt gốc
    *_variant("v5", "v0 + truy xuất 8 đoạn, ngân sách passages 2400 token", M6B_TOP8, modes=("retrieved",)),
    # V5 không đạt tiêu chí → V6 nối tiếp v0
    *_variant("v6", "v0 + Planner (truy vấn con)", {"pipeline.use_planner": True}, modes=("retrieved",)),
    # V6 không đạt tiêu chí → V7 nối tiếp v0
    *_variant("v7", "v0 + vòng Critic–Editor (tối đa 2), Editor 768 token",
              {"pipeline.max_rounds": 2, "agents.editor.max_tokens": 768}),
)
# Các bước cấu hình sau khi chọn prompt: (phương án, cấu hình đang giữ để so, có phải bước vòng Critic–Editor).
# Điền sau khi có kết quả V1–V4, vì mỗi bước nối tiếp phương án thắng ở bước trước.
M6B_STEPS: tuple[tuple[str, str, bool], ...] = (("v5", "v0", False), ("v6", "v0", False), ("v7", "v0", True))

# ---------------------------------------------------------------- M6c (docs mục 11.3)

# Cấu hình M6b (configs/m6b.yaml = v0: chỉ Writer, prompt gốc), chỉ đổi model. L là mốc, F để tham khảo; R2 thêm sau khi R trượt tiêu chí.
M6C_RUNS: tuple[RunSpec, ...] = tuple(
    RunSpec(name if m == "retrieved" else f"{name}-given", 5, model, m, dict(NO_PIPELINE), description=desc, dev_only=True)
    for name, model, desc in (("w-base", MODEL_L, "trước fine-tune (L), chỉ Writer"),
                              ("w-rag", MODEL_R, "sau fine-tune trên dữ liệu dạng RAG (R), chỉ Writer"),
                              ("w-rag2", MODEL_R2, "sau fine-tune trên dữ liệu dạng RAG bản 2 (R2), chỉ Writer"),
                              ("w-ft", MODEL_F, "sau fine-tune trên vi-alpaca (F), chỉ Writer"))
    for m in ("given", "retrieved"))
RUN_BY_NAME = {r.name: r for r in (*RUNS, *M6B_RUNS, *M6C_RUNS)}

# Các cặp so sánh chính (bootstrap ghép cặp trong báo cáo): (hệ thống, mốc so sánh, ý nghĩa)
COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("full", "rag1", "pipeline vs không pipeline (retriever thật)"),
    ("full-given", "rag1-given", "pipeline vs không pipeline (ngữ cảnh cho sẵn)"),
    ("ft-given", "base-given", "sau vs trước fine-tune (ngữ cảnh cho sẵn)"),
    ("ft", "base", "sau vs trước fine-tune (retriever thật)"),
    ("full", "noplanner", "có vs không Planner"),
    ("full-given", "rounds1-given", "2 vòng vs 1 vòng Critic–Editor"),
    ("rounds3-given", "full-given", "3 vòng vs 2 vòng Critic–Editor"),
    ("gate-given", "full-given", "có vs không cổng trả lời được"),
    ("full", "closedbook", "có tài liệu vs không tài liệu"),
)


def select_runs(priorities: list[int] | None = None, names: list[str] | None = None) -> list[RunSpec]:
    """Không nêu tên → ma trận M6 (RUNS). Phương án M6b, M6c chỉ chạy khi gọi đúng tên."""
    unknown = sorted(set(names or []) - set(RUN_BY_NAME))
    if unknown:
        raise ValueError(f"không có cấu hình {unknown}; có: {list(RUN_BY_NAME)}")
    pool = RUN_BY_NAME.values() if names else RUNS
    return [r for r in pool if (not priorities or r.priority in priorities) and (not names or r.name in names)]


def models_needed(runs: list[RunSpec]) -> list[str]:
    return sorted({r.model for r in runs})
