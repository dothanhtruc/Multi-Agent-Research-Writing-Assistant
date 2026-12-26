"""Đường dẫn của một bộ eval: "test" (bộ 100 câu chính thức), "val" (bộ nhỏ để chạy thử đường đi) hoặc "dev" (M6a).

- test: bộ câu và bảng kết quả nhỏ commit vào docs/results/; input, run, gói chấm nằm trong outputs/ (gitignore).
- val:  mọi thứ nằm trong outputs/m6/val/, không commit; chỉ để kiểm tra đường đi trước khi chạy test.
- dev:  100 câu từ split val, cùng cấu trúc với test, để so và chọn phương án ở M6b–M6c (mục 11.1). Bộ câu và bảng
        nhỏ commit vào docs/results/m6a_*; input và log ở outputs/m6/dev/, run ở outputs/runs/m6dev-*.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from core.config import PROJECT_ROOT, Config

EVAL_NAMES = ("test", "val", "dev")


@dataclass(frozen=True)
class EvalLayout:
    name: str            # "test" | "val" | "dev"
    split: str           # split của Vietnamese_RAG
    root: Path           # outputs/m6 hoặc outputs/m6/val: log sinh câu trả lời, runs_index.json, khoá chạy
    eval_set: Path       # JSON bộ câu (không có text passages)
    inputs_dir: Path     # JSONL cho run_pipeline.py --input, một file mỗi chế độ ngữ cảnh
    run_prefix: str      # thư mục chạy: outputs/runs/<run_prefix>-<cấu hình>-r<lượt>
    runs_root: Path
    grading_dir: Path    # gói chấm, mapping, điểm nhập lại
    report_dir: Path     # bảng tổng hợp
    report_prefix: str   # tiền tố tên file bảng

    def input_file(self, mode: str) -> Path:
        return self.inputs_dir / f"{mode}.jsonl"

    def run_dir(self, run: str, rep: int) -> Path:
        return self.runs_root / self.run_name(run, rep)

    def run_name(self, run: str, rep: int) -> str:
        return f"{self.run_prefix}-{run}-r{rep}"


def layout(name: str, cfg: Config) -> EvalLayout:
    if name not in EVAL_NAMES:
        raise ValueError(f"bộ eval phải thuộc {EVAL_NAMES}, nhận {name!r}")
    outputs = cfg.paths.outputs
    runs_root = outputs / "runs"
    if name == "test":
        return EvalLayout(
            name="test", split="test", root=outputs / "m6",
            eval_set=PROJECT_ROOT / "docs" / "results" / "m6_eval_set.json",
            inputs_dir=outputs / "m6" / "inputs", run_prefix="m6", runs_root=runs_root,
            grading_dir=outputs / "m6" / "grading",
            report_dir=PROJECT_ROOT / "docs" / "results", report_prefix="m6_",
        )
    if name == "dev":
        root = outputs / "m6" / "dev"
        return EvalLayout(
            name="dev", split="val", root=root, eval_set=PROJECT_ROOT / "docs" / "results" / "m6a_dev_set.json",
            inputs_dir=root / "inputs", run_prefix="m6dev", runs_root=runs_root, grading_dir=root / "grading",
            report_dir=PROJECT_ROOT / "docs" / "results", report_prefix="m6a_",
        )
    root = outputs / "m6" / "val"
    return EvalLayout(
        name="val", split="val", root=root, eval_set=root / "eval_set.json", inputs_dir=root / "inputs",
        run_prefix="m6val", runs_root=runs_root, grading_dir=root / "grading",
        report_dir=root / "report", report_prefix="m6val_",
    )
