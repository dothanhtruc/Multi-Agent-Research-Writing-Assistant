"""M6d: tổng kết phần cải thiện từ kết quả đã lưu. Không chạy model, không chấm thêm.

    python scripts/m6d_report.py    # → docs/results/m6d_summary.md, m6d_test_v1_v2.csv, m6d_dev_directions.csv, m6d_dev_vs_test.csv

Đọc các CSV m6_*, m6a_*, m6b_*, m6c_* trong docs/results/ và manifest + results.jsonl của các run test m6-rag1* (để đối
chiếu config) trong outputs/runs/. Định nghĩa từng số: src/eval/m6d.py.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from core.config import DEFAULT_CONFIG_PATH, load_config
from eval import m6d
from eval.auto_report import pct, table
from eval.eval_set import GROUP_LABELS, load_eval_set
from eval.layout import layout
from eval.report import write_csv
from eval.review import FLAGGED_POST_HOC
from pipeline.result import config_fingerprint

VARIANT_TEXT = {
    "V1": "prompt `writer_v5`: trả lời đủ ý", "V2": "prompt `writer_v6`: kiểm đúng đối tượng",
    "V3": "prompt `writer_v7` = V1 + V2", "V4": "prompt `writer_v8` = V3 + 2 ví dụ", "V5": "`top_k` 8, 2400 token",
    "V6": "+ Planner", "V7": "+ Critic–Editor, tối đa 2 vòng", "F": "SFT trên vi-alpaca (M5)",
    "R": "SFT dạng RAG, dữ liệu bản 1", "R2": "SFT dạng RAG, dữ liệu bản 2"}
TEST_REFUSAL_RUNS = (("full", "v1"), ("rag1", "v2"), ("base", "L, hệ thống đầy đủ"), ("full-given", "v1"),
                     ("rag1-given", "v2"), ("base-given", "L, hệ thống đầy đủ"), ("gate-given", "v1 + cổng"))
FIELD_TEXT = {"agents.writer.template": "thiếu `agents.writer.template` (thêm ở M6b, mặc định `writer` là prompt cũ)"}


def ci(lo: float, hi: float) -> str:
    return f"[{pct(lo, True)}; {pct(hi, True)}]"


def scope_label(s: str) -> str:
    return "Tất cả" if s == "all" else GROUP_LABELS.get(s, f"– `{s}`")


def config_section(runs_root: Path, grades: list[dict]) -> list[str]:
    selected = load_config(DEFAULT_CONFIG_PATH.parent / "m6b.yaml")
    want = selected.model_dump(mode="json", exclude={"paths"})
    body = []
    for name in ("m6-rag1-r1", "m6-rag1-r2", "m6-rag1-given-r1", "m6-rag1-given-r2"):
        path = runs_root / name
        if not (path / "manifest.json").exists():
            raise SystemExit(f"thiếu {path}: cần run test đã lưu của M6 để đối chiếu config (không chạy lại)")
        man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        steps: Counter[str] = Counter()
        with open(path / "results.jsonl", encoding="utf-8") as f:
            for line in f:
                steps.update(s["step"] for s in json.loads(line)["steps"])
        diff = "; ".join(FIELD_TEXT.get(k, f"`{k}`: {a} (m6b.yaml: {b})")
                         for k, (a, b) in m6d.config_diff(man["config"], want).items())
        body.append([f"`{name}`", f"`{man['config_sha1']}`", diff, ", ".join(f"{k} {n}" for k, n in steps.items())])
    same = {r: m6d.identical_reps(grades, r) for r in ("rag1", "rag1-given")}
    return ["## 1. v2 = `rag1`", "",
            f"`configs/m6b.yaml` có mã hash `{config_fingerprint(selected)}`. Config trong manifest của các run test:", "",
            *table(["Run", "Mã hash", "Khác `configs/m6b.yaml`", "Bước đã chạy (số lần)"], body, left=4), "",
            "Ở chế độ given, `use_planner` không có tác dụng: không lượt nào có bước `planner`. Hai lượt giống hệt nhau: "
            + ", ".join(f"`{r}` {a}/{n} câu" for r, (a, n) in same.items()) + ".", ""]


def test_section(rows: list[dict], runs_csv: list[dict]) -> list[str]:
    L = ["## 2. Bảng A: v1 và v2 trên test", "",
         "Điểm do chatbot chấm ở M6 (Claude Opus 5.6, effort High). **Chênh lệch = v2 − v1**, ngược dấu với "
         "`m6_comparisons.csv`; `*` = CI 95% không chứa 0. \"Do bản nháp\" = phần chênh lệch đã có ở bản nháp Writer "
         "(runtime, và ngữ cảnh khác do Planner); phần còn lại là tác dụng của việc bỏ Critic–Editor.", ""]
    for mode in m6d.MODES:
        L += [f"### {mode}", ""]
        L += table(["Phạm vi", "n", "v1", "v2", "v2 − v1", "CI 95%", "thắng/thua", "nháp giống", "do bản nháp",
                    "n (bỏ cờ)", "v2 − v1 (bỏ cờ)", "CI 95% (bỏ cờ)"],
                   [[scope_label(r["scope"]), r["n"], pct(r["v1"]), pct(r["v2"]),
                     pct(r["diff"], True) + (" *" if m6d.clear(r) else ""), ci(r["ci_lo"], r["ci_hi"]),
                     f"{r['wins']}/{r['losses']}", f"{r['same_draft']}/{r['n']}", pct(r["draft_diff"], True),
                     r["n_kept"], pct(r["diff_kept"], True), ci(r["ci_lo_kept"], r["ci_hi_kept"])]
                    for r in rows if r["mode"] == mode])
        L += [""]
    cost = {(r["run"], r["rep"]): r for r in runs_csv}
    L += ["### Chi phí", "", "Lượt 2, lúc máy ở trạng thái bình thường (mục 10.9). Lời gọi LLM và token giống nhau ở hai "
          "lượt, còn latency phụ thuộc trạng thái máy.", ""]
    body = []
    for mode, suffix in m6d.MODES.items():
        a, b = cost[(m6d.V1 + suffix, "2")], cost[(m6d.V2 + suffix, "2")]
        f = lambda k: (float(a[k]), float(b[k]))
        body.append([mode, "{:.2f} → {:.2f}".format(*f("llm_calls")), "{:.0f} → {:.0f}".format(*f("prompt_tokens")),
                     "{:.0f} → {:.0f}".format(*f("output_tokens")), "{:.1f} → {:.1f}".format(*f("latency_mean")),
                     "{:.1f}×".format(f("latency_mean")[0] / f("latency_mean")[1])])
    return L + table(["Ngữ cảnh (v1 → v2)", "lời gọi LLM/câu", "token vào", "token ra", "s/câu", "v1 chậm hơn"], body) + [""]


def dev_section(rows: list[dict]) -> list[str]:
    L = ["## 3. Bảng B: mọi hướng cải thiện đã thử trên dev", "",
         "Chỉ số tự động, trung bình given và retrieved (V5, V6 chỉ có retrieved, so với mốc ở retrieved). Mỗi khối có "
         "**mốc riêng**, không so chéo hai khối. \"Từ chối\" là số câu trả lời gộp các chế độ đã chạy, trong ngoặc là của "
         "mốc. Cột \"chống nhiễu + từ chối\" tính thống nhất cho mọi hướng **sau khi có kết quả**: chỉ R2 dùng nó làm tiêu "
         "chí. Thêm cột này vì điểm tích hợp của R bị thổi phồng do chép tài liệu (mục 11.3).", ""]
    for base, title in (("D", "Prompt và cấu hình (M6b), so với D = `v0`"),
                        ("L", "Fine-tune (M5, M6c), so với L = `w-base`")):
        L += [f"### {title}", ""]
        L += table(["Hướng", "Nội dung", "Δ tất cả [CI 95%]", "Δ chống nhiễu", "Δ chống nhiễu + từ chối [CI 95%]",
                    "từ chối đúng", "nhầm: chống nhiễu", "nhầm: tích hợp", "latency"],
                   [[r["variant"], VARIANT_TEXT[r["variant"]], f"{pct(r['gain'], True)} {ci(r['ci_lo'], r['ci_hi'])}",
                     pct(r["noise_diff"], True),
                     f"{pct(r['noise_refusal_gain'], True)} {ci(r['noise_refusal_ci_lo'], r['noise_refusal_ci_hi'])}",
                     *(f"{r[k]}/{r[k + '_n']} ({r[k + '_base']})" for k in ("right_refusals", "wrong_noise",
                                                                            "wrong_integration")),
                     f"{r['latency_ratio']:.2f}×"] for r in rows if r["base"] == base], left=2)
        L += [""]
    L += ["### Tiêu chí", "", "Ba bộ tiêu chí, mỗi bộ duyệt trước khi chạy hoặc train: `src/eval/m6b.py`, `src/eval/m6c.py`.",
          ""]
    L += table(["Hướng", "Bộ tiêu chí", "Kết quả", "Vì sao không đạt"],
               [[r["variant"], r["rule"], "không áp" if r["passed"] == "" else "đạt" if r["passed"] else "**không đạt**",
                 r["reasons"]] for r in rows], left=4)
    n = sum(r["passed"] is True for r in rows)
    judged = sum(r["passed"] != "" for r in rows)
    return L + ["", f"**{n}/{judged} hướng đạt tiêu chí.** Vì vậy v2 dùng prompt gốc và model gốc.", ""]


def direction_section(rows: list[dict]) -> list[str]:
    main = [r for r in rows if r["main"]]
    count = Counter(r["direction"] for r in main)
    both = [r for r in main if r["test_clear"] and r["dev_clear"]]
    one = [r for r in main if r["test_clear"] or r["dev_clear"]]
    same = lambda rs: sum(r["direction"] == "cùng" for r in rs)
    L = ["## 4. Bảng C: dev có báo đúng chiều của test không", "",
         "Test chấm bằng chatbot, dev bằng chỉ số tự động: chỉ so chiều. `*` = CI 95% không chứa 0. Cột \"test, tự động\" "
         "chấm cùng câu trả lời test bằng chỉ số của dev (`m6a_metric_agreement.csv`, không có CI): cột này cũng ngược chiều "
         "với dev thì khác biệt đến từ bộ câu chứ không phải từ thang chấm; ô trống = hai run khác bộ câu nên không trừ được.", ""]

    def body(rs: list[dict]) -> list[list]:
        return [[r["label"], scope_label(r["scope"]), pct(r["test"], True) + (" *" if r["test_clear"] else ""),
                 pct(r["test_auto"], True), pct(r["dev"], True) + (" *" if r["dev_clear"] else ""),
                 "**ngược**" if r["direction"] == "ngược" else r["direction"]] for r in rs]
    head = ["Cặp", "Phạm vi", "test (chatbot)", "test, tự động", "dev", "chiều"]
    L += table(head, body(main), left=2)
    L += ["", f"{len(main)} ô: {count['cùng']} cùng chiều, {count['ngược']} ngược chiều, {count['bằng 0']} ô có một bên bằng 0.",
          f"- CI không chứa 0 ở **cả hai** bộ: {len(both)} ô, {same(both)} cùng chiều.",
          f"- CI không chứa 0 ở ít nhất một bộ: {len(one)} ô, {same(one)} cùng chiều.", "",
          "Hai cặp thêm, không tính vào số trên. L − D không được khai báo trước ở M6; đưa vào vì đã biết là hai bộ câu lệch "
          "nhau (mục 11.1).", ""]
    return L + table(head, body([r for r in rows if not r["main"]]), left=2) + [""]


def refusal_section(grades: list[dict], critic: list[dict]) -> list[str]:
    body = []
    for run, name in TEST_REFUSAL_RUNS:
        c = m6d.refusal_counts(grades, [run])
        body.append([f"`{run}`", name, *("{}/{}".format(*c[g]) for g in ("refusal", *m6d.ANSWERABLE)),
                     *(pct(c[g][0] / c[g][1]) for g in m6d.ANSWERABLE)])
    both = [m6d.refusal_counts(grades, [m6d.V2 + s]) for s in m6d.MODES.values()]
    mean = {g: sum(c[g][0] / c[g][1] for c in both) / len(both) for g in m6d.ANSWERABLE}
    L = ["## 5. Từ chối đúng và từ chối nhầm trên test", "",
         "Lượt 1. Trên dev, D và L (chỉ Writer) không từ chối nhầm câu nào (bảng B). Trên test, v2 từ chối nhầm trung bình hai "
         f"chế độ {pct(mean['noise'])}% ở chống nhiễu và {pct(mean['integration'])}% ở tích hợp, tức model gốc cũng không giữ "
         "được mức \"≤ 5% mỗi nhóm\" đã áp cho R, R2 trên dev. Bảng này chỉ để ghi hạn chế, không dùng để đổi lựa chọn.", ""]
    L += table(["Run", "Cấu hình", "từ chối đúng", "nhầm: chống nhiễu", "nhầm: tích hợp", "% nhầm: chống nhiễu",
                "% nhầm: tích hợp"], body, left=2)
    L += ["", "## 6. Critic–Editor trên dev", "",
          "\"Critic chấp nhận\" = trong số câu chưa đạt điểm tối đa, số câu dừng vì Critic không tìm thấy lỗi. Hai cột cuối so "
          "bản cuối với bản nháp Writer của cùng câu. `v7` là v2 + Critic–Editor (Editor 768 token).", ""]
    return L + table(["Run", "Nhóm", "n", "chưa đạt tối đa", "Critic chấp nhận", "tốt hơn nháp", "kém hơn nháp"],
                     [[f"`{r['run']}`", GROUP_LABELS[r["group"]], r["n"], r["not_full"], r["accepted"], r["better"],
                       r["worse"]] for r in critic], left=2)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    lay = layout("test", cfg)
    res = lay.report_dir
    grades = m6d.read_rows(res / "m6_grades.csv")
    dev = m6d.read_rows(res / "m6a_dev_scores.csv")
    b_rows, c_rows = m6d.read_rows(res / "m6b_dev_scores.csv"), m6d.read_rows(res / "m6c_v2_dev_scores.csv")
    with open(res / "m6a_metric_agreement.csv", encoding="utf-8", newline="") as f:
        auto = {(r["run"], r["scope"]): float(r["auto"]) for r in csv.DictReader(f)}
    with open(res / "m6_runs.csv", encoding="utf-8", newline="") as f:
        runs_csv = list(csv.DictReader(f))

    a = m6d.v1_v2_table(grades, FLAGGED_POST_HOC, cfg.seed)
    b = m6d.dev_table(b_rows, c_rows, cfg.seed)
    c = m6d.direction_table(grades, dev, auto, cfg.seed)
    critic = m6d.critic_table(dev, ("full", "full-given")) + m6d.critic_table(b_rows, ("v7", "v7-given"))
    prints = [load_eval_set(layout(n, cfg).eval_set)[0]["fingerprint"][:16] for n in ("test", "dev")]
    L = ["# M6d — Tổng kết phần cải thiện", "",
         "Sinh bởi `scripts/m6d_report.py` từ kết quả đã lưu của M6–M6c; **không chạy thêm câu nào trên test và không chấm "
         f"thêm**. Bộ test `{prints[0]}…`, bộ dev `{prints[1]}…`. Điểm 0–100. Phân tích: `docs/design-decisions.md` mục 11.5.", "",
         "- **v1**: hệ thống đầy đủ (`full`, `full-given`). **v2**: cấu hình chọn trên dev, RAG một bước với prompt và model "
         "gốc (`configs/m6b.yaml`), chính là `rag1`, `rag1-given` của M6.",
         "- Bộ test đã dùng ở M6 để rút ra các điểm yếu mà M6a–M6c tìm cách sửa, nên không phải dữ liệu chưa từng dùng.",
         "- Điểm test (chatbot) và điểm dev (chỉ số tự động) là hai thang khác nhau, không so số tuyệt đối.", "",
         *config_section(lay.runs_root, grades), *test_section(a, runs_csv), *dev_section(b), *direction_section(c),
         *refusal_section(grades, critic)]
    write_csv(res / "m6d_test_v1_v2.csv", a)
    write_csv(res / "m6d_dev_directions.csv", b)
    write_csv(res / "m6d_dev_vs_test.csv", c)
    (res / "m6d_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
