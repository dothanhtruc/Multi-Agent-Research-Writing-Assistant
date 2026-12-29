"""Trang Streamlit của demo. Mở bằng `python scripts/run_demo.py`, không chạy trực tiếp file này.

Pipeline chạy ở luồng riêng (app/engine.py). Trang chỉ đọc lại trạng thái mỗi POLL_S giây bằng st.fragment, nên
bấm nút hay tải lại trang giữa chừng không làm hỏng câu đang chạy: id lượt chạy nằm trên URL (?run=...).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app import preflight, render
from app.engine import MAX_QUESTION_CHARS, MODES, Busy, DemoEngine, DemoRun, load_mode_configs
from app.examples import EXAMPLES

POLL_S = 0.5


@st.cache_resource(show_spinner="Đang nạp tài liệu và model, lần đầu mất khoảng nửa phút…")
def get_engine() -> DemoEngine:
    return DemoEngine.load()


def pick_example(question: str) -> None:
    st.session_state["question"] = question


def show_run(engine: DemoEngine, run: DemoRun) -> None:
    @st.fragment(run_every=None if run.done else POLL_S)
    def live() -> None:
        done = run.done  # đọc một lần: các phần bên dưới phải cùng một trạng thái
        res, passages = run.result, run.passages
        st.html(render.stats_html(run))
        left, right = st.columns([1, 1], gap="medium")
        with left:
            st.html("<div class='ma'><h3>Các bước</h3></div>")
            st.html(render.step_cards(run.events, len(passages), running=not done))
        with right:
            if not done:
                st.html(render.waiting_card())
            elif res is None or res.final is None:
                error = run.crash or (res.error if res else None)
                st.html(render.problem_card(preflight.explain_error(error, engine.cfgs[run.mode])))
                st.session_state["ready"] = False
            else:
                st.html(render.answer_card(res))
            if passages:
                st.html("<div class='ma'><h3>Tài liệu tìm được</h3></div>")
                st.html(render.passages_html(
                    passages, res.final.passage_ids if res and res.final else (),
                    res.context.truncated if res and res.context else ()))
        if done and st.session_state.get("polling") == run.id:
            st.session_state["polling"] = None
            st.rerun()  # vẽ lại cả trang: ngừng đọc định kỳ, mở lại nút Hỏi

    if not run.done:
        st.session_state["polling"] = run.id
    st.html(f"<div class='ma'><p class='text'><b>Câu hỏi:</b> {render.esc(run.question)}</p></div>")
    live()


def main() -> None:
    st.set_page_config(page_title="Trợ lý nghiên cứu", page_icon="📚", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    st.title("Trợ lý nghiên cứu", anchor=False)
    st.caption("Hệ thống chỉ trả lời từ kho tài liệu có sẵn (Vietnamese_RAG), và có thể trả lời sai. "
               "Mọi thứ chạy trên máy này, bằng một model 3B.")

    # Chỉ kiểm khi mở trang và sau một lượt lỗi, không kiểm mỗi lần vẽ lại: gọi Ollama qua "localhost" trên Windows
    # có thể mất ~2 s, đủ để ô câu hỏi chưa kịp điền khi người dùng bấm Hỏi.
    problems = [] if st.session_state.get("ready") else preflight.check(load_mode_configs()["fast"])
    if problems:
        st.subheader("Chưa chạy được, cần làm trước:", anchor=False)
        for p in problems:
            st.html(render.problem_card(p))
        st.button("Kiểm tra lại")
        return
    engine = get_engine()
    st.session_state["ready"] = True
    run = engine.get(st.query_params.get("run"))
    if run is not None and "question" not in st.session_state:  # vừa tải lại trang: điền lại câu hỏi và chế độ
        st.session_state["question"], st.session_state["mode"] = run.question, run.mode

    st.write("Câu ví dụ:")
    with st.container(horizontal=True):
        for ex in EXAMPLES:
            st.button(ex.short, key=f"ex-{ex.id}", help=f"{ex.question}\n\nKhi chạy thử: {ex.seen}",
                      on_click=pick_example, args=(ex.question,))
    with st.form("ask", border=False):
        question = st.text_input("Câu hỏi", key="question", max_chars=MAX_QUESTION_CHARS,
                                 placeholder="Nhập câu hỏi, hoặc bấm một câu ví dụ ở trên")
        mode = st.radio("Chế độ", list(MODES), key="mode", horizontal=True,
                        format_func=lambda k: f"{MODES[k].label}: {MODES[k].steps} ({MODES[k].timing})")
        asked = st.form_submit_button("Hỏi", type="primary", disabled=engine.busy)
    if asked:
        try:
            st.query_params["run"] = engine.start(question, mode).id
            st.rerun()  # vẽ lại với nút Hỏi đã khoá
        except (ValueError, Busy) as e:
            st.warning(str(e))

    if run is not None:
        show_run(engine, run)


if __name__ == "__main__":
    main()
