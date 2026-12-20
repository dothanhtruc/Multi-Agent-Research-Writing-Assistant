import pytest

from agents.prompts import PromptTemplate, TemplateError, available_templates, load_template

GOOD = """# name: demo
# version: 2
# vars: question, passages
[system]
Bạn là trợ lý. Ví dụ JSON: {"a": [1]} và ký tự $$ giữ nguyên.
[user]
Tài liệu:
$passages

Câu hỏi: ${question}
"""


def test_parse_and_render():
    t = PromptTemplate.parse(GOOD)
    assert (t.name, t.version, t.vars) == ("demo", "2", ("question", "passages"))
    r = t.render(question="Hà Nội ở đâu?", passages="[1] abc")
    assert r.system == 'Bạn là trợ lý. Ví dụ JSON: {"a": [1]} và ký tự $ giữ nguyên.'
    assert r.user == "Tài liệu:\n[1] abc\n\nCâu hỏi: Hà Nội ở đâu?"
    assert t.info == {"name": "demo", "version": "2", "sha1": t.sha1}
    assert len(t.sha1) == 12


def test_value_with_dollar_not_reinterpreted():
    t = PromptTemplate.parse(GOOD)
    assert "$passages" in t.render(question="x", passages="$passages").user


def test_sha1_changes_with_content():
    assert PromptTemplate.parse(GOOD).sha1 != PromptTemplate.parse(GOOD + "thêm\n").sha1


def test_render_missing_or_extra_var():
    t = PromptTemplate.parse(GOOD)
    with pytest.raises(TemplateError, match="thiếu"):
        t.render(question="x")
    with pytest.raises(TemplateError, match="thừa"):
        t.render(question="x", passages="y", foo="z")


@pytest.mark.parametrize(
    "text, msg",
    [
        (GOOD.replace("# version: 2\n", ""), "version"),
        (GOOD.replace("[user]\n", ""), r"\[system\] và \[user\]"),
        (GOOD.replace("# vars: question, passages", "# vars: question"), "vars khai báo"),
        (GOOD.replace("Câu hỏi", "Giá $5"), r"\$"),
        ("# name: x\n# version: 1\n# vars: a\nlạc chỗ\n[system]\n$a\n[user]\nb", "ngoài mục"),
    ],
)
def test_parse_errors(text, msg):
    with pytest.raises(TemplateError, match=msg):
        PromptTemplate.parse(text)


def test_load_checks_name_matches_file(tmp_path):
    (tmp_path / "other.txt").write_text(GOOD, encoding="utf-8")
    with pytest.raises(TemplateError, match="khác tên file"):
        PromptTemplate.load("other", tmp_path)
    (tmp_path / "demo.txt").write_text(GOOD, encoding="utf-8")
    assert PromptTemplate.load("demo", tmp_path).name == "demo"


@pytest.mark.parametrize("name", available_templates())
def test_shipped_templates_load_and_render(name):
    """Mọi template trong src/agents/prompts/ nạp được và render đủ biến, không còn $ thừa."""
    t = load_template(name)
    r = t.render(**{v: f"<{v}>" for v in t.vars})
    assert r.system and r.user
    for v in t.vars:
        assert f"<{v}>" in r.system + r.user
    assert "$" not in (r.system + r.user).replace("<", "").replace(">", "")
