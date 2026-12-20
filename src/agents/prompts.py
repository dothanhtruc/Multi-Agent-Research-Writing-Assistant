"""Nạp và render prompt template của agent (src/agents/prompts/<tên>.txt).

Định dạng file:

    # name: writer
    # version: 1
    # vars: question, passages, refusal
    [system]
    ... system prompt, có thể dùng $question ...
    [user]
    ... prompt của người dùng ...

- Header: các dòng "# khoá: giá trị" ở đầu file (name, version, vars bắt buộc).
- Render bằng string.Template của thư viện chuẩn: biến viết $ten hoặc ${ten}, "$$" là ký tự $.
  Dùng $ thay vì {} nên ví dụ JSON trong prompt không phải escape.
- Biến khai báo ở "vars" phải khớp đúng với các biến có trong template (kiểm tra lúc nạp);
  render thiếu hoặc thừa biến đều báo lỗi.
- sha1 tính trên toàn bộ nội dung file: log ghi cả version (tăng tay) lẫn sha1, nên quên tăng
  version vẫn phân biệt được hai bản template.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

_HEADER = re.compile(r"#\s*(\w+)\s*:\s*(.*)")
_SECTION = re.compile(r"\[(system|user)\]")


class TemplateError(ValueError):
    """Template sai định dạng hoặc render sai biến."""


def _identifiers(t: Template) -> set[str]:
    """Tên biến trong template (Template.get_identifiers chỉ có từ Python 3.11)."""
    names: set[str] = set()
    for m in t.pattern.finditer(t.template):
        if m.group("invalid") is not None:
            raise TemplateError(f"ký tự $ không hợp lệ ở vị trí {m.start()} (dùng $$ cho ký tự $)")
        name = m.group("named") or m.group("braced")
        if name:
            names.add(name)
    return names


@dataclass(frozen=True)
class RenderedPrompt:
    system: str
    user: str


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    vars: tuple[str, ...]
    system: str
    user: str
    sha1: str

    @classmethod
    def parse(cls, text: str, source: str = "<string>") -> "PromptTemplate":
        header: dict[str, str] = {}
        sections: dict[str, list[str]] = {}
        current: str | None = None
        for line in text.splitlines():
            stripped = line.strip()
            if current is None:
                m = _HEADER.fullmatch(stripped)
                if m:
                    header[m.group(1).lower()] = m.group(2).strip()
                    continue
                if not stripped:
                    continue
            m = _SECTION.fullmatch(stripped)
            if m:
                current = m.group(1)
                if current in sections:
                    raise TemplateError(f"{source}: mục [{current}] xuất hiện hai lần")
                sections[current] = []
                continue
            if current is None:
                raise TemplateError(f"{source}: dòng nằm ngoài mục [system]/[user]: {line!r}")
            sections[current].append(line)

        for key in ("name", "version", "vars"):
            if not header.get(key):
                raise TemplateError(f"{source}: thiếu header '# {key}: ...'")
        if set(sections) != {"system", "user"}:
            raise TemplateError(f"{source}: cần đủ hai mục [system] và [user], có {sorted(sections)}")

        system = "\n".join(sections["system"]).strip()
        user = "\n".join(sections["user"]).strip()
        declared = tuple(v.strip() for v in header["vars"].split(",") if v.strip())
        used = _identifiers(Template(system)) | _identifiers(Template(user))
        if set(declared) != used:
            raise TemplateError(
                f"{source}: vars khai báo {sorted(declared)} khác biến dùng trong template {sorted(used)}"
            )
        return cls(
            name=header["name"],
            version=header["version"],
            vars=declared,
            system=system,
            user=user,
            sha1=hashlib.sha1(text.encode("utf-8")).hexdigest()[:12],
        )

    @classmethod
    def load(cls, name: str, prompts_dir: Path = PROMPTS_DIR) -> "PromptTemplate":
        path = Path(prompts_dir) / f"{name}.txt"
        tpl = cls.parse(path.read_text(encoding="utf-8"), source=str(path))
        if tpl.name != name:
            raise TemplateError(f"{path}: header name={tpl.name!r} khác tên file {name!r}")
        return tpl

    def render(self, **values: object) -> RenderedPrompt:
        missing = set(self.vars) - set(values)
        extra = set(values) - set(self.vars)
        if missing or extra:
            raise TemplateError(f"template {self.name}: thiếu biến {sorted(missing)}, thừa biến {sorted(extra)}")
        str_values = {k: str(v) for k, v in values.items()}
        return RenderedPrompt(
            system=Template(self.system).substitute(str_values),
            user=Template(self.user).substitute(str_values),
        )

    @property
    def info(self) -> dict[str, str]:
        """Ghi vào log: tên + phiên bản + sha1 nội dung."""
        return {"name": self.name, "version": self.version, "sha1": self.sha1}


@lru_cache(maxsize=None)
def load_template(name: str) -> PromptTemplate:
    """Template trong src/agents/prompts/ (cache theo tên)."""
    return PromptTemplate.load(name)


def available_templates() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))
