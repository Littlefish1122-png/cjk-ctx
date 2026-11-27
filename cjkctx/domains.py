"""领域词表包：JSON 定义、发现与校验（零第三方依赖）。

包内 cjkctx/data/domains/*.json 随 wheel 一起分发；用户可用环境变量
CJKCTX_DOMAIN_DIR 指向自己的目录（多个目录用 os.pathsep 分隔），同名 id
覆盖内置包——这样社区 PR 的草稿包可以本地验证而不必改源码。

每个包的 patterns 是「实体类型 -> 正则表达式」，最终合并成一个带命名组的
正则；同名实体类型在多个包中出现时按加载顺序合并为 alternation。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

SCHEMA = 1
_PACK_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_KIND = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
_NESTED_QUANT = re.compile(r"\([^()]*[+*][^()]*\)[+*{]")
_FORBIDDEN = ("(?P<", "(?<", r"\g<", "(?P=")
_MAX_PATTERN_CHARS = 800
_MAX_PATTERNS = 64


@dataclass(frozen=True)
class DomainPack:
    schema: int
    id: str
    title: str
    description: str
    patterns: dict[str, str]
    source: str = "<memory>"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def builtin_domain_dir() -> Path:
    try:
        from importlib.resources import files
        return files("cjkctx").joinpath("data", "domains")  # type: ignore[return-value]
    except Exception:
        return Path(__file__).parent / "data" / "domains"


def domain_dirs() -> list[Path]:
    """内置目录 + 用户覆盖目录（后者优先）。"""
    dirs = [builtin_domain_dir()]
    extra = os.environ.get("CJKCTX_DOMAIN_DIR", "")
    dirs.extend(Path(p).expanduser() for p in extra.split(os.pathsep) if p.strip())
    return dirs


def discover() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in domain_dirs():
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            found[p.stem] = p  # 后加载的用户目录覆盖内置同 id
    return found


def validate_pack(raw: Any, source: str = "<memory>") -> DomainPack:
    if not isinstance(raw, dict):
        raise ValueError("词表包根节点必须是 JSON 对象")
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"schema 必须为 {SCHEMA}，当前为 {raw.get('schema')!r}")
    pid = raw.get("id")
    if not isinstance(pid, str) or not _PACK_ID.fullmatch(pid):
        raise ValueError(f"id 非法：{pid!r}（需 ^[a-z0-9][a-z0-9_-]{{0,31}}$）")
    title, desc = raw.get("title"), raw.get("description")
    if not isinstance(title, str) or not 1 <= len(title) <= 80:
        raise ValueError("title 必须是 1~80 字符的字符串")
    if not isinstance(desc, str) or len(desc) > 500:
        raise ValueError("description 必须是 <=500 字符的字符串")
    patterns = raw.get("patterns")
    if not isinstance(patterns, dict) or not 1 <= len(patterns) <= _MAX_PATTERNS:
        raise ValueError(f"patterns 必须是 1~{_MAX_PATTERNS} 个条目的对象")
    for kind, pat in patterns.items():
        if not _KIND.fullmatch(kind):
            raise ValueError(f"实体类型非法：{kind!r}")
        if not isinstance(pat, str) or not pat.strip():
            raise ValueError(f"{kind} 的正则不能为空")
        if len(pat) > _MAX_PATTERN_CHARS:
            raise ValueError(f"{kind} 的正则超过 {_MAX_PATTERN_CHARS} 字符")
        if any(token in pat for token in _FORBIDDEN):
            raise ValueError(f"{kind} 不得使用命名组或反向引用（会与合并器冲突）")
        if _NESTED_QUANT.search(pat):
            raise ValueError(f"{kind} 疑似嵌套量词，可能导致灾难性回溯")
        try:
            re.compile(f"(?P<{kind}>{pat})")
        except re.error as exc:
            raise ValueError(f"{kind} 正则无法编译：{exc}") from exc
    return DomainPack(SCHEMA, pid, title, desc, dict(patterns), source)


def load_pack(name: str) -> DomainPack:
    path = discover().get(name)
    if path is None:
        raise ValueError(f"未知词表包 {name!r}；可用：{', '.join(sorted(discover()))}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"读取 {path} 失败：{exc}") from exc
    return validate_pack(raw, str(path))


def validate_all() -> list[dict[str, Any]]:
    result = []
    for name, path in sorted(discover().items()):
        try:
            pack = load_pack(name)
            result.append({"id": name, "source": str(path), "ok": True,
                           "entities": len(pack.patterns)})
        except ValueError as exc:
            result.append({"id": name, "source": str(path), "ok": False, "error": str(exc)})
    return result


def parse_domain_list(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = value.split(",")
    else:
        items = []
        for v in value:
            items.extend(str(v).split(","))
    out: list[str] = []
    for item in items:
        name = item.strip()
        if name and name not in out:
            out.append(name)
    for name in out:
        if name not in discover():
            raise ValueError(f"未知词表包 {name!r}；可用：{', '.join(sorted(discover()))}")
    return out


def merge_patterns(names: Iterable[str], include_base: bool = True) -> dict[str, str]:
    """合并多个包的实体正则；领域包优先匹配，general 作为兜底基线。

    顺序会影响重叠实体的归属：正则交替从左到右匹配，领域包放前面可以避免
    基线里的宽泛 Person 规则吞掉「紫微曰」这类领域实体。
    """
    ids = list(dict.fromkeys(parse_domain_list(names)))
    if include_base and "general" not in ids:
        ids.append("general")
    merged: dict[str, list[str]] = {}
    for name in ids:
        for kind, pat in load_pack(name).patterns.items():
            bucket = merged.setdefault(kind, [])
            if pat not in bucket:
                bucket.append(pat)
    return {k: p[0] if len(p) == 1 else "(?:" + "|".join(p) + ")" for k, p in merged.items()}


def compile_combined(patterns: dict[str, str]) -> re.Pattern[str]:
    if not patterns:
        raise ValueError("没有可用的实体模式")
    combined = re.compile("|".join(f"(?P<{k}>{v})" for k, v in patterns.items()))
    if set(combined.groupindex) != set(patterns):
        raise ValueError("合并后命名组不一致")
    return combined
