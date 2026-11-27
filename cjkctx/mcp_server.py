"""零依赖 MCP stdio server：把压缩/图谱能力暴露给 Claude、WorkBuddy、Cursor 等。

仅用标准库实现 JSON-RPC 2.0 + tools/list + tools/call，可直接作为参考骨架。
生产环境建议换成官方 mcp SDK 以获得更完整的协议支持。

开箱即用：启动时自动加载包内默认词表（305 个 1-token 码字，从 8 部真实古籍学习）。
可用环境变量 CJKCTX_TABLE 指向自己的词表 JSON 覆盖；CJKCTX_TABLE_DIR 让 table_id
跨进程持久化（默认仅内存，重启后失效）。

领域词表：CJKCTX_DOMAIN=mingli,history 预选；CJKCTX_DOMAIN_DIR 指向本地词表目录；
CJKCTX_DOMAIN_NO_BASE=1 只使用指定包、不加载 general 基线。
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .codec import ReversibleCodec, CodecTable, default_table_path, load_default_table
from .domains import discover, domain_dirs, load_pack, parse_domain_list
from .graph import DomainGraph

_default_table_path = default_table_path  # 兼容旧的内部引用


def _load_codec() -> ReversibleCodec:
    path = os.environ.get("CJKCTX_TABLE")
    table = CodecTable.load(path) if path else load_default_table()
    codec = ReversibleCodec(symbols=table.code_symbols())
    codec._phrases = table.phrases  # 预置词表，无需 fit
    return codec


codec = _load_codec()
_INCLUDE_BASE = os.environ.get("CJKCTX_DOMAIN_NO_BASE", "").strip() not in ("1", "true", "yes")
_DEFAULT_DOMAINS = parse_domain_list(os.environ.get("CJKCTX_DOMAIN", ""))
GRAPHS: dict[tuple[str, ...], DomainGraph] = {}


def _graph_for(domains: list[str] | tuple[str, ...] | None = None) -> DomainGraph:
    ids = list(parse_domain_list(domains)) if domains else list(_DEFAULT_DOMAINS)
    key = tuple(ids + (["general"] if _INCLUDE_BASE and "general" not in ids else []))
    if key not in GRAPHS:
        GRAPHS[key] = DomainGraph(":memory:", domains=ids, include_base=_INCLUDE_BASE)
    return GRAPHS[key]


graph = _graph_for()
TABLES: dict[str, CodecTable] = {}
_TABLE_DIR = os.environ.get("CJKCTX_TABLE_DIR")
_start = 1
if _TABLE_DIR:
    Path(_TABLE_DIR).mkdir(parents=True, exist_ok=True)
    for p in Path(_TABLE_DIR).glob("*.json"):
        TABLES[p.stem] = CodecTable.load(p)
        if p.stem.startswith("t") and p.stem[1:].isdigit():
            _start = max(_start, int(p.stem[1:]) + 1)
_TABLE_IDS = itertools.count(_start)


def _save_table(key: str, table: CodecTable) -> None:
    TABLES[key] = table
    if _TABLE_DIR:
        table.save(Path(_TABLE_DIR) / f"{key}.json")


def tool_compress(text: str) -> dict:
    code, table = codec.encode(text)
    key = f"t{next(_TABLE_IDS)}"
    _save_table(key, table)
    return {"code": code, "table_id": key, "stats": ReversibleCodec.stats(text, code)}


def tool_decompress(code: str, table_id: str) -> dict:
    if table_id not in TABLES:
        return {"error": f"unknown table_id: {table_id}"}
    return {"text": ReversibleCodec.decode(code, TABLES[table_id])}


def tool_index(title: str, content: str, domains: list[str] | None = None) -> dict:
    g = _graph_for(domains)
    doc_id = g.add_doc(title, content)
    return {"doc_id": doc_id, "stats": g.stats()}


def tool_query(keyword: str, limit: int = 5, domains: list[str] | None = None) -> dict:
    return _graph_for(domains).query(keyword, limit)


def tool_domains() -> dict:
    return {
        "available": [
            {"id": p.id, "title": p.title, "description": p.description,
             "entities": len(p.patterns), "source": p.source}
            for p in (load_pack(name) for name in sorted(discover()))
        ],
        "active": list(graph.domain_packs),
        "dirs": [str(d) for d in domain_dirs()],
    }


TOOLS = {
    "cjk_compress": {
        "description": "可逆压缩中文文本（默认 1-token 码字），返回压缩串与还原所需 table_id",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        "fn": lambda a: tool_compress(a["text"]),
    },
    "cjk_decompress": {
        "description": "用 table_id 将压缩串无损还原为原文",
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string"}, "table_id": {"type": "string"}},
            "required": ["code", "table_id"],
        },
        "fn": lambda a: tool_decompress(a["code"], a["table_id"]),
    },
    "cjk_index": {
        "description": "把一篇文档写入领域知识图谱（可选 domains 选择词表包，自动抽取实体与共现边）",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"},
                "domains": {"type": "array", "items": {"type": "string"},
                            "description": "词表包 id；省略则用服务器默认配置"},
            },
            "required": ["title", "content"],
        },
        "fn": lambda a: tool_index(a["title"], a["content"], a.get("domains")),
    },
    "cjk_query": {
        "description": "按关键词查询知识图谱子图与原文片段（domains 需与建库时一致）",
        "inputSchema": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
                "domains": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["keyword"],
        },
        "fn": lambda a: tool_query(a["keyword"], int(a.get("limit", 5)), a.get("domains")),
    },
    "cjk_stats": {
        "description": "查看图谱规模、词表与当前领域包配置",
        "inputSchema": {"type": "object", "properties": {}},
        "fn": lambda a: {**graph.stats(), "codec_phrases": len(codec._phrases),
                         "codec_symbols": len(codec.symbols or []), "tables": len(TABLES),
                         "graphs": len(GRAPHS)},
    },
    "cjk_domains": {
        "description": "列出可用的领域词表包、当前激活的包与搜索目录",
        "inputSchema": {"type": "object", "properties": {}},
        "fn": lambda a: tool_domains(),
    },
}


def handle(msg: dict[str, Any]) -> dict[str, Any]:
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        return {
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cjk-ctx", "version": __version__},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "tools": [
                    {"name": name, "description": t["description"], "inputSchema": t["inputSchema"]}
                    for name, t in TOOLS.items()
                ]
            },
        }
    if method == "tools/call":
        name = msg["params"]["name"]
        args = msg["params"].get("arguments", {})
        if name not in TOOLS:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "unknown tool"}}
        try:
            result = TOOLS[name]["fn"](args)
            return {
                "jsonrpc": "2.0", "id": mid,
                "result": {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]},
            }
        except Exception as exc:  # noqa: BLE001 - 服务器需把错误回传而非崩溃
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": str(exc)}}
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" not in msg:  # notification，无需回复
            continue
        sys.stdout.write(json.dumps(handle(msg), ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
