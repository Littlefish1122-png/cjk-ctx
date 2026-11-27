"""轻量领域知识图谱：从中文语料抽取「实体—实体—出处」三元组，SQLite 落地。

为什么不是 Neo4j：MVP 阶段零依赖、单文件可分发，SQLite 足够跑通
「检索子图 -> 还原原文 -> 喂给 agent」这条链路。规模化后可平滑换成图库。
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Iterable

from .domains import (
    compile_combined,
    merge_patterns,
    parse_domain_list,
)

# 向后兼容：旧代码引用 ENTITY_PATTERNS / COMBINED 仍然得到通用基线。
# 真正的实体规则已外置到 cjkctx/data/domains/*.json，可用 CLI `cjk-ctx domains` 查看/校验。
try:
    from .domains import load_pack as _load_pack
    ENTITY_PATTERNS: dict[str, str] = dict(_load_pack("general").patterns)
except Exception:  # 极端情况下（数据文件缺失）保留内联兜底
    ENTITY_PATTERNS = {
        "book": r"《([^》]{1,20})》",
        "Person": r"([\u4e00-\u9fff]{2,4})(?:曰|云|谓)",
        "Ganzhi": r"([甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥])",
        "Star": r"(紫微|太乙|太阳|太阴|贪狼|巨门|禄存|文曲|文昌|廉贞|武曲|破军|七杀)",
        "Dynasty": r"(唐|宋|元|明|清|汉|周|秦|魏|晋|隋)",
        "Term": r"(三命|五行|阴阳|格局|用神|大运|流年|纳音|神煞)",
    }
COMBINED = compile_combined(ENTITY_PATTERNS)


class DomainGraph:
    def __init__(
        self,
        db_path: str | Path = ":memory:",
        domains: str | Iterable[str] | None = None,
        include_base: bool = True,
    ) -> None:
        """domains 为词表包 id 列表；默认在 general 基线上叠加指定领域包。"""
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.include_base = include_base
        self.domain_packs = parse_domain_list(domains)
        self.patterns = merge_patterns(self.domain_packs, include_base=include_base)
        if include_base and "general" not in self.domain_packs:
            self.domain_packs.append("general")  # 基线兜底，优先级低于领域包
        self._combined = compile_combined(self.patterns)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs(
                id INTEGER PRIMARY KEY, title TEXT, content TEXT, nchar INTEGER
            );
            CREATE TABLE IF NOT EXISTS entities(
                id INTEGER PRIMARY KEY, name TEXT, kind TEXT, doc_id INTEGER,
                UNIQUE(name, kind, doc_id)
            );
            CREATE TABLE IF NOT EXISTS edges(
                a INTEGER, b INTEGER, doc_id INTEGER, weight INTEGER DEFAULT 1,
                PRIMARY KEY(a, b, doc_id)
            );
            """
        )
        self.conn.commit()

    @staticmethod
    def extract(text: str) -> list[tuple[str, str]]:
        """兼容旧 API：只使用通用基线。实例请用 _extract 以应用领域包。"""
        found: list[tuple[str, str]] = []
        for m in COMBINED.finditer(text):
            kind = m.lastgroup
            name = m.group(kind)
            if kind and name:
                found.append((name, kind))
        return found

    def _extract(self, text: str) -> list[tuple[str, str]]:
        found: list[tuple[str, str]] = []
        for m in self._combined.finditer(text):
            kind = m.lastgroup
            name = m.group(kind)
            if kind and name:
                found.append((name, kind))
        return found

    def add_doc(self, title: str, content: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO docs(title, content, nchar) VALUES(?,?,?)",
            (title, content, len(content)),
        )
        doc_id = int(cur.lastrowid)
        ents = self._extract(content)
        ids: list[int] = []
        for name, kind in set(ents):
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO entities(name, kind, doc_id) VALUES(?,?,?)",
                (name, kind, doc_id),
            )
            eid = self.conn.execute(
                "SELECT id FROM entities WHERE name=? AND kind=? AND doc_id=?",
                (name, kind, doc_id),
            ).fetchone()[0]
            ids.append(eid)
        # 同文档实体视为共现边（MVP 级关系抽取）
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                self.conn.execute(
                    "INSERT INTO edges(a,b,doc_id,weight) VALUES(?,?,?,1) "
                    "ON CONFLICT(a,b,doc_id) DO UPDATE SET weight=weight+1",
                    (a, b, doc_id),
                )
        self.conn.commit()
        return doc_id

    def add_corpus(self, docs: Iterable[tuple[str, str]]) -> int:
        n = 0
        for title, content in docs:
            self.add_doc(title, content)
            n += 1
        return n

    def query(self, keyword: str, limit: int = 5) -> dict:
        """返回与关键词直接相连的子图，以及命中的原文片段。"""
        rows = self.conn.execute(
            "SELECT id, name, kind FROM entities WHERE name LIKE ? ORDER BY id",
            (f"%{keyword}%",),
        ).fetchall()
        nodes: dict[int, dict] = {}
        neighbors: list[dict] = []
        for eid, name, kind in rows[:limit]:
            nodes[eid] = {"id": eid, "name": name, "kind": kind}
            for a, b, w in self.conn.execute(
                "SELECT a,b,weight FROM edges WHERE a=? OR b=? ORDER BY weight DESC LIMIT 10",
                (eid, eid),
            ):
                other = b if a == eid else a
                row = self.conn.execute(
                    "SELECT name, kind, doc_id FROM entities WHERE id=?", (other,)
                ).fetchone()
                if not row:
                    continue
                nodes[other] = {"id": other, "name": row[0], "kind": row[1]}
                neighbors.append({"from": name, "to": row[0], "weight": w})

        snippets = self.conn.execute(
            "SELECT d.title, substr(d.content, max(1, instr(d.content, ?)-40), 160) "
            "FROM docs d WHERE d.content LIKE ? LIMIT ?",
            (keyword, f"%{keyword}%", limit),
        ).fetchall()
        return {
            "keyword": keyword,
            "nodes": list(nodes.values()),
            "edges": neighbors,
            "snippets": [{"title": s[0], "text": s[1]} for s in snippets],
        }

    def stats(self) -> dict:
        q = lambda sql: self.conn.execute(sql).fetchone()[0]
        return {
            "docs": q("SELECT count(*) FROM docs"),
            "entities": q("SELECT count(*) FROM entities"),
            "edges": q("SELECT count(*) FROM edges"),
            "domain_packs": list(self.domain_packs),
            "entity_kinds": len(self.patterns),
        }
