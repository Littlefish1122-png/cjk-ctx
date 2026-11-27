"""领域词表包的零依赖回归测试：python -m unittest discover -s tests"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cjkctx.codec import ReversibleCodec, load_default_table
from cjkctx.domains import (
    discover,
    load_pack,
    merge_patterns,
    parse_domain_list,
    validate_all,
    validate_pack,
)
from cjkctx.graph import DomainGraph


class DomainPackTests(unittest.TestCase):
    def test_builtin_packs_validate(self) -> None:
        results = validate_all()
        self.assertTrue(results)
        self.assertTrue(all(r["ok"] for r in results), results)
        self.assertIn("general", {r["id"] for r in results})

    def test_merge_keeps_same_kind_as_alternation(self) -> None:
        patterns = merge_patterns(["mingli", "history"])
        self.assertIn("紫微", patterns["Star"])
        self.assertIn("天机", patterns["Star"])  # 领域包扩展了基线的 Star
        self.assertIn("玄武门之变", patterns["Event"])

    def test_unknown_pack_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_domain_list("does-not-exist")

    def test_unsafe_patterns_are_rejected(self) -> None:
        base = {"schema": 1, "id": "badpack", "title": "bad", "description": "",
                "patterns": {"Thing": "(x)"}}
        cases = [
            {"Thing": "(?P<Other>x)"},   # 命名组会与合并器冲突
            {"Thing": "(a+)+"},          # 灾难性回溯
            {"Thing": "(unclosed"},      # 语法错误
            {"bad-kind": "(x)"},         # 类型名非法
        ]
        for patterns in cases:
            with self.subTest(patterns=patterns):
                raw = {**base, "patterns": patterns}
                with self.assertRaises(ValueError):
                    validate_pack(raw)

    def test_user_dir_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pack = {"schema": 1, "id": "testpack", "title": "测试", "description": "临时包",
                    "patterns": {"Local": "(测试实体)"}}
            Path(tmp, "testpack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
            with patch.dict(os.environ, {"CJKCTX_DOMAIN_DIR": tmp}):
                self.assertIn("testpack", discover())
                g = DomainGraph(domains=["testpack"], include_base=False)
                found = g._extract("这里有一个测试实体。")
                self.assertIn(("测试实体", "Local"), found)

    def test_graph_extracts_domain_entities(self) -> None:
        g = DomainGraph(domains=["mingli", "history"])
        text = "紫微曰：甲子年，玄武门之变，科举取士。"
        kinds = {kind for _, kind in g._extract(text)}
        self.assertTrue({"Star", "Ganzhi", "Event", "Institution"} <= kinds)
        self.assertIn("general", g.domain_packs)
        # 旧静态 API 仍只使用基线
        self.assertEqual(DomainGraph.extract("《三命通会》"), [("《三命通会》", "book")])

    def test_default_table_roundtrip(self) -> None:
        table = load_default_table()
        codec = ReversibleCodec(symbols=table.code_symbols())
        codec._phrases = table.phrases
        text = "紫微斗数论命，以五行格局定用神，参合大运流年而断吉凶。"
        code, out_table = codec.encode(text)
        self.assertEqual(codec.decode(code, out_table), text)

    def test_cli_roundtrip_is_byte_identical(self) -> None:
        """CLI 必须沿用表内显式码字，并关闭平台换行转换。"""
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp, "raw.txt")
            raw.write_bytes("甲子日，紫微曰：格局已成。\n第二行\n".encode("utf-8"))
            code, restored = Path(tmp, "c.txt"), Path(tmp, "r.txt")
            root = Path(__file__).resolve().parents[1]
            for args in (["compress", str(raw), "--out", str(code)],
                         ["decompress", str(code), "--out", str(restored)]):
                subprocess.run([sys.executable, "-m", "cjkctx.cli", *args],
                               cwd=root, check=True, capture_output=True)
            self.assertEqual(restored.read_bytes(), raw.read_bytes())


if __name__ == "__main__":
    unittest.main()
