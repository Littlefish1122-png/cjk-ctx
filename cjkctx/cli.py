"""CLI：cjkctx fit / compress / decompress / index / query / serve"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .codec import ReversibleCodec, CodecTable, load_default_table
from .domains import discover, domain_dirs, load_pack, parse_domain_list, validate_all
from .graph import DomainGraph


def read_text(p: str) -> str:
    # newline="" 关闭通用换行转换，保证 Windows 上字节级无损往返；
    # 用 open 而非 Path.read_text，兼容 Python 3.10~3.12（后者没有 newline 参数）。
    with Path(p).open("r", encoding="utf-8", newline="") as fh:
        return fh.read()


def write_text(p: str, text: str) -> None:
    with Path(p).open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def main() -> None:
    ap = argparse.ArgumentParser(prog="cjkctx", description="中文可逆压缩 + 领域知识图谱")
    sub = ap.add_subparsers(dest="cmd", required=True)

    fit = sub.add_parser("fit", help="从语料学习压缩词表")
    fit.add_argument("corpus", help="语料文本文件，或包含多个 txt 的目录")
    fit.add_argument("--out", default="table.json")
    fit.add_argument("--min-count", type=int, default=3)

    comp = sub.add_parser("compress", help="压缩文本（省略 --table 用包内默认词表）")
    comp.add_argument("input")
    comp.add_argument("--table", default=None)
    comp.add_argument("--out", default="compressed.txt")

    dec = sub.add_parser("decompress", help="还原文本")
    dec.add_argument("input")
    dec.add_argument("--table", default=None)
    dec.add_argument("--out", default="restored.txt")

    idx = sub.add_parser("index", help="建立知识图谱索引")
    idx.add_argument("corpus", help="语料文本文件或目录")
    idx.add_argument("--db", default="graph.sqlite")
    idx.add_argument("--domain", action="append", default=[],
                     help="领域词表 id，可重复或逗号分隔（如 mingli,history）")
    idx.add_argument("--no-base", action="store_true", help="不加载 general 基线")

    dom = sub.add_parser("domains", help="列出 / 校验 / 查看领域词表包")
    dom.add_argument("--validate", action="store_true", help="校验所有包的 JSON 与正则")
    dom.add_argument("--show", metavar="ID", help="打印指定包的完整定义")

    qry = sub.add_parser("query", help="查询图谱")
    qry.add_argument("keyword")
    qry.add_argument("--db", default="graph.sqlite")

    sub.add_parser("serve", help="以 MCP stdio 模式启动")
    bch = sub.add_parser("bench", help="压缩基准（真实 token 计数）")
    bch.add_argument("corpus", nargs="?", help="语料目录；省略则跑 sample/ 样例（无 token 计数）")
    bch.add_argument("--min-count", type=int, default=5, help="短语最小出现次数（默认 5）")
    bch.add_argument("--out", default="", help="把完整结果写为 JSON 文件")
    bch.add_argument("--no-graph", action="store_true", help="跳过图谱统计以加速")

    args = ap.parse_args()

    if args.cmd == "fit":
        paths = sorted(Path(args.corpus).glob("*.txt")) if Path(args.corpus).is_dir() else [Path(args.corpus)]
        codec = ReversibleCodec(min_count=args.min_count).fit(read_text(p) for p in paths)
        table = CodecTable(version=1, phrases=codec._phrases, protected=sorted(codec.protected))
        table.save(args.out)
        print(json.dumps({"phrases": len(table.phrases), "saved": args.out}, ensure_ascii=False))

    elif args.cmd == "compress":
        table = CodecTable.load(args.table) if args.table else load_default_table()
        # 必须带上表里的显式码字，否则会退回 PUA 生成码字，与表的 symbols 不一致
        codec = ReversibleCodec(symbols=table.code_symbols(), protected=table.protected)
        codec._phrases = table.phrases
        raw = read_text(args.input)
        code, _ = codec.encode(raw)
        write_text(args.out, code)
        print(json.dumps(ReversibleCodec.stats(raw, code), ensure_ascii=False))

    elif args.cmd == "decompress":
        table = CodecTable.load(args.table) if args.table else load_default_table()
        code = read_text(args.input)
        write_text(args.out, ReversibleCodec.decode(code, table))
        print(json.dumps({"out": args.out}, ensure_ascii=False))

    elif args.cmd == "index":
        g = DomainGraph(args.db, domains=parse_domain_list(args.domain),
                        include_base=not args.no_base)
        paths = sorted(Path(args.corpus).glob("*.txt")) if Path(args.corpus).is_dir() else [Path(args.corpus)]
        n = g.add_corpus((p.stem, read_text(p)) for p in paths)
        print(json.dumps({"indexed": n, "stats": g.stats()}, ensure_ascii=False))

    elif args.cmd == "domains":
        if args.validate:
            result = {"packs": validate_all(), "dirs": [str(d) for d in domain_dirs()]}
        elif args.show:
            result = load_pack(args.show).to_dict()
        else:
            result = {
                "packs": [
                    {"id": p.id, "title": p.title, "description": p.description,
                     "entities": len(p.patterns), "source": p.source}
                    for p in (load_pack(name) for name in sorted(discover()))
                ],
                "dirs": [str(d) for d in domain_dirs()],
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.cmd == "query":
        g = DomainGraph(args.db)
        print(json.dumps(g.query(args.keyword), ensure_ascii=False, indent=2))

    elif args.cmd == "serve":
        from .mcp_server import main
        main()

    elif args.cmd == "bench":
        from .bench import run, run_sample
        result = run(args.corpus, min_count=args.min_count,
                     with_graph=not args.no_graph) if args.corpus else run_sample()
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(json.dumps({"saved": args.out, "error": result.get("error")}, ensure_ascii=False))
        else:
            print(text)


if __name__ == "__main__":
    main()
