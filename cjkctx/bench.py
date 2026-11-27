"""真实语料基准：字符压缩率 vs 真实 token 节省率。

核心诚实性设计：
  1. 私用区码字在 cl100k 是 3 token、o200k 是 2 token —— 字符压缩率高估收益。
  2. 1-token 安全码字（312 个）可翻转结论，但词表容量受限。
  3. 词表本身要随上下文传输，必须计入成本，否则净收益是假的。

这是项目最关键的差异化资产之一：发布「中文领域上下文压缩基准」，
让后来者必须在你的榜单上比较，形成引用与 fork 的自然入口。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

from .codec import ReversibleCodec, CodecTable
from .graph import DomainGraph
from .symbols import safe_single_token_symbols, multi_char_codes

ENC_NAMES = ("cl100k_base", "o200k_base")


def _load_encodings(names: Iterable[str] = ENC_NAMES):
    try:
        import tiktoken
    except ImportError:
        return {}
    return {n: tiktoken.get_encoding(n) for n in names}


def _count(text: str, encs: dict) -> dict:
    return {n: len(e.encode(text)) for n, e in encs.items()}


def _fit(corpus: list[str], symbols: list[str] | None, max_phrases: int,
         min_count: int) -> ReversibleCodec:
    kw = dict(ngram=(2, 6), min_count=min_count, max_phrases=max_phrases)
    if symbols is None:
        codec = ReversibleCodec(**kw)
    else:
        codec = ReversibleCodec(**kw, alphabet="custom", symbols=symbols)
    return codec.fit(corpus)


def _round(x: float) -> float:
    return round(x, 4)


def run(corpus_dir: str | Path, min_count: int = 3, with_graph: bool = True) -> dict:
    corpus_path = Path(corpus_dir)
    paths = sorted(corpus_path.glob("*.txt")) if corpus_path.is_dir() else [corpus_path]
    if not paths or not all(p.exists() for p in paths):
        return {"error": f"语料不存在或为空: {corpus_path}"}

    corpus = [p.read_text(encoding="utf-8", errors="replace") for p in paths]
    encs = _load_encodings()
    if not encs:
        return {"error": "未安装 tiktoken：需要先 pip install tiktoken 才能跑真实 token 基准"}

    # 枚举双 tokenizer 通用的 1-token 码字（安全符号），并剔除语料中实际出现的字符
    safe_syms = safe_single_token_symbols(list(encs.values()))
    corpus_chars = set().union(*(set(t) for t in corpus))
    removed = [s for s in safe_syms if s in corpus_chars]
    safe_syms = [s for s in safe_syms if s not in corpus_chars]
    if len(safe_syms) < 64:
        return {"error": f"可用码字不足 64 个（原始 {len(safe_syms)+len(removed)}，语料冲突 {len(removed)}），无法评估 1-token 方案"}

    # 多字符码字：从 BPE 词表挖定长 4 字母的 1-token 码字，突破 305 容量天花板
    multi_codes, multi_stats = multi_char_codes(list(encs.values()), corpus)
    multi_meta = {"stats": multi_stats}

    raw_tokens = [_count(t, encs) for t in corpus]
    raw_total_chars = sum(len(t) for t in corpus)
    raw_total_tokens = {n: sum(d[n] for d in raw_tokens) for n in encs}

    strategies: dict = {}
    configs = [
        ("pua", None, 4000, "私用区码字 U+E000+，cl100k 下 3 token / o200k 下 2 token"),
        ("pua_matched", None, len(safe_syms), "私用区码字，但词表规模与 safe1 相同（分离码字成本变量）"),
        ("safe1", safe_syms, len(safe_syms), "双 tokenizer 通用 1-token 符号，容量受限于码字表"),
    ]
    if multi_codes and len(multi_codes) >= 256:
        configs.append(("multi4", multi_codes, len(multi_codes),
                        "定长 4 字母 BPE 1-token 码字，容量约 3400（字符数反增但 token 大省）"))
    for name, syms, cap, desc in configs:
        t0 = time.time()
        codec = _fit(corpus, syms, cap, min_count)
        # protected 用默认值
        fit_sec = time.time() - t0
        t1 = time.time()
        per_doc = []
        for p, text, rt in zip(paths, corpus, raw_tokens):
            try:
                code, table = codec.encode(text)
                restored = codec.decode(code, table)
                lossless = restored == text
            except ValueError as e:
                return {"error": f"[{name}] 码字冲突: {e}"}
            ct = _count(code, encs)
            vocab_tokens = _count(table.to_json(), encs)
            per_doc.append({
                "doc": p.stem,
                "raw_chars": len(text),
                "coded_chars": len(code),
                "char_ratio": _round(1 - len(code) / max(len(text), 1)),
                "raw_tokens": rt,
                "coded_tokens": ct,
                "token_ratio": {n: _round(1 - ct[n] / max(rt[n], 1)) for n in encs},
                "vocab_tokens": vocab_tokens,
                "net_tokens": {n: rt[n] - ct[n] - vocab_tokens[n] for n in encs},
                "net_ratio": {n: _round((rt[n] - ct[n] - vocab_tokens[n]) / max(rt[n], 1)) for n in encs},
                "lossless": lossless,
            })
        encode_sec = time.time() - t1
        total_coded = sum(d["coded_chars"] for d in per_doc)
        # 取第一份词表作为「一次传输成本」的度量（两策略词表大小可能因容量不同）
        first_table = CodecTable(
            version=2, phrases=codec._phrases, protected=sorted(codec.protected),
            alphabet="custom" if syms else "pua",
            symbols=syms[: len(codec._phrases)] if syms else None,
        )
        vocab_once = _count(first_table.to_json(), encs)
        strategies[name] = {
            "desc": desc,
            "capacity": cap,
            "phrases_learned": len(codec._phrases),
            "fit_seconds": _round(fit_sec),
            "encode_seconds": _round(encode_sec),
            "aggregate": {
                "raw_chars": raw_total_chars,
                "coded_chars": total_coded,
                "char_savings": _round(1 - total_coded / max(raw_total_chars, 1)),
                "raw_tokens": raw_total_tokens,
                "coded_tokens": {n: sum(d["coded_tokens"][n] for d in per_doc) for n in encs},
                "vocab_tokens_once": vocab_once,
                "net_tokens": {n: raw_total_tokens[n] - sum(d["coded_tokens"][n] for d in per_doc)
                                 - vocab_once[n] for n in encs},
                "net_token_savings": {n: _round((raw_total_tokens[n] - sum(d["coded_tokens"][n] for d in per_doc)
                                                  - vocab_once[n]) / max(raw_total_tokens[n], 1)) for n in encs},
            },
            "per_doc": per_doc,
        }

    graph_stats = None
    if with_graph:
        g = DomainGraph()
        g.add_corpus((p.stem, t) for p, t in zip(paths, corpus))
        graph_stats = g.stats()

    return {
        "corpus_dir": str(corpus_path),
        "docs": len(paths),
        "total_chars": raw_total_chars,
        "tokenizers": list(encs),
        "safe_symbol_count": len(safe_syms),
        "safe_symbols_removed_by_corpus": len(removed),
        "multi_char_codes": multi_meta,
        "raw_tokens": raw_total_tokens,
        "strategies": strategies,
        "graph": graph_stats,
        "note": ("字符压缩率 ≠ token 节省率。私用区码字在 cl100k 为 3 token，"
                 "1-token 码字才是真实节省；词表传输成本已计入净收益。"),
    }


BUILTIN_SAMPLE = """三命通会论五行生尅。甲木生亥，乙木生午，丙火生寅，丁火生酉。
乾为天，坤为地，乾坤定位，而易行乎其中矣。紫微贪狼同宫，主聪明而多欲。
太乙贵人临命，逢凶化吉。用神者，八字之所倚轻重也。大运流年，皆可损益其格局。
卷一曰：五行之气，在天为风，在地为木；在天为热，在地为火。
卷二云：纳音配卦，神煞相参，不可偏废。"""


def run_sample() -> dict:
    """无参数时跑内置样例，不依赖 tiktoken / 外部语料（安装后即可运行）。"""
    sample = Path(__file__).resolve().parent.parent / "sample"
    paths = sorted(sample.glob("*.txt")) if sample.is_dir() else []
    if paths:
        docs = [(p.stem, p.read_text(encoding="utf-8")) for p in paths]
    else:
        docs = [("builtin-sample", BUILTIN_SAMPLE)]
    corpus = [text for _, text in docs]
    codec = ReversibleCodec(min_count=2).fit(corpus)
    per_doc = []
    for name, text in docs:
        code, table = codec.encode(text)
        per_doc.append({
            "doc": name,
            **ReversibleCodec.stats(text, code),
            "lossless": codec.decode(code, table) == text,
        })
    g = DomainGraph()
    g.add_corpus((name, text) for name, text in docs)
    total = sum(s["raw_chars"] for s in per_doc)
    saved = sum(s["raw_chars"] - s["coded_chars"] for s in per_doc)
    return {
        "docs": len(docs),
        "phrases_learned": len(codec._phrases),
        "aggregate": {"raw_chars": total, "coded_chars": total - saved,
                      "char_savings": round(saved / max(total, 1), 4)},
        "graph": g.stats(), "per_doc": per_doc,
        "note": "样例模式：字符级近似，未计 token；生产请用 corpus 参数指向真实语料。",
    }
