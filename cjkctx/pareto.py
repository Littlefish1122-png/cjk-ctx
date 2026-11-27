"""v3 帕累托曲线：扫描词表规模，量化 token 收益 vs 下游掉点的权衡。

设计（v3.1 修正）：
  - 每个规模用「纯定长 4 字母码字」——定长天然前缀无关，解码唯一。
  - 早期 v3.0 用「单字符 + 4 字母混合」，不同长度码字共存会触发解码歧义
    （原文含 ASCII 字母时，长度分组贪心会把原文字符与码字误拼），已废弃。
  - 各规模独立 fit（固定 fit_sample_chars），问答数据集全局共用（种子固定）。
  - 单字符 safe1（305 词）作为「不掉点参考点」单独评测记录，不参与规模扫描。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .codec import ReversibleCodec
from .symbols import safe_single_token_symbols, multi_char_codes
from . import qa

ENC_NAMES = ("cl100k_base", "o200k_base")


def _count(text: str, encs: dict) -> dict:
    return {n: len(e.encode(text, disallowed_special=())) for n, e in encs.items()}


def _measure(codec: ReversibleCodec, corpus: list[str], encs: dict,
             raw_tokens: dict) -> dict:
    """无损 + token 收益（词表成本入账）。"""
    coded_chars = 0
    coded_tokens = {k: 0 for k in encs}
    lossless = True
    for t in corpus:
        code, table = codec.encode(t)
        if codec.decode(code, table) != t:
            lossless = False
        coded_chars += len(code)
        ct = _count(code, encs)
        for k in encs:
            coded_tokens[k] += ct[k]
    vocab = _count(codec.encode("测试" * 50)[1].to_json(), encs)
    return {
        "char_savings": round(1 - coded_chars / max(sum(len(t) for t in corpus), 1), 4),
        "net_token_savings": {
            k: round((raw_tokens[k] - coded_tokens[k] - vocab[k]) / max(raw_tokens[k], 1), 4)
            for k in encs
        },
        "vocab_tokens": vocab,
        "lossless": lossless,
    }


def run(corpus_dir: str | Path, scales: list[int] | None = None, min_count: int = 5,
        per_doc: int = 30, seed: int = 42, fit_sample_chars: int = 80000,
        with_qa: bool = True) -> dict:
    t_start = time.time()
    corpus_path = Path(corpus_dir)
    paths = sorted(corpus_path.glob("*.txt"))
    if not paths:
        return {"error": f"语料不存在: {corpus_path}"}
    corpus = [p.read_text(encoding="utf-8", errors="replace") for p in paths]

    try:
        import tiktoken
        encs = {n: tiktoken.get_encoding(n) for n in ENC_NAMES}
    except ImportError:
        return {"error": "需要 tiktoken"}

    enc_list = list(encs.values())
    multi, mstats = multi_char_codes(enc_list, corpus)
    if len(multi) < 500:
        return {"error": f"4 字母码字池不足: {len(multi)}"}

    if scales is None:
        scales = [305, 600, 1000, 1600, 2200, 2800, 3455]
    scales = sorted(set(min(n, len(multi)) for n in scales))

    items = qa.build_dataset(corpus_dir, per_doc=per_doc, seed=seed) if with_qa else []

    raw_tokens = {n: sum(_count(t, encs)[n] for t in corpus) for n in encs}
    fit_corpus = [t[:fit_sample_chars] for t in corpus]

    points = []
    for n in scales:
        t1 = time.time()
        codec = ReversibleCodec(ngram=(2, 6), min_count=min_count, max_phrases=n,
                                alphabet="custom", symbols=multi[:n]).fit(fit_corpus)
        m = _measure(codec, corpus, encs, raw_tokens)
        point = {"scale": n, "phrases": len(codec._phrases), "code_len": 4, **m,
                 "elapsed_sec": round(time.time() - t1, 1)}
        if with_qa and items:
            qa_res = qa.evaluate(corpus_dir, per_doc=per_doc, seed=seed, min_count=min_count,
                                 fit_sample_chars=fit_sample_chars, codec_override=codec)
            if not qa_res.get("error"):
                point["qa"] = {
                    "raw_top1": qa_res["conditions"]["raw"]["top1"],
                    "compressed_top1": qa_res["conditions"]["compressed"]["top1"],
                    "restored_top1": qa_res["conditions"]["restored"]["top1"],
                    "drop": round(qa_res["conditions"]["raw"]["top1"] -
                                  qa_res["conditions"]["compressed"]["top1"], 4),
                    "n": qa_res["conditions"]["raw"]["n"],
                    "integrity": qa_res["decoded_integrity"],
                }
        points.append(point)

    # 参考点：单字符 safe1（305），纯定长 1 字符，作为「不掉点参考」
    reference = None
    single = safe_single_token_symbols(enc_list)
    corpus_chars = set().union(*(set(t) for t in corpus))
    single = [s for s in single if s not in corpus_chars]
    c1 = ReversibleCodec(ngram=(2, 6), min_count=min_count,
                         max_phrases=len(single), alphabet="custom", symbols=single).fit(fit_corpus)
    m1 = _measure(c1, corpus, encs, raw_tokens)
    reference = {"scale": len(c1._phrases), "phrases": len(c1._phrases), "code_len": 1, **m1}
    if with_qa and items:
        q1 = qa.evaluate(corpus_dir, per_doc=per_doc, seed=seed, min_count=min_count,
                         fit_sample_chars=fit_sample_chars, codec_override=c1)
        if not q1.get("error"):
            reference["qa"] = {
                "raw_top1": q1["conditions"]["raw"]["top1"],
                "compressed_top1": q1["conditions"]["compressed"]["top1"],
                "restored_top1": q1["conditions"]["restored"]["top1"],
                "drop": round(q1["conditions"]["raw"]["top1"] -
                              q1["conditions"]["compressed"]["top1"], 4),
                "n": q1["conditions"]["raw"]["n"],
                "integrity": q1["decoded_integrity"],
            }

    # 帕累托（token 收益最大 + 掉点最小），含参考点
    frontier = points + ([reference] if reference else [])
    usable = [p for p in frontier if "qa" in p]
    pareto = []
    for p in usable:
        dominated = any(
            (o["net_token_savings"]["cl100k_base"] >= p["net_token_savings"]["cl100k_base"])
            and (o["qa"]["drop"] <= p["qa"]["drop"])
            and (o["net_token_savings"]["cl100k_base"] > p["net_token_savings"]["cl100k_base"]
                 or o["qa"]["drop"] < p["qa"]["drop"])
            for o in usable
        )
        if not dominated:
            pareto.append({"scale": p["scale"], "code_len": p["code_len"]})

    return {
        "corpus": str(corpus_path),
        "docs": len(paths),
        "seed": seed,
        "per_doc": per_doc,
        "multi_pool": len(multi),
        "multi_stats": mstats,
        "fit_seconds": "shared-sample",
        "total_seconds": round(time.time() - t_start, 1),
        "points": points,
        "reference_safe1": reference,
        "pareto": pareto,
        "note": ("v3.1：纯定长码字，各规模独立 fit、共用问答集；safe1 单字符作不掉点参考。"
                 "早期混合长度方案因解码歧义废弃，已修正。掉点=原文top1-压缩top1。"),
    }
