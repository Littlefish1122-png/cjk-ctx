"""跨 5 模型 tokenizer 的真实 token 收益基准。

回答核心问题：在 Qwen/GLM/DeepSeek 上，之前 cl100k/o200k 设计的码字
还省 token 吗？国产模型对中文更高效（分母小），收益是否被吃掉？

策略对照：
  - pua          : 私用区码字（cl100k 下 3 token，负面参照）
  - safe1        : 双 tiktoken 通用单字符码字（305）
  - safe1_5way   : 五模型通用单字符码字（298）
  - multi4       : 双 tiktoken 通用 4 字母码字（3455）
  - multi4_5way  : 五模型通用 4 字母码字（2793）

输出每个策略 × 每个 tokenizer 的净收益（含词表传输成本）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .codec import ReversibleCodec, CodecTable
from .symbols import safe_single_token_symbols, multi_char_codes
from .zh_tokenizers import Bundle

ROUND = 4


def _r(x):
    return round(x, ROUND)


def run(corpus_dir: str | Path, min_count: int = 5, fit_sample_chars: int | None = None,
        with_pua: bool = True) -> dict:
    corpus_path = Path(corpus_dir)
    paths = sorted(corpus_path.glob("*.txt")) if corpus_path.is_dir() else [corpus_path]
    if not paths:
        return {"error": f"语料不存在: {corpus_path}"}
    texts = [p.read_text(encoding="utf-8", errors="replace") for p in paths]
    if fit_sample_chars:
        fit_texts = [t[:fit_sample_chars] for t in texts]
    else:
        fit_texts = texts

    bundle = Bundle()
    if not bundle.names:
        return {"error": "无可用 tokenizer"}
    names = bundle.names
    raw_counts = [bundle.count(t) for t in texts]
    raw_total = {n: sum(d[n] for d in raw_counts) for n in names}
    raw_chars = sum(len(t) for t in texts)

    # 码字池
    try:
        import tiktoken
        tk_encs = [tiktoken.get_encoding(n) for n in ("cl100k_base", "o200k_base")]
    except ImportError:
        return {"error": "需要 tiktoken"}
    cc = set().union(*(set(t) for t in texts))
    single = [s for s in safe_single_token_symbols(tk_encs) if s not in cc]
    multi, multi_stats = multi_char_codes(tk_encs, texts)
    single5, single_fail = bundle.filter_one_token(single)
    multi5, multi_fail = bundle.filter_one_token(multi)

    configs = []
    if with_pua:
        configs.append(("pua", None, 4000))
    configs += [
        ("safe1", single, len(single)),
        ("safe1_5way", single5, len(single5)),
        ("multi4", multi, len(multi)),
        ("multi4_5way", multi5, len(multi5)),
    ]

    strategies = {}
    for name, syms, cap in configs:
        t0 = time.time()
        codec = ReversibleCodec(ngram=(2, 6), min_count=min_count,
                                max_phrases=cap,
                                alphabet="custom" if syms else "pua",
                                symbols=syms)
        if syms:
            codec.symbols = syms
        codec.fit(fit_texts)
        fit_sec = time.time() - t0

        coded_total = {n: 0 for n in names}
        coded_chars = 0
        all_lossless = True
        per_doc = []
        for p, text in zip(paths, texts):
            try:
                code, table = codec.encode(text)
            except ValueError as e:
                return {"error": f"[{name}] 码字冲突: {e}"}
            restored = codec.decode(code, table)
            lossless = restored == text
            all_lossless = all_lossless and lossless
            ct = bundle.count(code)
            for n in names:
                coded_total[n] += ct[n]
            coded_chars += len(code)
            # 分段净收益（词表成本按全文只计一次，这里显示毛收益）
            per_doc.append({
                "doc": p.stem,
                "raw_chars": len(text), "coded_chars": len(code),
                "raw_tokens": bundle.count(text),
                "coded_tokens": ct,
                "lossless": lossless,
            })

        # 词表成本：一次传输
        table = CodecTable(version=2, phrases=codec._phrases,
                           protected=sorted(codec.protected),
                           alphabet="custom" if syms else "pua",
                           symbols=syms[:len(codec._phrases)] if syms else None)
        vocab = bundle.count(table.to_json())

        net = {}
        for n in names:
            r = raw_total[n]
            net[n] = {
                "raw_tokens": r,
                "coded_tokens": coded_total[n],
                "vocab_once": vocab[n],
                "net_tokens": r - coded_total[n] - vocab[n],
                "net_savings": _r((r - coded_total[n] - vocab[n]) / max(r, 1)),
                "gross_savings": _r((r - coded_total[n]) / max(r, 1)),
            }
        strategies[name] = {
            "capacity": cap,
            "phrases_learned": len(codec._phrases),
            "fit_seconds": _r(fit_sec),
            "lossless_all": all_lossless,
            "coded_chars": coded_chars,
            "char_savings": _r(1 - coded_chars / max(raw_chars, 1)),
            "per_model": net,
            "per_doc": per_doc,
        }

    return {
        "corpus_dir": str(corpus_path),
        "docs": len(paths),
        "total_chars": raw_chars,
        "tokenizers": list(names),
        "raw_tokens": raw_total,
        "raw_token_density": {n: _r(raw_total[n] / max(raw_chars, 1)) for n in names},
        "pools": {
            "single": len(single), "single_5way": len(single5), "single_fail": single_fail,
            "multi4": len(multi), "multi4_5way": len(multi5), "multi4_fail": multi_fail,
        },
        "strategies": strategies,
        "note": ("国产 tokenizer 对中文 token 密度更低（分母更小），且 DeepSeek 会拒绝部分码字。"
                 "净收益含词表传输成本；所有编码均验证无损。"),
    }
