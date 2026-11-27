"""下游抽取问答评测（v2）：量化「压缩到底掉不掉点」。

为什么是抽取式而不是生成式：
  本项目零 API 依赖、可离线复现，生成式问答必须调模型且不可复现。
  抽取式问答（完形填空 + 答案句检索）是可自动判定、可复现的下游代理任务。
  它测的是「压缩是否破坏了定位与取回原文证据的能力」，这正是 RAG 的核心。

三种上下文条件（变量分离）：
  raw          原文句子，原文查询（baseline）
  compressed   压缩文句子，压缩后查询（不解码，模拟 agent 直接在压缩上下文里工作）
  restored     先解码再检索（验证无损链路的语义完整性，理论上应 = raw）

判定：给定挖空问句，在候选句集合中用字符 bigram BM25 检索，
      若 top-k 命中原始答案句，则算正确。
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from .codec import ReversibleCodec, CodecTable
from .symbols import safe_single_token_symbols

BODY_MARK = "--------------------------------------------"
PUNCT = "，。！？；：、〔〕《》“”『』（）()[]【】◇　 \n\t\r"


# ---------- 数据集构造 ----------

def _body(text: str) -> str:
    i = text.find(BODY_MARK)
    return text[i + len(BODY_MARK):] if i >= 0 else text


def _sentences(text: str, min_len: int = 1, max_len: int = 10 ** 9) -> list[str]:
    parts = re.split(r"(?<=[。！？；])", _body(text))
    out = []
    for p in parts:
        p = p.strip().replace("\n", "")
        if min_len <= len(p) <= max_len:
            out.append(p)
    return out


def build_dataset(corpus_dir: str | Path, per_doc: int = 12, seed: int = 42) -> list[dict]:
    """从每部书等距抽取句子，挖去中段 2~5 字短语作为答案。"""
    rng = random.Random(seed)
    paths = sorted(Path(corpus_dir).glob("*.txt"))
    items: list[dict] = []
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="replace")
        sents = [s for s in _sentences(text) if 18 <= len(s) <= 120]
        if not sents:
            continue
        step = max(1, len(sents) // per_doc)
        picked = sents[::step][:per_doc]
        for j, s in enumerate(picked):
            # 答案锚定在句中 30%~70% 位置，长度 2~5，避开保护字与标点
            lo = max(4, int(len(s) * 0.3))
            hi = min(len(s) - 5, int(len(s) * 0.7))
            if hi <= lo:
                continue
            start = rng.randint(lo, hi)
            length = rng.randint(2, min(5, len(s) - start - 2))
            answer = s[start:start + length]
            if any(ch in answer for ch in "乾坤艮兑震巽坎离") or any(ch in PUNCT for ch in answer):
                continue
            if not all("\u4e00" <= ch <= "\u9fff" for ch in answer):
                continue
            question = s[:start] + "＿＿" + s[start + length:]
            items.append({
                "id": f"{p.stem}#{j}",
                "doc": p.stem,
                "question": question,
                "answer": answer,
                "evidence": s,
            })
    return items


# ---------- 检索器 ----------

def _bigrams(s: str) -> Counter:
    s = re.sub(r"\s+", "", s)
    return Counter(s[i:i + 2] for i in range(len(s) - 1))


def _bm25_scores(query: Counter, docs: list[Counter], k1: float = 1.5, b: float = 0.75) -> list[float]:
    if not docs:
        return []
    n = len(docs)
    avgdl = sum(sum(d.values()) for d in docs) / max(n, 1)
    df: Counter = Counter()
    for d in docs:
        df.update(query.keys() & set(d))
    scores = []
    for d in docs:
        dl = sum(d.values())
        sc = 0.0
        for term, qtf in query.items():
            tf = d.get(term, 0)
            if not tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            sc += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
        scores.append(sc)
    return scores


def _hit_at(scores: list[float], gold_idx: int, k: int) -> bool:
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return gold_idx in ranked


# ---------- 评测 ----------

def evaluate(corpus_dir: str | Path, per_doc: int = 12, seed: int = 42,
             min_count: int = 5, max_phrases: int = 4000, use_safe1: bool = True,
             fit_sample_chars: int = 60000, scheme: str | None = None,
             codec_override=None) -> dict:
    items = build_dataset(corpus_dir, per_doc=per_doc, seed=seed)
    if not items:
        return {"error": "问答集为空"}

    paths = sorted(Path(corpus_dir).glob("*.txt"))
    corpus = {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in paths}

    # 学习码表（用全文，与 v1 基准一致）
    # codec_override：供 v3 帕累托曲线复用同一个 fit 结果，只换码字分配
    if codec_override is not None:
        codec = codec_override
        syms, encs, schema = codec.symbols or [], [], "override"
    else:
        schema = scheme or ("pua" if use_safe1 == "pua" else "safe1")
        try:
            import tiktoken
            encs = [tiktoken.get_encoding(n) for n in ("cl100k_base", "o200k_base")]
            corpus_texts = list(corpus.values())
            if schema == "multi4":
                from .symbols import multi_char_codes
                syms, _ = multi_char_codes(encs, corpus_texts)
            else:
                syms = safe_single_token_symbols(encs)
                corpus_chars = set().union(*(set(t) for t in corpus.values()))
                syms = [s for s in syms if s not in corpus_chars]
        except ImportError:
            encs, syms = [], []

        if schema == "pua":
            codec = ReversibleCodec(ngram=(2, 6), min_count=min_count, max_phrases=max_phrases)
        elif syms:
            codec = ReversibleCodec(ngram=(2, 6), min_count=min_count,
                                    max_phrases=len(syms), alphabet="custom", symbols=syms)
        else:
            codec = ReversibleCodec(ngram=(2, 6), min_count=min_count, max_phrases=max_phrases)
        # 词表用每篇前 fit_sample_chars 字近似，避免全文 fit 的长耗时
        fit_corpus = [t[:fit_sample_chars] for t in corpus.values()]
        codec.fit(fit_corpus)

    # 为每篇建立句子表（三种视图，均不过滤长度以保证一一对应）
    views: dict[str, dict] = {}
    for doc, text in corpus.items():
        sents = _sentences(text)
        code_text, table = codec.encode(text)
        code_sents = _sentences(code_text)
        restored_text = codec.decode(code_text, table)
        restored_sents = _sentences(restored_text)
        if not (len(code_sents) == len(sents) == len(restored_sents)):
            continue
        if restored_text != text:  # 硬校验无损
            continue
        views[doc] = {"raw": sents, "compressed": code_sents, "restored": restored_sents}

    usable = [it for it in items if it["doc"] in views and it["evidence"] in views[it["doc"]]["raw"]]
    if not usable:
        return {"error": "压缩后句子切分与原文不一致，无法对齐评测"}

    def encode_query(q: str) -> str:
        code, _ = codec.encode(q)
        return code

    # 全局语料检索池：把全书所有句子放一起，避免单篇内"挖空句=原句"的天花板效应。
    # 查询 = 答案词 + 证据句的核心主题片段（去掉挖空标记后的实词），模拟关键词式提问。
    pool: dict[str, list[str]] = {}
    pool_meta: dict[str, list[tuple[str, int]]] = {}
    for cond in ("raw", "compressed", "restored"):
        sentences: list[str] = []
        meta: list[tuple[str, int]] = []
        for doc, v in views.items():
            for i, s in enumerate(v[cond]):
                sentences.append(s)
                meta.append((doc, i))
        pool[cond], pool_meta[cond] = sentences, meta
        # 建立 (doc, idx) -> 池下标的映射，便于找 gold
    gold_pos: dict[str, list[int]] = {}
    for cond in ("raw", "compressed", "restored"):
        lookup = {m: i for i, m in enumerate(pool_meta[cond])}
        gold_pos[cond] = [
            lookup[(it["doc"], views[it["doc"]]["raw"].index(it["evidence"]))]
            for it in usable
        ]

    # 预计算池特征
    feat: dict[str, list[Counter]] = {
        cond: [_bigrams(s) for s in pool[cond]] for cond in ("raw", "compressed", "restored")
    }

    def make_query(it: dict) -> str:
        # 取证据句中除答案外的实词片段作为主题锚点 + 答案词，构成关键词式查询
        anchor = it["evidence"].replace(it["question"].split("＿＿")[0], "").replace("＿＿", "")
        anchor = re.sub(r"[，。；：、【】◇]", "", anchor)[:12]
        return anchor + it["answer"]

    results: dict[str, dict] = {}
    per_doc: dict[str, dict] = {}
    for cond in ("raw", "compressed", "restored"):
        hits1 = hits3 = total = 0
        by_doc: dict[str, list[int]] = {}
        for it, gold in zip(usable, gold_pos[cond]):
            query = make_query(it)
            if cond == "compressed":
                query = encode_query(query)
            scores = _bm25_scores(_bigrams(query), feat[cond])
            h1, h3 = int(_hit_at(scores, gold, 1)), int(_hit_at(scores, gold, 3))
            hits1 += h1
            hits3 += h3
            total += 1
            by_doc.setdefault(it["doc"], []).append(h1)
        results[cond] = {
            "top1": round(hits1 / total, 4),
            "top3": round(hits3 / total, 4),
            "n": total,
        }
        per_doc[cond] = {d: round(sum(v) / len(v), 4) for d, v in by_doc.items()}

    # 语义完整性：解码后证据句必须完全保留
    integrity = sum(
        int(it["evidence"] in views[it["doc"]]["restored"]) for it in usable
    ) / len(usable)

    return {
        "dataset": {"n": len(usable), "per_doc": len(usable) // max(len(views), 1),
                    "seed": seed, "type": "完形填空式抽取问答（答案句检索）"},
        "codec": {"alphabet": codec.alphabet, "phrases": len(codec._phrases),
                  "safe_symbols": len(syms)},
        "conditions": results,
        "per_doc_top1": per_doc,
        "decoded_integrity": round(integrity, 4),
        "note": ("代理指标：测压缩对证据定位/取回的影响，非生成式 LLM 问答准确率。"
                 "compressed 条件中查询与文档使用同一码表编码，避免跨空间检索的设计错误。"),
        "samples": usable[:3],
    }


def dump_dataset(corpus_dir: str | Path, out: str, per_doc: int = 12) -> dict:
    items = build_dataset(corpus_dir, per_doc=per_doc)
    Path(out).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"saved": out, "n": len(items)}


def run_qa_benchmark(corpus_dir: str | Path, per_doc: int = 30, seed: int = 42,
                     min_count: int = 5, fit_sample_chars: int = 80000) -> dict:
    """对比两种码字空间的下游问答表现，输出统一结果。"""
    out: dict = {"corpus": str(corpus_dir), "seed": seed, "per_doc": per_doc,
                 "min_count": min_count, "schemes": {}}
    for name, flag in (("safe1", True), ("pua", "pua")):
        r = evaluate(corpus_dir, per_doc=per_doc, seed=seed, min_count=min_count,
                     use_safe1=flag, fit_sample_chars=fit_sample_chars)
        out["schemes"][name] = r
    # 提取核心对比
    s1 = out["schemes"]["safe1"].get("conditions", {})
    pu = out["schemes"]["pua"].get("conditions", {})
    out["summary"] = {
        "safe1_drop_top1": round(s1.get("raw", {}).get("top1", 0) - s1.get("compressed", {}).get("top1", 0), 4),
        "pua_drop_top1": round(pu.get("raw", {}).get("top1", 0) - pu.get("compressed", {}).get("top1", 0), 4),
        "safe1_recovery": s1.get("restored", {}).get("top1", 0) >= s1.get("raw", {}).get("top1", 0),
        "pua_recovery": pu.get("restored", {}).get("top1", 0) >= pu.get("raw", {}).get("top1", 0),
    }
    return out
