"""v7 扩展题库：从 8 部真实古籍稳定构造 300+ 题。

与 qa.build_dataset 的区别（旧函数保持不变，v2-v6 可复现）：
  1. 二次切分：先按句末标点，再按句中标点，最后对无标点长段按固定窗口滑切。
     这解决《三命通会_四库本》整篇 1 句（448k 字）与《五行大义》句子过短的问题。
  2. 长度窗口放宽到 12-160 字，答案位置放宽到 20%-80%，长度 2-6 字。
  3. 答案抽取失败时重试多个位置，尽量保证每部书贡献题目数接近配额。
  4. 种子固定，题目可复现；输出 id 带序号，便于与 v6 的 33 题对照。
"""
from __future__ import annotations

import random
import re
from pathlib import Path

from .qa import BODY_MARK, PUNCT

SENT_END = "。！？；"
CLAUSE = "，、：,;〔〕《》“”『』（）()【】"
PROTECT = "乾坤艮兑震巽坎离"


def _body(text: str) -> str:
    i = text.find(BODY_MARK)
    return text[i + len(BODY_MARK):] if i >= 0 else text


def _segments(text: str, min_len: int = 12, max_len: int = 160) -> list[str]:
    text = _body(text).replace("\n", "").replace("\r", "").replace("\t", "")
    # 第一层：句末标点
    parts = re.split(f"(?<=[{re.escape(SENT_END)}])", text)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) > max_len:
            # 第二层：句中标点
            sub = re.split(f"(?<=[{re.escape(CLAUSE)}])", p)
            for s in sub:
                s = s.strip()
                if not s:
                    continue
                if len(s) > max_len:
                    # 第三层：无标点长段按窗口滑切，步长 = 3/4 窗口，保证覆盖
                    step = max(1, int(max_len * 0.75))
                    for i in range(0, len(s), step):
                        piece = s[i:i + max_len].strip()
                        if min_len <= len(piece) <= max_len:
                            out.append(piece)
                elif min_len <= len(s) <= max_len:
                    out.append(s)
        elif min_len <= len(p) <= max_len:
            out.append(p)
    return out


def _valid_answer(s: str, start: int, length: int) -> bool:
    a = s[start:start + length]
    if len(a) != length:
        return False
    if any(ch in a for ch in PROTECT) or any(ch in a for ch in PUNCT):
        return False
    return all("\u4e00" <= ch <= "\u9fff" for ch in a)


def build_dataset_large(corpus_dir: str | Path, per_doc: int = 40, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []
    for p in sorted(Path(corpus_dir).glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="replace")
        sents = _segments(text)
        if not sents:
            continue
        # 等距抽取，尽量覆盖全书；不足配额时全取
        step = max(1, len(sents) // per_doc)
        picked = sents[::step][:per_doc]
        for j, s in enumerate(picked):
            lo = max(3, int(len(s) * 0.2))
            hi = min(len(s) - 4, int(len(s) * 0.8))
            if hi <= lo:
                continue
            # 多次重试，避免答案恰落在保护字/标点上而丢题
            for _ in range(12):
                start = rng.randint(lo, hi)
                length = rng.randint(2, min(6, len(s) - start - 2))
                if _valid_answer(s, start, length):
                    answer = s[start:start + length]
                    items.append({
                        "id": f"{p.stem}#{j:04d}",
                        "doc": p.stem,
                        "question": s[:start] + "＿＿" + s[start + length:],
                        "answer": answer,
                        "evidence": s,
                    })
                    break
    return items


if __name__ == "__main__":
    from collections import Counter
    ds = build_dataset_large("corpus", per_doc=42, seed=42)
    print("total", len(ds))
    print("by_doc", dict(Counter(x["doc"] for x in ds)))
    print("answer_len", dict(Counter(len(x["answer"]) for x in ds)))
    for x in ds[:3]:
        print(x["id"], repr(x["answer"]), x["question"][:80])
