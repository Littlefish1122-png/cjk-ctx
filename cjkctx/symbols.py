"""码字空间：把「高频短语 -> 单个符号」的符号来源显式化。

为什么重要：
    私用区字符 (U+E000+) 在 cl100k_base 下是 3 token、o200k_base 下 2 token，
    而假名/希腊/几何符号中有 312 个字符在两个 tokenizer 下都是 1 token。
    因此"字符数下降"与"token 数下降"可能方向相反。本模块把码字选择做成
    可切换、可审计的一等公民。
"""
from __future__ import annotations

import unicodedata

PUA_START = 0xE000
PUA_END = 0xF8FF
MAX_PUA = PUA_END - PUA_START + 1

# 覆盖区：假名、希腊、西里尔、拉丁扩展、符号、圈码、几何、杂项符号、emoji
_SCAN_RANGES = (
    (0x3041, 0x30FF), (0x0370, 0x03FF), (0x0400, 0x04FF),
    (0x00C0, 0x024F), (0x2000, 0x27FF), (0x2460, 0x24FF),
    (0x25A0, 0x25FF), (0x2600, 0x26FF), (0x1F300, 0x1F5FF),
)
_EXCLUDE_NAMES = ("CJK", "IDEOGRAPH", "UNIFIED", "HANGUL", "TIBETAN",
                  "ARABIC", "DEVANAGARI", "THAI", "HEBREW", "LETTERLIKE")


def safe_single_token_symbols(encodings) -> list[str]:
    """枚举在给定所有 tokenizer 中均编码为 1 token 的非汉字符号。

    结果稳定按码位排序，便于复现。需要 tiktoken；无依赖时调用方不应使用本函数。
    """
    out: set[str] = set()
    for lo, hi in _SCAN_RANGES:
        for cp in range(lo, hi + 1):
            ch = chr(cp)
            try:
                name = unicodedata.name(ch)
            except ValueError:
                continue
            if any(x in name for x in _EXCLUDE_NAMES):
                continue
            if ch.isspace() or ch.isdigit():
                continue
            if all(len(enc.encode(ch)) == 1 for enc in encodings):
                out.add(ch)
    return sorted(out)


def pua_symbols(n: int) -> list[str]:
    return [chr(PUA_START + i) for i in range(min(n, MAX_PUA))]


def multi_char_codes(encodings, corpus_texts, word_len: int = 4) -> tuple[list[str], dict]:
    """从 BPE 词表挖掘「多字符但整体 1 token」的码字，突破单字符 305 个的容量天花板。

    设计要点：
      - 定长码字（默认 4）天然前缀无关，保证解码唯一可逆。
      - 严格验证 roundtrip：decode([tid]) 得到的串 encode 回去必须仍是 1 token，
        否则「码字」在下游会被切成多个 token，节省是假的。
      - 必须所有 tokenizer 都判为 1 token，换模型才不失效。
      - 剔除语料中出现过的码字串（n-gram 冲突），否则可逆性被破坏。
      - 默认纯小写字母：视觉中性、无语义、在中文古籍语料中几乎不出现。

    返回 (码字列表, 统计字典)。需要 tiktoken；码字按词表顺序稳定输出。
    """
    try:
        import tiktoken  # noqa: F401
    except ImportError:
        return [], {"error": "需要 tiktoken"}

    per_enc: list[set[str]] = []
    for enc in encodings:
        found: set[str] = set()
        for tid in range(enc.n_vocab):
            try:
                t = enc.decode([tid])
            except Exception:
                continue
            if len(t) != word_len or not t.isascii() or not t.isalpha() or not t.islower():
                continue
            # roundtrip：只有 encode 回去恰好 1 token 才算真码字
            try:
                if len(enc.encode(t, disallowed_special=())) != 1:
                    continue
            except Exception:
                continue
            found.add(t)
        per_enc.append(found)

    if not per_enc:
        return [], {"error": "无可用 tokenizer"}
    pool = set.intersection(*per_enc)
    raw_count = len(pool)

    # 剔除语料中实际出现的码字串（定长 n-gram 冲突）
    joined = "\n".join(corpus_texts)
    grams = {joined[i:i + word_len] for i in range(max(0, len(joined) - word_len + 1))}
    conflicts = pool & grams
    pool -= grams

    stats = {
        "word_len": word_len,
        "raw_multi_codes": raw_count,
        "corpus_conflicts_removed": len(conflicts),
        "usable_codes": len(pool),
        "tokenizers": len(encodings),
        "alphabet": "lower",
    }
    return sorted(pool), stats
