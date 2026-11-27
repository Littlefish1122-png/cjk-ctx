"""多模型 tokenizer 统一接口：cl100k / o200k / Qwen / GLM / DeepSeek。

为什么重要：
    之前所有 token 收益都建立在 tiktoken 的 cl100k/o200k 上。但国产模型
    （Qwen/GLM/DeepSeek）的 tokenizer 对中文效率更高（约 0.81 token/字 vs
    cl100k 的 1.26），这同时带来两个后果：
      1. 分母（原文 token）变小 → 压缩能省的绝对空间变小。
      2. 码字在各模型下不都是 1 token → 收益可能部分/全部失效。
    本模块把所有 tokenizer 收敛到 count/text 接口，让基准可以用 5 个模型
    同时计数，并暴露"码字是否在该模型下 1 token"的判定。

依赖：tiktoken（必）、tokenizers（可选，缺失时退化为只有 tiktoken 两个）。
tokenizer.json 放在 <项目根>/tokenizers/{qwen,glm,deepseek}.json。
"""
from __future__ import annotations

from pathlib import Path

TK_NAMES = ("cl100k_base", "o200k_base")
HF_NAMES = ("qwen", "glm", "deepseek")
ALL_NAMES = TK_NAMES + HF_NAMES


class Bundle:
    """持有多个 tokenizer 的统一计数接口。"""

    def __init__(self, names=ALL_NAMES, root: Path | None = None):
        self._tk = {}
        self._hf = {}
        root = root or Path(__file__).resolve().parent.parent
        try:
            import tiktoken
        except ImportError:
            tiktoken = None
        for n in names:
            if n in TK_NAMES and tiktoken is not None:
                self._tk[n] = tiktoken.get_encoding(n)
            elif n in HF_NAMES:
                try:
                    from tokenizers import Tokenizer
                    p = root / "tokenizers" / f"{n}.json"
                    if p.exists():
                        self._hf[n] = Tokenizer.from_file(str(p))
                except ImportError:
                    pass
        self.names = tuple(self._tk) + tuple(self._hf)

    def count(self, text: str) -> dict[str, int]:
        out = {n: len(e.encode(text, disallowed_special=())) for n, e in self._tk.items()}
        out.update({n: len(e.encode(text, add_special_tokens=False).ids)
                    for n, e in self._hf.items()})
        return out

    def is_one_token(self, s: str) -> tuple[bool, str | None]:
        """判定字符串在所有已加载 tokenizer 下是否恰好 1 token。"""
        for n, e in self._tk.items():
            if len(e.encode(s, disallowed_special=())) != 1:
                return False, n
        for n, e in self._hf.items():
            if len(e.encode(s, add_special_tokens=False).ids) != 1:
                return False, n
        return True, None

    def filter_one_token(self, codes: list[str]) -> tuple[list[str], dict]:
        """返回在所有模型下都是 1 token 的码字，并给出每个模型的失效数。"""
        keep = []
        fail = {n: 0 for n in self.names}
        for s in codes:
            ok, who = self.is_one_token(s)
            if ok:
                keep.append(s)
            else:
                fail[who] = fail.get(who, 0) + 1
        return keep, fail
