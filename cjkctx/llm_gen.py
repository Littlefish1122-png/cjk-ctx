"""本地 LLM 生成式问答复核（v5）。

回答 v2/v3 抽取式代理指标无法回答的问题：把压缩文直接喂给真实 LLM，
生成式问答掉不掉点？

三个上下文条件（变量分离）：
  raw        原文句子 + 挖空问句 → baseline
  restored   先压缩再解码还原的句子（无损链路，理论上 = raw）
  encoded    压缩文句子 + 码字对照表（让模型能查表理解伪词）→ 真实"直接用压缩上下文"

为什么 encoded 必须给码字表：
  码字（假名/4字母）是模型训练时没见过的伪词。不给表等于让模型猜乱码，
  测的是"模型不懂码字"而非"压缩是否丢信息"。给表才是公平测试——
  代价是码字表本身要占 prompt token，这个成本正是产品决策的关键。
  注意：只给该题证据句用到的码字（局部表），不是全量词表。

模型：Qwen2.5-0.5B-Instruct ONNX INT4，纯 CPU，零 API，任何人可复现。
判定：模型输出包含 gold answer（归一化后子串匹配）即正确。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .qa import build_dataset, _sentences
from .codec import ReversibleCodec
from .symbols import safe_single_token_symbols, multi_char_codes

MODEL_DIR_NAME = "local_model"
SYSTEM_PROMPT = "你是一个中文古籍阅读理解助手。仔细阅读上文，回答填空问题，只输出填入的词语本身，不要解释。"


class LocalQwen:
    """Qwen2.5-0.5B ONNX 推理器（无 transformers 依赖，支持 KV cache）。"""

    def __init__(self, model_dir: str | Path | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.dir = Path(model_dir) if model_dir else Path(__file__).resolve().parent.parent / MODEL_DIR_NAME
        onnx_path = self.dir / "model_q4f16.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}")
        self.tok = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(onnx_path), opts,
                                         providers=["CPUExecutionProvider"])
        self.inames = {i.name for i in self.sess.get_inputs()}
        self.onames = [o.name for o in self.sess.get_outputs()]
        cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.n_layers = cfg["num_hidden_layers"]
        self.eos_ids = {cfg.get("eos_token_id", 151645)}
        if isinstance(self.eos_ids, int):
            self.eos_ids = {self.eos_ids}

    def _prompt(self, user: str) -> str:
        return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n")

    def generate(self, user: str, max_new: int = 20) -> str:
        import numpy as np
        ids = self.tok.encode(self._prompt(user), add_special_tokens=False).ids
        n = len(ids)
        # 首轮必须喂空 past（shape [1, n_kv_heads, 0, head_dim]）
        past = {}
        for inp in self.sess.get_inputs():
            if inp.name.startswith("past_key_values."):
                shp = [1 if (isinstance(d, str) or d == 0) else d for d in inp.shape]
                shp[2] = 0
                past[inp.name] = np.zeros(shp, dtype=np.float32)
        cur = np.array([ids], dtype=np.int64)
        pos = np.array([list(range(n))], dtype=np.int64)
        amask = np.ones((1, n), dtype=np.int64)
        out = []
        onames = [o.name for o in self.sess.get_outputs()]
        for _ in range(max_new):
            feeds = {"input_ids": cur, "attention_mask": amask, "position_ids": pos, **past}
            res = self.sess.run(None, feeds)
            logits = res[0]
            # present.N.key -> past_key_values.N.key
            new_past = {}
            for oi, nm in enumerate(onames):
                if nm.startswith("present."):
                    target = "past_key_values." + nm[len("present."):]
                    if target in self.inames:
                        new_past[target] = res[oi]
            past = new_past
            lg = logits[0, -1, :].copy()
            vocab = self.tok.get_vocab_size()
            if lg.shape[0] > vocab:
                lg[vocab:] = -1e9
            nxt = int(np.argmax(lg))
            if nxt in self.eos_ids:
                break
            out.append(nxt)
            cur = np.array([[nxt]], dtype=np.int64)
            pos = np.array([[n + len(out) - 1]], dtype=np.int64)
            amask = np.ones((1, n + len(out)), dtype=np.int64)
        return self.tok.decode(out, skip_special_tokens=True).strip()

    def score_text(self, text: str) -> float:
        """计算文本的平均 token log-probability（长度归一化）。

        用于候选项打分：把候选填入句子，谁的补全更"自然"（logprob 高）就选谁。
        这消除了字母输出的位置偏置，且对码字/原文一视同仁。
        """
        import numpy as np
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if len(ids) < 2:
            return -1e9
        past = {}
        for inp in self.sess.get_inputs():
            if inp.name.startswith("past_key_values."):
                shp = [1 if isinstance(d, str) else d for d in inp.shape]
                shp[2] = 0
                past[inp.name] = np.zeros(shp, dtype=np.float32)
        feeds = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "position_ids": np.array([list(range(len(ids)))], dtype=np.int64),
            **past,
        }
        logits = self.sess.run(None, feeds)[0][0]
        # 逐位置计算 logprob，避免 (seq,151936) 大数组拷贝导致内存溢出
        score = 0.0
        vocab = logits.shape[-1]
        chunk = 16384
        for i in range(len(ids) - 1):
            row = logits[i]  # float32 view, no copy
            m = float(row.max())
            # 分块 logsumexp，避免一次性分配 151936 长度的 exp 数组
            total = 0.0
            for start in range(0, vocab, chunk):
                seg = row[start:start + chunk]
                total += float(np.exp(seg - m).sum())
            lse = m + float(np.log(total))
            score += float(row[ids[i + 1]]) - lse
        return score / (len(ids) - 1)


def _normalize(s: str) -> str:
    return re.sub(r"[\s，。！？、；：《》“”（）()\[\]【】＿…]+", "", s)


def _is_correct(pred: str, gold: str) -> bool:
    p, g = _normalize(pred), _normalize(gold)
    return bool(g) and (g in p or (len(p) >= 2 and p in g))


def _make_codec(corpus_texts, scheme, min_count, fit_sample_chars):
    import tiktoken
    encs = [tiktoken.get_encoding(n) for n in ("cl100k_base", "o200k_base")]
    cc = set().union(*(set(t) for t in corpus_texts))
    if scheme == "multi4":
        syms, _ = multi_char_codes(encs, corpus_texts)
    else:
        syms = [s for s in safe_single_token_symbols(encs) if s not in cc]
    codec = ReversibleCodec(ngram=(2, 6), min_count=min_count, max_phrases=len(syms),
                            alphabet="custom", symbols=syms).fit(
                                [t[:fit_sample_chars] for t in corpus_texts])
    return codec, syms


def _views(text, codec):
    """返回 (raw_sents, code_sents, restored_sents) —— 三者按句子一一对应。"""
    raw = _sentences(text)
    code, table = codec.encode(text)
    restored = codec.decode(code, table)
    cs = _sentences(code)
    rs = _sentences(restored)
    if len(cs) != len(raw) or len(rs) != len(raw):
        return None
    rev = {}
    try:
        syms = table.code_symbols()
        rev = {s: ph for s, ph in zip(syms, table.phrases)}
    except Exception:
        pass
    return raw, cs, rs, rev, code


def _pick_distractors(gold: str, pool: list[str], rng, k: int = 3) -> list[str]:
    """从其他答案中挑 k 个长度相近、且与 gold 不同的干扰项。"""
    # logprob 打分对候选长度敏感，必须严格等长，否则短选项天然占优。
    cand = [a for a in pool if a != gold and len(a) == len(gold)]
    rng.shuffle(cand)
    out = []
    for a in cand:
        if a not in out:
            out.append(a)
        if len(out) >= k:
            break
    # 同长候选不够时，用固定汉字池合成等长干扰项（可复现、无语义偏置）
    filler = "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏"
    while len(out) < k:
        s = "".join(filler[(len(out) * 3 + j) % len(filler)] for j in range(len(gold)))
        if s != gold and s not in out:
            out.append(s)
        else:
            out.append("".join(filler[(len(out) * 3 + j + 1) % len(filler)] for j in range(len(gold))))
    return out[:k]


def evaluate(corpus_dir, llm: LocalQwen, codec_scheme: str = "safe1",
             per_doc: int = 3, seed: int = 42, min_count: int = 5,
             fit_sample_chars: int = 60000, max_items: int | None = None,
             conditions=("raw", "restored", "encoded")) -> dict:
    paths = sorted(Path(corpus_dir).glob("*.txt"))
    texts = [p.read_text(encoding="utf-8", errors="replace") for p in paths]
    items = build_dataset(corpus_dir, per_doc=per_doc, seed=seed)
    codec, syms = _make_codec(texts, codec_scheme, min_count, fit_sample_chars)

    # 直接对每题的挖空问句做三种表示的编码/解码，无需整篇句子对齐：
    #   raw      = 原文挖空句
    #   restored = 挖空句编码后再解码（无损，应严格等于 raw）
    #   encoded  = 挖空句的压缩表示 + 局部码字对照表
    usable = items
    if max_items:
        usable = usable[:max_items]
    if not usable:
        return {"error": "无可用评测样本"}

    import random
    rng = random.Random(seed + 1)
    answer_pool = [it["answer"] for it in usable]
    results = {c: {"correct": 0, "n": 0, "samples": []} for c in conditions}
    t0 = time.time()
    for idx, it in enumerate(usable):
        gold = it["answer"]
        distract = _pick_distractors(gold, answer_pool, rng, 3)
        options = [gold] + distract

        question = it["question"]  # 含 ＿＿ 占位
        code_q, table = codec.encode(question)
        restored_q = codec.decode(code_q, table)
        rev = {}
        try:
            syms_t = table.code_symbols()
            rev = {s: ph for s, ph in zip(syms_t, table.phrases)}
        except Exception:
            pass
        used = sorted({ch for ch in code_q if ch in rev})
        keymap = "；".join(f"{s}={rev[s]}" for s in used[-12:])
        contexts = {
            "raw": question,
            "restored": restored_q,
            "encoded": f"{code_q}\n码字对照（部分）：{keymap}" if keymap else code_q,
        }

        # logprob 打分：统一用「上下文 + 候选词」格式，把候选填入 ＿＿ 位置，
        # 算补全后整句的平均 logprob，选最高。三条件的差别只在上下文表示形式：
        # raw 原文 / restored 无损还原 / encoded 压缩文+码字对照。
        for cond in conditions:
            base = contexts[cond]
            scored = []
            for opt in options:
                if hasattr(llm, "score_pair"):
                    # 7B 优化版：只算候选词相对上下文的条件 logprob，
                    # 避免每次重复前向整段固定指令（速度差 3-5 倍）。
                    scored.append((llm.score_pair(base, opt), opt))
                    continue
                if "＿＿" in base:
                    filled = base.replace("＿＿", opt, 1)
                else:
                    # encoded 下 ＿＿ 被编码掉：附加候选词
                    filled = f"{base} 填:{opt}"
                scored.append((llm.score_text(filled), opt))
            scored.sort(reverse=True)
            picked_word = scored[0][1]
            ok = picked_word == gold
            r = results[cond]
            r["correct"] += int(ok); r["n"] += 1
            r["samples"].append({
                "id": it["id"], "gold": gold, "picked": picked_word,
                "scores": {o: round(s, 3) for s, o in scored}, "correct": ok,
            })
        print(f"[{idx+1}/{len(usable)}] {it['id']} gold={gold!r} " +
              " ".join(f"{c}:{results[c]['samples'][-1]['picked']}" for c in conditions), flush=True)

    for c in results:
        r = results[c]
        r["accuracy"] = round(r["correct"] / max(r["n"], 1), 4)
    return {
        "scheme": codec_scheme, "phrases": len(codec._phrases),
        "symbols": len(syms), "docs": len(paths), "n_items": len(usable),
        "conditions": {c: {k: v for k, v in r.items() if k != "samples"} | {"samples": r["samples"][:50]}
                       for c, r in results.items()},
        "elapsed_s": round(time.time() - t0, 1),
        "model": "Qwen2.5-0.5B-Instruct ONNX INT4",
        "task": "4 选 1 填空（logprob 打分，无位置偏置）",
        "note": ("用整句平均 logprob 选候选，消除字母输出的位置偏置；"
                 "encoded 条件附局部码字对照表；restored 验证无损链路；raw 为 baseline。"),
    }
