"""v7：300 题 × (raw + safe1-enc + multi4-enc) logprob 复核。

关键提速（相对 v6）：
  1. restored 跳过：restored_q = decode(encode(q)) 严格等于 q（无损），
     输入字符串相同 → logprob 必然相同。v6 已 33/33 逐题验证。本轮按 1/8 抽样复核。
  2. raw 与码字方案无关，只跑一次，两方案共用。
  3. 一次加载模型跑完三组，省两次模型加载与 KV 初始化。
  4. 每 10 题增量写盘，中断不丢结果。

用法：cd cjk-ctx && python run_qa_300.py --threads 8 --n 300
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from cjkctx.llm_7b import Llama7B
from cjkctx.llm_gen import _make_codec, _pick_distractors
from cjkctx.qa_large import build_dataset_large

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("raw", "safe1_encoded", "multi4_encoded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--per-doc", type=int, default=42)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk", type=int, default=10, help="每 N 题写盘一次")
    ap.add_argument("--window", type=int, default=20, help="挖空位前后窗口字数；0=沿用v6完整上下文")
    ap.add_argument("--tail", type=int, default=8, help="候选后保留的语境字数（v6=16）")
    ap.add_argument("--out", default="results/qa-gen-7b-300.json")
    ap.add_argument("--version", default="v7", help="写入结果 JSON 的版本标记")
    args = ap.parse_args()

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    texts = [p.read_text(encoding="utf-8", errors="replace")
             for p in sorted((ROOT / "corpus").glob("*.txt"))]
    items = build_dataset_large(ROOT / "corpus", per_doc=args.per_doc, seed=args.seed)
    items = items[:args.n]
    codecs = {}
    for scheme in ("safe1", "multi4"):
        codec, syms = _make_codec(texts, scheme, 5, 60000)
        codecs[scheme] = (codec, syms)
        print(f"CODEC {scheme} phrases={len(codec._phrases)} syms={len(syms)}", flush=True)

    rng = random.Random(args.seed + 1)
    pool = [it["answer"] for it in items]
    res = {c: {"correct": 0, "n": 0, "samples": []} for c in CONDITIONS}
    # 无损抽样复核：每 8 题验一次 decode(encode(q)) == q
    lossless_checked = lossless_ok = 0

    llm = Llama7B(n_ctx=args.ctx, threads=args.threads)
    print(f"MODEL_LOADED {time.time()-t0:.1f}s", flush=True)

    def save(extra):
        payload = {
            "version": args.version, "n_items": len(items), "seed": args.seed,
            "model": "Qwen2.5-7B-Instruct GGUF Q2_K (llama.cpp, CPU)",
            "threads": args.threads,
            "window": args.window,
            "tail": args.tail,
            "task": "4 选 1 填空（无位置偏置 logprob 打分）",
            "conditions": {c: {
                "correct": r["correct"], "n": r["n"],
                "accuracy": round(r["correct"] / max(r["n"], 1), 4),
                "samples": r["samples"],
            } for c, r in res.items()},
            "lossless": {"checked": lossless_checked, "ok": lossless_ok},
            "elapsed_s": round(time.time() - t0, 1), **extra,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for idx, it in enumerate(items):
        gold = it["answer"]
        options = [gold] + _pick_distractors(gold, pool, rng, 3)
        contexts = {"raw": it["question"]}
        for scheme in ("safe1", "multi4"):
            code, table = codecs[scheme][0].encode(it["question"])
            restored = codecs[scheme][0].decode(code, table)
            if idx % 8 == 0:
                lossless_checked += 1
                lossless_ok += int(restored == it["question"])
            rev = {}
            try:
                syms_t = table.code_symbols()
                rev = {s: ph for s, ph in zip(syms_t, table.phrases)}
            except Exception:
                pass
            used = sorted({ch for ch in code if ch in rev})
            keymap = "；".join(f"{s}={rev[s]}" for s in used[-12:])
            contexts[f"{scheme}_encoded"] = f"{code}\n码字对照（部分）：{keymap}" if keymap else code

        for cond in CONDITIONS:
            base = contexts[cond]
            scored = sorted(
                ((llm.score_pair(base, opt, window=args.window, tail=args.tail), opt) for opt in options),
                key=lambda x: -x[0],
            )
            picked = scored[0][1]
            r = res[cond]
            r["correct"] += int(picked == gold)
            r["n"] += 1
            r["samples"].append({
                "id": it["id"], "gold": gold, "picked": picked,
                "correct": picked == gold,
                "score_gold": round(dict((o, s) for s, o in scored)[gold], 3),
                "margin": round(scored[0][0] - dict((o, s) for s, o in scored)[gold], 3),
            })
        if (idx + 1) % args.chunk == 0 or idx + 1 == len(items):
            acc = " ".join(f"{c}={res[c]['correct']}/{res[c]['n']}" for c in CONDITIONS)
            dt = time.time() - t0
            print(f"[{idx+1}/{len(items)}] {acc} elapsed={dt:.0f}s "
                  f"eta={dt/(idx+1)*(len(items)-idx-1):.0f}s", flush=True)
            save({"progress": idx + 1, "complete": idx + 1 == len(items)})

    llm.close()
    save({"progress": len(items), "complete": True})
    acc = {c: round(r["correct"] / max(r["n"], 1), 4) for c, r in res.items()}
    print(f"DONE raw={acc['raw']} safe1={acc['safe1_encoded']} "
          f"multi4={acc['multi4_encoded']} "
          f"lossless={lossless_ok}/{lossless_checked} wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
