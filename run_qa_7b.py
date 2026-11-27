"""用 Qwen2.5-7B Q2_K 跑 logprob 版生成式问答复核（v6）。

用法（工作目录 cjk-ctx）：
  python run_qa_7b.py --smoke                  # 2 题冒烟，验证 API/数值
  python run_qa_7b.py --scheme safe1 --out results/qa-gen-7b-safe1.json
  python run_qa_7b.py --scheme multi4 --out results/qa-gen-7b-multi4.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cjkctx.llm_7b import Llama7B
from cjkctx.llm_gen import evaluate

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scheme", default="safe1", choices=["safe1", "multi4"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--per-doc", type=int, default=12, help="与 v5 一致：每部文档最多 12 题，共 33 题")
    args = ap.parse_args()

    t0 = time.time()
    llm = Llama7B(n_ctx=args.ctx, threads=args.threads)
    print(f"MODEL_LOADED {time.time()-t0:.1f}s vocab={llm.n_vocab} model={llm.model_path}", flush=True)
    schemes = ["safe1"] if args.smoke else [args.scheme]
    results = {}
    for scheme in schemes:
        r = evaluate(str(ROOT / "corpus"), llm, codec_scheme=scheme,
                     per_doc=2 if args.smoke else args.per_doc,
                     max_items=2 if args.smoke else None)
        r["model"] = "Qwen2.5-7B-Instruct GGUF Q2_K (llama.cpp, CPU)"
        r["scoring"] = "平均 token logprob（ChatML 指令 + 填入候选后的整句）"
        r["task"] = "4 选 1 填空（无位置偏置 logprob 打分）"
        results[scheme] = r
        print(f"SCHEME {scheme} raw={r['conditions']['raw']['accuracy']} "
              f"restored={r['conditions']['restored']['accuracy']} "
              f"encoded={r['conditions']['encoded']['accuracy']} "
              f"elapsed={r['elapsed_s']}s", flush=True)
        if args.out and not args.smoke:
            out = ROOT / args.out
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"SAVED {out}", flush=True)
    llm.close()
    print(f"WALL {time.time()-t0:.1f}s decode_calls={llm.n_calls}", flush=True)


if __name__ == "__main__":
    main()
