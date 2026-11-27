"""把 7B logprob 评测结果生成 HTML 报告（v6）。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "CJK-CTX生成式问答7B复核v6报告.html"
FILES = {
    "safe1": ROOT / "results" / "qa-gen-7b-safe1.json",
    "multi4": ROOT / "results" / "qa-gen-7b-multi4.json",
}


def load(name):
    p = FILES[name]
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def pct(x):
    return f"{x*100:.2f}%"


def main():
    data = {k: load(k) for k in FILES}
    rows = []
    details = []
    for name, r in data.items():
        if not r:
            continue
        cs = r["conditions"]
        raw, rest, enc = cs["raw"], cs["restored"], cs["encoded"]
        same = sum(a["picked"] == b["picked"]
                   for a, b in zip(raw["samples"], rest["samples"]))
        n = raw["n"]
        changed = sum(a["picked"] != b["picked"]
                      for a, b in zip(raw["samples"], enc["samples"]))
        rows.append(f"""<tr>
          <td class="name">{name}</td><td>{pct(raw['accuracy'])}</td>
          <td>{pct(rest['accuracy'])}</td><td>{pct(enc['accuracy'])}</td>
          <td>{same}/{n}</td><td>{changed}/{n}</td><td>{r['phrases']}</td>
        </tr>""")
        details.append(f"""
        <h3>{name} · 逐题明细</h3>
        <table class="small"><thead><tr><th>题目</th><th>答案</th>
        <th>raw</th><th>restored</th><th>encoded</th><th>logprob（raw, 前三候选）</th></tr></thead><tbody>
        """)
        for a in raw["samples"]:
            sid = a["id"]
            rb = next((x for x in rest["samples"] if x["id"] == sid), {})
            eb = next((x for x in enc["samples"] if x["id"] == sid), {})
            sc = a.get("scores", {})
            top = sorted(sc.items(), key=lambda kv: -kv[1])[:3]
            scs = "、".join(f"{w}:{v:.2f}" for w, v in top)
            details.append(f"<tr><td>{sid}</td><td>{a['gold']}</td>"
                           f"<td class='{'ok' if a['correct'] else 'bad'}'>{a['picked']}</td>"
                           f"<td>{rb.get('picked','')}</td><td>{eb.get('picked','')}</td>"
                           f"<td class='mono'>{scs}</td></tr>")
        details.append("</tbody></table>")

    if not rows:
        raise SystemExit("没有可用的 7B 结果 JSON，请先运行 run_qa_7b.py")

    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CJK-CTX 生成式问答 7B 复核 v6</title>
<style>
:root {{ --ink:#1c2330; --muted:#5c6878; --line:#dfe4ec; --bg:#f7f9fc;
  --card:#fff; --accent:#2b6cb0; --ok:#1a7f5a; --bad:#b83232; }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.7 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif }}
.wrap {{ max-width:1080px; margin:0 auto; padding:36px 24px 64px }}
h1 {{ font-size:28px; margin:0 0 8px }} h2 {{ font-size:20px; margin:36px 0 12px }}
h3 {{ font-size:16px; margin:24px 0 8px }} p {{ margin:8px 0 }}
.sub {{ color:var(--muted); margin-bottom:24px }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px;
  padding:18px 20px; margin:14px 0; box-shadow:0 1px 2px #00000008 }}
table {{ width:100%; border-collapse:collapse; background:var(--card); font-size:14px }}
th,td {{ border:1px solid var(--line); padding:8px 10px; text-align:left }}
th {{ background:#eef3fa; font-weight:600 }} td.name {{ font-weight:700 }}
td.ok {{ color:var(--ok) }} td.bad {{ color:var(--bad) }}
.mono {{ font-family:Consolas,monospace; font-size:12px; color:var(--muted) }}
.small {{ font-size:12px }} .small td {{ padding:5px 7px }}
.note {{ border-left:4px solid var(--accent); padding-left:12px; color:var(--muted) }}
.key {{ color:var(--accent); font-weight:700 }}
</style></head><body><div class="wrap">
<h1>CJK-CTX 生成式问答复核 v6：7B 模型 logprob 版</h1>
<div class="sub">2026-11-24 · Qwen2.5-7B-Instruct GGUF Q2_K · llama.cpp CPU · 33 道真实古籍 4 选 1 填空</div>

<div class="card">
<p><span class="key">为什么换模型</span>：v5 用 Qwen2.5-0.5B ONNX INT4，输出有严重位置偏置（33 题中 24 次选 B），
且全量 logprob 重跑时 ONNX 会话在 2GB 可用内存下反复 <code>bad allocation</code>。
本轮按约定换用 7B：不是因为 7B 更省内存，而是 <b>Q2_K GGUF + llama.cpp 内存映射</b>能在同等内存下运行，
同时模型能力足以让准确率具备参考价值。</p>
<p><span class="key">怎么做到无位置偏置</span>：不再让模型输出 A/B/C/D，而是把候选词回填到原文挖空位置，
用 <b>逐 token 平均 logprob</b> 给四个候选打分，选最高者。四个候选严格等长，干扰项优先取其它题目答案，
不足时用固定汉字池合成等长项，排除长度偏置。</p>
<p><span class="key">三条件变量分离</span>：<code>raw</code> 原文；<code>restored</code> 压缩→解码还原（应逐字等于 raw）；
<code>encoded</code> 压缩文 + 局部码字对照表。raw/restored 的逻辑一致性是本轮最硬的指标。</p>
</div>

<h2>结果总表</h2>
<table><thead><tr><th>方案</th><th>raw 准确率</th><th>restored 准确率</th><th>encoded 准确率</th>
<th>raw=restored 逐题一致</th><th>encoded 改变答案</th><th>短语数</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>

<div class="note" style="margin-top:14px">
读法：准确率看 33 题的绝对数（抽样误差约 ±8 个百分点，不宜过度解读）；
真正稳健的结论是 raw 与 restored 的逐题一致性——同样的输入字符串必然给出同样的 logprob 排序。
encoded 改变答案的题数衡量"压缩表示是否影响模型判断"，与 v2/v3 抽取式掉点方向对照。
</div>

<h2>逐题明细</h2>
{''.join(details)}

<h2>方法与限制（诚实声明）</h2>
<div class="card">
<ul>
<li>模型：Qwen2.5-7B-Instruct Q2_K（2.9GB，GGUF V3，28 层，vocab 152064），纯 CPU / 4 线程，
通过 llama.cpp C API 直接读取逐 token logits；未量化到 FP16，Q2_K 本身有精度损失。</li>
<li>打分口径：候选回填原位后，计算候选及后文 16 字的平均 logprob；压缩文条件因挖空标记可能被编码掉，
退化为在末尾附加候选。前缀 KV 在同一题四个候选间复用，保证比较公平。</li>
<li>样本：复用 v2 的 33 道题（8 部真实古籍，种子 42）。题库规模小，准确率是方向性证据，不是榜单成绩。</li>
<li>干扰项：严格等长；同长真实答案不足时用固定汉字池合成。合成项可能比真实干扰项更容易/更难，
但三条件使用完全相同的选项集合，条件间比较不受影响。</li>
<li>本轮只改变了评测模型与打分方式，不改变压缩算法；因此 raw=restored 的结论可以跨版本复用，
而 encoded 掉点的绝对数值仍需更大样本复核。</li>
</ul>
</div>

<h2>复现</h2>
<div class="card mono">
# 1) 下载 Qwen2.5-7B-Instruct-GGUF / qwen2.5-7b-instruct-q2_k.gguf 到 cjk-ctx/local_model/<br>
# 2) 下载 llama.cpp b12676 win-cpu-x64 预编译包，解压到 cjk-ctx/llama/<br>
cd cjk-ctx<br>
python run_qa_7b.py --scheme safe1 --out results/qa-gen-7b-safe1.json<br>
python run_qa_7b.py --scheme multi4 --out results/qa-gen-7b-multi4.json<br>
python gen_7b_report.py
</div>
</div></body></html>"""
    OUT.write_text(html, encoding="utf-8")
    print(f"SAVED {OUT}")
    for name, r in data.items():
        if r:
            cs = r["conditions"]
            print(name, {c: cs[c]["accuracy"] for c in cs})


if __name__ == "__main__":
    main()
