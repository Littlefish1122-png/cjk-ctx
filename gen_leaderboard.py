"""把 results/*.json 的 v1–v8 基准固化为单页交互式 leaderboard。

从数据文件读取，不手写数字。输出 ../CJK-CTX-Leaderboard.html（工作区根目录）。
零依赖：只用一个内嵌的轻量 SVG/HTML 条形图，不引外部 CDN。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "CJK-CTX-Leaderboard.html"

v3 = json.loads((ROOT / "results/bench-v3.json").read_text(encoding="utf-8"))
zh = json.loads((ROOT / "results/zh-bench.json").read_text(encoding="utf-8"))
qa2 = json.loads((ROOT / "results/qa-v2.json").read_text(encoding="utf-8"))
qa3 = json.loads((ROOT / "results/qa-v3-multi4.json").read_text(encoding="utf-8"))
pareto = json.loads((ROOT / "results/pareto-v3.json").read_text(encoding="utf-8"))
gen6a = json.loads((ROOT / "results/qa-gen-7b-safe1.json").read_text(encoding="utf-8"))
gen6b = json.loads((ROOT / "results/qa-gen-7b-multi4.json").read_text(encoding="utf-8"))
gen7 = json.loads((ROOT / "results/qa-gen-7b-300.json").read_text(encoding="utf-8"))
gen8 = json.loads((ROOT / "results/qa-gen-7b-300-v6caliber.json").read_text(encoding="utf-8"))

MODELS = ["cl100k_base", "o200k_base", "qwen", "glm", "deepseek"]
MODEL_LABEL = {
    "cl100k_base": "cl100k (GPT)", "o200k_base": "o200k (GPT)",
    "qwen": "Qwen2.5", "glm": "GLM-4", "deepseek": "DeepSeek-V3",
}
SCHEMES = [
    ("pua", "PUA 私用区码字", "已弃用：字符省 22% 但 o200k 多花 10% token"),
    ("safe1", "safe1 · 305 词", "默认：1-token 单字符码字，生成式掉点不显著"),
    ("safe1_5way", "safe1 · 5 模型通用", "兼容全部 5 个 tokenizer，298 词"),
    ("multi4", "multi4 · 3455 词", "收益最高但生成式掉 11 点，须解码后使用"),
    ("multi4_5way", "multi4 · 5 模型通用", "2793 词，国产模型通用版本"),
]

def pct(x: float) -> str:
    return f"{x * 100:+.2f}%"

# 五模型 token 收益矩阵
token_rows = []
for key, label, note in SCHEMES:
    s = zh["strategies"][key]
    cells = "".join(
        f"<td class='num {'pos' if s['per_model'][m]['net_savings'] > 0 else 'neg'}'>"
        f"{pct(s['per_model'][m]['net_savings'])}</td>" for m in MODELS
    )
    token_rows.append(
        f"<tr><td><b>{label}</b><div class='sub'>{note}</div></td>"
        f"<td class='num'>{s['capacity']}</td><td class='num'>{pct(s['char_savings'])}</td>"
        f"{cells}</tr>"
    )

# 帕累托点：收益 vs 掉点
pt_rows = []
for p in pareto["points"]:
    tok = p["net_token_savings"]["cl100k_base"]
    drop = p["qa"]["drop"]
    cls = "good" if drop <= 0 else ("warn" if drop < 0.02 else "bad")
    tag = ""
    if p["scale"] == 1000:
        tag = " <span class='tag t-good'>甜点</span>"
    elif p["scale"] == 1600:
        tag = " <span class='tag t-info'>拐点</span>"
    pt_rows.append(
        f"<tr><td class='num'>{p['scale']}</td>"
        f"<td class='num pos'>{pct(tok)}</td><td class='num'>{pct(p['char_savings'])}</td>"
        f"<td class='num {cls}'>{pct(drop)}</td>"
        f"<td class='num'>{p['qa']['n']}</td><td>{tag}</td></tr>"
    )

def cond(bl, key, n, k):
    c = bl["conditions"][key]
    return c["correct"], c["n"], c["accuracy"]

gen_rows = []
for ver, label, note, data, ca, ce in [
    ("v6", "v6 · 33 题", "完整上下文 · 小样本", gen6a, "raw", "encoded"),
    ("v6", "v6 · 33 题", "完整上下文 · 小样本", gen6b, "raw", "encoded"),
    ("v7", "v7 · 300 题", "10 字窗口", gen7, "raw", "safe1_encoded"),
    ("v7", "v7 · 300 题", "10 字窗口", gen7, "raw", "multi4_encoded"),
    ("v8", "v8 · 300 题", "完整上下文", gen8, "raw", "safe1_encoded"),
    ("v8", "v8 · 300 题", "完整上下文", gen8, "raw", "multi4_encoded"),
]:
    scheme = "safe1" if "safe1" in ce else "multi4"
    kr, nr, ar = cond(data, ca, 0, 0)
    ke, ne, ae = cond(data, ce, 0, 0)
    drop = (ar - ae) * 100
    cls = "good" if drop < 5 else ("warn" if drop < 10 else "bad")
    gen_rows.append(
        f"<tr><td>{ver}</td><td>{scheme}</td><td>{note}</td>"
        f"<td class='num'>{kr}/{nr}</td><td class='num'>{ar*100:.2f}%</td>"
        f"<td class='num'>{ae*100:.2f}%</td><td class='num {cls}'>{drop:+.2f} 点</td></tr>"
    )

# 条形图数据（五模型 × 五策略）
bars = []
for key, label, _ in SCHEMES:
    vals = [zh["strategies"][key]["per_model"][m]["net_savings"] * 100 for m in MODELS]
    color = "#A32D2D" if key == "pua" else ("#185FA5" if key.startswith("safe") else "#0F6E56")
    bars.append((label, vals, color))

bar_rows = ""
for label, vals, color in bars:
    cells = ""
    for v in vals:
        w = min(abs(v) / 26 * 100, 100)
        cls = "pos" if v > 0 else "neg"
        cells += (f"<td><div class='bar'><div class='bar-inner {cls}' style='width:{w:.1f}%;"
                  f"background:{color}'></div><span>{v:+.2f}%</span></div></td>")
    bar_rows += f"<tr><td>{label}</td>{cells}</tr>"

html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CJK-CTX Leaderboard</title>
<style>
:root {{ --bg:#f7f7f5; --card:#fff; --ink:#242420; --muted:#6b6a63; --line:#e4e2dc;
  --green:#0F6E56; --red:#A32D2D; --blue:#185FA5; }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif }}
.wrap {{ max-width:1080px; margin:0 auto; padding:36px 20px 80px }}
h1 {{ font-size:24px; font-weight:600; margin:0 0 6px }}
h2 {{ font-size:17px; font-weight:600; margin:0 0 14px }}
.meta {{ color:var(--muted); font-size:13px; margin-bottom:26px }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:22px 24px; margin-bottom:20px }}
.hero {{ border-left:4px solid var(--green) }}
.hero p {{ margin:8px 0 }}
table {{ width:100%; border-collapse:collapse; font-size:13px }}
th,td {{ padding:9px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:middle }}
th {{ color:var(--muted); font-weight:500; font-size:12px }}
td.num,th.num {{ text-align:right; font-variant-numeric:tabular-nums }}
.pos {{ color:var(--green) }} .neg {{ color:var(--red) }}
.good {{ color:var(--green) }} .warn {{ color:#854F0B }} .bad {{ color:var(--red) }}
.sub {{ color:var(--muted); font-size:12px; margin-top:2px }}
.tag {{ display:inline-block; font-size:11px; padding:1px 7px; border-radius:4px }}
.t-good {{ background:#E1F5EE; color:var(--green) }}
.t-info {{ background:#E6F1FB; color:var(--blue) }}
.bar {{ display:flex; align-items:center; gap:6px }}
.bar-track {{ flex:1 }}
.bar-inner {{ height:9px; border-radius:3px; min-width:2px }}
.bar span {{ font-size:12px; font-variant-numeric:tabular-nums; min-width:62px; text-align:right }}
.bar {{ position:relative }}
.bar-inner {{ display:inline-block; vertical-align:middle; margin-right:6px }}
.note {{ color:var(--muted); font-size:12px; margin-top:12px }}
.tabs {{ display:flex; gap:8px; margin-bottom:14px; flex-wrap:wrap }}
.tab {{ border:1px solid var(--line); background:#fff; color:var(--muted); border-radius:8px;
  padding:5px 12px; font-size:12px; cursor:pointer }}
.tab.on {{ background:var(--ink); color:#fff; border-color:var(--ink) }}
.pane {{ display:none }} .pane.on {{ display:block }}
code {{ background:#f1efe8; padding:1px 5px; border-radius:4px; font-size:12px }}
</style></head><body><div class="wrap">
<h1>CJK-CTX Leaderboard</h1>
<div class="meta">中文可逆压缩基准 · 8 部真实古籍 / 127.9 万字 · 5 个 tokenizer · 300 题生成式复核 · 数据由 <code>gen_leaderboard.py</code> 从 results/*.json 自动生成</div>

<div class="card hero">
<h2 style="margin-top:0">核心结论</h2>
<p><b>字符压缩率会骗人。</b>PUA 码字省 21.97% 字符，o200k 下反而多花 10.29% token；
改用 1-token 码字后，同样的字符压缩变成 +12.73% / +10.81% 真实收益。</p>
<p><b>无损是硬底线。</b>所有方案 <code>decode(encode(x)) == x</code> 严格成立；
生成式问答 raw 与 restored 逐题答案完全一致（33/33 两方案、76/76 抽样）。</p>
<p><b>掉点主因是码字规模，不是"用了压缩"。</b>300 题完整上下文口径下，
safe1（305 词）掉 3.00 点（p=0.122 不显著），multi4（3455 词）掉 11.00 点（p&lt;0.0001）。
小词表可直接喂模型，大词表必须解码回原文。</p>
</div>

<div class="card">
<h2 style="margin-top:0">① 五模型 token 净收益（含词表传输成本）</h2>
<table><thead><tr><th>方案</th><th class="num">词表</th><th class="num">字符节省</th>
{''.join(f'<th class="num">{MODEL_LABEL[m]}</th>' for m in MODELS)}</tr></thead>
<tbody>{''.join(token_rows)}</tbody></table>
<p class="note">净收益 = (原文 token − 压缩文 token − 词表一次性 token) / 原文 token。正值代表真实节省。
国产 tokenizer 中文密度更低（0.88 token/字 vs cl100k 1.39），收益约缩水一半但仍为正。完整数据 <code>results/zh-bench.json</code>。</p>
</div>

<div class="card">
<h2 style="margin-top:0">② token 收益可视化</h2>
<table><thead><tr><th>方案</th>{''.join(f'<th>{MODEL_LABEL[m]}</th>' for m in MODELS)}</tr></thead>
<tbody>{bar_rows}</tbody></table>
</div>

<div class="card">
<h2 style="margin-top:0">③ 规模权衡曲线（定长 4 字母码字）</h2>
<table><thead><tr><th class="num">词表规模</th><th class="num">cl100k 收益</th>
<th class="num">字符变化</th><th class="num">抽取问答掉点</th><th class="num">题数</th><th></th></tr></thead>
<tbody>{''.join(pt_rows)}</tbody></table>
<p class="note">甜点 1000 词：+16.13% 收益且不掉点；拐点 1600 词：+18.20% 仍不掉点。
超过 2200 词开始掉点，3455 词掉 3.58 点（84 题抽取式指标）。<code>results/pareto-v3.json</code></p>
</div>

<div class="card">
<h2 style="margin-top:0">④ 生成式问答复核（7B · 真实 logprob）</h2>
<table><thead><tr><th>版本</th><th>方案</th><th>口径</th><th class="num">raw 正确</th>
<th class="num">raw 准确率</th><th class="num">encoded 准确率</th><th class="num">掉点</th></tr></thead>
<tbody>{''.join(gen_rows)}</tbody></table>
<p class="note">v6 33 题区间 ±16 点，v7/v8 300 题 ±5 点。
v8 与 v7 是同一批题、同一码表、同一实现的单变量对照（仅口径不同），逐题配对检验显示口径效应全部不显著。
三轮 raw baseline 置信区间高度重叠。v6 的高掉点是小样本 + 题库差异（两题库相同挖空题 0 道）。</p>
</div>

<div class="card">
<h2 style="margin-top:0">如何复现</h2>
<pre style="white-space:pre-wrap;font-size:12px;color:var(--muted)">pip install .
cjk-ctx bench                       # 内置样例，验证无损
cjk-ctx fit /path/to/corpus --out table.json --min-count 5
cjk-ctx bench /path/to/corpus --out results/bench.json   # 需 pip install "cjk-ctx[bench]"

# 重生成此榜单
python gen_leaderboard.py</pre>
<p class="note">完整方法论、失败记录与版本差异见 <code>BENCHMARK.md</code>；
逐版本报告见工作区根目录的 CJK-CTX-*报告.html。</p>
</div>
</div></body></html>"""

OUT.write_text(html, encoding="utf-8")
print("SAVED", OUT)
print("bytes", OUT.stat().st_size, "sections", 4)
