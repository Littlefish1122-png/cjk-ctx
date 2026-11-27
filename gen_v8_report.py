"""生成 v8 报告：v6 完整上下文口径 × 300 题，与 v6(33题)、v7(300题窗口口径) 三方对比。

核心：v7 与 v8 用同一批 300 题、同一套码表、同一实现，唯一差别是打分上下文口径，
因此可以做逐题配对的掉点变化检验，而不是只比较两个独立点估计。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V6_SAFE1 = ROOT / "results" / "qa-gen-7b-safe1.json"
V6_MULTI4 = ROOT / "results" / "qa-gen-7b-multi4.json"
V7 = ROOT / "results" / "qa-gen-7b-300.json"
V8 = ROOT / "results" / "qa-gen-7b-300-v6caliber.json"
OUT = ROOT.parent / "CJK-CTX生成式问答v6口径300题复核v8报告.html"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar(a: list[bool], b: list[bool]):
    """a 正确而 b 错 = lost；反之 = gained。返回 (lost, gained, p, drop, ci95)。"""
    lost = sum(1 for x, y in zip(a, b) if x and not y)
    gained = sum(1 for x, y in zip(a, b) if not x and y)
    n_pair = lost + gained
    n = len(a)
    if n_pair == 0:
        p = 1.0
    else:
        k = min(lost, gained)
        p = min(1.0, sum(math.comb(n_pair, i) for i in range(k + 1)) / (2 ** n_pair) * 2)
    drop = (lost - gained) / n if n else 0.0
    se = math.sqrt(max((lost + gained) - (lost - gained) ** 2 / n, 0)) / n if n else 0.0
    return lost, gained, p, drop, (drop - 1.96 * se, drop + 1.96 * se)


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def paired_delta(d7: list[int], d8: list[int]):
    """逐题掉点指示 d = raw_correct - enc_correct ∈ {-1,0,1}；
    检验 v8 相对 v7 的掉点变化是否显著（配对均值差，n 大用正态近似）。"""
    delta = [b - a for a, b in zip(d7, d8)]
    n = len(delta)
    if n < 2:
        return 0.0, 0.0, (0.0, 0.0), 1.0
    mean = sum(delta) / n
    var = sum((x - mean) ** 2 for x in delta) / (n - 1)
    se = math.sqrt(var / n)
    p = 2 * (1 - phi(abs(mean) / se)) if se > 0 else 1.0
    return mean, se, (mean - 1.96 * se, mean + 1.96 * se), p


def pstr(p: float) -> str:
    return "&lt;0.0001" if p < 0.0001 else f"{p:.4f}"


def sig(p: float) -> str:
    return "显著" if p < 0.05 else "不显著"


def main():
    from cjkctx.qa import build_dataset
    from cjkctx.qa_large import build_dataset_large
    _v6 = build_dataset(ROOT / "corpus", per_doc=12, seed=42)
    _v8 = build_dataset_large(ROOT / "corpus", per_doc=42, seed=42)[:300]
    ov_q = len({x["question"] for x in _v6} & {x["question"] for x in _v8})
    ov_e = len({x["evidence"] for x in _v6} & {x["evidence"] for x in _v8})

    v8 = json.loads(V8.read_text(encoding="utf-8"))
    v7 = json.loads(V7.read_text(encoding="utf-8"))
    v6s = json.loads(V6_SAFE1.read_text(encoding="utf-8"))
    v6m = json.loads(V6_MULTI4.read_text(encoding="utf-8"))

    c8, c7 = v8["conditions"], v7["conditions"]
    n_total = v8["n_items"]
    complete = bool(v8.get("complete"))
    done8 = len(c8["raw"]["samples"])
    done7 = len(c7["raw"]["samples"])
    n_pair = min(done8, done7)

    ids8 = [s["id"] for s in c8["raw"]["samples"]]
    ids7 = [s["id"] for s in c7["raw"]["samples"]]
    aligned = ids8[:n_pair] == ids7[:n_pair]
    if not aligned:
        print("WARNING: v7/v8 题目 ID 未对齐，配对检验不可信！")

    bl8 = {c: [s["correct"] for s in c8[c]["samples"]][:n_pair] for c in c8}
    bl7 = {c: [s["correct"] for s in c7[c]["samples"]][:n_pair] for c in c7}

    # v8 自身掉点检验
    ms = mcnemar(bl8["raw"], bl8["safe1_encoded"])
    mm = mcnemar(bl8["raw"], bl8["multi4_encoded"])
    msm = mcnemar(bl8["safe1_encoded"], bl8["multi4_encoded"])
    # v7 掉点（用于口径对照）
    ms7 = mcnemar(bl7["raw"], bl7["safe1_encoded"])
    mm7 = mcnemar(bl7["raw"], bl7["multi4_encoded"])

    # 口径效应：同题逐题配对
    d7s = [int(r) - int(e) for r, e in zip(bl7["raw"], bl7["safe1_encoded"])]
    d8s = [int(r) - int(e) for r, e in zip(bl8["raw"], bl8["safe1_encoded"])]
    d7m = [int(r) - int(e) for r, e in zip(bl7["raw"], bl7["multi4_encoded"])]
    d8m = [int(r) - int(e) for r, e in zip(bl8["raw"], bl8["multi4_encoded"])]
    ds = paired_delta(d7s, d8s)
    dm = paired_delta(d7m, d8m)
    # raw / encoded 各自被口径改变的配对检验
    mr = mcnemar(bl7["raw"], bl8["raw"])
    mes = mcnemar(bl7["safe1_encoded"], bl8["safe1_encoded"])
    mem = mcnemar(bl7["multi4_encoded"], bl8["multi4_encoded"])

    rows8 = []
    for key, label in (("raw", "raw 原文"), ("safe1_encoded", "safe1 压缩文"),
                       ("multi4_encoded", "multi4 压缩文")):
        c = c8[key]
        lo, hi = wilson(c["correct"], c["n"])
        rows8.append((label, c["correct"], c["n"], c["accuracy"], lo, hi))
    raw8 = c8["raw"]["accuracy"]
    drop8_s = raw8 - c8["safe1_encoded"]["accuracy"]
    drop8_m = raw8 - c8["multi4_encoded"]["accuracy"]
    drop7_s = c7["raw"]["accuracy"] - c7["safe1_encoded"]["accuracy"]
    drop7_m = c7["raw"]["accuracy"] - c7["multi4_encoded"]["accuracy"]
    v6_raw = v6s["conditions"]["raw"]["accuracy"]
    v6_s = v6s["conditions"]["encoded"]["accuracy"]
    v6_m = v6m["conditions"]["encoded"]["accuracy"]

    tr8 = "".join(
        f"<tr><td>{lab}</td><td class='num'>{k}/{nn}</td><td class='num'>{acc*100:.2f}%</td>"
        f"<td class='num'>{lo*100:.1f}% – {hi*100:.1f}%</td></tr>"
        for lab, k, nn, acc, lo, hi in rows8)

    lo6, hi6 = wilson(28, 33)
    tri = [
        ("v6", "33 题 · 旧题库", "完整上下文 + 后 16 字", 33, v6_raw, v6_s, v6_m,
         v6_raw - v6_s, v6_raw - v6_m, f"[{lo6*100:.0f}–{hi6*100:.0f}]"),
        ("v7", "300 题 · 新题库", "10 字窗口 + 后 8 字", 300,
         c7["raw"]["accuracy"], c7["safe1_encoded"]["accuracy"],
         c7["multi4_encoded"]["accuracy"], drop7_s, drop7_m, "±5"),
        ("v8", "300 题 · 新题库", "完整上下文 + 后 16 字", done8, raw8,
         c8["safe1_encoded"]["accuracy"], c8["multi4_encoded"]["accuracy"],
         drop8_s, drop8_m, "±5"),
    ]
    tr3 = "".join(
        f"<tr><td><b>{ver}</b></td><td>{ds_}</td><td>{cal}</td><td class='num'>{n}</td>"
        f"<td class='num'>{r*100:.2f}%</td><td class='num'>{s*100:.2f}%</td>"
        f"<td class='num'>{m*100:.2f}%</td><td class='num'>{d_s*100:+.2f}</td>"
        f"<td class='num'>{d_m*100:+.2f}</td><td class='num'>{ci}</td></tr>"
        for ver, ds_, cal, n, r, s, m, d_s, d_m, ci in tri)

    stat_rows = "".join(
        f"<tr><td>{lab}</td><td class='num'>{lost}</td><td class='num'>{gained}</td>"
        f"<td class='num'>{drop*100:+.2f} 点</td><td class='num'>[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]</td>"
        f"<td class='num'>{pstr(p)} · {sig(p)}</td></tr>"
        for lab, (lost, gained, p, drop, ci) in (("raw → safe1", ms), ("raw → multi4", mm)))

    cal_rows = "".join(
        f"<tr><td>{lab}</td><td class='num'>{d7*100:+.2f} 点</td><td class='num'>{d8*100:+.2f} 点</td>"
        f"<td class='num'>{delta*100:+.2f} 点</td>"
        f"<td class='num'>[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]</td>"
        f"<td class='num'>{pstr(p)} · {sig(p)}</td></tr>"
        for lab, d7, d8, delta, ci, p in (
            ("safe1 掉点", drop7_s, drop8_s, ds[0], ds[2], ds[3]),
            ("multi4 掉点", drop7_m, drop8_m, dm[0], dm[2], dm[3])))

    cond_rows = "".join(
        f"<tr><td>{lab}</td><td class='num'>{lost}</td><td class='num'>{gained}</td>"
        f"<td class='num'>{drop*100:+.2f} 点</td><td class='num'>{pstr(p)} · {sig(p)}</td></tr>"
        for lab, (lost, gained, p, drop, ci) in (
            ("raw 原文", mr), ("safe1 压缩文", mes), ("multi4 压缩文", mem)))

    status = ("" if complete else
              f"<div class='note'><b>进行中：</b>当前 {done8}/{n_total} 题，"
              f"结果为增量快照，不发布为最终结论。</div>")
    lossless = v8.get("lossless", {})
    meta = (f"种子 {v8['seed']} · 8 部真实古籍 · Qwen2.5-7B-Instruct Q2_K (llama.cpp CPU) · "
            f"{v8.get('threads')} 线程 · n_ctx 256 · 完整上下文 / 后 16 字")

    # 掉点条形图（纯 CSS，浅色主题）
    def bar(label, val, color):
        w = min(abs(val) / 20 * 100, 100)
        return (f"<div class='barrow'><span class='barlab'>{label}</span>"
                f"<div class='bartrack'><div class='barfill' style='width:{w:.1f}%;background:{color}'></div></div>"
                f"<span class='barval'>{val:+.2f} 点</span></div>")
    bars = "".join([
        bar("v6 safe1", (v6_raw - v6_s) * 100, "#8fa8d8"),
        bar("v6 multi4", (v6_raw - v6_m) * 100, "#5b78b8"),
        bar("v7 safe1", drop7_s * 100, "#7fbf9a"),
        bar("v7 multi4", drop7_m * 100, "#3f9d6a"),
        bar("v8 safe1", drop8_s * 100, "#e0956b"),
        bar("v8 multi4", drop8_m * 100, "#c0392b"),
    ])

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>CJK-CTX 生成式问答 v6 口径 300 题复核 v8</title>
<style>
:root {{ --bg:#f7f8fa; --card:#fff; --fg:#1f2329; --muted:#646a73; --line:#e5e6eb; --brand:#2563eb; --drop:#c0392b; }}
* {{ box-sizing:border-box }} body {{ margin:0; background:var(--bg); color:var(--fg);
 font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; line-height:1.7; padding:32px 20px }}
.wrap {{ max-width:1000px; margin:0 auto }} h1 {{ font-size:26px; margin:0 0 6px }}
h2 {{ font-size:19px; margin:30px 0 12px }} .meta {{ color:var(--muted); font-size:14px; margin-bottom:24px }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:20px 24px; margin:16px 0 }}
table {{ width:100%; border-collapse:collapse; font-size:14px }} th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left }}
th {{ background:#f2f3f5; font-weight:600 }} .num {{ text-align:right; font-variant-numeric:tabular-nums }}
.big {{ font-size:32px; font-weight:700; color:var(--drop) }} .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px }}
.kpi {{ text-align:center }} .kpi .lbl {{ color:var(--muted); font-size:13px }}
.note {{ background:#fffbe8; border-left:4px solid #f5a623; padding:12px 16px; font-size:14px; margin:16px 0 }}
.ok {{ color:#1a7f37; font-weight:600 }} code {{ background:#f2f3f5; padding:2px 6px; border-radius:4px; font-size:13px }}
.barrow {{ display:flex; align-items:center; gap:10px; margin:7px 0; font-size:13px }}
.barlab {{ width:110px; color:var(--muted); flex:none }} .bartrack {{ flex:1; background:#eef0f3; border-radius:4px; height:16px; overflow:hidden }}
.barfill {{ height:100%; border-radius:4px }} .barval {{ width:90px; text-align:right; font-variant-numeric:tabular-nums; flex:none }}
.small {{ font-size:13px; color:var(--muted) }}
</style></head><body><div class="wrap">
<h1>CJK-CTX 生成式问答复核 v8：v6 口径 × 300 题</h1>
<div class="meta">{meta}</div>
{status}

<div class="card"><h2 style="margin-top:0">这一轮回答了什么</h2>
<p>v6（33 题、完整上下文）得到 encoded 掉点 −12.12 / −15.15 点；v7（300 题、10 字窗口）得到
−3.67 / −13.00 点。两者<b>口径与样本量同时不同</b>，无法判断差异来自哪一个。本轮固定为
<b>v6 的完整上下文口径</b>，把样本扩到 300 题，于是有两个干净的对照：</p>
<ul>
<li><b>对照 A（单变量）</b>：v8 ↔ v7 —— 同一批 300 题、同一码表、同一实现，<b>只有打分上下文口径不同</b>，
可逐题配对检验「口径」的净效应。</li>
<li><b>对照 B（样本量）</b>：v8 ↔ v6 —— 同为完整上下文口径，但题库与样本量不同，
检验 v6 的高掉点是否只是 33 题小样本波动。</li>
</ul>
<p>无损链路抽样复核：<span class="ok">{lossless.get('ok',0)}/{lossless.get('checked',0)}</span> 题
<code>decode(encode(q)) == q</code> 严格成立；restored 因数学恒等跳过（v6 已 33/33 验证）。</p>
</div>

<div class="card" style="border-left:4px solid #2563eb"><h2 style="margin-top:0">结论</h2>
<p><b>口径不是主因。</b>v7 ↔ v8 是同一批 300 题、同一码表、同一实现的单变量对照，
把打分上下文从 10 字窗口换回 v6 的完整句子后，掉点仅变化
{ds[0]*100:+.2f} 点（safe1，配对 p={pstr(ds[3])}）和
{dm[0]*100:+.2f} 点（multi4，p={pstr(dm[3])}）；三个条件自身的准确率变化也<b>全部不显著</b>
（raw {pstr(mr[2])}、safe1 {pstr(mes[2])}、multi4 {pstr(mem[2])}）。</p>
<p><b>v6 的 −12.12 / −15.15 点主要是 33 题小样本波动与题库差异造成的。</b>
实测 v6 与 v8 <b>完全相同的挖空题仅 {ov_q} 道</b>、只有 {ov_e} 句原句重叠（33 vs 300 题），
且 v6 的 raw 区间宽达 {lo6*100:.0f}–{hi6*100:.0f}%；v8 的 {raw8*100:.2f}% 落在其中，
两者并不矛盾，只是 v6 精度不足。</p>
<p>跨 v6/v7/v8 三轮稳定的是方向性结论：<b>压缩表示会掉点，且掉点主因是码字规模
（305 vs 3455 短语）</b>。完整上下文口径下 safe1 掉 {drop8_s*100:.2f} 点的 CI 已跨 0
（p={pstr(ms[2])}，不显著），进一步支持「小词表压缩对生成式几乎无损、
大词表必须解码回原文再喂模型」。</p>
</div>

<div class="card"><h2 style="margin-top:0">三方总表</h2>
<table><thead><tr><th>版本</th><th>题库</th><th>打分上下文</th><th class="num">题数</th>
<th class="num">raw</th><th class="num">safe1</th><th class="num">multi4</th>
<th class="num">safe1 掉点</th><th class="num">multi4 掉点</th><th class="num">raw 区间</th></tr></thead>
<tbody>{tr3}</tbody></table>
<div style="margin-top:18px">{bars}</div>
<p class="small">条形长度按掉点绝对值 / 20 点归一；v6 的 33 题 Wilson 区间约 ±16 点，300 题约 ±5 点。</p>
</div>

<div class="card"><h2 style="margin-top:0">v8 结果总表（完整上下文口径，{done8} 题）</h2>
<table><thead><tr><th>条件</th><th class="num">正确</th><th class="num">准确率</th><th class="num">95% Wilson 区间</th></tr></thead>
<tbody>{tr8}</tbody></table>
</div>

<div class="grid">
<div class="card kpi"><div class="lbl">v8 safe1 掉点</div><div class="big">{drop8_s*100:+.2f} 点</div>
<div class="lbl">v6 {(v6_raw-v6_s)*100:+.2f} · v7 {drop7_s*100:+.2f}</div></div>
<div class="card kpi"><div class="lbl">v8 multi4 掉点</div><div class="big">{drop8_m*100:+.2f} 点</div>
<div class="lbl">v6 {(v6_raw-v6_m)*100:+.2f} · v7 {drop7_m*100:+.2f}</div></div>
</div>

<div class="card"><h2 style="margin-top:0">对照 A：口径的净效应（v7 ↔ v8 逐题配对，n={n_pair}）</h2>
<p>两轮用<b>完全相同的 300 道题、同样的 4 个选项、同样的码表</b>，唯一变量是窗口大小。
因此可逐题比较掉点指示 <code>raw_correct − enc_correct</code>，用配对均值差检验口径是否真的改变掉点。</p>
<table><thead><tr><th>指标</th><th class="num">v7（窗口）</th><th class="num">v8（完整）</th>
<th class="num">变化 Δ</th><th class="num">95% CI</th><th class="num">配对 p</th></tr></thead>
<tbody>{cal_rows}</tbody></table>
<p class="small">Δ 为正 = 完整上下文口径掉点更多。p 用配对均值差的正态近似（n={n_pair}）。</p>
<p style="margin-top:14px"><b>各条件自身是否被口径改变</b>（McNemar，lost = v7 对而 v8 错）：</p>
<table><thead><tr><th>条件</th><th class="num">lost</th><th class="num">gained</th>
<th class="num">净变化</th><th class="num">p</th></tr></thead><tbody>{cond_rows}</tbody></table>
<p class="small">若 raw 本身也显著变化，说明口径改变了题目难度，掉点差值需结合 baseline 一起判读。</p>
</div>

<div class="card"><h2 style="margin-top:0">v8 配对显著性检验（raw ↔ encoded）</h2>
<table><thead><tr><th>对比</th><th class="num">lost</th><th class="num">gained</th>
<th class="num">配对掉点</th><th class="num">95% CI</th><th class="num">McNemar p</th></tr></thead>
<tbody>{stat_rows}</tbody></table>
<p class="small">两方案之间差异：p={pstr(msm[2])}（{sig(msm[2])}）。</p>
</div>

<div class="card"><h2 style="margin-top:0">对照 B：v8 ↔ v6（同为完整上下文口径）</h2>
<p>v6：raw {v6_raw*100:.2f}%（28/33，95% CI {lo6*100:.1f}–{hi6*100:.1f}%），
safe1 掉 {(v6_raw-v6_s)*100:.2f} 点、multi4 掉 {(v6_raw-v6_m)*100:.2f} 点。
v8：raw {raw8*100:.2f}%，safe1 掉 {drop8_s*100:.2f} 点、multi4 掉 {drop8_m*100:.2f} 点。</p>
<p><b>注意：</b>两轮虽同为完整上下文，但题库不同（v6 为 <code>qa.py per_doc=12</code> 的 33 题旧题库，
v8 为 <code>qa_large.py per_doc=42</code> 的 300 题新题库），干扰项答案池也不同。
实测两题库<b>完全相同的挖空题仅 {ov_q} 道</b>，只有 {ov_e} 句原句重叠（{len(_v6)} vs {len(_v8)} 题），
因此这里观察到的是<b>「样本量 + 题库难度」的混合效应</b>，不能单独归因于样本量。
可判读的是区间是否重叠：33 题区间极宽，若 v8 的点估计落在其中，说明 v6 与 v8 并不矛盾，
只是 v6 的精度不足。</p>
</div>

<div class="card"><h2 style="margin-top:0">口径差异清单（诚实标注）</h2>
<table><thead><tr><th>维度</th><th>v6</th><th>v7</th><th>v8</th></tr></thead><tbody>
<tr><td>打分上下文</td><td>完整 before + 后 16 字</td><td>前/后各 10 字 + 候选后 8 字</td><td><b>完整 before + 后 16 字</b></td></tr>
<tr><td>题库</td><td>qa.py · 33 题</td><td>qa_large.py · 300 题</td><td>qa_large.py · 300 题</td></tr>
<tr><td>干扰项答案池</td><td>33 题答案</td><td>300 题答案</td><td>300 题答案</td></tr>
<tr><td>与 v6 同题数</td><td>33（自身）</td><td>{ov_q} 道同题 / {ov_e} 句同句</td><td>{ov_q} 道同题 / {ov_e} 句同句</td></tr>
<tr><td>条件</td><td>raw/restored/encoded，两方案分开</td><td>raw + 2 encoded，共用 raw</td><td>同 v7</td></tr>
<tr><td>n_ctx / threads</td><td>128 / 4</td><td>128 / 8</td><td>256 / 8</td></tr>
</tbody></table>
<p class="small">v7 ↔ v8 的唯一实质差异是打分上下文；n_ctx 上限与线程数只改变 KV 容量和浮点累加顺序，
不改变 logits 语义。v6 ↔ v8 除口径一致外，题库/样本量/答案池均不同，属混合对照。</p>
</div>

<div class="note"><b>耗时与硬件：</b>v6 完整上下文口径下每次打分约 3.7–6.9 秒（i5-8250U，4 核 8 线程，无 GPU，
Qwen2.5-7B Q2_K 内存映射纯 CPU），300 题 × 3 条件 × 4 候选约需 3–5 小时。
这也是 v7 当初改用 10 字窗口的原因；本轮为换取与 v6 可比性接受该代价。</div>

<div class="card"><h2 style="margin-top:0">复现</h2>
<pre><code>cd cjk-ctx
python run_qa_300.py --threads 8 --ctx 256 --n 300 --window 0 --tail 16 \\
    --version v8 --out results/qa-gen-7b-300-v6caliber.json
python gen_v8_report.py</code></pre>
<p class="meta">数据：results/qa-gen-7b-300-v6caliber.json（v8）、results/qa-gen-7b-300.json（v7）、
results/qa-gen-7b-{{safe1,multi4}}.json（v6）</p>
</div>
</div></body></html>"""
    OUT.write_text(html, encoding="utf-8")
    print("SAVED", OUT)
    print("v8", done8, "/", n_total, "complete", complete, "aligned", aligned)
    for lab, k, nn, acc, lo, hi in rows8:
        print(" ", lab, k, nn, round(acc, 4), "CI", round(lo, 4), round(hi, 4))
    print("v8 drop", round(drop8_s, 4), round(drop8_m, 4))
    print("v7 drop", round(drop7_s, 4), round(drop7_m, 4))
    print("v6 drop", round(v6_raw - v6_s, 4), round(v6_raw - v6_m, 4))
    print("caliber delta safe1", round(ds[0], 4), "p", round(ds[3], 5),
          "| multi4", round(dm[0], 4), "p", round(dm[3], 5))


if __name__ == "__main__":
    main()
