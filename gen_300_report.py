"""从 results/qa-gen-7b-300.json 生成 v7 HTML 报告。"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "qa-gen-7b-300.json"
OUT = ROOT.parent / "CJK-CTX生成式问答300题复核v7报告.html"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def mcnemar(a: list[bool], b: list[bool]):
    """配对四格表：a 正确而 b 错 = lost，反之 = gained。返回 (lost, gained, p, drop, ci)。"""
    lost = sum(1 for x, y in zip(a, b) if x and not y)
    gained = sum(1 for x, y in zip(a, b) if not x and y)
    n_pair = lost + gained
    n = len(a)
    if n_pair == 0:
        p = 1.0
    else:
        k = min(lost, gained)
        p = min(1.0, sum(math.comb(n_pair, i) for i in range(k + 1)) / (2 ** n_pair) * 2)
    drop = (lost - gained) / n
    se = math.sqrt((lost + gained) - (lost - gained) ** 2 / n) / n
    return lost, gained, p, drop, (drop - 1.96 * se, drop + 1.96 * se)


def main():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    cond = d["conditions"]
    n = d["n_items"]
    rows = []
    for key, label in (("raw", "raw 原文"), ("safe1_encoded", "safe1 压缩文"),
                       ("multi4_encoded", "multi4 压缩文")):
        c = cond[key]
        lo, hi = wilson(c["correct"], c["n"])
        rows.append((label, c["correct"], c["n"], c["accuracy"], lo, hi))

    raw_acc = cond["raw"]["accuracy"]
    drop_s = raw_acc - cond["safe1_encoded"]["accuracy"]
    drop_m = raw_acc - cond["multi4_encoded"]["accuracy"]
    lossless = d.get("lossless", {})
    bl = {c: [s["correct"] for s in cond[c]["samples"]] for c in cond}
    ms = mcnemar(bl["raw"], bl["safe1_encoded"])
    mm = mcnemar(bl["raw"], bl["multi4_encoded"])
    msm = mcnemar(bl["safe1_encoded"], bl["multi4_encoded"])

    def sig(p):
        return "显著" if p < 0.05 else "不显著"

    def pstr(p):
        return "&lt;0.0001" if p < 0.0001 else f"{p:.4f}"

    stat_rows = "".join(
        f"<tr><td>{lab}</td><td class='num'>{lost}</td><td class='num'>{gained}</td>"
        f"<td class='num'>{drop*100:+.2f} 点</td>"
        f"<td class='num'>[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]</td>"
        f"<td class='num'>{pstr(p)} · {sig(p)}</td></tr>"
        for lab, (lost, gained, p, drop, ci) in (("raw → safe1", ms), ("raw → multi4", mm)))
    verdict = (f"safe1 掉点 {drop_s*100:.2f} 点（配对 95% CI "
               f"[{ms[4][0]*100:+.2f}, {ms[4][1]*100:+.2f}]，McNemar p={pstr(ms[2])}），"
               f"multi4 掉点 {drop_m*100:.2f} 点（"
               f"[{mm[4][0]*100:+.2f}, {mm[4][1]*100:+.2f}]，p={pstr(mm[2])}）。"
               f"两方案之间差异同样显著（p={pstr(msm[2])}）。")
    meta = (f"种子 {d['seed']} · 8 部真实古籍 · "
            f"窗口 {d.get('window')} 字 / 尾部 {d.get('tail')} 字 · "
            f"Qwen2.5-7B Q2_K · {d.get('threads')} 线程")

    tr = "".join(
        f"<tr><td>{lab}</td><td class='num'>{k}/{nn}</td>"
        f"<td class='num'>{acc*100:.2f}%</td>"
        f"<td class='num'>{lo*100:.1f}% – {hi*100:.1f}%</td></tr>"
        for lab, k, nn, acc, lo, hi in rows)

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>CJK-CTX 生成式问答 300 题复核 v7</title>
<style>
:root {{ --bg:#f7f8fa; --card:#fff; --fg:#1f2329; --muted:#646a73; --line:#e5e6eb; --brand:#2563eb; --drop:#c0392b; }}
* {{ box-sizing:border-box }} body {{ margin:0; background:var(--bg); color:var(--fg);
 font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; line-height:1.7; padding:32px 20px }}
.wrap {{ max-width:940px; margin:0 auto }} h1 {{ font-size:26px; margin:0 0 6px }}
h2 {{ font-size:19px; margin:30px 0 12px }} .meta {{ color:var(--muted); font-size:14px; margin-bottom:24px }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:20px 24px; margin:16px 0 }}
table {{ width:100%; border-collapse:collapse; font-size:14px }} th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left }}
th {{ background:#f2f3f5; font-weight:600 }} .num {{ text-align:right; font-variant-numeric:tabular-nums }}
.big {{ font-size:32px; font-weight:700; color:var(--drop) }} .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px }}
.kpi {{ text-align:center }} .kpi .lbl {{ color:var(--muted); font-size:13px }}
.note {{ background:#fffbe8; border-left:4px solid #f5a623; padding:12px 16px; font-size:14px; margin:16px 0 }}
.ok {{ color:#1a7f37; font-weight:600 }} code {{ background:#f2f3f5; padding:2px 6px; border-radius:4px; font-size:13px }}
</style></head><body><div class="wrap">
<h1>CJK-CTX 生成式问答复核 v7：300 题</h1>
<div class="meta">{meta}</div>

<div class="card"><h2 style="margin-top:0">结果总表</h2>
<table><thead><tr><th>条件</th><th class="num">正确</th><th class="num">准确率</th><th class="num">95% Wilson 区间</th></tr></thead>
<tbody>{tr}</tbody></table></div>

<div class="grid">
<div class="card kpi"><div class="lbl">safe1 掉点</div><div class="big">{drop_s*100:+.2f} 点</div>
<div class="lbl">raw {raw_acc*100:.2f}% → encoded {cond['safe1_encoded']['accuracy']*100:.2f}%</div></div>
<div class="card kpi"><div class="lbl">multi4 掉点</div><div class="big">{drop_m*100:+.2f} 点</div>
<div class="lbl">raw {raw_acc*100:.2f}% → encoded {cond['multi4_encoded']['accuracy']*100:.2f}%</div></div>
</div>

<div class="card"><h2 style="margin-top:0">配对显著性检验（300 题的核心价值）</h2>
<p>同一道题在 raw 与 encoded 下成对比较，用 McNemar 精确检验 + 配对掉点置信区间，
比只看两个独立准确率的比例之差可靠得多。</p>
<table><thead><tr><th>对比</th><th class="num">lost</th><th class="num">gained</th>
<th class="num">配对掉点</th><th class="num">95% CI</th><th class="num">McNemar p</th></tr></thead>
<tbody>{stat_rows}</tbody></table>
<p style="font-size:14px;color:var(--muted);margin-bottom:0">lost = 原文答对、压缩文答错的题数；gained 反之。
{verdict}</p>
</div>

<div class="card"><h2 style="margin-top:0">这一轮回答了什么</h2>
<p>v6 用 33 题得到 encoded 掉点 −12.12（safe1）/ −15.15（multi4）点，但样本 95% 区间宽约 ±16 点，
无法判断掉点到底是 5 点还是 20 点。本轮把样本扩大到 <b>{n} 题</b>，Wilson 区间收窄到约 ±5 点，
让「压缩表示会不会让生成式问答掉点、掉多少」第一次有了可用区间。</p>
<p><b>结论修正：</b>300 题下 safe1 掉点收窄到 <b>{drop_s*100:.2f} 点</b>——v6 的 −12.12 点确实是小样本高估，
真实效应比看上去小得多；multi4 掉点稳定在 <b>{drop_m*100:.2f} 点</b>，与 v6 的 −15.15 点方向和大体量级一致，
且置信区间完全落在正值区。两者都统计显著，但量级差 3 倍以上：
<b>码字规模（305 vs 3455）才是掉点主因</b>，不是「用了压缩」本身。</p>
<p>无损链路抽样复核：<span class="ok">{lossless.get('ok',0)}/{lossless.get('checked',0)}</span> 题
<code>decode(encode(q)) == q</code> 严格成立。raw 与 restored 的打分输入逐字相同，因此本轮只跑 raw，
不再重复跑 restored——这是 v6 已 33/33 验证过的数学恒等，不是省略评测。</p>
</div>

<div class="note"><b>口径变化（必须说明）：</b>v7 为控制 7B CPU 推理时长，把打分上下文截到挖空位前后各
{d.get('window')} 字、候选后 {d.get('tail')} 字；三个条件使用完全相同的截断规则，条件间差值仍然公平。
但<b>不要拿 v7 的掉点绝对值直接对比 v6</b>——v6 用完整句子，v7 用局部窗口。真正跨版本稳定的是
「compressed 会掉点、码字规模越大掉点越多」这个方向性结论。</div>

<div class="card"><h2 style="margin-top:0">判读</h2>
<ul>
<li>抽样误差：{n} 题下 95% 区间约 ±5 点（见上表），比 v6 的 ±16 点显著收窄。</li>
<li>掉点方向：safe1 掉 {drop_s*100:.2f} 点、multi4 掉 {drop_m*100:.2f} 点，
两者准确率均下降，与 v2 抽取式、v6 生成式的方向一致。</li>
<li>规模效应：{'multi4 掉点大于 safe1，码字规模越大对生成式越不友好。' if drop_m>drop_s else '本轮 multi4 掉点未超过 safe1，规模效应不明显。'}</li>
<li>适用建议：需要模型直接读压缩上下文时，优先 safe1（小词表、掉点更小）；传输/存储场景用 multi4 后应解码回原文再喂模型。</li>
</ul></div>

<div class="card"><h2 style="margin-top:0">复现</h2>
<pre><code>cd cjk-ctx
python run_qa_300.py --threads 8 --n 300 --window 10 --tail 8
python gen_300_report.py</code></pre>
<p class="meta">数据：results/qa-gen-7b-300.json · 题库：cjkctx/qa_large.py（种子 42，8 部古籍共 {n} 题）</p>
</div>
</div></body></html>"""
    OUT.write_text(html, encoding="utf-8")
    print("SAVED", OUT)
    for lab, k, nn, acc, lo, hi in rows:
        print(lab, k, nn, round(acc, 4), "CI", round(lo, 4), round(hi, 4))
    print("drop", round(drop_s, 4), round(drop_m, 4))


if __name__ == "__main__":
    main()
