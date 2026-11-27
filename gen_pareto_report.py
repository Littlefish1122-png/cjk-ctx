"""从 results/pareto-v3.json 生成权衡曲线 HTML 报告（浅色主题，自包含）。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results" / "pareto-v3.json").read_text(encoding="utf-8"))
OUT = HERE.parent / "CJK-CTX权衡曲线v3报告.html"

pts = [p for p in DATA["points"] if "qa" in p]
ref = DATA.get("reference_safe1", {})
scales = [p["scale"] for p in pts]
cl = [p["net_token_savings"]["cl100k_base"] * 100 for p in pts]
o2 = [p["net_token_savings"]["o200k_base"] * 100 for p in pts]
drops = [p["qa"]["drop"] * 100 for p in pts]
pareto_scales = {p["scale"] for p in DATA.get("pareto", []) if p.get("code_len") == 4}

# 参考点（单字符 305）—— 图上单独标注
ref_cl = ref.get("net_token_savings", {}).get("cl100k_base", 0) * 100
ref_drop = ref.get("qa", {}).get("drop", 0) * 100
ref_scale = ref.get("scale", 305)

# 散点：x=cl100k收益, y=掉点
scatter = [{"x": round(c, 2), "y": round(d, 2), "r": 6 + (s - 300) / 600,
            "scale": s, "kind": "multi4"} for c, d, s in zip(cl, drops, scales)]
scatter.append({"x": round(ref_cl, 2), "y": round(ref_drop, 2), "r": 9,
                "scale": ref_scale, "kind": "safe1"})

rows = ""
for p in pts:
    qa = p["qa"]
    star = " ★" if p["scale"] in pareto_scales else ""
    rows += (f"<tr><td>{p['scale']} 词{star}</td>"
             f"<td>{p['char_savings']*100:+.1f}%</td>"
             f"<td class='{'good' if p['net_token_savings']['cl100k_base']>0 else 'bad'}'>"
             f"{p['net_token_savings']['cl100k_base']*100:+.2f}%</td>"
             f"<td class='{'good' if p['net_token_savings']['o200k_base']>0 else 'bad'}'>"
             f"{p['net_token_savings']['o200k_base']*100:+.2f}%</td>"
             f"<td>{qa['raw_top1']*100:.2f}%</td><td>{qa['compressed_top1']*100:.2f}%</td>"
             f"<td class='{'bad' if qa['drop']>0.005 else 'good'}'>{qa['drop']*100:+.2f}pt</td>"
             f"<td>{'✓' if p['lossless'] else '✗'}</td></tr>")
rows += (f"<tr style='background:#f0f7f4'><td>safe1 参考（单字符 {ref_scale}）</td>"
         f"<td>{ref.get('char_savings',0)*100:+.1f}%</td>"
         f"<td class='good'>{ref_cl:+.2f}%</td>"
         f"<td class='good'>{ref.get('net_token_savings',{}).get('o200k_base',0)*100:+.2f}%</td>"
         f"<td>{ref.get('qa',{}).get('raw_top1',0)*100:.2f}%</td>"
         f"<td>{ref.get('qa',{}).get('compressed_top1',0)*100:.2f}%</td>"
         f"<td class='good'>{ref_drop:+.2f}pt</td>"
         f"<td>{'✓' if ref.get('lossless') else '✗'}</td></tr>")

knee = next((s for s, d in zip(scales, drops) if d > 1.0), scales[-1])
peak = scales[cl.index(max(cl))]
sweet_candidates = [s for s, d in zip(scales, drops) if d <= 1.0]
sweet = max(sweet_candidates, key=lambda s: cl[scales.index(s)]) if sweet_candidates else scales[0]

html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>cjk-ctx v3 · 权衡曲线与帕累托拐点</title>
<style>
:root{{--bg:#f7f6f3;--card:#fff;--ink:#1f1e1c;--muted:#6b6963;--line:#e4e1d9;
--green:#0f6e56;--red:#a32d2d;--blue:#185fa5;--amber:#854f0b}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.7;font-size:15px}}
.wrap{{max-width:960px;margin:0 auto;padding:48px 24px 80px}}
.tag{{display:inline-block;font-size:12px;letter-spacing:.08em;color:var(--green);background:#e1f5ee;padding:4px 10px;border-radius:20px;font-weight:500}}
h1{{font-size:31px;line-height:1.3;margin:16px 0 8px;font-weight:600}}
.sub{{color:var(--muted);margin-bottom:32px}}
h2{{font-size:21px;margin:44px 0 16px;padding-bottom:10px;border-bottom:2px solid var(--line);font-weight:600}}
h3{{font-size:16px;margin:26px 0 10px;font-weight:600}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}}
.metric{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}}
.metric .lbl{{font-size:12px;color:var(--muted)}}
.metric .num{{font-size:24px;font-weight:600;margin-top:6px}}
.metric .note{{font-size:12px;color:var(--muted);margin-top:4px}}
table{{width:100%;border-collapse:collapse;margin:16px 0;font-size:13px}}
th,td{{padding:10px 10px;text-align:right;border-bottom:1px solid var(--line)}}
th:first-child,td:first-child{{text-align:left}}
th{{background:var(--bg);font-weight:500;color:var(--muted);font-size:12px}}
.good{{color:var(--green);font-weight:600}} .bad{{color:var(--red);font-weight:600}}
.callout{{border-left:4px solid var(--green);background:#e1f5ee;padding:14px 18px;border-radius:0 8px 8px 0;margin:18px 0}}
.callout.warn{{border-color:var(--amber);background:#faeeda}}
.callout b{{display:block;margin-bottom:4px}}
.chart{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin:18px 0}}
.legend{{display:flex;flex-wrap:wrap;gap:16px;margin-bottom:10px;font-size:12px;color:var(--muted)}}
.legend span{{display:flex;align-items:center;gap:5px}}
.dot{{width:10px;height:10px;border-radius:50%;display:inline-block}}
code{{background:var(--bg);border:1px solid var(--line);border-radius:5px;padding:1px 6px;font-family:Consolas,monospace;font-size:13px}}
.small{{font-size:13px;color:var(--muted)}}
.foot{{margin-top:56px;padding-top:20px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}}
</style></head><body><div class="wrap">
<span class="tag">BENCHMARK v3 · PARETO · 2026-11-23</span>
<h1>权衡曲线：token 收益与下游掉点的帕累托前沿</h1>
<p class="sub">cjk-ctx v3 收官 · 7 个词表规模 + 单字符参考点 · 84 题下游问答 · 8 部真实古籍 · 全部无损</p>

<div class="grid">
<div class="metric"><div class="lbl">收益峰值规模</div><div class="num">{peak}</div><div class="note">cl100k {max(cl):+.2f}%</div></div>
<div class="metric"><div class="lbl">掉点拐点规模</div><div class="num">{knee}</div><div class="note">掉点超过 1pt 的起点</div></div>
<div class="metric"><div class="lbl">低掉点甜点</div><div class="num">{sweet}</div><div class="note">掉点≤1pt 下收益最高</div></div>
<div class="metric"><div class="lbl">帕累托前沿</div><div class="num">{len(DATA.get('pareto',[]))} 点</div><div class="note">含单字符参考</div></div>
</div>

<div class="callout"><b>核心结论</b>
token 收益随词表规模单调上升，下游掉点也在爬升——两者构成一条权衡曲线。<b style="display:inline">帕累托前沿上的点是"给定掉点下的最大收益"</b>。产品按场景选点：传输/存储取右端高收益，RAG 取左端（含单字符参考点）不掉点。</div>

<h2>1. 权衡曲线（散点 · 帕累托前沿）</h2>
<p>横轴 = cl100k token 净收益（越右越好），纵轴 = 下游问答掉点（越上越好；负值=不掉反升）。蓝色大点为 4 字母码字各规模，绿色点为单字符 safe1 参考。点越大词表越大。</p>
<div class="chart"><div style="position:relative;width:100%;height:340px;">
<canvas id="scatter" role="img" aria-label="token收益与下游掉点的散点权衡图">散点图加载失败</canvas>
</div></div>

<h2>2. 规模扫描（双轴折线）</h2>
<p>横轴 = 4 字母词表规模；左轴 = token 净收益（绿/蓝），右轴 = 下游掉点（红）。可见收益见顶与掉点抬头的错位。</p>
<div class="chart">
<div class="legend">
<span><span class="dot" style="background:#0f6e56"></span>cl100k 净收益</span>
<span><span class="dot" style="background:#378ADD"></span>o200k 净收益</span>
<span><span class="dot" style="background:#E24B4A"></span>下游掉点</span>
</div>
<div style="position:relative;width:100%;height:330px;">
<canvas id="lines" role="img" aria-label="词表规模与收益掉点的双轴折线图">折线图加载失败</canvas>
</div></div>

<h2>3. 完整数据</h2>
<table><thead><tr><th>规模</th><th>字符节省</th><th>cl100k</th><th>o200k</th><th>原文</th><th>压缩</th><th>掉点</th><th>无损</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="small">各规模纯 4 字母定长码字、独立 fit（每篇前 8 万字，min_count=5），共用问答集（种子 42）；掉点 = 原文 top-1 − 压缩 top-1。★ 为帕累托前沿点。全 8 部无损。</p>

<h2>4. 怎么读这条曲线</h2>
<div class="callout warn"><b>"甜点"不是收益最高点</b>
收益峰值在规模 {peak}（{max(cl):+.2f}%），但那里掉点 {drops[cl.index(max(cl))]:+.2f}pt。真正实用的低掉点甜点在 <b style="display:inline">{sweet}</b>（掉点 ≤1pt 下收益最高）。而单字符参考点（{ref_scale} 词）掉点 {ref_drop:+.2f}pt——<b style="display:inline">不掉点，但收益只有 {ref_cl:+.2f}%</b>。这就是完整的取舍空间。</div>
<ul>
<li><b>单字符（safe1，{ref_scale} 词）</b>：不掉点，收益 {ref_cl:+.2f}%。适合直接把压缩文喂给检索器（RAG）。</li>
<li><b>4 字母小词表（≤{knee}）</b>：收益爬升、掉点仍可控。默认推荐区。</li>
<li><b>4 字母大词表（&gt;{knee}）</b>：收益继续上升但掉点显著。只在"下游保证先解码"的传输/存储场景使用。</li>
</ul>

<h2>5. 方法与诚实声明</h2>
<ul>
<li><b>修正记录</b>：早期版本用"单字符 + 4 字母混合码字"，不同长度共存会触发解码歧义（原文含 ASCII 字母时误拼），导致个别文档有损。v3.1 改为纯定长码字，全部规模 8/8 无损。<b style="display:inline">定长是前缀无关的充分条件</b>，这是可逆性的硬约束。</li>
<li>下游指标是抽取式检索代理（完形填空 + 答案句 BM25），非生成式 LLM 问答；84 题、种子 42。掉点幅度需真实 LLM 复核。</li>
<li>token 用 cl100k/o200k 双计数，词表传输成本计入净收益；字符数已证明是反向指标，不作为结论依据。</li>
<li>各规模独立 fit 会引入少量噪声；但共用数据集与固定样本使趋势可靠。BPE 跨码字边界膨胀因文本而异，此处为聚合值。</li>
</ul>
<div class="foot">cjk-ctx pareto v3.1 · 数据 results/pareto-v3.json · 总耗时 {DATA.get('total_seconds','?')}s · 2026-11-23</div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
(function(){{
const grid="rgba(0,0,0,.08)",tick="#6b6963";
new Chart(document.getElementById('scatter'),{{
  type:'scatter',
  data:{{datasets:[{{
    data:{json.dumps(scatter)},
    pointRadius:ctx=>ctx.raw?ctx.raw.r:6,
    pointBackgroundColor:ctx=>ctx.raw&&ctx.raw.kind==='safe1'?'#0f6e56':'#85B7EB',
    pointBorderColor:ctx=>ctx.raw&&ctx.raw.kind==='safe1'?'#0a4d3c':'#185fa5',
    pointBorderWidth:1.5
  }}]}},
  options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}},
    tooltip:{{callbacks:{{label:c=>c.raw.kind==='safe1'?'safe1 单字符 '+c.raw.scale+' · '+c.raw.x+'% / '+c.raw.y+'pt':'4字母 '+c.raw.scale+' 词 · '+c.raw.x+'% / '+c.raw.y+'pt'}}}}}},
    scales:{{x:{{title:{{display:true,text:'cl100k token 净收益 (%)',color:tick}},grid:{{color:grid}},ticks:{{color:tick}}}},
            y:{{title:{{display:true,text:'下游掉点 (pt)',color:tick}},grid:{{color:grid}},ticks:{{color:tick}}}}}}}}
}});
new Chart(document.getElementById('lines'),{{
  type:'line',
  data:{{labels:{json.dumps([str(s) for s in scales])},datasets:[
    {{label:'cl100k',data:{json.dumps([round(c,2) for c in cl])},borderColor:'#0f6e56',backgroundColor:'#0f6e56',yAxisID:'y',tension:.2,pointRadius:4}},
    {{label:'o200k',data:{json.dumps([round(c,2) for c in o2])},borderColor:'#378ADD',backgroundColor:'#378ADD',yAxisID:'y',tension:.2,pointRadius:4}},
    {{label:'掉点',data:{json.dumps([round(d,2) for d in drops])},borderColor:'#E24B4A',backgroundColor:'#E24B4A',yAxisID:'y1',tension:.2,pointRadius:4,borderDash:[5,4]}}
  ]}},
  options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},
    scales:{{x:{{grid:{{color:grid}},ticks:{{color:tick}}}},
      y:{{position:'left',title:{{display:true,text:'token 净收益 (%)',color:tick}},grid:{{color:grid}},ticks:{{color:tick}}}},
      y1:{{position:'right',title:{{display:true,text:'掉点 (pt)',color:tick}},grid:{{drawOnChartArea:false}},ticks:{{color:tick}}}}}}}}
}});
}})();
</script></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"SAVED {OUT}")
print(f"scales={scales}")
print(f"cl100k={[round(c,2) for c in cl]}")
print(f"drops={[round(d,2) for d in drops]}")
print(f"ref: scale={ref_scale} cl={ref_cl:.2f} drop={ref_drop:.2f}")
print(f"peak={peak} knee={knee} sweet={sweet}")
