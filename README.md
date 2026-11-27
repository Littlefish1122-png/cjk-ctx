# cjk-ctx

[![PyPI](https://img.shields.io/pypi/v/cjk-ctx.svg)](https://pypi.org/project/cjk-ctx/)
[![GitHub](https://img.shields.io/badge/github-Littlefish1122--png%2Fcjk--ctx-24292f?logo=github)](https://github.com/Littlefish1122-png/cjk-ctx)
[![Reports](https://img.shields.io/badge/reports-online-0F6E56)](https://littlefish1122-png.github.io/cjk-ctx/)

中文专业文献的**可逆压缩 + 领域图谱**上下文层。零第三方依赖，Python 3.10+。
不用 API key、不用 GPU：内置 305 词码表，安装即用；实测在 GPT tokenizer 上省 **12.7% token**，
解码后原文逐字还原。

基准细节：[BENCHMARK.md](https://github.com/Littlefish1122-png/cjk-ctx/blob/main/BENCHMARK.md) ·
在线报告：[littlefish1122-png.github.io/cjk-ctx](https://littlefish1122-png.github.io/cjk-ctx/) ·
[Leaderboard](https://littlefish1122-png.github.io/cjk-ctx/leaderboard.html)


## 30 秒快速开始

```bash
uvx cjk-ctx bench                         # 无需安装、无需 clone，直接从 PyPI 运行

# 或安装后使用
pip install cjk-ctx
cjk-ctx bench                             # 内置样例，零语料也能跑
```

> 已发布：[pypi.org/project/cjk-ctx](https://pypi.org/project/cjk-ctx/)（0.2.2）。
> 下面 MCP 片段的 `uvx cjk-ctx serve` 会从 PyPI 拉取并缓存；国内网络慢时可先
> `pip install cjk-ctx`，再把 command 换成 `cjk-ctx`、args 换成 `["serve"]`。
> 本地源码调试则用 `command: "python"`、`args: ["-m", "cjkctx.cli", "serve"]`、`cwd` 设为仓库目录。

想用真实语料（可选，需 `pip install "cjk-ctx[bench]"` 才有真实 token 计数）：

```bash
cjk-ctx fit /path/to/corpus --out table.json --min-count 5
cjk-ctx compress doc.txt --table table.json --out doc.cjk
cjk-ctx decompress doc.cjk --table table.json --out doc.restored.txt
# doc.restored.txt 与 doc.txt 逐字相同
cjk-ctx index /path/to/corpus --db graph.sqlite
cjk-ctx query 紫微 --db graph.sqlite
cjk-ctx bench /path/to/corpus --out bench.json
```

**默认码表**：包内 `cjkctx/data/default_table.json`（305 个 1-token 码字，从 8 部真实古籍学习而来），
所以 `compress` 不指定 `--table` 也能跑。MCP server 启动时自动加载它；
要换自己的码表，设环境变量 `CJKCTX_TABLE=/path/to/table.json`。

> **码字方案怎么选**
> - `safe1`（305 词，默认）：省 12.7% token，生成式问答掉点不显著（−3.0 点，p=0.12），**直接喂模型用这个**。
> - `multi4`（3455 词）：省 24.9% token，但生成式掉 11 点（显著）。只适合传输/存储，用完必须解码回原文。
> - `PUA`：字符数看着省 22%，实际多花 10% token，已弃用。

## 接入 MCP 客户端

MCP server 提供 6 个工具：`cjk_compress`、`cjk_decompress`、`cjk_index`、`cjk_query`、
`cjk_stats`、`cjk_domains`（列出可用领域词表）。
command 统一为 `uvx`，args 为 `["cjk-ctx", "serve"]`；码表可经 `env.CJKCTX_TABLE` 覆盖。
`table_id` 默认仅内存有效（重启后失效）；设置 `CJKCTX_TABLE_DIR=/path/to/dir` 可跨进程持久化。
领域词表可用 `CJKCTX_DOMAIN=mingli,history` 预选，或用 `CJKCTX_DOMAIN_DIR` 加载本地 PR 草稿包。

<details><summary>Claude Desktop / Claude Code</summary>

配置文件位置：macOS `~/Library/Application Support/Claude/claude_desktop_config.json`，
Windows `%APPDATA%\Claude\claude_desktop_config.json`。

```json
{
  "mcpServers": {
    "cjk-ctx": {
      "command": "uvx",
      "args": ["cjk-ctx", "serve"]
    }
  }
}
```

Claude Code 用 `claude mcp add cjk-ctx -- uvx cjk-ctx serve`。

</details>

<details><summary>WorkBuddy</summary>

配置文件：`~/.workbuddy/mcp.json`（若已有其他 server，把 `cjk-ctx` 合并进 `mcpServers`，不要覆盖）。

```json
{
  "mcpServers": {
    "cjk-ctx": {
      "command": "uvx",
      "args": ["cjk-ctx", "serve"]
    }
  }
}
```

写入后需到连接器管理页右上角自定义连接器入口点「信任」才会生效，不会自动激活。

</details>

<details><summary>Cursor</summary>

配置文件：项目根 `.cursor/mcp.json`（仅当前项目）或 `~/.cursor/mcp.json`（全局）。

```json
{
  "mcpServers": {
    "cjk-ctx": {
      "command": "uvx",
      "args": ["cjk-ctx", "serve"]
    }
  }
}
```

</details>

<details><summary>Codex（CLI / IDE 扩展共用配置）</summary>

最快：`codex mcp add cjk-ctx -- uvx cjk-ctx serve`。
或编辑 `~/.codex/config.toml`（项目级用 `.codex/config.toml`，仅受信任项目加载；已有配置请合并，不要覆盖）：

```toml
[mcp_servers.cjk-ctx]
command = "uvx"
args = ["cjk-ctx", "serve"]
# env = { CJKCTX_DOMAIN = "mingli,history" }
```

`codex mcp list` 查看服务器，TUI 里 `/mcp` 查看当前工具。

</details>

<details><summary>MiniMax Code</summary>

配置文件：`~/.minimax/mcp.json`（也可在插件管理 → MCP Servers 中用 JSON 模式粘贴；已有配置请合并）。

```json
{
  "mcpServers": {
    "cjk-ctx": {
      "type": "stdio",
      "command": "uvx",
      "args": ["cjk-ctx", "serve"],
      "enabled": true,
      "description": "中文可逆压缩 + 领域图谱"
    }
  }
}
```

`mcode mcp list --human` 查看状态，`mcode mcp tools cjk-ctx` 查看暴露的工具。

</details>

<details><summary>DeepSeek Harness（官方 MCP 客户端插件）</summary>

在所用 profile 的 `$DSH_HOME/profiles/<profile>/cordis.patch.yml` 中追加一条（保留已有配置）：
`serverName` 只允许 `[A-Za-z0-9_-]{1,32}`，工具会以 `mcp__cjk_ctx__cjk_compress` 这样的名字出现。

```yaml
- id: mcp-cjk-ctx
  name: '@deepseek-ai/dsh-mcp-client'
  config:
    serverName: cjk_ctx
    transport: stdio
    command: uvx
    args: ['cjk-ctx', 'serve']
    failOnStartupError: true
```

需要绝对路径时可把 command 改成 `python`、args 改成 `['-m', 'cjkctx.cli', 'serve']` 并加 `cwd`。

</details>

<details><summary>DeepSeek Code（社区客户端，注意能力边界）</summary>

配置位于 `.deepseek-code.json`：

```json
{
  "provider": "deepseek",
  "model": "deepseek-chat",
  "apiKey": "env:DEEPSEEK_API_KEY",
  "mcpServers": {
    "cjk-ctx": {
      "command": "uvx",
      "args": ["cjk-ctx", "serve"],
      "enabled": true
    }
  }
}
```

⚠️ 该社区项目的文档明确写着目前只实现了 MCP 配置与 TUI 开关（`/mcp`），
agent loop **尚未真正执行 MCP 工具调用**；要实际调用请选上面任一宿主。
DeepSeek 网页/API 本身不是 MCP 客户端——它们只是模型服务，需要一个 MCP 宿主。

</details>

<details><summary>其他 JSON 客户端（Cherry Studio 等）</summary>

凡支持 `mcpServers` JSON 导入的客户端可直接粘贴下面这段（路径按客户端要求填写）：

```json
{
  "mcpServers": {
    "cjk-ctx": {
      "command": "uvx",
      "args": ["cjk-ctx", "serve"]
    }
  }
}
```

</details>

本地源码调试时可把 command 换成 `python`，args 换成 `["-m", "cjkctx.cli", "serve"]`，cwd 设为仓库目录。

## 为什么是这个方向

通用 token 压缩（headroom 80k / caveman 122k）和代码知识图谱（graphify 152k）都已是红海，
但 headroom 明文承认对散文压缩很少奏效，且现有图谱只索引代码。中文专业文献（古籍、命理、
招投标、法律）是可验证的空白，也是本项目的切入点。

## 三种分发形态

- **库**：`from cjkctx.codec import ReversibleCodec`（核心零依赖，内置默认码表）
- **CLI**：`cjkctx --help` 或 `python -m cjkctx.cli --help`
- **MCP**：`cjkctx serve`（stdio JSON-RPC，6 个工具）

## 领域词表包（社区可 PR）

实体抽取规则已从代码里搬出，改为包内 JSON：`cjkctx/data/domains/{general,mingli,history,bidding,legal}.json`。
`general` 是默认基线，领域包叠加在其上（领域实体优先匹配）。贡献新领域只需新增一个 JSON，
见 [CONTRIBUTING.md](CONTRIBUTING.md)；合入后随 wheel 一起分发。

```bash
cjk-ctx domains                          # 列出所有包
cjk-ctx domains --validate               # 校验 schema / 正则安全
cjk-ctx domains --show mingli            # 查看某个包
cjk-ctx index corpus/ --domain mingli,history --db graph.sqlite
# 草稿包本地试用，不改源码：
CJKCTX_DOMAIN_DIR=/path/to/drafts cjk-ctx index corpus/ --domain yourdomain --db graph.sqlite
```

## 设计取舍

- **保护字**：`乾坤艮兑震巽坎离` 默认排除在短语替换外，避免被繁简/异体字归并误伤。
- **无损可逆**：1-token 安全码字（兼容旧私用区表）映射回原词，`decode(encode(x)) == x`；
  CLI 关闭平台换行转换，Windows 上也保证字节级一致。
- **图谱**：MVP 用 SQLite 存共现边，零依赖；实体规则来自可 PR 的领域词表包；
  规模化后可平滑替换为图数据库。
- **基准诚实性**：字符级压缩率 ≠ 模型 token 节省率。`bench.py` 的 `note` 已标注，
  生产评估必须换真实 tokenizer 并补语义保持评测。

## 第一版基准结果（2026-11-23）

见 `BENCHMARK.md` 与 `docs/bench-v1-token.html`。8 部真实古籍 / 127.9 万字，全部无损：

| 方案 | 字符节省 | cl100k 净收益 | o200k 净收益 |
|---|---:|---:|---:|
| PUA 4000 词 | 21.97% | +0.34% | **-10.29%** |
| PUA 等规模 305 词 | 8.96% | +0.65% | -2.25% |
| 1-token 码字 305 词 | 8.96% | **+12.73%** | **+10.81%** |

**核心结论：字符压缩率会骗人。** PUA 码字在 cl100k 是 3 token、o200k 是 2 token，
导致"省了 22% 字符"反而多花 10% token。改用 1-token 安全符号后同样字符压缩变成正收益。
词表传输成本已计入；盈亏平衡点约 4~8 万字。

指定 1-token 码字空间（需在有 tiktoken 的环境）：

```python
import tiktoken
from cjkctx.codec import ReversibleCodec, CodecTable
from cjkctx.symbols import safe_single_token_symbols
encs = [tiktoken.get_encoding(n) for n in ("cl100k_base", "o200k_base")]
syms = [s for s in safe_single_token_symbols(encs) if s not in set(text)]
codec = ReversibleCodec(ngram=(2,6), min_count=5, max_phrases=len(syms),
                        alphabet="custom", symbols=syms).fit([text])
code, table = codec.encode(text)
assert codec.decode(code, table) == text
```

## v2 下游问答评测

见 `BENCHMARK.md` 的 v2 章节与 `results/qa-v2.json`。84 题完形填空抽取问答，三条件对照：

| 方案 | 原文 | 压缩文 | 解码还原 | 掉点 |
|---|---:|---:|---:|---:|
| 1-token 码字 | 89.29% | 90.48% | 89.29% | +1.19（不降） |
| PUA 码字 | 89.29% | 85.71% | 89.29% | -3.58 |

**码字选择同时影响 token 成本与下游准确率，方向一致**；解码后语义 100% 恢复。注意这是抽取式检索代理指标，非生成式 LLM 问答。

```bash
python - <<'PY'
from cjkctx.qa import run_qa_benchmark
r = run_qa_benchmark("corpus", per_doc=30)   # 双方案 × 三条件
print(r["summary"])
PY
```

## v3 码字空间扩展

见 `BENCHMARK.md` 的 v3 章节与 `docs/bench-v3-codes.html`。从 BPE 词表挖定长 4 字母的 1-token 码字，容量从 305 扩到 3,455：

| 方案 | 词表 | cl100k 净收益 | o200k 净收益 | 下游掉点 |
|---|---:|---:|---:|---:|
| safe1 单字符 | 305 | +12.73% | +10.81% | +1.19 |
| multi4 多字符 | 3455 | **+24.86%** | **+20.37%** | −3.58 |

**token 收益翻倍，但下游掉 3.58 点**——码字形态在"token 成本 vs 下游准确率"的权衡曲线上选点。下游会解码（传输/存储）用 multi4；直接喂检索器（RAG）用 safe1；PUA 弃用。字符数在 multi4 下反而增加 32.87%，彻底证明它是无效指标。盈亏平衡点升到 10~20 万字。

```python
from cjkctx.symbols import multi_char_codes
codes, stats = multi_char_codes(encs, corpus_texts)  # 3455 个定长码字
codec = ReversibleCodec(ngram=(2,6), min_count=5, max_phrases=len(codes),
                        alphabet="custom", symbols=codes).fit(corpus)
```

## v3.1 帕累托权衡曲线

见 `BENCHMARK.md` 的 v3.1 章节与 `docs/bench-v3-pareto.html`。扫描 7 个词表规模 + 单字符参考点，全部 8/8 无损：

| 规模 | cl100k 收益 | 下游掉点 |
|---|---:|---:|
| safe1 单字符 305 | +9.29% | −1.19 |
| 4 字母 1000（甜点） | +16.13% | −1.19 |
| 4 字母 1600（拐点） | +18.20% | 0.00 |
| 4 字母 3455（峰值） | +21.38% | +3.58 |

**甜点是 1000 词**：+16.1% 收益且不掉点，比峰值只少 5 点收益却保住下游质量。规模是主因、形态是次因（单字符 305 与 4 字母 305 收益几乎相同）。边际收益递减、边际掉点递增，典型权衡曲线。选点规则：RAG 取 1000，传输/存储取 3455。

修了一个硬 bug：早期混合长度码字会因原文 ASCII 字母触发解码歧义导致有损；改为纯定长后全规模无损。**定长 = 前缀无关 = 可逆**。

```python
from cjkctx.pareto import run
r = run("corpus", scales=[305, 600, 1000, 1600, 2200, 2800, 3455])
print(r["pareto"])  # 帕累托前沿
```

## v4 五模型 tokenizer 验证

见 `BENCHMARK.md` 的 v4 章节与 `docs/bench-v4-tokenizers.html`。Qwen/GLM/DeepSeek 的 tokenizer.json 放在 `tokenizers/`，用 `tokenizers` 0.23.3 加载（非核心依赖，缺失不影响 MVP）。

| 策略 | 词表 | cl100k | Qwen | GLM | DeepSeek |
|---|---:|---:|---:|---:|---:|
| PUA 4000 | 4000 | +0.34% | −22.21% | −21.77% | −23.91% |
| safe1_5way | 298 | +12.65% | +7.65% | +7.06% | +6.77% |
| multi4_5way | 2793 | +23.76% | +14.87% | +13.37% | +12.59% |

**收益在国产模型上缩水约一半但依然为正**：国产 tokenizer 中文密度 0.88 token/字（cl100k 1.39），分母变小。只有 DeepSeek 挑剔（拒绝 19% 的 4 字母码字），筛掉后反而从 +10.03% 升到 +12.59%。面向国产报 +7~15%，面向 GPT 报 +15~25%，PUA 彻底弃用。

```python
from cjkctx.zh_tokenizers import Bundle
from cjkctx.zh_bench import run
b = Bundle()                          # 5 个 tokenizer 统一计数
r = run("corpus", min_count=5)        # 5 策略 × 5 模型（约 3 分钟）
```

## v5/v6 生成式问答复核（已完成）

- **v5**（`docs/bench-v5-gen-qa.html`）：0.5B ONNX INT4，33 题 `restored` 与 `raw` 逐题答案 33/33 一致；但 0.5B 有严重位置偏置（24/33 选 B），letter 版准确率不可信，全量 logprob 因内存 `bad allocation` 未跑完，诚实标注未发布。
- **v6**（`docs/bench-v6-7b.html`）：换 Qwen2.5-7B-Instruct Q2_K GGUF（2.9GB）+ llama.cpp 内存映射，ctypes 直调 C API，用「候选回填原位 + 逐 token 平均 logprob」彻底消除位置偏置；四个候选严格等长，前缀 KV 跨候选复用。33 题 × 2 方案全量跑完：

| 方案 | raw | restored | encoded | raw=restored 逐题一致 | encoded 改变答案 |
|---|---:|---:|---:|---:|---:|
| safe1（305 短语） | 84.85% | 84.85% | 72.73% | 33/33 | 6/33 |
| multi4（3455 短语） | 84.85% | 84.85% | 69.70% | 33/33 | 7/33 |

**结论**：无损解码在生成式层面零损伤（逐题完全一致）；压缩表示本身会掉 12–15 点，码字规模越大掉点越多，与抽取式方向一致。33 题抽样误差 ±8 点，只作方向性证据。

代码 `cjkctx/llm_7b.py`、`cjkctx/llm_gen.py`、`run_qa_7b.py`，数据 `results/qa-gen-7b-{safe1,multi4}.json`。复现：下载 Qwen2.5-7B-Instruct-GGUF 的 `qwen2.5-7b-instruct-q2_k.gguf` 到 `local_model/`，llama.cpp b12676 win-cpu-x64 解压到 `llama/`，然后 `python run_qa_7b.py --scheme safe1` 与 `--scheme multi4`。

## v7 300 题大样本复核（已完成）

见 `docs/bench-v7-300q.html`。v6 只有 33 题、区间 ±16 点，掉点数字不可靠。
新题库 `cjkctx/qa_large.py` 用三层切分（句末标点 → 句中标点 → 无标点长段滑窗）解决四库本整篇仅 1 句、
五行大义句子过短的问题，8 部书稳定产出 330 题（取 300）。restored 因数学恒等跳过，raw 两方案共用，
一次加载模型跑完三组，全量约 89 分钟 CPU。

| 条件 | 正确 | 准确率 | 95% Wilson |
|---|---:|---:|---:|
| raw 原文 | 243/300 | 81.00% | 76.2–85.0% |
| safe1 压缩文 | 232/300 | 77.33% | 72.3–81.7% |
| multi4 压缩文 | 204/300 | 68.00% | 62.5–73.0% |

McNemar 配对检验：**safe1 掉 3.67 点**（CI [+0.85, +6.48]，p=0.0192）、
**multi4 掉 13.00 点**（CI [+8.38, +17.62]，p<0.0001），两方案间差异也显著（p=0.000128）。
**结论修正**：v6 的 safe1 −12.12 点是小样本高估；掉点主因是码字规模（305 vs 3455）而非压缩本身，
小词表压缩对生成式几乎无损，大词表必须解码后再喂模型。

⚠️ 口径：v7 为控制 CPU 时长把上下文截到挖空位前后各 10 字 / 候选后 8 字（v6 用整句），
条件间差值仍公平，但**掉点绝对值不可与 v6 直接对比**。无损抽样 76/76 通过。

代码 `run_qa_300.py`、`cjkctx/qa_large.py`、`gen_300_report.py`，数据 `results/qa-gen-7b-300.json`。
复现：`python run_qa_300.py --threads 8 --n 300 --window 10 --tail 8`。

## v8 完整上下文口径复核（已完成）

见 `docs/bench-v8-300q-v6caliber.html`。按 v6 的完整上下文口径
（`--window 0 --tail 16`）重跑**同一批 300 题**，消除 v7 的局部窗口差异，与 v6、v7 三方对比。

| 版本 | 题库 | 打分口径 | raw | safe1 掉点 | multi4 掉点 |
|---|---|---|---:|---:|---:|
| v6 | 33 题（旧） | 完整上下文 | 84.85% | +12.12 | +15.15 |
| v7 | 300 题（新） | 10 字窗口 | 81.00% | +3.67 | +13.00 |
| v8 | 300 题（新） | 完整上下文 | 81.67% | +3.00 | +11.00 |

v8 详细：raw 245/300 = 81.67%、safe1 236/300 = 78.67%、multi4 212/300 = 70.67%；
McNemar safe1 掉 3.00 点（CI [−0.38, +6.38]，p=0.122 **不显著**）、
multi4 掉 11.00 点（CI [+6.14, +15.86]，p<0.0001 显著），两方案差异 p=0.0015。

**结论**：v7↔v8 是同一批 300 题、同一码表、同一实现的单变量对照（只换口径），
逐题配对显示口径效应**全部不显著**（掉点差 safe1 −0.67 点 p=0.71、multi4 −2.00 点 p=0.38；
raw/safe1/multi4 三条件自身 p=0.79/0.52/0.26）。因此 v6 的 −12/−15 主要是
33 题小样本波动与题库差异（两题库同题 **0 道**、仅 6 句原句重叠）造成，**不是上下文口径造成**。
三轮 raw 区间高度重叠，方向性结论稳定：掉点主因是码字规模（305 vs 3455）。

⚠️ 代价与口径：完整上下文下 300 题跑 114 分钟（i5-8250U 无 GPU、Q2_K 纯 CPU），
n_ctx 提到 256 以容纳最长 137 token 的样本；无损抽样 76/76 通过。
代码 `gen_v8_report.py`，数据 `results/qa-gen-7b-300-v6caliber.json`。
复现：`python run_qa_300.py --threads 8 --ctx 256 --n 300 --window 0 --tail 16 --version v8 --out results/qa-gen-7b-300-v6caliber.json`。

## 仓库结构

```
cjkctx/        核心包（零依赖）：codec 编解码、symbols 码字搜索、graph 图谱、mcp_server、domains 领域包
cjkctx/data/   内置 305 词默认码表 + 5 个领域词表 JSON
docs/          11 个自包含 HTML 报告（GitHub Pages 的来源目录）
results/       所有基准的原始 JSON，报告由脚本从这里生成
corpus/        8 部真实古籍（127.9 万字，公开领域底本）
tests/         领域包校验与无损往返回归测试
*.py（根目录）  生成报告、跑 7B 评测的脚本
```

不进仓库：`local_model/`（7B GGUF，3.3 GB）、`tokenizers/`（真实词表，34 MB）、`llama/`（运行时），
复现时按 `BENCHMARK.md` 的复现章节自行下载。

## 文档与报告

所有基准报告都是自包含静态 HTML，源码在 `docs/`，已通过 GitHub Pages 上线
（<https://littlefish1122-png.github.io/cjk-ctx/>），离线时直接双击文件也能读：

| 页面 | 内容 |
|---|---|
| [`index.html`](https://littlefish1122-png.github.io/cjk-ctx/) | 报告索引页（关键数字 + 阅读顺序） |
| [`bench-v1-token.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v1-token.html) | v1 真实语料 token 收益 |
| [`bench-v2-qa.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v2-qa.html) | v2 抽取式问答 |
| [`bench-v3-codes.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v3-codes.html) | v3 码字扩到 3455 词 |
| [`bench-v3-pareto.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v3-pareto.html) | v3.1 帕累托权衡曲线 |
| [`bench-v4-tokenizers.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v4-tokenizers.html) | v4 五模型 tokenizer |
| [`bench-v5-gen-qa.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v5-gen-qa.html) | v5 生成式复核（0.5B） |
| [`bench-v6-7b.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v6-7b.html) | v6 7B logprob 复核 |
| [`bench-v7-300q.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v7-300q.html) | v7 300 题（窗口口径） |
| [`bench-v8-300q-v6caliber.html`](https://littlefish1122-png.github.io/cjk-ctx/bench-v8-300q-v6caliber.html) | v8 300 题（完整上下文口径） |
| [`leaderboard.html`](https://littlefish1122-png.github.io/cjk-ctx/leaderboard.html) | 综合榜单 |


## 下一步

1. ~~在完整上下文口径下重跑 300 题~~ → **v8 已完成**（口径效应不显著，掉点归因于样本量/题库差异）。
2. ~~打包安装 + MCP 接入 + 榜单页~~ → **已完成**（`pyproject.toml`、三份 MCP 配置、`CJK-CTX-Leaderboard.html`）。
3. ~~发布到 PyPI~~ → **已完成**：`cjk-ctx 0.2.2` 已发布到
   [pypi.org/project/cjk-ctx](https://pypi.org/project/cjk-ctx/)，`uvx cjk-ctx` / `pip install cjk-ctx`
   均为真实入口；wheel 与 sdist 的 twine check、干净 venv 安装、MCP 握手全部通过。
4. ~~把实体规则外置为可贡献的领域词表~~ → **已完成**：5 个内置包（通用/命理/史学/招投标/法律）、
   CLI `domains`、MCP `cjk_domains`、环境变量覆盖、安全校验与 8 项测试；见 `CONTRIBUTING.md`。
5. 语料扩到 137 部全库，按部类分层报告。
6. ~~开源到 GitHub~~ → **已完成**：<https://github.com/Littlefish1122-png/cjk-ctx>（公开，MIT），
   报告归档 `docs/` 并开 Pages 上线；仓库 74 个文件 / 4.9 MB，模型与词表已排除。
