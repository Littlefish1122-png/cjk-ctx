# 贡献指南

欢迎 PR，尤其是**领域词表包**：这是本项目最需要社区沉淀的部分。
核心原则：零第三方依赖、无损可逆、规则可审查。

## 一、新增领域词表包

1. 在 `cjkctx/data/domains/` 新增 `<id>.json`。`id` 只能含小写字母、数字、`-`、`_`，
   长度 ≤ 32，且以字母/数字开头。已有：`general`（基线）、`mingli`、`history`、
   `bidding`、`legal`。
2. JSON 结构（UTF-8，ASCII 直引号）：

```json
{
  "schema": 1,
  "id": "yourdomain",
  "title": "领域中文名",
  "description": "一句话说明适用语料与实体范围",
  "patterns": {
    "EntityKind": "(实体一|实体二|实体三)",
    "AnotherKind": "(规则二)"
  }
}
```

3. 约束（由 `cjkctx.domains.validate_pack` 自动检查）：
   - `patterns` 1~64 项；单条正则 ≤ 800 字符；类型名匹配 `^[A-Za-z][A-Za-z0-9_]{0,31}$`。
   - **禁止命名组、后向引用**（`(?P<...)`、`(?<...>`、`\g<...>`、`(?P=...)`）：合并器会为每种
     类型自动加命名组，自定义命名组会冲突。
   - **禁止嵌套量词**（如 `(a+)+`）：stdlib `re` 没有超时，灾难性回溯会卡死 MCP 进程。
     优先用字面量 alternation，例如 `(甲骨文|金文|小篆)`。
   - 不要提交真实合同/诉状/个人隐私文本，也不要整段粘贴有版权的点校本；只提交实体模式。
   - 繁简转换时**保留「乾」字原形**（不可归并成「干」）。

4. 合并规则：领域包优先于 `general` 基线；同一 `EntityKind` 在多个包中出现时，
   正则按加载顺序合并为 alternation（不会互相覆盖）。

## 二、本地验证

```bash
python -m cjkctx.cli domains --validate       # 校验所有包的 schema / 正则
python -m cjkctx.cli domains --show yourdomain
python -m unittest discover -s tests -v       # 含安全规则、覆盖、无损往返测试

# 不改源码，用环境变量加载草稿包并试跑索引
CJKCTX_DOMAIN_DIR=/path/to/drafts python -m cjkctx.cli index corpus/ \
  --domain yourdomain --db /tmp/graph.sqlite
```

`CJKCTX_DOMAIN_DIR` 可用 `os.pathsep` 分隔多个目录；同名 id 后加载的覆盖先加载的。
MCP 侧可用 `CJKCTX_DOMAIN=yourdomain,history` 预选，或调用 `cjk_domains` / 给
`cjk_index` 传 `domains` 参数。

PR 描述请附：包 id、适用语料举例 2~3 句、上述校验命令的输出、以及你确认没有
隐私/版权内容的声明。

## 三、发布检查（维护者）

1. 同步 `pyproject.toml` 与 `cjkctx/__init__.py` 的版本号。
2. `uv build` → `uvx twine check dist/*`。
3. 在临时 venv 中安装 wheel，验证 `cjk-ctx bench`、`cjk-ctx domains --validate`、
   MCP `initialize / tools/list` 握手与默认码表往返。
4. `uv publish --token <PyPI token>`（token 只经环境变量/命令行传入，切勿写进仓库）。
