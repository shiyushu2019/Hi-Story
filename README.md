# Hi-Story

按北京时间采集每日新闻，生成摘要，合并同一事件的报道，再按重要性分级。关注国际局势、公共卫生、灾害及其他有较大公共影响的事件。

## 安装

在项目目录运行以下 PowerShell 命令。摘要、去重和分级使用 DeepSeek API。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "你的 API Key"
```

## 运行

```powershell
.\.venv\Scripts\python.exe crawler.py
.\.venv\Scripts\python.exe short.py
.\.venv\Scripts\python.exe dedup.py
.\.venv\Scripts\python.exe rank.py
```

四个脚本默认只处理北京时间昨天。用 `--date-range START END` 指定日期区间，包含起止两天。补跑单日时，起止日期填同一天。在每个阶段使用相同的区间。

```powershell
.\.venv\Scripts\python.exe crawler.py --date-range 2026-12-25 2026-12-27
```

各阶段逐日写入 `checkpoints/`。

| 脚本 | 每日输出 | 内容 |
| --- | --- | --- |
| `crawler.py` | `YYYY-MM-DD.json` | 采集的标题、正文、时间和来源 |
| `short.py` | `YYYY-MM-DD_short.json` | 摘要和标签，必要时改写标题 |
| `dedup.py` | `YYYY-MM-DD_dedup.json` | 合并重复报道，保留各篇来源 |
| `rank.py` | `YYYY-MM-DD_rank.json` | 全量比较后分级，1 级恢复原文，2 级保留去重稿，3 级逐条改写成无标题的一句话 |

每天有新闻时选出 1–3 条 1 级新闻，其余由 2、3 级平分，相差至多一条。摘要和 3 级改写按来源语言选用中英文提示词。

## 配置与续跑

- 在 `common.py` 的 `NEWS_SOURCES` 中用 `enable` 启停新闻源。当前启用中国新闻网、联合国新闻英文版、CNN、卫报、世卫组织疫情通报和 GDACS。CNN 和卫报默认走 `http://127.0.0.1:1234`，由 `use_proxy` 控制。历史采集取决于各站归档，GDACS 只覆盖当前 RSS 可见的警报。
- 模型和单价配置也在 `common.py`。重复识别和全量排名固定开启 `high` 思考，摘要、综合稿和一句话改写遵循共用设置。
- 费用预估带 `[COST]` 前缀。给 `short.py` 加 `--estimate-only` 可只看预估费用。
- 摘要或排名中断后，用原命令重跑即可复用已保存的进度。排名完成后会清理临时进度文件。
