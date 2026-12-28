# Hi-Story

按北京时间采集每日新闻，生成摘要，合并同一事件的报道，再按重要性分级。关注国际局势、公共卫生、灾害及其他有较大公共影响的事件。

## 安装

在项目目录运行以下 PowerShell 命令。摘要、去重和分级使用 DeepSeek API。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "你的 API Key"
```

导出 PDF 需要 Tectonic 或 XeLaTeX。除 PATH 外，Windows 下也会查找 `%LOCALAPPDATA%\Programs\Tectonic\tectonic.exe`。

## 运行

```powershell
.\.venv\Scripts\python.exe crawler.py
.\.venv\Scripts\python.exe short.py
.\.venv\Scripts\python.exe dedup.py
.\.venv\Scripts\python.exe rank.py
.\.venv\Scripts\python.exe output.py
```

各脚本默认只处理北京时间昨天。用 `--date-range START END` 指定日期区间，包含起止两天。补跑单日时，起止日期填同一天。在每个阶段使用相同的区间。

```powershell
.\.venv\Scripts\python.exe crawler.py --date-range 2026-12-25 2026-12-27
```

前四个脚本逐日写入 `checkpoints/`。

| 脚本 | 每日输出 | 内容 |
| --- | --- | --- |
| `crawler.py` | `YYYY-MM-DD.json` | 采集的标题、正文、时间和来源 |
| `short.py` | `YYYY-MM-DD_short.json` | 摘要和标签，必要时改写标题 |
| `dedup.py` | `YYYY-MM-DD_dedup.json` | 合并重复报道，保留各篇来源 |
| `rank.py` | `YYYY-MM-DD_rank.json` | 当日综述和分级新闻，1 级恢复原文，2 级保留去重稿，3 级逐条改写成无标题的一句话 |

每天有新闻时选出 1–3 条 1 级新闻，其余由 2、3 级平分，相差至多一条。摘要和 3 级改写按来源语言选用中英文提示词。

重复识别独立跑两轮，结果一致就采用。有分歧时追加第三轮，仍无一致结果就跑第四轮，只合并至少三轮都归在一起的新闻。全量排名独立跑两轮，有分歧时追加第三轮。三份结果都不同时，按各条等级的中位数、等级总和排序，并按各级条数的中位数分配。每轮单独打印费用预估。

同一事件的综合稿和简讯按整组来源选语言。全英文组用英文，全中文组和中英混合组用中文。

3 级新闻只保留一件核心事实。中文最多 120 个字符，英文最多 35 个词。每条最多尝试四次，仍不合格时跳过并打印 ID。

排名文件的顶层字段为 `summary`（当日中文综述）和 `articles`（分级新闻数组）。综述基于当天全部去重稿。

`output.py` 从排名文件生成 `outputs/YYYY-MM-DD.tex` 和 `outputs/YYYY-MM-DD.pdf`。简报包含当日综述、分级新闻和可点击的来源链接。刊期与发布时间使用北京时间。

## 配置与续跑

- 在 `common.py` 的 `NEWS_SOURCES` 中用 `enable` 启停新闻源。当前启用中国新闻网、联合国新闻英文版、CNN、卫报、世卫组织疫情通报和 GDACS。CNN 和卫报默认走 `http://127.0.0.1:1234`，由 `use_proxy` 控制。历史采集取决于各站归档，GDACS 只覆盖当前 RSS 可见的警报。
- 模型和单价配置也在 `common.py`。重复识别、全量排名和当日综述固定开启 `high` 思考，逐篇摘要、综合稿和一句话改写遵循共用设置。
- 费用预估带 `[COST]` 前缀，按缓存未命中计算。简讯按当天待处理条目汇总，估算不含重试。给 `short.py` 加 `--estimate-only` 可只看预估费用。
- 每次运行会在 `log/` 生成一份按时间戳命名的日志。通过 `main.py` 运行时，调度和各脚本分别写日志。
- 摘要或排名中断后，用原命令重跑即可复用已保存的进度。排名完成后会清理临时进度文件。
- 重新采集后，先跑摘要和去重，再排名。排名会核对来源清单，并利用新检查点中的原文指纹检测内容变动。
