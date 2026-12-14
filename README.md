# LLM Leaderboards Hub

一个面向模型选择的排行榜数据项目：由 Python 采集并汇总多源评测，供 ZhuYe-Pages 上的页面展示综合能力、API 调用成本和部分订阅套餐。

## 使用与理解榜单

- **综合能力**：将 Arena、LiveBench、LLM2014、Rank 汇集的 HLE 归一化后按四个评测维度汇总（人类偏好 0.30、客观智能体 0.30、私有滚动 0.25、前沿考试 0.15）；至少覆盖两个维度才进入正式榜。各榜在**各自候选集**内做「50% 分位 + 50% p10–max」归一化；模型缺某一维时**不补零**，按已覆盖维度重归一权重，再乘覆盖系数 `0.92 + 0.02 × 维数`（最高 1.00）。分数是当前样本内的相对指标，不是绝对智商，也不保证跨榜完全可比。模型名称归一化可能合并不同运行配置（如 High / xHigh）。
- **暂估成绩**：LLM2014 工程编程等来源若仍含 `Pending`、Timeout 等未结算任务，条目会标 `score_status=provisional`：页面可展示暂估分，但**不进入该榜的归一化与综合分**，以免未完成行扭曲他人相对位置。
- **实际计分依据**：每条正式综合模型在 `unified_models.json` 的 `composite_breakdown` 中列出实际参评来源、缺项后的有效维度权重与覆盖系数；名义四维权重见 `methodology.pillar_weights`。
- **外部综合榜**：AIHOT、Artificial Analysis 等聚合榜仅作交叉核对（见 `external_sources.json`），**不采集进综合分，也不按厂商校准名次**。
- **API 性价比**：横轴为每百万 token 的估算费用，默认输入与输出数量为 3:1，可以在页面调整；纵轴为综合分。最优选择线表示没有其他模型同时更便宜且分数更高。图表只包含有正式排名和完整输入、输出价格的模型，不是单次任务的实测费用。
- **订阅套餐**：聊天与编程套餐分别按美元月费分档；当前数据是 Tokenews 给出的部分模型与其低成本套餐记录，不是完整套餐清单。套餐分类依据名称，无法确认的显示在“待分类”；用量、价格、汇率和可用模型应以原始来源为准。未公开的信息不会推断。
- **来源状态**：某一来源暂时失败时沿用其上次有效快照并标记旧数据；第一次没有成功数据时标记错误或空数据。网站显示来源更新时间。整体采集运行可能包含不同日期的数据。

本站聚合不同来源的公开结果，未证明数据完全独立或不存在重复。来源和方法见 `collector/config/sources_catalog.json` 及网站数据源说明。综合榜中的 Rank HLE 数据是 Rank 汇集的第三方报告，不等于 Rank 自行评测。模型、套餐和价格可能有变化，不应把它作为购买建议。

## 运行采集与测试

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r collector/requirements.txt
python3 -m collector.main --output data/api/v1
python3 -m unittest collector.tests.test_pipeline -v
```

输出包括 `data/api/v1/manifest.json`、`unified_models.json` 和各来源快照。采集异常会保留该来源最后一次有效的数据并标记为旧数据。

## GitHub Actions 和网站数据

将代码和 `data/api/v1/` 推送到公开 GitHub 仓库的默认分支。工作流每天北京时间 0 点（UTC `0 16 * * *`）运行，也支持手动触发，需授予 Actions Contents 写入权限；分支保护规则也需允许自动提交。用户无需提供 Cloudflare Deploy Hook。

ZhuYe-Pages 的 `/leaderboards/` 页面在访问时通过 `https://gh-proxy.com/` 加速读取本仓库 `main` 分支的数据，代理失败时回退到 GitHub 原始地址。请先公开并推送仓库及数据；若仓库地址或分支变化，同步修改 ZhuYe-Pages 的 `source/leaderboards/js/data.js`。第三方代理仅用于公开数据，不应传递凭据。GitHub 定时任务可能延迟或被跳过，代理缓存也可能影响更新时效；以各来源更新时间为准。

本地仓库尚无提交而远程分支已有历史时，先检查并对接历史，不要强推覆盖。

## 数据使用和发布前核查

请在公开发布或商业使用前分别检查每个来源的数据条款和用途，保留来源、评测版本与归属说明：

- Arena 的 [Hugging Face 数据集](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset)标注 CC BY 4.0，需遵守署名等要求。
- [Rank 的数据使用说明](https://llmleaderboard.com/data-license)允许使用其拥有权利的原始编排与 Agent Index，但不替第三方评测数据授权。
- 项目中记载 BenchLM 数据为 CC BY-NC 4.0，应检查适用范围，非商业条款可能限制用途；其他数据源的再分发权、具体数据与限制仍需独立确认。不要仅凭本 README 将所有来源视为可任意再分发。

## 项目结构

- `collector/`：采集器、模型名称归一化、综合评分和测试。
- `data/api/v1/`：供公开读取的数据快照。
- `.github/workflows/sync-and-deploy.yml`：每日数据更新工作流。
