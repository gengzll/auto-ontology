<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Frontline Client Intelligence Graph — Auto-Ontology Demo（合成数据）

**假设**：一个共享的 CIB 客户本体 + 知识图谱，把客户、关系、交易、产品和事件信号连起来，
能否显著提升一线商机识别的质量？今天的 RAG 和分析方案是分开处理这些信号的。

这个 demo 用**完全合成**的数据（公司名、人名和银行名都是拼出来的，与真实机构无关），
在 Auto-Ontology 上把三个 lighthouse 实验跑通，并给出可复现的基准对比。

## 一、Demo 包含什么

| 文件 | 作用 |
|---|---|
| `generate.py` | 生成合成 CIB 数据库（Postgres SQL）、三个实验的答案、评测问题集 |
| `seed.py` | 建库 `cib_client_intel` 并导入数据 |
| `publish_analyses.py` | 把银行口径的指标（钱包份额、跨币种支付占比、供应商集中度等）作为审核过的 SQL 注册进 Auto-Ontology |
| `graph_lab.py` | 三个实验的图谱 + 分析逻辑和基线对比，透明的 Python 规则，不调用模型 |
| `evaluate.py` | 把问题表里的问题发给 Auto-Ontology（`/api/chat/completions`），用 gold SQL 打分 |
| `generated/` | 生成结果：`questions.json`、`ground_truth.json`、`results/`（SQL 文件太大，不入库，运行 `generate.py` 即可重建） |

### 数据模型：每个 schema 对应银行今天的一个"数据孤岛"

| Schema | 表 | 对应的现实来源 |
|---|---|---|
| `crm` | `client_group`, `legal_entity`, `entity_ownership`, `banker`, `coverage_assignment`, `contact`, `contact_role`（任职履历）, `call_report` | CRM / 客户主数据 / 拜访报告 |
| `payments` | `account`, `payment_flow_monthly` | 交易银行支付流水（月度汇总，按对手方和币种） |
| `products` | `product_holding` | 产品持有 |
| `wallet` | `wallet_estimate`, `client_financials`, `debt_instrument` | 钱包估算、财务数据、债务到期 |
| `pipeline` | `opportunity` | 现有商机管线（"今天的商机识别"） |
| `deals` | `deal`, `deal_party` | 历史交易（GB / TB / Markets） |
| `events` | `corporate_event` | 公司事件（并购、新市场、债券到期、评级下调……） |
| `analytics`（视图） | `group_entity_hierarchy`, `entity_relationship` | **用 SQL 表达的图**：递归股权层级、跨孤岛的关系边表 |

规模：30 个客户集团（其中 15 个是 3～4 层、跨 10 余国的复杂集团）、364 个法人实体、
70 家非客户公司（供应商、并购标的等）、18,852 行支付流水、241 份拜访报告、81 个公司事件，共约 2.2 万行。

### 信号是"埋"进去的，所以有标准答案

* **实验 1**：每个客户集团在 7 类需求（FX 套保、供应链金融、资金池、DCM 再融资、并购顾问、
  贸易融资、利率互换）上各有一个隐藏状态：真实需求、只在拜访报告里出现的需求、无任何信号的需求、
  已持有、只在子公司持有（母公司层面看像缺口）、客户明确拒绝、结构性信号存在但其实没需求
  （比如竞争对手已在提供，我们看不到）……各个孤岛的数据都按这个状态生成。
* **实验 2**：40 个 2024–2025 年的历史事件，以及事件后 9 个月内客户实际做了哪些 GB/TB/Markets 交易
  （不管是跟我们做的，还是输给了竞争对手）。
* **实验 3**：15 个复杂集团各埋了一条到另一家公司的多跳关系：深层子公司的大供应商、
  前子公司 CFO 跳槽、董事会交叉任职、合资公司、我们做过顾问的少数股权交易。

## 二、三个 lighthouse 实验怎么对应

| 实验 | 需求文档里的设计 | Demo 里的做法 | 对比基线 |
|---|---|---|---|
| 1. Cross-sell / NBA | 20–30 个客户；支付 + 产品持有 + 钱包 + 管线 + 拜访报告；对比今天的商机识别 | 25 个重点集团；沿股权层级把各孤岛信号汇总到集团，每条推荐附证据链 | A. 现有管线；B. 单孤岛的同业产品缺口模型（只看母公司层面） |
| 2. Event → Opportunity | 30–50 个历史事件；还原图谱能否识别出 GB/TB/Markets 商机；精度和银行家接受度 | 40 个事件；**point-in-time**：只用事件日期当天及以前的数据（当时持有什么、在哪些国家有实体、评级……） | 按事件类型的固定 playbook |
| 3. Relationship Intelligence | 10–20 个复杂集团；法人 + 联系人 + 拜访 + 历史交易；测多跳问题 | 15 个复杂集团；股权、支付、人员履历、交易四类边上的最短路径 | 只看母公司直接关系（模拟现有 Client Advisor 的单跳检索） |

### 当前结果（`generated/results/summary.md`，seed 固定，可复现）

**实验 1 — 58 个真实需求，25 个重点集团**

| 方法 | 推荐数 | 命中 | 精度 | 召回 |
|---|---:|---:|---:|---:|
| A. 现有管线 | 47 | 25 | 53% | 43% |
| B. 单孤岛产品缺口模型 | 57 | 17 | 30% | 29% |
| C. 图谱（仅结构化信号） | 64 | 45 | 70% | 78% |
| D. 图谱 + 拜访报告意图 | 64 | 48 | 75% | 83% |

图谱 + 拜访报告找到的真实需求里，有 26 个不在现有管线中。

**实验 2 — 40 个事件，69 个实际发生的（事件, 产品）商机**

| 方法 | 预测数 | 命中 | 精度 | 召回 |
|---|---:|---:|---:|---:|
| 固定 playbook | 135 | 69 | 51% | 100% |
| 图谱上下文（point-in-time） | 88 | 63 | 72% | 91% |

**实验 3 — 15 对"客户 A ↔ 公司 B"**：单跳检索找到 3/15，图谱最短路径找到 15/15，平均 3.1 跳。例如：

```
Kestrel Chemicals Group plc -> [owns 100%] Kestrel Chemicals Americas Holdings Inc.
  -> [owns 80%] Emberly Chemicals S.A. de C.V. -> [former CFO] Victor Umarov
  -> [CFO] Elmstead Retail LLC
```

> **请注意怎么解读这些数字**：信号是 `generate.py` 埋的，`graph_lab.py` 的规则是对着同一套逻辑写的，
> 所以有循环论证的成分。这些数字证明的是**机制和对比框架能跑通**、图谱方法在结构上能覆盖
> 单孤岛方法看不到的东西；**不能**用来估计真实数据上的提升幅度。真实效果只能在 PO 确认后用真实的
> 20–30 个客户来测。

### 结果明细（可直接拿给银行家看）

* `results/exp1_recommendations.csv` — 每条推荐的证据链，例如
  *"bond of USD 1,236m matures 2027-03-30 | our Capital Markets wallet share is 5%"*
* `results/banker_feedback_template.csv` — **银行家接受度**收集模板（接受 / 已知 / 备注）。
  合成数据无法模拟银行家接受度，这一项需要真人填写。
* `results/exp2_event_predictions.csv` — 每个事件的预测与实际结果
* `results/exp3_paths.json` — 每对关系的路径

## 三、问题表 → 技术 → demo 覆盖情况

`generated/questions.json` 里有 16 个问题，每个都带 gold SQL 或标准答案：

| 问题类型 | 最佳技术 | Demo 中的问题 | Auto-Ontology 的角色 |
|---|---|---|---|
| 找最新拜访报告 | Search / vector RAG | Q01 | 结构化部分可答（按日期取最新）；全文检索属于 RAG |
| 总结授信报告 | LLM + RAG | Q02 | **故意不在范围内**：数据里没有授信文档，期望它回答"数据无法回答" |
| 客户 X 的收入 | SQL / 语义层 | Q03 | 核心场景：语义层 + text-to-SQL |
| 客户 X 有哪些产品 | SQL / graph | Q04 | 需要沿股权层级汇总（视图 + 已注册指标） |
| 子公司、流水、钱包、近期事件意味着什么商机 | Graph + analytics + LLM | Q05 | 语义层取数，`graph_lab.py` 给出可对照的答案 |
| A 和 B 怎么连起来的 | Graph | Q06a–e | 通过 `analytics.entity_relationship` 边表 + 递归 SQL |
| 相关客户做过哪些类似交易 | GraphRAG | Q07 | 结构化部分 |
| 我的组合变了什么、该做什么 | Graph + analytics + agent | Q08 | 取变化部分；"该做什么"需要 agent 结合实验 1 的输出 |
| 多跳：集团全部法人 / 无产品的子公司 / 谁见过 B 公司现任 CFO / 债务到期 + 份额低 | Graph | Q09–Q12 | 现有 Client Advisor 难以可靠回答的那类问题 |

## 四、运行步骤

前置：按仓库根目录 [README](../../README.md#quickstart) 用 Docker Compose 起好 Auto-Ontology，
并准备一个 NVIDIA API key（`nvapi-...`）。

1. **生成并导入数据**（seed 固定，每次生成结果都一样）：

   ```bash
   uv run python demos/cib_client_intelligence/generate.py
   ```

   ```bash
   docker compose up -d --wait postgres
   ```

   ```bash
   POSTGRES_USER=postgres POSTGRES_PASSWORD='<你的密码>' uv run python demos/cib_client_intelligence/seed.py
   ```

2. **把库接到 Auto-Ontology**：在 `.env` 里设置（多个库用逗号分隔），然后重启 stack，
   或者在 **Settings → Connections** 里添加：

   ```dotenv
   CONNECTION_STRINGS=postgresql://postgres:<你的密码>@postgres:5432/cib_client_intel
   ```

3. **生成本体**：**Settings → Semantic Compilation** 打开编译，等它提示 ready。
   编译会读取 21 张表、2 个图谱视图、40 个声明的外键（已用 Auto-Ontology 自己的 Postgres connector 验证过），
   生成术语、关系和列描述。可以在 UI 的语义图里看 *Legal Entity → Entity Ownership → Legal Entity* 这类关系。

4. **注册银行口径的指标**：先在用户菜单 → **API Tokens** 里新建 token，然后：

   ```bash
   AUTO_ONTOLOGY_API_KEY=<token> uv run python demos/cib_client_intelligence/publish_analyses.py --base-url http://localhost:3000
   ```

5. **跑三个实验**（不需要 Auto-Ontology，只需要数据库）：

   ```bash
   uv run python demos/cib_client_intelligence/graph_lab.py --dsn postgresql://postgres:<你的密码>@localhost:5432/cib_client_intel
   ```

6. **评测 Auto-Ontology 回答问题表**：

   ```bash
   AUTO_ONTOLOGY_API_KEY=<token> uv run python demos/cib_client_intelligence/evaluate.py --dsn postgresql://postgres:<你的密码>@localhost:5432/cib_client_intel --base-url http://localhost:3000
   ```

   结果写到 `generated/results/eval_report.md`。加 `--gold-only` 只打印标准答案，加 `--only Q04,Q06a` 只跑部分问题。

演示时可以直接在 **Chat** 里问 `questions.json` 里的问题，答案会带 SQL 和推理步骤，
再用 `evaluate.py --gold-only` 的输出现场对照。

## 五、局限和下一步

* **数据是合成的**，见上面的说明。数据结构贴近 CIB 实际，但分布、噪声和数据质量都比真实情况干净。
* **拜访报告的"意图识别"目前是关键词占位**（`graph_lab.py` 里的 `TEXT_CUES`）。故意保留了一半
  换了说法的句子，关键词抓不到，所以 C→D 只提升了几个点；这里正是真实方案里接 LLM 抽取的位置。
* **Auto-Ontology 是语义层 / 本体，不是图数据库**。多跳问题靠 `analytics` 下的递归视图和关系边表，
  用 SQL 实现。如果真实场景的路径查询更深、更频繁，下一步可以把本体用 Ossie YAML 导出
  （**Settings → Import / Export**），再灌进图数据库做 GraphRAG。
* **银行家接受度**只能由真人测：用 `banker_feedback_template.csv`。
* 真实试点需要的数据：20–30 个客户的产品持有、支付流水（对手方 + 币种）、钱包估算、管线、
  拜访报告；30–50 个历史事件及其后续交易；10–20 个复杂集团的法人层级、联系人履历和交易对手方。
