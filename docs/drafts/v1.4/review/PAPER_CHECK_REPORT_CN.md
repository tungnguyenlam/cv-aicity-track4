# 学术论文评审报告

> **⚠️ 免责声明：** 本报告中的每一项结果都必须由作者自行核实。自动脚本与 LLM 审查均可能存在误报和漏报，请勿盲目修改。
>
> 四位评审者未修改论文。由于用户要求更新报告，核实后的意见随后应用于 v1.4。之后用户指出文字质量差，故从摘要到结论的正文已全部重写；实验结果未变，评审者未看过新的文字。可搜索原文引自被评审的草稿，因此已修复条目的原文可能不再出现在文件中。v1.3 未改动。

- **论文：** `docs/drafts/v1.4/ortho_cas.tex`
- **格式：** LaTeX
- **目标：** 采用 ICML 2026 模板的课程项目报告；未提供页数限制或评分标准
- **标准：** 优先 ICML 2026 模板，其次 Zhuang Liu Lab 指南
- **评审者：** Agent A 至 D 由 Gemini Helium 运行；结果由 Claude 核实并汇总
- **日期：** 2026-12-29

## 1. 总览

| 严重度 | 数量 |
|---|---:|
| 🔴 FAIL | 13 |
| 🟡 WARN | 66 |
| 🟢 PASS | 32 |
| 🔵 INFO | 24 |

在 79 项 FAIL 和 WARN 中，63 项已修复，14 项部分修复，0 项未修复，2 项未采纳。

### 全部 FAIL 与 WARN 条目

| ID | 优先级 | 严重度 | Agent | 规则 | 可搜索原文 | 状态 |
|---|---|---|---|---|---|---|
| A-01 | P0 | 🔴 FAIL | A | C.2 | `` ``falling'' drops from 24.7\% to 2.4\% of the rows `` | 已修复 |
| A-02 | P0 | 🔴 FAIL | A | G.4, G.5 | `We find that the better choice depends on how well the model already works.` | 部分修复 |
| A-03 | P0 | 🔴 FAIL | A | G.4, G.5 | `We could not reproduce this.` | 部分修复 |
| B-01 | P0 | 🔴 FAIL | B | L.3, G.1 | `keep 764 further videos as a \textbf{holdout}` | 已修复 |
| C-01 | P0 | 🔴 FAIL | C | FG.F2 | `Change in mAP predicted on Real val (circles, 95\% intervals)` | 已修复 |
| D-01 | P0 | 🔴 FAIL | D | C.2, C.6 | `{{Team Xiilab.AIpex}}` | 已修复 |
| A-06 | P0 | 🟡 WARN | A | S.7 | `No weight was set from a Test score, but two design decisions followed one` | 已修复 |
| A-04 | P1 | 🔴 FAIL | A | G.1, AP.4 | `keep 764 further videos as a \textbf{holdout}` | 已修复 |
| A-05 | P1 | 🔴 FAIL | A | G.4, G.5 | `for six refinements with a predicted effect below three points` | 已修复 |
| B-02 | P1 | 🔴 FAIL | B | AP.4, L.3 | `The table includes four systems that the main text does not discuss in detail.` | 已修复 |
| C-02 | P1 | 🔴 FAIL | C | AP.2, LA.4 | `The difference to \citet{xiilab2026prc} is clear on one-frame Real val` | 部分修复 |
| D-02 | P1 | 🔴 FAIL | D | C.6 | `https://github.com/aiclub-uit/aicity2026-track4` | 已修复 |
| D-03 | P1 | 🔴 FAIL | D | C.6 | `arXiv preprint arXiv:2610.31930` | 已修复 |
| D-04 | P1 | 🔴 FAIL | D | C.6 | `bai2025qwen3vl` | 已修复 |
| A-07 | P1 | 🟡 WARN | A | G.5 | `and for 98.7\% when they are combined` | 已修复 |
| A-08 | P1 | 🟡 WARN | A | C.2, G.5 | `the winner adapts its retriever with DoRA on a frozen backbone` | 已修复 |
| A-09 | P1 | 🟡 WARN | A | S.5 | `The training loss is $\mathcal{L}=\mathcal{L}_{\text{app}}` | 部分修复 |
| A-10 | P1 | 🟡 WARN | A | G.5, AP.4 | `the 2B pass adds 1.4 and matching 3.6` | 已修复 |
| A-11 | P1 | 🟡 WARN | A | G.5 | `With the 8B reranker alone, the partner frame` | 已修复 |
| A-12 | P1 | 🟡 WARN | A | G.5 | `the mean score gap between correct and wrong images grows from 2 to 37` | 已修复 |
| A-13 | P1 | 🟡 WARN | A | L.5 | `can satisfy most of the training data through clothing and scene alone` | 已修复 |
| A-14 | P1 | 🟡 WARN | A | G.2 | `with the effect of each stage measured there` | 已修复 |
| A-15 | P1 | 🟡 WARN | A | AP.1, AP.5 | `with 36,000 gallery images` | 部分修复 |
| A-16 | P1 | 🟡 WARN | A | S.6 | `The first is a real mistake.` | 部分修复 |
| B-03 | P1 | 🟡 WARN | B | L.3, F.1 | `pulls a model towards synthetic images` | 已修复 |
| B-04 | P1 | 🟡 WARN | B | L.3 | `Released rerankers then read each query-image pair.` | 已修复 |
| B-05 | P1 | 🟡 WARN | B | L.3 | `and removes 0.9 to 1.4 mAP from the reranker` | 已修复 |
| B-06 | P1 | 🟡 WARN | B | L.3 | `the training annotations of the previous edition` | 已修复 |
| B-07 | P1 | 🟡 WARN | B | AP.4 | `the 8B reranker accounts for most of the gain:` | 已修复 |
| B-08 | P1 | 🟡 WARN | B | L.3, L.9 | `the best mixing weight at test time turned out to be zero` | 已修复 |
| B-09 | P1 | 🟡 WARN | B | L.3 | `while 32\% of the Test queries are longer` | 已修复 |
| B-10 | P1 | 🟡 WARN | B | L.3 | `of queries alone, and for 98.7\%` | 已修复 |
| B-11 | P1 | 🟡 WARN | B | L.3 | `runs over the three additional passes` | 已修复 |
| B-12 | P1 | 🟡 WARN | B | G.4 | `The prices add only 0.2 with an interval that includes zero` | 已修复 |
| B-13 | P1 | 🟡 WARN | B | L.3 | `which was 384~px in training and 768~px at test time` | 已修复 |
| B-14 | P1 | 🟡 WARN | B | L.3 | `give similar results on our scores` | 已修复 |
| B-15 | P1 | 🟡 WARN | B | L.3 | `Our own rule would not have allowed this submission.` | 已修复 |
| C-03 | P1 | 🟡 WARN | C | FG.T3 | `+ statement check & 96.74 & 94.59 & 99.19 & 99.49` | 已修复 |
| C-04 | P1 | 🟡 WARN | C | AP.3, LA.4 | `\newpage` | 已修复 |
| C-05 | P1 | 🟡 WARN | C | FG.G1, FG.D1 | `Overview of \method.` | 已修复 |
| C-06 | P1 | 🟡 WARN | C | FG.T2 | `\begin{tabular}{@{}lccccc@{}}` | 已修复 |
| C-07 | P1 | 🟡 WARN | C | FG.L6, LA.4 | `\label{tab:prior}` | 部分修复 |
| C-08 | P1 | 🟡 WARN | C | LA.1 | `Zero-Shot Reranking and Collision-Aware\\` | 已修复 |
| C-09 | P1 | 🟡 WARN | C | LA.1 | `if four points of mAP are acceptable` | 部分修复 |
| D-05 | P1 | 🟡 WARN | D | C.1, L.5 | `captioned by Qwen2-VL` | 已修复 |
| D-06 | P1 | 🟡 WARN | D | C.1 | `\Cref{tab:prior} places these numbers among published ones.` | 已修复 |
| A-17 | P2 | 🟡 WARN | A | G.1 | `have a near-duplicate, against 1.6\% in Test` | 已修复 |
| A-18 | P2 | 🟡 WARN | A | AP.4 | `The appendix gives the details.` | 已修复 |
| A-19 | P2 | 🟡 WARN | A | LLM.2 | `\section*{Use of Language Models}` | 已修复 |
| B-16 | P2 | 🟡 WARN | B | F.1, L.7 | `unmodified vision-language models` | 部分修复 |
| B-17 | P2 | 🟡 WARN | B | L.3, G.2 | `small validation gains do not carry over` | 已修复 |
| B-18 | P2 | 🟡 WARN | B | L.3, L.1 | `averages over the five choices` | 已修复 |
| B-19 | P2 | 🟡 WARN | B | L.3, L.4 | `adapt the attention layers of its last six blocks` | 部分修复 |
| B-20 | P2 | 🟡 WARN | B | F.1 | `the 2B model scores the best ten again` | 已修复 |
| B-21 | P2 | 🟡 WARN | B | L.3 | `All weights are chosen on Real val.` | 已修复 |
| B-22 | P2 | 🟡 WARN | B | F.6 | `We keep two decimals because` | 已修复 |
| B-23 | P2 | 🟡 WARN | B | L.3 | `over the last row of the first block` | 已修复 |
| B-24 | P2 | 🟡 WARN | B | L.3, F.1 | `Neither idea helped when we tried a version of it` | 已修复 |
| B-25 | P2 | 🟡 WARN | B | L.3, S.2 | `These rows change the heads and the loss together` | 已修复 |
| B-26 | P2 | 🟡 WARN | B | L.3 | `allowing each image once` | 已修复 |
| B-27 | P2 | 🟡 WARN | B | F.6, F.1 | `Small effects do not` | 部分修复 |
| B-28 | P2 | 🟡 WARN | B | L.3 | `names other colors than the query` | 部分修复 |
| B-29 | P2 | 🟡 WARN | B | L.3 | `The 2B system with matching (92.60 mAP)` | 已修复 |
| B-30 | P2 | 🟡 WARN | B | L.3, L.7 | `after it had helped the 2B system` | 已修复 |
| B-31 | P2 | 🟡 WARN | B | L.7, F.1 | `Neither idea is new with us.` | 已修复 |
| B-32 | P2 | 🟡 WARN | B | S.1 | `We also expect the largest remaining gain` | 已修复 |
| B-33 | P2 | 🟡 WARN | B | L.3, L.9 | `a query can leave the price step at a margin of 1.5` | 已修复 |
| B-34 | P2 | 🟡 WARN | B | L.3, L.9 | `They were tested on a broader set` | 部分修复 |
| B-35 | P2 | 🟡 WARN | B | L.3, F.1 | `The difference to \citet{xiilab2026prc} is clear` | 已修复 |
| B-36 | P2 | 🟡 WARN | B | L.3 | `It uses all five frames per video` | 已修复 |
| C-10 | P2 | 🟡 WARN | C | FG.R2, FG.L2 | `\Cref{fig:pipeline} shows the three stages.` | 已修复 |
| C-11 | P2 | 🟡 WARN | C | FG.T2, F.6 | `Crop around people as second view (2B)` | 已修复 |
| C-12 | P2 | 🟡 WARN | C | FG.T2, FG.G1 | `\begin{tabular}{@{}lccc@{}}` | 已修复 |
| C-13 | P2 | 🟡 WARN | C | FG.R1, FG.G1 | `A controlled comparison of synthetic training at two stages` | 未采纳 |
| C-14 | P2 | 🟡 WARN | C | FG.T2, FG.T | `identical caption; the video occurs twice under different names` | 已修复 |
| D-07 | P2 | 🟡 WARN | D | C.1 | `Other papers report 73 to 78 mAP` | 已修复 |
| D-08 | P2 | 🟡 WARN | D | C.1 | `CMP, run by \citet{denteh2026smartlab}` | 部分修复 |
| D-09 | P2 | 🟡 WARN | D | C.3 | `ortho_cas.bib` | 未采纳 |
| D-10 | P2 | 🟡 WARN | D | C.1 | `which can search a large gallery with one matrix product` | 已修复 |

### 冲突与仲裁

| ID | 来源 A | 来源 B | 问题 | 处理 |
|---|---|---|---|---|
| K-1 | ICML 2026 | figure-guide | 表格标题置于表上或表下 | 以 ICML 为准：置于表格上方。 |
| K-2 | ICML 2026 | writing-guide F.4 | 标题使用标题式还是句子式大写 | 以 ICML 为准：标题式大写。 |
| K-3 | Agent A (A-09, A-15) | Agent C (C-02) | 增加细节还是减少页数 | 细节优先，置于附录。页数限制未知，请查阅课程要求。 |
| K-4 | Agent C (C-05) | Agent A (A-02) | 图 1 放入精度数字还是保持论点克制 | 图 1 不放数字。 |
| K-5 | Agent C (C-13) | Text length | 为合成训练结果增加图表 | 不增加，与表 3 重复。 |
| K-6 | Agent B (rewrites 4, 28, 30) | Agent A (A-02, A-03, A-12) | 改写保留了事实核查已否定的措辞 | 以事实核查为准，并合并语言修改。 |
| K-7 | Skill: do not edit the paper | User request: update the report | 是否修改源文件 | 用户要求更新报告，故将核实后的意见应用于 v1.4；v1.3 未改动。 |

## 2. Phase 2：Python 自动检查结果

`quick_check.py` 在评审前和修改后各运行一次，结果均为 0 FAIL、0 WARN、1 INFO。

- 🔵 INFO，`P.2`，`ortho_cas.tex`：检测到一个主 TeX 文件。
- 关于 `C.3`：修改前 38 条参考文献，修改后 40 条；指南的典型值为 60。
- 修改后的论文编译无错误、无溢出盒子、无未定义引用（10 页）。

## 3. Agent A：研究叙事、创新性与论证逻辑

| ID | 严重度 | 优先级 | 规则 | 可搜索原文 | 发现与处理 | 状态 |
|---|---|---|---|---|---|---|
| A-01 | 🔴 FAIL | P0 | C.2 | `` ``falling'' drops from 24.7\% to 2.4\% of the rows `` | 2.4% 是 10 个分片试验的推算值。实际 20 万对子集中有 8,000 行，即 4.0%（`curation_report.json`）。已改为 4.0%。 | 已修复 |
| A-02 | 🔴 FAIL | P0 | G.4, G.5 | `We find that the better choice depends on how well the model already works.` | 核心论点由单个 2B 重排序器的一次 LoRA 训练推广而来（训练 384 px，测试 768 px），而同样的训练在 Real val 上反而有提升。摘要、引言和 4.2 节现已将论点限定于本系统和一次训练，结论也说明仅凭 Real val 会被误导。区分各原因的实验仍然缺失。 | 部分修复 |
| A-03 | 🔴 FAIL | P0 | G.4, G.5 | `We could not reproduce this.` | 从未运行过取得 90.89 mAP 的四视图编码，因此“无法复现”的说法不成立。现文说明我们没有运行该设置，也无法解释 48.5 分的差距。该实验仍待完成。 | 部分修复 |
| A-04 | 🔴 FAIL | P1 | G.1, AP.4 | `keep 764 further videos as a \textbf{holdout}` | 这 764 个视频是同一批 1,064 个视频的剩余部分，并非额外数据；此外“Real val”指代多个子集。措辞已更正，表 3 和表 8 的标题注明了所用查询集。 | 已修复 |
| A-05 | 🔴 FAIL | P1 | G.4, G.5 | `for six refinements with a predicted effect below three points` | 图 2 中有两行并非严格对应：第 2 行匹配步骤不同，第 5 行融合权重不同。标题现已说明。 | 已修复 |
| A-06 | 🟡 WARN | P0 | S.7 | `No weight was set from a Test score, but two design decisions followed one` | 局限性一节未提及曾查看 Test 的查询长度和图像尺寸，也未提及某次提交约 30% 的分数来自更早的一次运行。两点均已披露（第 5 节、附录 C）。 | 已修复 |
| A-07 | 🟡 WARN | P1 | G.5 | `and for 98.7\% when they are combined` | 98.7% 是在等权重下测得，而非 0.6/0.4。现文已注明。 | 已修复 |
| A-08 | 🟡 WARN | P1 | C.2, G.5 | `the winner adapts its retriever with DoRA on a frozen backbone` | 评审者所得文件中找不到三项事实。现均已确认：17.9 GB 见运行日志，DoRA 见冠军队 README，R@5/R@10 见评测服务器。 | 已修复 |
| A-09 | 🟡 WARN | P1 | S.5 | `The training loss is $\mathcal{L}=\mathcal{L}_{\text{app}}` | 仅凭正文无法复现方法。附录 A 现给出动作损失、KL 方向、含“none”选项的价格问题、各头的尺寸、文本处理方式和自助法次数。重排序器的完整提示词仍未列出。 | 部分修复 |
| A-10 | 🟡 WARN | P1 | G.5, AP.4 | `the 2B pass adds 1.4 and matching 3.6` | 2B 重排序的提升在单帧 Real val 上消失。4.1 节现已说明。 | 已修复 |
| A-11 | 🟡 WARN | P1 | G.5 | `With the 8B reranker alone, the partner frame` | 该测试使用了两个检索器，而熵权重的效果是在 2B 系统上测得。两句均已注明正确设置。 | 已修复 |
| A-12 | 🟡 WARN | P1 | G.5 | `the mean score gap between correct and wrong images grows from 2 to 37` | 未说明每个查询有十个候选；R@5/R@10 是下降而非“变化”。已修复。 | 已修复 |
| A-13 | 🟡 WARN | P1 | L.5 | `can satisfy most of the training data through clothing and scene alone` | 论断缺乏来源，现改为推理式表述。3.2 节补充了约 70 个视觉 token 的数字。 | 已修复 |
| A-14 | 🟡 WARN | P1 | G.2 | `with the effect of each stage measured there` | 并非每个阶段都在 Test 上测量。该贡献现区分 Test 与 Real val 的测量。 | 已修复 |
| A-15 | 🟡 WARN | P1 | AP.1, AP.5 | `with 36,000 gallery images` | 附录 D 缺少模型名称，表 8 未说明其单帧候选列表平均仅 2.3 张图像。主要名称和说明已补充；COCO 图库的构建仍只是简述。 | 部分修复 |
| A-16 | 🟡 WARN | P1 | S.6 | `The first is a real mistake.` | 四个例子中三个是标题文本问题，只有一个是模型错误。标题现说明这不是随机样本，并解释为何不展示图像。仍建议增加模型错误的例子。 | 部分修复 |
| A-17 | 🟡 WARN | P2 | G.1 | `have a near-duplicate, against 1.6\% in Test` | 现已定义近似重复。报告还说明第三名团队使用了属于 Test 的图像来选择设置，以及冠军队给予原始 8B 重排序器的权重为零。 | 已修复 |
| A-18 | 🟡 WARN | P2 | AP.4 | `The appendix gives the details.` | 附录 A 和 B 从未按编号引用。已修复。 | 已修复 |
| A-19 | 🟡 WARN | P2 | LLM.2 | `\section*{Use of Language Models}` | 主题涉及监控画面检索，却没有影响声明。已增加简短的 Broader Impact 一节。 | 已修复 |
| A-20 | 🟢 PASS | P2 | G.3 | `This creates a conflict.` | 动机建立在已发表结果之间的真实矛盾之上。 | - |
| A-21 | 🟢 PASS | P2 | G.2 | `Our contributions are:` | 三项贡献，每项对应一节。 | - |
| A-22 | 🟢 PASS | P2 | G.1 | `one-frame Real val` | 正文未出现团队内部代号。 | - |
| A-23 | 🟢 PASS | P2 | S.4 | `The system has three stages.` | 引言不含实现细节。 | - |
| A-24 | 🟢 PASS | P2 | S.10 | `The results also change how we would run such a project again.` | 结论提供了摘要之外的内容。 | - |
| A-25 | 🟢 PASS | P2 | LLM.2 | `we used AI assistants` | 已披露 AI 助手的使用。 | - |
| A-26 | 🟢 PASS | P2 | C.1, C.2 | `Published results on the same test set.` | 引自其他论文的数字与原文一致。 | - |
| A-27 | 🔵 INFO | P2 | C.2 | `Frozen SigLIP2 & -- & 42.37` | 旧日志为 42.38；评测服务器显示 42.37，报告采用后者。 | - |
| A-28 | 🔵 INFO | P2 | C.2 | `The training split holds 1,013,605 synthetic pairs.` | 本地文件计数为 1,013,606；报告以基准论文为准。 | - |
| A-29 | 🔵 INFO | P2 | C.6 | `radford2021clip` | 两条参考文献从未被引用。已删除。 | 已修复 |
| A-30 | 🔵 INFO | P2 | C.2 | `in order of submission` | 评审者无法核对同一天内的顺序；服务器上的提交时间证实无误。 | - |

Agent A 还将草稿中的数字与日志逐一比对。三处不符（A-01、A-04、A-07），均已更正；其余相符或随后得到确认（A-08）。完整表格见 [phase3_agent_a.md](phase3_agent_a.md)。

### 逐节整体评审（针对被评审的草稿）

| 章节 | 不足（按重要性排序） | 优点 |
|---|---|---|
| 摘要 | 由单一训练方案得出一般性论断（A-02）；仍未说明重排序器在 Real val 上有提升。 | 数字具体；坦率说明为何不计入 96.74。 |
| 1 引言 | 将比较称为“受控”（A-02），夸大各阶段效果（A-14）；未说明没有目标标签时如何找出弱阶段。 | 已发表结果间的真实矛盾；无过早细节。 |
| 2 任务、数据与评测集 | "falling" 占比错误（A-01），留出集措辞错误且 Real val 含义多重（A-04），近似重复未定义（A-17）。 | 字节级检查发现与上一届测试集重叠；单帧 Real val 的理由清楚。 |
| 3 方法 | 缺少复现细节（A-09），召回率对应的权重有误（A-07），论断缺来源且未给 token 数（A-13）。 | 三个阶段清晰；式 (1) 至 (4) 与代码一致。 |
| 4 实验 | 48.5 分差距未解释（A-03），仅一种训练方案（A-02），图 2 部分行不对应（A-05），2B 提升未说明局限（A-10），表 4 模型错误过少（A-16），4.3 节范围不严谨（A-11）。 | 完整展示负面结果；配对集较好地模拟 Test；表 2 仅作背景。 |
| 5 局限性 | 缺少对 Test 输入的查看及混合分数的说明（A-06）；384 与 768 px 的差异仅见于 4.2 节。 | 坦率说明 16 次提交、竞赛规则和单次训练。 |
| 6 相关工作 | 缺少关于最佳方案的两项事实（A-17），一项需要来源（A-08）。 | 简短、公允，位于结论之前。 |
| 7 结论与讨论 | 规则表述略显宽泛；无影响声明（A-19）。 | 对验证数据和后续工作有实用建议。 |
| 附录 A-E | 缺少引用（A-18）、模型名称和候选列表规模（A-15），以及评审者找不到的数值（A-08）。 | 列出全部提交；展示 2B 重排序的无效结果。 |

## 4. Agent B：学术语言、章节结构与术语一致性

| ID | 严重度 | 优先级 | 规则 | 可搜索原文 | 发现与处理 | 状态 |
|---|---|---|---|---|---|---|
| B-01 | 🔴 FAIL | P0 | L.3, G.1 | `keep 764 further videos as a \textbf{holdout}` | 与 A-04 相同。已修复。 | 已修复 |
| B-02 | 🔴 FAIL | P1 | AP.4, L.3 | `The table includes four systems that the main text does not discuss in detail.` | 正文未讨论的系统只有两个。已修复。 | 已修复 |
| B-03 | 🟡 WARN | P1 | L.3, F.1 | `pulls a model towards synthetic images` | 全文为美式拼写，此处为英式。已改为 "toward"。 | 已修复 |
| B-04 | 🟡 WARN | P1 | L.3 | `Released rerankers then read each query-image pair.` | 重排序器只读取候选列表中的图文对。此处和图 1 标题均已修复。 | 已修复 |
| B-05 | 🟡 WARN | P1 | L.3 | `and removes 0.9 to 1.4 mAP from the reranker` | 下降仅出现在 Test 上，且动词不当。已改写。 | 已修复 |
| B-06 | 🟡 WARN | P1 | L.3 | `the training annotations of the previous edition` | 外部读者不清楚“上一届”所指。首次出现处现写明 2025 年版基准，"rows" 改为 "pairs"。 | 已修复 |
| B-07 | 🟡 WARN | P1 | AP.4 | `the 8B reranker accounts for most of the gain:` | 缺少对附录 A 和 B 的引用。已修复。 | 已修复 |
| B-08 | 🟡 WARN | P1 | L.3, L.9 | `the best mixing weight at test time turned out to be zero` | 可能被理解为在 Test 上调参。现改为“在两个验证集上”。KL 已写出全称。 | 已修复 |
| B-09 | 🟡 WARN | P1 | L.3 | `while 32\% of the Test queries are longer` | "longer" 修饰对象错误。已修复。 | 已修复 |
| B-10 | 🟡 WARN | P1 | L.3 | `of queries alone, and for 98.7\%` | 不清楚哪个模型对应哪个数值。现已分别注明。 | 已修复 |
| B-11 | 🟡 WARN | P1 | L.3 | `runs over the three additional passes` | 现列出三次附加打分，并说明匹配使用价格调整后的分数（已在代码中核实）。 | 已修复 |
| B-12 | 🟡 WARN | P1 | G.4 | `The prices add only 0.2 with an interval that includes zero` | 未给出区间。现为 +0.22 [-0.13, +0.56]。 | 已修复 |
| B-13 | 🟡 WARN | P1 | L.3 | `which was 384~px in training and 768~px at test time` | 可能与放大视图混淆。现改为“训练时最多 384 px，Test 上最多 768 px”。 | 已修复 |
| B-14 | 🟡 WARN | P1 | L.3 | `give similar results on our scores` | 与附录 E 矛盾。现文给出差值 0.2 和 1.1 mAP。 | 已修复 |
| B-15 | 🟡 WARN | P1 | L.3 | `Our own rule would not have allowed this submission.` | 该规则此前从未说明，现已写明。4.5 和 4.6 节的两处生硬表达也已修正。 | 已修复 |
| B-16 | 🟡 WARN | P2 | F.1, L.7 | `unmodified vision-language models` | 摘要未使用统一术语 "released"。已修复。过去时保留，因其描述已完成的实验。 | 部分修复 |
| B-17 | 🟡 WARN | P2 | L.3, G.2 | `small validation gains do not carry over` | 过于绝对，因为六项中有两项成立。现改为 "often do not"。 | 已修复 |
| B-18 | 🟡 WARN | P2 | L.3, L.1 | `averages over the five choices` | 第 2 节的小幅措辞修正。 | 已修复 |
| B-19 | 🟡 WARN | P2 | L.3, L.4 | `adapt the attention layers of its last six blocks` | 现改为与附录 A 一致的 "attention projections"。式 (1) 中的小常数仍未用文字解释。 | 部分修复 |
| B-20 | 🟡 WARN | P2 | F.1 | `the 2B model scores the best ten again` | "best ten"、"top ten"、"top 10" 混用。现统一为 "top 10" 和 "top 5"。 | 已修复 |
| B-21 | 🟡 WARN | P2 | L.3 | `All weights are chosen on Real val.` | 仅使用其中一半进行选择。已修复。 | 已修复 |
| B-22 | 🟡 WARN | P2 | F.6 | `We keep two decimals because` | 下一句却只用一位小数。现改为“表格保留两位小数”。 | 已修复 |
| B-23 | 🟡 WARN | P2 | L.3 | `over the last row of the first block` | 现直接写出系统名称，而非其在表中的位置。 | 已修复 |
| B-24 | 🟡 WARN | P2 | L.3, F.1 | `Neither idea helped when we tried a version of it` | 语法问题，以及应使用已定义名称 "Test"。已修复。 | 已修复 |
| B-25 | 🟡 WARN | P2 | L.3, S.2 | `These rows change the heads and the loss together` | 长段落已拆分，指代不明的 "these rows" 已替换。 | 已修复 |
| B-26 | 🟡 WARN | P2 | L.3 | `allowing each image once` | 缺少动词。已修复。 | 已修复 |
| B-27 | 🟡 WARN | P2 | F.6, F.1 | `Small effects do not` | 已加 "often"，定义 "second look"，统一 "paired Real val"。4.4 节仍混用一位与两位小数。 | 部分修复 |
| B-28 | 🟡 WARN | P2 | L.3 | `names other colors than the query` | 语法已修正，并注明该表为示例。"lower or missing" 未改。 | 部分修复 |
| B-29 | 🟡 WARN | P2 | L.3 | `The 2B system with matching (92.60 mAP)` | 2B 系统有多个。现改为 "top-20 2B system"。 | 已修复 |
| B-30 | 🟡 WARN | P2 | L.3, L.7 | `after it had helped the 2B system` | 第 5 节的小幅措辞修正。 | 已修复 |
| B-31 | 🟡 WARN | P2 | L.7, F.1 | `Neither idea is new with us.` | 时态混用、表达不地道。现已解释 "hubs"。 | 已修复 |
| B-32 | 🟡 WARN | P2 | S.1 | `We also expect the largest remaining gain` | 一段包含两个主题。已拆分。 | 已修复 |
| B-33 | 🟡 WARN | P2 | L.3, L.9 | `a query can leave the price step at a margin of 1.5` | 不了解“none”选项便无法理解，现已解释。附录 A 的术语已统一。 | 已修复 |
| B-34 | 🟡 WARN | P2 | L.3, L.9 | `They were tested on a broader set` | "broader" 含义不清，一行缺少区间，一处为 "-0.00"。均已修复。COCO 众所周知且已引用，故未写全称。 | 部分修复 |
| B-35 | 🟡 WARN | P2 | L.3, F.1 | `The difference to \citet{xiilab2026prc} is clear` | 现改为 "difference from"，列标题也更清晰。 | 已修复 |
| B-36 | 🟡 WARN | P2 | L.3 | `It uses all five frames per video` | "it" 指代不明。已修复。 | 已修复 |
| B-37 | 🟢 PASS | P2 | S.3 | `\begin{abstract}` | 摘要长度符合限制。 | - |
| B-38 | 🟢 PASS | P2 | S.4 | `\section{Introduction}` | 引言停留在思路层面。 | - |
| B-39 | 🟢 PASS | P2 | S.8, S.9 | `\section{Related Work}` | 相关工作位于结论之前，共三段。 | - |
| B-40 | 🟢 PASS | P2 | S.10 | `\section{Conclusion and Discussion}` | 结论含实用建议与后续方向。 | - |
| B-41 | 🟢 PASS | P2 | S.11, S.12 | `\section{Train the Weak Stage, Keep the Strong One}` | 标题信息充分，无孤立小节。 | - |
| B-42 | 🟢 PASS | P2 | F.5 | `\renewcommand{\paragraph}` | 段落标题一致。 | - |
| B-43 | 🟢 PASS | P2 | L.6, L.8 | (full file) | 无缩写形式或陈词滥调。 | - |
| B-44 | 🟢 PASS | P2 | L.10 | (full file) | 未出现 "i.e." 和 "e.g."。 | - |
| B-45 | 🟢 PASS | P2 | P.3 | `\newcommand{\method}` | 方法名由单一宏生成。 | - |
| B-46 | 🟢 PASS | P2 | SUB.3 | (full file) | 无残留注释或 TODO。 | - |
| B-47 | 🟢 PASS | P2 | AP.5-AP.8 | `\section*{\Large Appendix}` | 附录每节均有说明文字。 | - |
| B-48 | 🟢 PASS | P2 | C.5, C.8, C.9 | (full file) | 引用命令、空格和顺序正确。 | - |
| B-49 | 🔵 INFO | P2 | F.4 | `\section{Task, Data and Evaluation Sets}` | 标题大写遵循 ICML，优先于实验室指南。 | - |
| B-50 | 🔵 INFO | P2 | F.2 | `ranks 51--100` | 破折号仅用于表格，属惯例。 | - |
| B-51 | 🔵 INFO | P2 | C.3 | `ortho_cas.bib` | 评审时 38 条参考文献（现为 40 条），少于指南的 60 条；对课程报告可接受。 | - |
| B-52 | 🔵 INFO | P2 | SUB.2 | `\method therefore trains only` | 将摘要粘贴到网页表单前需替换宏。 | - |
| B-53 | 🔵 INFO | P2 | AP.2, LA.1 | `The difference to` | 附录 E 跨页且留白较多。已改善。 | - |
| B-54 | 🔵 INFO | P2 | L.9 | `one A100` | 常见硬件术语，无需展开。 | - |
| B-55 | 🔵 INFO | P2 | F.3 | `\textbf{\method}` | 表 1 中加粗方法名便于查找。保留。 | - |
| B-56 | 🔵 INFO | P2 | F.1 | `s_{qj} =` | 字母 s 有两种含义（式 2 和式 3）。未修改。 | - |
| B-57 | 🔵 INFO | P2 | L.3 | `\norm\!\left(` | 式 1 中的归一化原先没有文字说明。已修复。 | - |
| B-58 | 🔵 INFO | P2 | L.3 | `for Sim2Real Text-Based Person Anomaly Search` | "Sim2Real" 仅出现在标题中。 | - |
| B-59 | 🔵 INFO | P2 | L.3 | `If it fails` | "fails" 语气较强但清楚。 | - |

Agent B 还提出 58 处改写。其中 35 处按原样采用；其余与事实更正或版式修改重叠，故人工合并其有用部分。新旧文本见 [phase3_agent_b.md](phase3_agent_b.md)。

## 5. Agent C：科研图表、字体、标题与排版

| ID | 严重度 | 优先级 | 规则 | 可搜索原文 | 发现与处理 | 状态 |
|---|---|---|---|---|---|---|
| C-01 | 🔴 FAIL | P0 | FG.F2 | `Change in mAP predicted on Real val (circles, 95\% intervals)` | 图 2 被缩小，文字仅 6.3 pt。现按栏宽生成，8 pt 保持 8 pt（第 5 页，`figures/transfer.pdf`）。 | 已修复 |
| C-02 | 🔴 FAIL | P1 | AP.2, LA.4 | `The difference to \citet{xiilab2026prc} is clear on one-frame Real val` | 最后一页约 74% 空白。附录现紧接参考文献。最后一页右栏仍有空余。 | 部分修复 |
| C-03 | 🟡 WARN | P1 | FG.T3 | `+ statement check & 96.74 & 94.59 & 99.19 & 99.49` | 表 6 未标出最佳值。已修复。 | 已修复 |
| C-04 | 🟡 WARN | P1 | AP.3, LA.4 | `\newpage` | 参考文献页有一半空白。已修复。 | 已修复 |
| C-05 | 🟡 WARN | P1 | FG.G1, FG.D1 | `Overview of \method.` | 概览图没有输出，"50" 无单位，且有双空格。已替换为新图：底图由 Gemini 生成，文字标签为矢量，照片来自真实数据集，并包含输出图像。有意不放精度数字，因表 1 已列出。 | 已修复 |
| C-06 | 🟡 WARN | P1 | FG.T2 | `\begin{tabular}{@{}lccccc@{}}` | 表 1 列宽不一。已修复。 | 已修复 |
| C-07 | 🟡 WARN | P1 | FG.L6, LA.4 | `\label{tab:prior}` | 表 2 与表 3 起始高度不同。现已接近，但不完全一致。 | 部分修复 |
| C-08 | 🟡 WARN | P1 | LA.1 | `Zero-Shot Reranking and Collision-Aware\\` | 标题断行不佳。现为均衡的两行。 | 已修复 |
| C-09 | 🟡 WARN | P1 | LA.1 | `if four points of mAP are acceptable` | 有十一个段落以单词行结尾。部分已消除，部分仍在（如第 3 页的 "CPU." 和 "first."）。 | 部分修复 |
| C-10 | 🟡 WARN | P2 | FG.R2, FG.L2 | `\Cref{fig:pipeline} shows the three stages.` | 连续两页无图。图 1 现位于第 2 页。 | 已修复 |
| C-11 | 🟡 WARN | P2 | FG.T2, F.6 | `Crop around people as second view (2B)` | 表 7 和表 8 存在断行不佳、缺少区间说明、"-0.00" 及空单元格。已修复。 | 已修复 |
| C-12 | 🟡 WARN | P2 | FG.T2, FG.G1 | `\begin{tabular}{@{}lccc@{}}` | 表 3 末列小数点未对齐。已修复。 | 已修复 |
| C-13 | 🟡 WARN | P2 | FG.R1, FG.G1 | `A controlled comparison of synthetic training at two stages` | 评审者建议为表 3 增加柱状图。未采纳，因为会重复同样的七行数据。 | 未采纳 |
| C-14 | 🟡 WARN | P2 | FG.T2, FG.T | `identical caption; the video occurs twice under different names` | 表 4 比标题窄，且一处评注形似引文。已修复。 | 已修复 |
| C-15 | 🔵 INFO | P2 | FG.T3 | `= \textbf{\method}` | 表 1 中的加粗标签。有意保留。 | - |
| C-16 | 🔵 INFO | P2 | FG.D4, FG.D6 | `figures/pipeline.pdf` | 图 1 被略微放大，线条变粗。新图按印刷宽度制作。 | - |
| C-17 | 🔵 INFO | P2 | FG.P2, FG.G1 | `fine-tuned 2B reranker, top 20` | 图 2 可选的行底纹。新尺寸下无需。 | - |
| C-18 | 🔵 INFO | P2 | AP.2 | (PDF page count) | 任务说明写 9 页，PDF 实为 10 页；十页均已检查。 | - |
| C-19 | 🟢 PASS | P2 | FG.F1, FG.E1-E3 | `figures/make_figures.py` | 两幅图均为嵌入 Arial 的矢量文件。 | - |
| C-20 | 🟢 PASS | P2 | FG.P1, P3, P4 | `figures/transfer.pdf` | 配色清晰，对色盲读者友好。 | - |
| C-21 | 🟢 PASS | P2 | FG.CA2, CA3 | `icml2026.sty` | 标题位置遵循 ICML 规则。 | - |
| C-22 | 🟢 PASS | P2 | FG.T1 | `\toprule` | 所有表格均无竖线。 | - |
| C-23 | 🟢 PASS | P2 | FG.T3 | `\label{tab:ladder}` | 表 1、2、5、8 的最佳值标注正确。 | - |
| C-24 | 🟢 PASS | P2 | FG.L2, L3 | `\cref{fig:transfer}` | 所有图表均被引用。 | - |
| C-25 | 🟢 PASS | P2 | C.10 | `\definecolor{citecolor}{HTML}{0071BC}` | 链接颜色柔和易读。 | - |
| C-26 | 🟢 PASS | P2 | FG.C1, AP.5, AP.8 | `\section*{\Large Appendix}` | 被评审的草稿未包含数据集图像。新的图 1 应用户要求使用了数据集照片，因此公开分享前须核对数据使用条款。 | - |

## 6. Agent D：参考文献、引用真实性与格式

| ID | 严重度 | 优先级 | 规则 | 可搜索原文 | 发现与处理 | 状态 |
|---|---|---|---|---|---|---|
| D-01 | 🔴 FAIL | P0 | C.2, C.6 | `{{Team Xiilab.AIpex}}` | 冠军方案以队名和代码仓库引用。现改为 Park 和 Lee，ECCV Workshops 2026（已核对作者 README 与挑战赛综述）。 | 已修复 |
| D-02 | 🔴 FAIL | P1 | C.6 | `https://github.com/aiclub-uit/aicity2026-track4` | 已发表于 ECCV Workshops 2026。已更新。 | 已修复 |
| D-03 | 🔴 FAIL | P1 | C.6 | `arXiv preprint arXiv:2610.31930` | 已发表于 ECCV Workshops 2026。已更新。 | 已修复 |
| D-04 | 🔴 FAIL | P1 | C.6 | `bai2025qwen3vl` | 两条从未被引用。已删除。 | 已修复 |
| D-05 | 🟡 WARN | P1 | C.1, L.5 | `captioned by Qwen2-VL` | Qwen2-VL 缺少引用。已补充。 | 已修复 |
| D-06 | 🟡 WARN | P1 | C.1 | `\Cref{tab:prior} places these numbers among published ones.` | 缺少 STAR、GenAI4E 和 Divide and Align。三篇均已核实并补充。表 2 还注明 ActPair 团队的排行榜成绩（93.66）与其论文（90.14）不同。 | 已修复 |
| D-07 | 🟡 WARN | P2 | C.1 | `Other papers report 73 to 78 mAP` | 用了复数，但只有一个来源。已改写。 | 已修复 |
| D-08 | 🟡 WARN | P2 | C.1 | `CMP, run by \citet{denteh2026smartlab}` | 现已引用 CMP 原论文。未注明配置编号。 | 部分修复 |
| D-09 | 🟡 WARN | P2 | C.3 | `ortho_cas.bib` | 参考文献少于指南建议。仅在需要处新增四条，不凑数。 | 未采纳 |
| D-10 | 🟡 WARN | P2 | C.1 | `which can search a large gallery with one matrix product` | 式 (2) 含两个内积。现改为“无需对每一对运行交叉编码器”。 | 已修复 |
| D-11 | 🟢 PASS | P2 | C.5 | `\citet{denteh2026smartlab} report` | 文内引用与括号引用使用正确。 | - |
| D-12 | 🟢 PASS | P2 | C.1 | `\citep{yang2025beyond}` | 关于九篇被引文献的论断与全文一致。 | - |
| D-13 | 🟢 PASS | P2 | C.6, C.7 | `ortho_cas.bib` | 无重复条目，会议名简洁。 | - |
| D-14 | 🟢 PASS | P2 | C.8, C.9 | `\citep{yang2023aptm,tan2024mllm}` | 空格与顺序正确。 | - |
| D-15 | 🟢 PASS | P2 | C.10 | `\definecolor{citecolor}{HTML}{0071BC}` | 链接颜色符合指南。 | - |
| D-16 | 🔵 INFO | P2 | C.2 | `lin2014coco` | 正式版 8 位作者，arXiv 版 10 位。采用正式版。 | - |
| D-17 | 🔵 INFO | P2 | C.2 | `yang2023aptm` | 不同版本作者顺序不同。采用正式版顺序。 | - |
| D-18 | 🔵 INFO | P2 | C.2 | `Asiedu, Dickson G.` | 挑战赛综述中一位作者姓名有误。采用论文本身的写法。 | - |
| D-19 | 🔵 INFO | P2 | C.1 | `in the spirit of WiSE-FT` | WiSE-FT 混合的是权重而非嵌入，因此谨慎措辞恰当。 | - |
| D-20 | 🔵 INFO | P2 | C.1 | `& 98.35 & 97.22 & yes` | 评审者未能确认 97.22。冠军队 README 与 SMART Lab 论文中的排行榜证实为 97.2194。 | - |

### 逐条核查

前 38 行由 Agent D 核查；最后四行在评审后新增，由 Claude 核查。

| 键 | 状态 | 会议/期刊 | 网址 | 处理 |
|---|---|---|---|---|
| `yang2025beyond` | 已核实 | ICCV 2025 | https://arxiv.org/abs/2411.17776 | - |
| `tang2026aicity` | 已核实 | ECCV Workshops 2026 | https://arxiv.org/abs/2608.17044 | - |
| `aicity2026faq` | 已核实 | Website FAQ | https://www.aicitychallenge.org/2026-faqs/ | - |
| `epstein2020oops` | 已核实 | CVPR 2020 | https://arxiv.org/abs/1911.11206 | - |
| `sultani2018ucfcrime` | 已核实 | CVPR 2018 | https://arxiv.org/abs/1801.04264 | - |
| `lin2014coco` | 已核实 | ECCV 2014 | https://doi.org/10.1007/978-3-319-10602-1_48 | - |
| `he2025efficient` | 已核实 | WWW Workshops 2025 | https://arxiv.org/abs/2502.03230 | - |
| `nguyen2025hybrid` | 已核实 | WWW Workshops 2025 | https://arxiv.org/abs/2511.22470 | - |
| `xie2026ssdc` | 已核实 | Findings of ACL 2026 | https://aclanthology.org/2026.findings-acl.197/ | - |
| `zhang2026lightair` | 已核实 | ACM MM 2026 | https://arxiv.org/abs/2608.09152 | - |
| `fu2026gradco` | 已核实 | arXiv preprint | https://arxiv.org/abs/2610.37267 | - |
| `nguyen2026actpair` | 已核实 | ECCV Workshops 2026 | https://arxiv.org/abs/2608.23503 | - |
| `pham2026falcon` | 已核实 | ECCV Workshops 2026 | https://arxiv.org/abs/2608.09474 | - |
| `denteh2026smartlab` | 不符 | ECCV Workshops 2026 | https://arxiv.org/abs/2610.31930 | 条目已更正 |
| `traore2026scout` | 已核实 | ECCV Workshops 2026 | https://arxiv.org/abs/2609.19483 | - |
| `phamduy2026protocol` | 不符 | ECCV Workshops 2026 | https://github.com/aiclub-uit/aicity2026-track4 | 条目已更正 |
| `xiilab2026prc` | 不符 | ECCV Workshops 2026, Oral | https://github.com/xiilab/aic26_xiilab.aipex_track4 | 条目已更正 |
| `jiang2023irra` | 已核实 | CVPR 2023 | https://arxiv.org/abs/2303.12501 | - |
| `yang2023aptm` | 已核实 | ACM MM 2023 | https://doi.org/10.1145/3581783.3611709 | - |
| `tan2024mllm` | 已核实 | CVPR 2024 | https://arxiv.org/abs/2405.04940 | - |
| `radford2021clip` | 已核实 | ICML 2021 | https://arxiv.org/abs/2103.00020 | 已删除，未被引用 |
| `oord2018cpc` | 已核实 | arXiv preprint | https://arxiv.org/abs/1807.03748 | - |
| `tschannen2025siglip2` | 已核实 | arXiv preprint | https://arxiv.org/abs/2502.14786 | - |
| `li2026qwen3vl` | 已核实 | arXiv preprint | https://arxiv.org/abs/2601.04720 | - |
| `bai2025qwen3vl` | 已核实 | arXiv preprint | https://arxiv.org/abs/2511.21631 | 已删除，未被引用 |
| `yang2025qwen3` | 已核实 | arXiv preprint | https://arxiv.org/abs/2505.09388 | - |
| `hu2022lora` | 已核实 | ICLR 2022 | https://arxiv.org/abs/2106.09685 | - |
| `liu2024dora` | 已核实 | ICML 2024 | https://arxiv.org/abs/2402.09353 | - |
| `wortsman2022wiseft` | 已核实 | CVPR 2022 | https://arxiv.org/abs/2109.01903 | - |
| `gao2021lce` | 已核实 | ECIR 2021 | https://arxiv.org/abs/2101.08751 | - |
| `liu2025lamra` | 已核实 | CVPR 2025 | https://arxiv.org/abs/2412.01720 | - |
| `lin2024vqascore` | 已核实 | ECCV 2024 | https://arxiv.org/abs/2404.01291 | - |
| `yuksekgonul2023bow` | 已核实 | ICLR 2023 | https://arxiv.org/abs/2210.01936 | - |
| `bogolin2022qbnorm` | 已核实 | CVPR 2022 | https://arxiv.org/abs/2112.12777 | - |
| `cuturi2013sinkhorn` | 已核实 | NeurIPS 2013 | https://arxiv.org/abs/1306.0895 | - |
| `touvron2019fixres` | 已核实 | NeurIPS 2019 | https://arxiv.org/abs/1906.06423 | - |
| `gulrajani2021domainbed` | 已核实 | ICLR 2021 | https://arxiv.org/abs/2007.01434 | - |
| `baek2022agreement` | 已核实 | NeurIPS 2022 | https://arxiv.org/abs/2206.13089 | - |
| `volan2026star` | 已核实 | ECCV Workshops 2026 | https://github.com/VLTisME/STAR | 新增 |
| `vu2026genai4e` | 已核实 | ECCV Workshops 2026 | https://arxiv.org/abs/2608.12843 | 新增 |
| `ergasti2026seda` | 已核实 | ECCV 2026 | https://doi.org/10.1007/978-3-032-37595-7_35 | 新增 |
| `wang2024qwen2vl` | 已核实 | arXiv 2024 | https://arxiv.org/abs/2409.12191 | 新增 |

## 7. Agent E：汇总修改计划

已勾选为完成；部分修复或未修复的条目保持未勾选。

### P0 — 必须修复

- [x] **A-01** (已修复) | `` ``falling'' drops from 24.7\% to 2.4\% of the rows `` | 2.4% 是 10 个分片试验的推算值。实际 20 万对子集中有 8,000 行，即 4.0%（`curation_report.json`）。已改为 4.0%。
- [ ] **A-02** (部分修复) | `We find that the better choice depends on how well the model already works.` | 核心论点由单个 2B 重排序器的一次 LoRA 训练推广而来（训练 384 px，测试 768 px），而同样的训练在 Real val 上反而有提升。摘要、引言和 4.2 节现已将论点限定于本系统和一次训练，结论也说明仅凭 Real val 会被误导。区分各原因的实验仍然缺失。
- [ ] **A-03** (部分修复) | `We could not reproduce this.` | 从未运行过取得 90.89 mAP 的四视图编码，因此“无法复现”的说法不成立。现文说明我们没有运行该设置，也无法解释 48.5 分的差距。该实验仍待完成。
- [x] **A-06** (已修复) | `No weight was set from a Test score, but two design decisions followed one` | 局限性一节未提及曾查看 Test 的查询长度和图像尺寸，也未提及某次提交约 30% 的分数来自更早的一次运行。两点均已披露（第 5 节、附录 C）。
- [x] **B-01** (已修复) | `keep 764 further videos as a \textbf{holdout}` | 与 A-04 相同。已修复。
- [x] **C-01** (已修复) | `Change in mAP predicted on Real val (circles, 95\% intervals)` | 图 2 被缩小，文字仅 6.3 pt。现按栏宽生成，8 pt 保持 8 pt（第 5 页，`figures/transfer.pdf`）。
- [x] **D-01** (已修复) | `{{Team Xiilab.AIpex}}` | 冠军方案以队名和代码仓库引用。现改为 Park 和 Lee，ECCV Workshops 2026（已核对作者 README 与挑战赛综述）。

### P1 — 应当修复

- [x] **A-04** (已修复) | `keep 764 further videos as a \textbf{holdout}` | 这 764 个视频是同一批 1,064 个视频的剩余部分，并非额外数据；此外“Real val”指代多个子集。措辞已更正，表 3 和表 8 的标题注明了所用查询集。
- [x] **A-05** (已修复) | `for six refinements with a predicted effect below three points` | 图 2 中有两行并非严格对应：第 2 行匹配步骤不同，第 5 行融合权重不同。标题现已说明。
- [x] **A-07** (已修复) | `and for 98.7\% when they are combined` | 98.7% 是在等权重下测得，而非 0.6/0.4。现文已注明。
- [x] **A-08** (已修复) | `the winner adapts its retriever with DoRA on a frozen backbone` | 评审者所得文件中找不到三项事实。现均已确认：17.9 GB 见运行日志，DoRA 见冠军队 README，R@5/R@10 见评测服务器。
- [ ] **A-09** (部分修复) | `The training loss is $\mathcal{L}=\mathcal{L}_{\text{app}}` | 仅凭正文无法复现方法。附录 A 现给出动作损失、KL 方向、含“none”选项的价格问题、各头的尺寸、文本处理方式和自助法次数。重排序器的完整提示词仍未列出。
- [x] **A-10** (已修复) | `the 2B pass adds 1.4 and matching 3.6` | 2B 重排序的提升在单帧 Real val 上消失。4.1 节现已说明。
- [x] **A-11** (已修复) | `With the 8B reranker alone, the partner frame` | 该测试使用了两个检索器，而熵权重的效果是在 2B 系统上测得。两句均已注明正确设置。
- [x] **A-12** (已修复) | `the mean score gap between correct and wrong images grows from 2 to 37` | 未说明每个查询有十个候选；R@5/R@10 是下降而非“变化”。已修复。
- [x] **A-13** (已修复) | `can satisfy most of the training data through clothing and scene alone` | 论断缺乏来源，现改为推理式表述。3.2 节补充了约 70 个视觉 token 的数字。
- [x] **A-14** (已修复) | `with the effect of each stage measured there` | 并非每个阶段都在 Test 上测量。该贡献现区分 Test 与 Real val 的测量。
- [ ] **A-15** (部分修复) | `with 36,000 gallery images` | 附录 D 缺少模型名称，表 8 未说明其单帧候选列表平均仅 2.3 张图像。主要名称和说明已补充；COCO 图库的构建仍只是简述。
- [ ] **A-16** (部分修复) | `The first is a real mistake.` | 四个例子中三个是标题文本问题，只有一个是模型错误。标题现说明这不是随机样本，并解释为何不展示图像。仍建议增加模型错误的例子。
- [x] **B-02** (已修复) | `The table includes four systems that the main text does not discuss in detail.` | 正文未讨论的系统只有两个。已修复。
- [x] **B-03** (已修复) | `pulls a model towards synthetic images` | 全文为美式拼写，此处为英式。已改为 "toward"。
- [x] **B-04** (已修复) | `Released rerankers then read each query-image pair.` | 重排序器只读取候选列表中的图文对。此处和图 1 标题均已修复。
- [x] **B-05** (已修复) | `and removes 0.9 to 1.4 mAP from the reranker` | 下降仅出现在 Test 上，且动词不当。已改写。
- [x] **B-06** (已修复) | `the training annotations of the previous edition` | 外部读者不清楚“上一届”所指。首次出现处现写明 2025 年版基准，"rows" 改为 "pairs"。
- [x] **B-07** (已修复) | `the 8B reranker accounts for most of the gain:` | 缺少对附录 A 和 B 的引用。已修复。
- [x] **B-08** (已修复) | `the best mixing weight at test time turned out to be zero` | 可能被理解为在 Test 上调参。现改为“在两个验证集上”。KL 已写出全称。
- [x] **B-09** (已修复) | `while 32\% of the Test queries are longer` | "longer" 修饰对象错误。已修复。
- [x] **B-10** (已修复) | `of queries alone, and for 98.7\%` | 不清楚哪个模型对应哪个数值。现已分别注明。
- [x] **B-11** (已修复) | `runs over the three additional passes` | 现列出三次附加打分，并说明匹配使用价格调整后的分数（已在代码中核实）。
- [x] **B-12** (已修复) | `The prices add only 0.2 with an interval that includes zero` | 未给出区间。现为 +0.22 [-0.13, +0.56]。
- [x] **B-13** (已修复) | `which was 384~px in training and 768~px at test time` | 可能与放大视图混淆。现改为“训练时最多 384 px，Test 上最多 768 px”。
- [x] **B-14** (已修复) | `give similar results on our scores` | 与附录 E 矛盾。现文给出差值 0.2 和 1.1 mAP。
- [x] **B-15** (已修复) | `Our own rule would not have allowed this submission.` | 该规则此前从未说明，现已写明。4.5 和 4.6 节的两处生硬表达也已修正。
- [ ] **C-02** (部分修复) | `The difference to \citet{xiilab2026prc} is clear on one-frame Real val` | 最后一页约 74% 空白。附录现紧接参考文献。最后一页右栏仍有空余。
- [x] **C-03** (已修复) | `+ statement check & 96.74 & 94.59 & 99.19 & 99.49` | 表 6 未标出最佳值。已修复。
- [x] **C-04** (已修复) | `\newpage` | 参考文献页有一半空白。已修复。
- [x] **C-05** (已修复) | `Overview of \method.` | 概览图没有输出，"50" 无单位，且有双空格。已替换为新图：底图由 Gemini 生成，文字标签为矢量，照片来自真实数据集，并包含输出图像。有意不放精度数字，因表 1 已列出。
- [x] **C-06** (已修复) | `\begin{tabular}{@{}lccccc@{}}` | 表 1 列宽不一。已修复。
- [ ] **C-07** (部分修复) | `\label{tab:prior}` | 表 2 与表 3 起始高度不同。现已接近，但不完全一致。
- [x] **C-08** (已修复) | `Zero-Shot Reranking and Collision-Aware\\` | 标题断行不佳。现为均衡的两行。
- [ ] **C-09** (部分修复) | `if four points of mAP are acceptable` | 有十一个段落以单词行结尾。部分已消除，部分仍在（如第 3 页的 "CPU." 和 "first."）。
- [x] **D-02** (已修复) | `https://github.com/aiclub-uit/aicity2026-track4` | 已发表于 ECCV Workshops 2026。已更新。
- [x] **D-03** (已修复) | `arXiv preprint arXiv:2610.31930` | 已发表于 ECCV Workshops 2026。已更新。
- [x] **D-04** (已修复) | `bai2025qwen3vl` | 两条从未被引用。已删除。
- [x] **D-05** (已修复) | `captioned by Qwen2-VL` | Qwen2-VL 缺少引用。已补充。
- [x] **D-06** (已修复) | `\Cref{tab:prior} places these numbers among published ones.` | 缺少 STAR、GenAI4E 和 Divide and Align。三篇均已核实并补充。表 2 还注明 ActPair 团队的排行榜成绩（93.66）与其论文（90.14）不同。

### P2 — 可选优化

- [x] **A-17** (已修复) | `have a near-duplicate, against 1.6\% in Test` | 现已定义近似重复。报告还说明第三名团队使用了属于 Test 的图像来选择设置，以及冠军队给予原始 8B 重排序器的权重为零。
- [x] **A-18** (已修复) | `The appendix gives the details.` | 附录 A 和 B 从未按编号引用。已修复。
- [x] **A-19** (已修复) | `\section*{Use of Language Models}` | 主题涉及监控画面检索，却没有影响声明。已增加简短的 Broader Impact 一节。
- [ ] **B-16** (部分修复) | `unmodified vision-language models` | 摘要未使用统一术语 "released"。已修复。过去时保留，因其描述已完成的实验。
- [x] **B-17** (已修复) | `small validation gains do not carry over` | 过于绝对，因为六项中有两项成立。现改为 "often do not"。
- [x] **B-18** (已修复) | `averages over the five choices` | 第 2 节的小幅措辞修正。
- [ ] **B-19** (部分修复) | `adapt the attention layers of its last six blocks` | 现改为与附录 A 一致的 "attention projections"。式 (1) 中的小常数仍未用文字解释。
- [x] **B-20** (已修复) | `the 2B model scores the best ten again` | "best ten"、"top ten"、"top 10" 混用。现统一为 "top 10" 和 "top 5"。
- [x] **B-21** (已修复) | `All weights are chosen on Real val.` | 仅使用其中一半进行选择。已修复。
- [x] **B-22** (已修复) | `We keep two decimals because` | 下一句却只用一位小数。现改为“表格保留两位小数”。
- [x] **B-23** (已修复) | `over the last row of the first block` | 现直接写出系统名称，而非其在表中的位置。
- [x] **B-24** (已修复) | `Neither idea helped when we tried a version of it` | 语法问题，以及应使用已定义名称 "Test"。已修复。
- [x] **B-25** (已修复) | `These rows change the heads and the loss together` | 长段落已拆分，指代不明的 "these rows" 已替换。
- [x] **B-26** (已修复) | `allowing each image once` | 缺少动词。已修复。
- [ ] **B-27** (部分修复) | `Small effects do not` | 已加 "often"，定义 "second look"，统一 "paired Real val"。4.4 节仍混用一位与两位小数。
- [ ] **B-28** (部分修复) | `names other colors than the query` | 语法已修正，并注明该表为示例。"lower or missing" 未改。
- [x] **B-29** (已修复) | `The 2B system with matching (92.60 mAP)` | 2B 系统有多个。现改为 "top-20 2B system"。
- [x] **B-30** (已修复) | `after it had helped the 2B system` | 第 5 节的小幅措辞修正。
- [x] **B-31** (已修复) | `Neither idea is new with us.` | 时态混用、表达不地道。现已解释 "hubs"。
- [x] **B-32** (已修复) | `We also expect the largest remaining gain` | 一段包含两个主题。已拆分。
- [x] **B-33** (已修复) | `a query can leave the price step at a margin of 1.5` | 不了解“none”选项便无法理解，现已解释。附录 A 的术语已统一。
- [ ] **B-34** (部分修复) | `They were tested on a broader set` | "broader" 含义不清，一行缺少区间，一处为 "-0.00"。均已修复。COCO 众所周知且已引用，故未写全称。
- [x] **B-35** (已修复) | `The difference to \citet{xiilab2026prc} is clear` | 现改为 "difference from"，列标题也更清晰。
- [x] **B-36** (已修复) | `It uses all five frames per video` | "it" 指代不明。已修复。
- [x] **C-10** (已修复) | `\Cref{fig:pipeline} shows the three stages.` | 连续两页无图。图 1 现位于第 2 页。
- [x] **C-11** (已修复) | `Crop around people as second view (2B)` | 表 7 和表 8 存在断行不佳、缺少区间说明、"-0.00" 及空单元格。已修复。
- [x] **C-12** (已修复) | `\begin{tabular}{@{}lccc@{}}` | 表 3 末列小数点未对齐。已修复。
- [ ] **C-13** (未采纳) | `A controlled comparison of synthetic training at two stages` | 评审者建议为表 3 增加柱状图。未采纳，因为会重复同样的七行数据。
- [x] **C-14** (已修复) | `identical caption; the video occurs twice under different names` | 表 4 比标题窄，且一处评注形似引文。已修复。
- [x] **D-07** (已修复) | `Other papers report 73 to 78 mAP` | 用了复数，但只有一个来源。已改写。
- [ ] **D-08** (部分修复) | `CMP, run by \citet{denteh2026smartlab}` | 现已引用 CMP 原论文。未注明配置编号。
- [ ] **D-09** (未采纳) | `ortho_cas.bib` | 参考文献少于指南建议。仅在需要处新增四条，不凑数。
- [x] **D-10** (已修复) | `which can search a large gallery with one matrix product` | 式 (2) 含两个内积。现改为“无需对每一对运行交叉编码器”。

### 仍需作者处理的事项

1. 若时间允许，运行四视图冻结 SigLIP2 测试（A-03）。这是读者最先会质疑之处。
2. 在一致的图像尺寸下，或在集成中，测试训练后的重排序器（A-02）。
3. 将表 4 中的一个标题文本问题替换为真实的模型错误（A-16）。
4. 查阅课程的页数限制与评分标准（K-3）。
5. 确认标题、团队贡献和 AI 使用声明。
6. 阅读 "Test was scored repeatedly" 一段并决定是否认同（A-06）。

### 推荐修改顺序

1. 内容、逻辑与实验
2. 参考文献
3. 正文与标题
4. 图表
5. 最终版式，包括单词行（C-09）
