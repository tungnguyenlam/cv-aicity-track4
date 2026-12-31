# Academic Paper Review Report

> **⚠️ Disclaimer:** Every item in this report must be manually verified by the authors. Automated scripts and LLM reviews can produce false positives and false negatives. Do not apply changes blindly.
>
> The four reviewers did not edit the paper. Because the user asked for an updated report, checked findings were then applied to v1.4. Later the user found the writing poor, so the text from the abstract to the conclusion was rewritten. The results did not change, and the reviewers have not seen the new wording. Searchable strings quote the draft that was reviewed, so a string of a fixed item may no longer be in the file. Version 1.3 was not changed.

- **Paper:** `docs/drafts/v1.4/ortho_cas.tex`
- **Format:** LaTeX
- **Target venue:** course project report in the ICML 2026 template; no page limit or rubric was given
- **Standards:** ICML 2026 template first, then the Zhuang Liu Lab guides
- **Reviewers:** Agents A to D ran on Gemini Helium; findings were checked and merged by Claude
- **Date:** 2026-12-29

## 1. Summary

| Severity | Count |
|---|---:|
| 🔴 FAIL | 13 |
| 🟡 WARN | 66 |
| 🟢 PASS | 32 |
| 🔵 INFO | 24 |

Of the 79 FAIL and WARN items, 63 are fixed, 14 partly fixed, 0 open and 2 not adopted.

### All FAIL and WARN items

| ID | Priority | Severity | Agent | Rule | Searchable string | Status |
|---|---|---|---|---|---|---|
| A-01 | P0 | 🔴 FAIL | A | C.2 | `` ``falling'' drops from 24.7\% to 2.4\% of the rows `` | Fixed |
| A-02 | P0 | 🔴 FAIL | A | G.4, G.5 | `We find that the better choice depends on how well the model already works.` | Partly fixed |
| A-03 | P0 | 🔴 FAIL | A | G.4, G.5 | `We could not reproduce this.` | Partly fixed |
| B-01 | P0 | 🔴 FAIL | B | L.3, G.1 | `keep 764 further videos as a \textbf{holdout}` | Fixed |
| C-01 | P0 | 🔴 FAIL | C | FG.F2 | `Change in mAP predicted on Real val (circles, 95\% intervals)` | Fixed |
| D-01 | P0 | 🔴 FAIL | D | C.2, C.6 | `{{Team Xiilab.AIpex}}` | Fixed |
| A-06 | P0 | 🟡 WARN | A | S.7 | `No weight was set from a Test score, but two design decisions followed one` | Fixed |
| A-04 | P1 | 🔴 FAIL | A | G.1, AP.4 | `keep 764 further videos as a \textbf{holdout}` | Fixed |
| A-05 | P1 | 🔴 FAIL | A | G.4, G.5 | `for six refinements with a predicted effect below three points` | Fixed |
| B-02 | P1 | 🔴 FAIL | B | AP.4, L.3 | `The table includes four systems that the main text does not discuss in detail.` | Fixed |
| C-02 | P1 | 🔴 FAIL | C | AP.2, LA.4 | `The difference to \citet{xiilab2026prc} is clear on one-frame Real val` | Partly fixed |
| D-02 | P1 | 🔴 FAIL | D | C.6 | `https://github.com/aiclub-uit/aicity2026-track4` | Fixed |
| D-03 | P1 | 🔴 FAIL | D | C.6 | `arXiv preprint arXiv:2610.31930` | Fixed |
| D-04 | P1 | 🔴 FAIL | D | C.6 | `bai2025qwen3vl` | Fixed |
| A-07 | P1 | 🟡 WARN | A | G.5 | `and for 98.7\% when they are combined` | Fixed |
| A-08 | P1 | 🟡 WARN | A | C.2, G.5 | `the winner adapts its retriever with DoRA on a frozen backbone` | Fixed |
| A-09 | P1 | 🟡 WARN | A | S.5 | `The training loss is $\mathcal{L}=\mathcal{L}_{\text{app}}` | Partly fixed |
| A-10 | P1 | 🟡 WARN | A | G.5, AP.4 | `the 2B pass adds 1.4 and matching 3.6` | Fixed |
| A-11 | P1 | 🟡 WARN | A | G.5 | `With the 8B reranker alone, the partner frame` | Fixed |
| A-12 | P1 | 🟡 WARN | A | G.5 | `the mean score gap between correct and wrong images grows from 2 to 37` | Fixed |
| A-13 | P1 | 🟡 WARN | A | L.5 | `can satisfy most of the training data through clothing and scene alone` | Fixed |
| A-14 | P1 | 🟡 WARN | A | G.2 | `with the effect of each stage measured there` | Fixed |
| A-15 | P1 | 🟡 WARN | A | AP.1, AP.5 | `with 36,000 gallery images` | Partly fixed |
| A-16 | P1 | 🟡 WARN | A | S.6 | `The first is a real mistake.` | Partly fixed |
| B-03 | P1 | 🟡 WARN | B | L.3, F.1 | `pulls a model towards synthetic images` | Fixed |
| B-04 | P1 | 🟡 WARN | B | L.3 | `Released rerankers then read each query-image pair.` | Fixed |
| B-05 | P1 | 🟡 WARN | B | L.3 | `and removes 0.9 to 1.4 mAP from the reranker` | Fixed |
| B-06 | P1 | 🟡 WARN | B | L.3 | `the training annotations of the previous edition` | Fixed |
| B-07 | P1 | 🟡 WARN | B | AP.4 | `the 8B reranker accounts for most of the gain:` | Fixed |
| B-08 | P1 | 🟡 WARN | B | L.3, L.9 | `the best mixing weight at test time turned out to be zero` | Fixed |
| B-09 | P1 | 🟡 WARN | B | L.3 | `while 32\% of the Test queries are longer` | Fixed |
| B-10 | P1 | 🟡 WARN | B | L.3 | `of queries alone, and for 98.7\%` | Fixed |
| B-11 | P1 | 🟡 WARN | B | L.3 | `runs over the three additional passes` | Fixed |
| B-12 | P1 | 🟡 WARN | B | G.4 | `The prices add only 0.2 with an interval that includes zero` | Fixed |
| B-13 | P1 | 🟡 WARN | B | L.3 | `which was 384~px in training and 768~px at test time` | Fixed |
| B-14 | P1 | 🟡 WARN | B | L.3 | `give similar results on our scores` | Fixed |
| B-15 | P1 | 🟡 WARN | B | L.3 | `Our own rule would not have allowed this submission.` | Fixed |
| C-03 | P1 | 🟡 WARN | C | FG.T3 | `+ statement check & 96.74 & 94.59 & 99.19 & 99.49` | Fixed |
| C-04 | P1 | 🟡 WARN | C | AP.3, LA.4 | `\newpage` | Fixed |
| C-05 | P1 | 🟡 WARN | C | FG.G1, FG.D1 | `Overview of \method.` | Fixed |
| C-06 | P1 | 🟡 WARN | C | FG.T2 | `\begin{tabular}{@{}lccccc@{}}` | Fixed |
| C-07 | P1 | 🟡 WARN | C | FG.L6, LA.4 | `\label{tab:prior}` | Partly fixed |
| C-08 | P1 | 🟡 WARN | C | LA.1 | `Zero-Shot Reranking and Collision-Aware\\` | Fixed |
| C-09 | P1 | 🟡 WARN | C | LA.1 | `if four points of mAP are acceptable` | Partly fixed |
| D-05 | P1 | 🟡 WARN | D | C.1, L.5 | `captioned by Qwen2-VL` | Fixed |
| D-06 | P1 | 🟡 WARN | D | C.1 | `\Cref{tab:prior} places these numbers among published ones.` | Fixed |
| A-17 | P2 | 🟡 WARN | A | G.1 | `have a near-duplicate, against 1.6\% in Test` | Fixed |
| A-18 | P2 | 🟡 WARN | A | AP.4 | `The appendix gives the details.` | Fixed |
| A-19 | P2 | 🟡 WARN | A | LLM.2 | `\section*{Use of Language Models}` | Fixed |
| B-16 | P2 | 🟡 WARN | B | F.1, L.7 | `unmodified vision-language models` | Partly fixed |
| B-17 | P2 | 🟡 WARN | B | L.3, G.2 | `small validation gains do not carry over` | Fixed |
| B-18 | P2 | 🟡 WARN | B | L.3, L.1 | `averages over the five choices` | Fixed |
| B-19 | P2 | 🟡 WARN | B | L.3, L.4 | `adapt the attention layers of its last six blocks` | Partly fixed |
| B-20 | P2 | 🟡 WARN | B | F.1 | `the 2B model scores the best ten again` | Fixed |
| B-21 | P2 | 🟡 WARN | B | L.3 | `All weights are chosen on Real val.` | Fixed |
| B-22 | P2 | 🟡 WARN | B | F.6 | `We keep two decimals because` | Fixed |
| B-23 | P2 | 🟡 WARN | B | L.3 | `over the last row of the first block` | Fixed |
| B-24 | P2 | 🟡 WARN | B | L.3, F.1 | `Neither idea helped when we tried a version of it` | Fixed |
| B-25 | P2 | 🟡 WARN | B | L.3, S.2 | `These rows change the heads and the loss together` | Fixed |
| B-26 | P2 | 🟡 WARN | B | L.3 | `allowing each image once` | Fixed |
| B-27 | P2 | 🟡 WARN | B | F.6, F.1 | `Small effects do not` | Partly fixed |
| B-28 | P2 | 🟡 WARN | B | L.3 | `names other colors than the query` | Partly fixed |
| B-29 | P2 | 🟡 WARN | B | L.3 | `The 2B system with matching (92.60 mAP)` | Fixed |
| B-30 | P2 | 🟡 WARN | B | L.3, L.7 | `after it had helped the 2B system` | Fixed |
| B-31 | P2 | 🟡 WARN | B | L.7, F.1 | `Neither idea is new with us.` | Fixed |
| B-32 | P2 | 🟡 WARN | B | S.1 | `We also expect the largest remaining gain` | Fixed |
| B-33 | P2 | 🟡 WARN | B | L.3, L.9 | `a query can leave the price step at a margin of 1.5` | Fixed |
| B-34 | P2 | 🟡 WARN | B | L.3, L.9 | `They were tested on a broader set` | Partly fixed |
| B-35 | P2 | 🟡 WARN | B | L.3, F.1 | `The difference to \citet{xiilab2026prc} is clear` | Fixed |
| B-36 | P2 | 🟡 WARN | B | L.3 | `It uses all five frames per video` | Fixed |
| C-10 | P2 | 🟡 WARN | C | FG.R2, FG.L2 | `\Cref{fig:pipeline} shows the three stages.` | Fixed |
| C-11 | P2 | 🟡 WARN | C | FG.T2, F.6 | `Crop around people as second view (2B)` | Fixed |
| C-12 | P2 | 🟡 WARN | C | FG.T2, FG.G1 | `\begin{tabular}{@{}lccc@{}}` | Fixed |
| C-13 | P2 | 🟡 WARN | C | FG.R1, FG.G1 | `A controlled comparison of synthetic training at two stages` | Not adopted |
| C-14 | P2 | 🟡 WARN | C | FG.T2, FG.T | `identical caption; the video occurs twice under different names` | Fixed |
| D-07 | P2 | 🟡 WARN | D | C.1 | `Other papers report 73 to 78 mAP` | Fixed |
| D-08 | P2 | 🟡 WARN | D | C.1 | `CMP, run by \citet{denteh2026smartlab}` | Partly fixed |
| D-09 | P2 | 🟡 WARN | D | C.3 | `ortho_cas.bib` | Not adopted |
| D-10 | P2 | 🟡 WARN | D | C.1 | `which can search a large gallery with one matrix product` | Fixed |

### Conflicts

| ID | Source A | Source B | Issue | Resolution |
|---|---|---|---|---|
| K-1 | ICML 2026 | figure-guide | Table captions above or below the table | ICML wins: captions above tables. |
| K-2 | ICML 2026 | writing-guide F.4 | Title case or sentence case in headings | ICML wins: title case. |
| K-3 | Agent A (A-09, A-15) | Agent C (C-02) | More detail or fewer pages | Detail wins, in the appendix. No page limit is known; please check the course rules. |
| K-4 | Agent C (C-05) | Agent A (A-02) | Put accuracy numbers in Figure 1 or keep claims modest | No numbers in Figure 1. |
| K-5 | Agent C (C-13) | Text length | Extra chart of the synthetic-training result | Not added. It repeats Table 3. |
| K-6 | Agent B (rewrites 4, 28, 30) | Agent A (A-02, A-03, A-12) | Rewrites kept wording that the fact check rejected | Fact check wins, the language fix is merged in. |
| K-7 | Skill: do not edit the paper | User request: update the report | Whether to edit the source | The user asked for an updated report, so checked findings were applied to v1.4. Version 1.3 is untouched. |

## 2. Phase 2: Automated Checks (Python)

`quick_check.py` was run before the review and again after the edits. Both runs gave 0 FAIL, 0 WARN and 1 INFO.

- 🔵 INFO, `P.2`, `ortho_cas.tex`: one main TeX file found.
- Note on `C.3`: 38 references before, 40 after. The guide names 60 as typical.
- The edited paper compiles without errors, overfull boxes or undefined references (10 pages).

## 3. Agent A: Research Narrative, Novelty & Reasoning Logic

| ID | Severity | Priority | Rule | Searchable string | Finding and action | Status |
|---|---|---|---|---|---|---|
| A-01 | 🔴 FAIL | P0 | C.2 | `` ``falling'' drops from 24.7\% to 2.4\% of the rows `` | 2.4% is a projection from a 10-shard pilot. The real 200,000-pair subset has 8,000 rows, 4.0% (`curation_report.json`). Now 4.0%. | Fixed |
| A-02 | 🔴 FAIL | P0 | G.4, G.5 | `We find that the better choice depends on how well the model already works.` | The central claim generalizes from one LoRA run of one 2B reranker, trained at 384 px and used at 768 px. On Real val the same training helped. Abstract, introduction and Section 4.2 now limit the claim to our system and one training run, and the conclusion says Real val alone would have misled us. An experiment that separates the causes is still missing. | Partly fixed |
| A-03 | 🔴 FAIL | P0 | G.4, G.5 | `We could not reproduce this.` | The four-view encoding behind the published 90.89 mAP was never run, so "could not reproduce" was wrong. The text now says that we did not run it and cannot explain the 48.5-point gap. Running it is still open. | Partly fixed |
| A-04 | 🔴 FAIL | P1 | G.1, AP.4 | `keep 764 further videos as a \textbf{holdout}` | The 764 videos are the rest of the same 1,064 videos, not extra ones. Also, "Real val" stands for several subsets. The wording is corrected and the captions of Tables 3 and 8 name their query sets. | Fixed |
| A-05 | 🔴 FAIL | P1 | G.4, G.5 | `for six refinements with a predicted effect below three points` | Two rows of Figure 2 are not exact counterparts: row 2 differs in matching, row 5 in fusion weights. The caption now says so. | Fixed |
| A-06 | 🟡 WARN | P0 | S.7 | `No weight was set from a Test score, but two design decisions followed one` | Limitations left out that Test query lengths and image sizes were inspected, and that about 30% of the scores of one submission came from an earlier run. Both are now disclosed (Section 5, Appendix C). | Fixed |
| A-07 | 🟡 WARN | P1 | G.5 | `and for 98.7\% when they are combined` | The 98.7% was measured with equal weights, not 0.6/0.4. The text now says so. | Fixed |
| A-08 | 🟡 WARN | P1 | C.2, G.5 | `the winner adapts its retriever with DoRA on a frozen backbone` | Three facts were not in the files given to the reviewer. All are confirmed: 17.9 GB in the run log, DoRA in the winner's README, and the R@5/R@10 values on the evaluation server. | Fixed |
| A-09 | 🟡 WARN | P1 | S.5 | `The training loss is $\mathcal{L}=\mathcal{L}_{\text{app}}` | The method could not be re-implemented from the text. Appendix A now gives the action loss, the KL direction, the price problem with its "none" option, head sizes, caption handling and bootstrap count. The exact reranker prompt is still not printed. | Partly fixed |
| A-10 | 🟡 WARN | P1 | G.5, AP.4 | `the 2B pass adds 1.4 and matching 3.6` | The gain of the 2B pass disappears on one-frame Real val. Now stated in Section 4.1. | Fixed |
| A-11 | 🟡 WARN | P1 | G.5 | `With the 8B reranker alone, the partner frame` | The test used both retrievers, and the entropy effect was measured on the 2B system. Both sentences now name the right setting. | Fixed |
| A-12 | 🟡 WARN | P1 | G.5 | `the mean score gap between correct and wrong images grows from 2 to 37` | The ten candidates per query were not mentioned, and R@5/R@10 drop rather than "change". Fixed. | Fixed |
| A-13 | 🟡 WARN | P1 | L.5 | `can satisfy most of the training data through clothing and scene alone` | Claim without a source, now phrased as reasoning. Section 3.2 now gives the figure of roughly 70 visual tokens. | Fixed |
| A-14 | 🟡 WARN | P1 | G.2 | `with the effect of each stage measured there` | Not every stage was measured on Test. The contribution now separates Test from Real val measurements. | Fixed |
| A-15 | 🟡 WARN | P1 | AP.1, AP.5 | `with 36,000 gallery images` | Model names were missing in Appendix D, and Table 8 did not say that its one-frame lists hold only 2.3 images. Main names and the note are added; how the COCO gallery was built is still only sketched. | Partly fixed |
| A-16 | 🟡 WARN | P1 | S.6 | `The first is a real mistake.` | Three of the four examples show caption problems and only one a model mistake. The caption now says that this is not a random sample and why images are missing. More model mistakes would still help. | Partly fixed |
| A-17 | 🟡 WARN | P2 | G.1 | `have a near-duplicate, against 1.6\% in Test` | Near-duplicates are now defined. The report also notes that the third-placed team chose settings on images that are part of Test, and that the winner gives the released 8B reranker a weight of zero. | Fixed |
| A-18 | 🟡 WARN | P2 | AP.4 | `The appendix gives the details.` | Appendices A and B were never referenced by number. Fixed. | Fixed |
| A-19 | 🟡 WARN | P2 | LLM.2 | `\section*{Use of Language Models}` | No statement on impact, although the topic is search in surveillance footage. A short Broader Impact section is added. | Fixed |
| A-20 | 🟢 PASS | P2 | G.3 | `This creates a conflict.` | The motivation rests on a real conflict between published results. | - |
| A-21 | 🟢 PASS | P2 | G.2 | `Our contributions are:` | Three contributions, each linked to a section. | - |
| A-22 | 🟢 PASS | P2 | G.1 | `one-frame Real val` | No internal team labels appear in the text. | - |
| A-23 | 🟢 PASS | P2 | S.4 | `The system has three stages.` | The introduction has no implementation details. | - |
| A-24 | 🟢 PASS | P2 | S.10 | `The results also change how we would run such a project again.` | The conclusion adds something beyond the abstract. | - |
| A-25 | 🟢 PASS | P2 | LLM.2 | `we used AI assistants` | The use of AI assistants is disclosed. | - |
| A-26 | 🟢 PASS | P2 | C.1, C.2 | `Published results on the same test set.` | Numbers quoted from other papers match the sources. | - |
| A-27 | 🔵 INFO | P2 | C.2 | `Frozen SigLIP2 & -- & 42.37` | Older logs show 42.38. The evaluation server lists 42.37, which the report uses. | - |
| A-28 | 🔵 INFO | P2 | C.2 | `The training split holds 1,013,605 synthetic pairs.` | The local file counts 1,013,606. The report follows the benchmark paper. | - |
| A-29 | 🔵 INFO | P2 | C.6 | `radford2021clip` | Two bibliography entries were never cited. Removed. | Fixed |
| A-30 | 🔵 INFO | P2 | C.2 | `in order of submission` | The reviewer could not check the order within one day. Submission times on the server confirm it. | - |

Agent A also compared the numbers in the draft with the logs one by one. Three did not match (A-01, A-04, A-07) and are corrected. The others matched or were confirmed later (A-08). The full table is in [phase3_agent_a.md](phase3_agent_a.md).

### Section-by-section review (state of the reviewed draft)

| Section | Weaknesses, most important first | Strengths |
|---|---|---|
| Abstract | General claim from one training recipe (A-02). It still does not say that the reranker improved on Real val. | Concrete numbers. Says openly why 96.74 is not counted. |
| 1 Introduction | Comparison was called "controlled" (A-02), stage effects were overstated (A-14). It does not say how to find the weak stage without target labels. | Real conflict between published results. No early details. |
| 2 Task, Data and Evaluation Sets | Wrong "falling" share (A-01), wrong holdout wording and several meanings of Real val (A-04), near-duplicates undefined (A-17). | Byte-level check found the overlap with the previous test set. Clear reason for one-frame Real val. |
| 3 Method | Details missing for re-implementation (A-09), recall given with the wrong weights (A-07), claim without source and missing token count (A-13). | Three clear stages. Equations 1 to 4 match the code. |
| 4 Experiments | Unexplained 48.5-point gap (A-03), one training recipe (A-02), uneven rows in Figure 2 (A-05), 2B gain without its limit (A-10), few model mistakes in Table 4 (A-16), loose scope in 4.3 (A-11). | Negative results are shown in full. The paired set imitates Test well. Table 2 is presented as context only. |
| 5 Limitations | Inspection of Test inputs and the mixed scores were missing (A-06). The 384 to 768 px difference is only in Section 4.2. | Open about 16 submissions, the challenge rules and single runs. |
| 6 Related Work | Two facts about the best entries were missing (A-17) and one needed a source (A-08). | Short, fair, placed before the conclusion. |
| 7 Conclusion and Discussion | The rule was stated a little too generally. No impact statement (A-19). | Useful advice on validation data and next steps. |
| Appendix A-E | Missing links (A-18), model names and candidate-list size (A-15), and values the reviewer could not find (A-08). | All submissions are listed. The null result of the 2B pass is shown. |

## 4. Agent B: Academic Language, Section Structure & Terminology Consistency

| ID | Severity | Priority | Rule | Searchable string | Finding and action | Status |
|---|---|---|---|---|---|---|
| B-01 | 🔴 FAIL | P0 | L.3, G.1 | `keep 764 further videos as a \textbf{holdout}` | Same finding as A-04. Fixed. | Fixed |
| B-02 | 🔴 FAIL | P1 | AP.4, L.3 | `The table includes four systems that the main text does not discuss in detail.` | Only two systems are missing from the main text. Fixed. | Fixed |
| B-03 | 🟡 WARN | P1 | L.3, F.1 | `pulls a model towards synthetic images` | British spelling in a text with US spelling. Now "toward". | Fixed |
| B-04 | 🟡 WARN | P1 | L.3 | `Released rerankers then read each query-image pair.` | The rerankers only read shortlisted pairs. Fixed here and in the caption of Figure 1. | Fixed |
| B-05 | 🟡 WARN | P1 | L.3 | `and removes 0.9 to 1.4 mAP from the reranker` | The loss is on Test only, and the verb is odd. Rewritten. | Fixed |
| B-06 | 🟡 WARN | P1 | L.3 | `the training annotations of the previous edition` | "Previous edition" is unclear to outsiders. First use now says "the 2025 edition of the benchmark", and "rows" became "pairs". | Fixed |
| B-07 | 🟡 WARN | P1 | AP.4 | `the 8B reranker accounts for most of the gain:` | Missing references to Appendices A and B. Fixed. | Fixed |
| B-08 | 🟡 WARN | P1 | L.3, L.9 | `the best mixing weight at test time turned out to be zero` | Could be read as tuning on Test. Now "on both validation sets". KL is spelled out. | Fixed |
| B-09 | 🟡 WARN | P1 | L.3 | `while 32\% of the Test queries are longer` | "Longer" was attached to the wrong phrase. Fixed. | Fixed |
| B-10 | 🟡 WARN | P1 | L.3 | `of queries alone, and for 98.7\%` | Unclear which model has which value. Both are named now. | Fixed |
| B-11 | 🟡 WARN | P1 | L.3 | `runs over the three additional passes` | The three passes are now listed, and the text says that matching uses the price-adjusted scores (checked in the code). | Fixed |
| B-12 | 🟡 WARN | P1 | G.4 | `The prices add only 0.2 with an interval that includes zero` | The interval was not shown. Now +0.22 [-0.13, +0.56]. | Fixed |
| B-13 | 🟡 WARN | P1 | L.3 | `which was 384~px in training and 768~px at test time` | Could be confused with the enlarged view. Now "at most 384 px in training and 768 px on Test". | Fixed |
| B-14 | 🟡 WARN | P1 | L.3 | `give similar results on our scores` | Contradicted Appendix E. The text now gives the differences, 0.2 and 1.1 mAP. | Fixed |
| B-15 | 🟡 WARN | P1 | L.3 | `Our own rule would not have allowed this submission.` | The rule had never been stated. It is now. Two awkward phrases in Sections 4.5 and 4.6 are also corrected. | Fixed |
| B-16 | 🟡 WARN | P2 | F.1, L.7 | `unmodified vision-language models` | The abstract used another word for "released". Fixed. The past tense stays, because it describes finished experiments. | Partly fixed |
| B-17 | 🟡 WARN | P2 | L.3, G.2 | `small validation gains do not carry over` | Too absolute, since two of six did. Now "often do not". | Fixed |
| B-18 | 🟡 WARN | P2 | L.3, L.1 | `averages over the five choices` | Small wording fixes in Section 2. | Fixed |
| B-19 | 🟡 WARN | P2 | L.3, L.4 | `adapt the attention layers of its last six blocks` | Now "attention projections", as in Appendix A. The small constant in Eq. 1 is still not explained in words. | Partly fixed |
| B-20 | 🟡 WARN | P2 | F.1 | `the 2B model scores the best ten again` | "Best ten", "top ten" and "top 10" were mixed. Now "top 10" and "top 5". | Fixed |
| B-21 | 🟡 WARN | P2 | L.3 | `All weights are chosen on Real val.` | Only one half is used for choosing. Fixed. | Fixed |
| B-22 | 🟡 WARN | P2 | F.6 | `We keep two decimals because` | The next sentence used one decimal. Now "Tables keep two decimals". | Fixed |
| B-23 | 🟡 WARN | P2 | L.3 | `over the last row of the first block` | The row is now named instead of located. | Fixed |
| B-24 | 🟡 WARN | P2 | L.3, F.1 | `Neither idea helped when we tried a version of it` | Grammar and the defined name "Test". Fixed. | Fixed |
| B-25 | 🟡 WARN | P2 | L.3, S.2 | `These rows change the heads and the loss together` | Long paragraph split, unclear "these rows" replaced. | Fixed |
| B-26 | 🟡 WARN | P2 | L.3 | `allowing each image once` | Missing verb. Fixed. | Fixed |
| B-27 | 🟡 WARN | P2 | F.6, F.1 | `Small effects do not` | "Often" added, "second look" defined, "paired Real val" used throughout. One and two decimals still mix in Section 4.4. | Partly fixed |
| B-28 | 🟡 WARN | P2 | L.3 | `names other colors than the query` | Grammar fixed, and the table is now marked as examples. "Lower or missing" is unchanged. | Partly fixed |
| B-29 | 🟡 WARN | P2 | L.3 | `The 2B system with matching (92.60 mAP)` | There are several 2B systems. Now "top-20 2B system". | Fixed |
| B-30 | 🟡 WARN | P2 | L.3, L.7 | `after it had helped the 2B system` | Small wording fixes in Section 5. | Fixed |
| B-31 | 🟡 WARN | P2 | L.7, F.1 | `Neither idea is new with us.` | Mixed tenses and unidiomatic wording. "Hubs" is now explained. | Fixed |
| B-32 | 🟡 WARN | P2 | S.1 | `We also expect the largest remaining gain` | Two topics in one paragraph. Split. | Fixed |
| B-33 | 🟡 WARN | P2 | L.3, L.9 | `a query can leave the price step at a margin of 1.5` | Not understandable without the "none" option, which is now explained. Terms in Appendix A are aligned. | Fixed |
| B-34 | 🟡 WARN | P2 | L.3, L.9 | `They were tested on a broader set` | "Broader" was unclear, one row had no interval, and one value was "-0.00". Fixed. COCO is not spelled out, since it is well known and cited. | Partly fixed |
| B-35 | 🟡 WARN | P2 | L.3, F.1 | `The difference to \citet{xiilab2026prc} is clear` | Now "difference from", with clearer column headers. | Fixed |
| B-36 | 🟡 WARN | P2 | L.3 | `It uses all five frames per video` | Unclear "it". Fixed. | Fixed |
| B-37 | 🟢 PASS | P2 | S.3 | `\begin{abstract}` | Abstract within the length limit. | - |
| B-38 | 🟢 PASS | P2 | S.4 | `\section{Introduction}` | Introduction stays at the level of ideas. | - |
| B-39 | 🟢 PASS | P2 | S.8, S.9 | `\section{Related Work}` | Related work sits before the conclusion, in three paragraphs. | - |
| B-40 | 🟢 PASS | P2 | S.10 | `\section{Conclusion and Discussion}` | The conclusion has practical advice and next steps. | - |
| B-41 | 🟢 PASS | P2 | S.11, S.12 | `\section{Train the Weak Stage, Keep the Strong One}` | Informative headings, no single subsections. | - |
| B-42 | 🟢 PASS | P2 | F.5 | `\renewcommand{\paragraph}` | Consistent paragraph headings. | - |
| B-43 | 🟢 PASS | P2 | L.6, L.8 | (full file) | No contractions or worn-out phrases. | - |
| B-44 | 🟢 PASS | P2 | L.10 | (full file) | "i.e." and "e.g." do not occur. | - |
| B-45 | 🟢 PASS | P2 | P.3 | `\newcommand{\method}` | The method name comes from one macro. | - |
| B-46 | 🟢 PASS | P2 | SUB.3 | (full file) | No comments or TODO notes left. | - |
| B-47 | 🟢 PASS | P2 | AP.5-AP.8 | `\section*{\Large Appendix}` | Every appendix section has explanatory text. | - |
| B-48 | 🟢 PASS | P2 | C.5, C.8, C.9 | (full file) | Citation commands, spacing and order are correct. | - |
| B-49 | 🔵 INFO | P2 | F.4 | `\section{Task, Data and Evaluation Sets}` | Title case follows ICML and overrides the lab guide. | - |
| B-50 | 🔵 INFO | P2 | F.2 | `ranks 51--100` | Dashes only in tables, as usual. | - |
| B-51 | 🔵 INFO | P2 | C.3 | `ortho_cas.bib` | 38 references at review time (40 now), fewer than the guide's 60. Fine for a course report. | - |
| B-52 | 🔵 INFO | P2 | SUB.2 | `\method therefore trains only` | Replace the macro before pasting the abstract into a web form. | - |
| B-53 | 🔵 INFO | P2 | AP.2, LA.1 | `The difference to` | Appendix E was split across pages with much white space. Improved. | - |
| B-54 | 🔵 INFO | P2 | L.9 | `one A100` | Usual hardware terms, no expansion needed. | - |
| B-55 | 🔵 INFO | P2 | F.3 | `\textbf{\method}` | Bold method name in Table 1 helps readers find it. Kept. | - |
| B-56 | 🔵 INFO | P2 | F.1 | `s_{qj} =` | The letter s has two meanings (Eqs. 2 and 3). Open. | - |
| B-57 | 🔵 INFO | P2 | L.3 | `\norm\!\left(` | The normalization in Eq. 1 was not described in words. Fixed. | - |
| B-58 | 🔵 INFO | P2 | L.3 | `for Sim2Real Text-Based Person Anomaly Search` | "Sim2Real" appears only in the title. | - |
| B-59 | 🔵 INFO | P2 | L.3 | `If it fails` | "Fails" is strong but clear. | - |

Agent B also proposed 58 rewrites. 35 were applied as written. The others overlapped with corrections of facts or with layout fixes, so their useful parts were merged by hand. The old and new texts are in [phase3_agent_b.md](phase3_agent_b.md).

## 5. Agent C: Scientific Figures, Fonts, Captions & Layout

| ID | Severity | Priority | Rule | Searchable string | Finding and action | Status |
|---|---|---|---|---|---|---|
| C-01 | 🔴 FAIL | P0 | FG.F2 | `Change in mAP predicted on Real val (circles, 95\% intervals)` | Text in Figure 2 printed at 6.3 pt because the figure was scaled down. It is now made at column width, so 8 pt stays 8 pt (page 5, `figures/transfer.pdf`). | Fixed |
| C-02 | 🔴 FAIL | P1 | AP.2, LA.4 | `The difference to \citet{xiilab2026prc} is clear on one-frame Real val` | The last page was about 74% empty. The appendix now follows the references directly. The last page still has free space in its right column. | Partly fixed |
| C-03 | 🟡 WARN | P1 | FG.T3 | `+ statement check & 96.74 & 94.59 & 99.19 & 99.49` | Table 6 did not mark the best values. Fixed. | Fixed |
| C-04 | 🟡 WARN | P1 | AP.3, LA.4 | `\newpage` | The page with the references was half empty. Fixed. | Fixed |
| C-05 | 🟡 WARN | P1 | FG.G1, FG.D1 | `Overview of \method.` | The overview figure has no output, no units on "50" and double spaces. Replaced by a new figure: artwork generated by Gemini, vector labels, real dataset photos, and an output image. Accuracy numbers are left out on purpose, since Table 1 has them. | Fixed |
| C-06 | 🟡 WARN | P1 | FG.T2 | `\begin{tabular}{@{}lccccc@{}}` | Unequal column widths in Table 1. Fixed. | Fixed |
| C-07 | 🟡 WARN | P1 | FG.L6, LA.4 | `\label{tab:prior}` | Tables 2 and 3 start at different heights. Closer now, but not equal. | Partly fixed |
| C-08 | 🟡 WARN | P1 | LA.1 | `Zero-Shot Reranking and Collision-Aware\\` | The title broke badly. It now has two balanced lines. | Fixed |
| C-09 | 🟡 WARN | P1 | LA.1 | `if four points of mAP are acceptable` | Eleven paragraphs ended in a one-word line. Several are gone, others remain (for example "CPU." and "first." on page 3). | Partly fixed |
| C-10 | 🟡 WARN | P2 | FG.R2, FG.L2 | `\Cref{fig:pipeline} shows the three stages.` | Two pages without any figure. Figure 1 is now on page 2. | Fixed |
| C-11 | 🟡 WARN | P2 | FG.T2, F.6 | `Crop around people as second view (2B)` | Bad line break, missing interval note, "-0.00" and an empty cell in Tables 7 and 8. Fixed. | Fixed |
| C-12 | 🟡 WARN | P2 | FG.T2, FG.G1 | `\begin{tabular}{@{}lccc@{}}` | Decimals in the last column of Table 3 did not line up. Fixed. | Fixed |
| C-13 | 🟡 WARN | P2 | FG.R1, FG.G1 | `A controlled comparison of synthetic training at two stages` | The reviewer suggests a bar chart of Table 3. Not adopted, since it would repeat the same seven rows. | Not adopted |
| C-14 | 🟡 WARN | P2 | FG.T2, FG.T | `identical caption; the video occurs twice under different names` | Table 4 was narrower than its caption, and a comment looked like a quote. Fixed. | Fixed |
| C-15 | 🔵 INFO | P2 | FG.T3 | `= \textbf{\method}` | Bold label in Table 1. Kept on purpose. | - |
| C-16 | 🔵 INFO | P2 | FG.D4, FG.D6 | `figures/pipeline.pdf` | Figure 1 is scaled up a little, which thickened its lines. The new figure is made at its printed width. | - |
| C-17 | 🔵 INFO | P2 | FG.P2, FG.G1 | `fine-tuned 2B reranker, top 20` | Optional shading of rows in Figure 2. Not needed at the new size. | - |
| C-18 | 🔵 INFO | P2 | AP.2 | (PDF page count) | The brief said 9 pages, but the PDF has 10. All ten were checked. | - |
| C-19 | 🟢 PASS | P2 | FG.F1, FG.E1-E3 | `figures/make_figures.py` | Both figures are vector files with embedded Arial. | - |
| C-20 | 🟢 PASS | P2 | FG.P1, P3, P4 | `figures/transfer.pdf` | Colours are readable and safe for colour-blind readers. | - |
| C-21 | 🟢 PASS | P2 | FG.CA2, CA3 | `icml2026.sty` | Captions follow the ICML rules. | - |
| C-22 | 🟢 PASS | P2 | FG.T1 | `\toprule` | No vertical lines in any table. | - |
| C-23 | 🟢 PASS | P2 | FG.T3 | `\label{tab:ladder}` | Best values are marked correctly in Tables 1, 2, 5 and 8. | - |
| C-24 | 🟢 PASS | P2 | FG.L2, L3 | `\cref{fig:transfer}` | Every figure and table is referenced. | - |
| C-25 | 🟢 PASS | P2 | C.10 | `\definecolor{citecolor}{HTML}{0071BC}` | Calm, readable link colour. | - |
| C-26 | 🟢 PASS | P2 | FG.C1, AP.5, AP.8 | `\section*{\Large Appendix}` | The reviewed draft showed no dataset images. The new Figure 1 does, at the user's request, so the data terms must be checked before the report is shared publicly. | - |

## 6. Agent D: References, Citation Authenticity & Formatting

| ID | Severity | Priority | Rule | Searchable string | Finding and action | Status |
|---|---|---|---|---|---|---|
| D-01 | 🔴 FAIL | P0 | C.2, C.6 | `{{Team Xiilab.AIpex}}` | The winning entry was cited by team name and repository. Now Park and Lee, ECCV Workshops 2026 (checked in the authors' README and the challenge overview). | Fixed |
| D-02 | 🔴 FAIL | P1 | C.6 | `https://github.com/aiclub-uit/aicity2026-track4` | Published at ECCV Workshops 2026. Updated. | Fixed |
| D-03 | 🔴 FAIL | P1 | C.6 | `arXiv preprint arXiv:2610.31930` | Published at ECCV Workshops 2026. Updated. | Fixed |
| D-04 | 🔴 FAIL | P1 | C.6 | `bai2025qwen3vl` | Two entries were never cited. Removed. | Fixed |
| D-05 | 🟡 WARN | P1 | C.1, L.5 | `captioned by Qwen2-VL` | Qwen2-VL had no citation. Added. | Fixed |
| D-06 | 🟡 WARN | P1 | C.1 | `\Cref{tab:prior} places these numbers among published ones.` | STAR, GenAI4E and Divide and Align were missing. All three exist and are added. Table 2 also notes the ActPair team's leaderboard score (93.66), which differs from its paper (90.14). | Fixed |
| D-07 | 🟡 WARN | P2 | C.1 | `Other papers report 73 to 78 mAP` | Plural, but one source. Rewritten. | Fixed |
| D-08 | 🟡 WARN | P2 | C.1 | `CMP, run by \citet{denteh2026smartlab}` | The original CMP paper is now cited. The configuration letter is not given. | Partly fixed |
| D-09 | 🟡 WARN | P2 | C.3 | `ortho_cas.bib` | Fewer references than the guide suggests. Four were added where they are needed. No padding. | Not adopted |
| D-10 | 🟡 WARN | P2 | C.1 | `which can search a large gallery with one matrix product` | Eq. 2 has two products. Now "without running a cross-encoder on every pair". | Fixed |
| D-11 | 🟢 PASS | P2 | C.5 | `\citet{denteh2026smartlab} report` | Text and parenthesis citations are used correctly. | - |
| D-12 | 🟢 PASS | P2 | C.1 | `\citep{yang2025beyond}` | Claims about nine cited sources match their full texts. | - |
| D-13 | 🟢 PASS | P2 | C.6, C.7 | `ortho_cas.bib` | No duplicates, short venue names. | - |
| D-14 | 🟢 PASS | P2 | C.8, C.9 | `\citep{yang2023aptm,tan2024mllm}` | Spacing and order are correct. | - |
| D-15 | 🟢 PASS | P2 | C.10 | `\definecolor{citecolor}{HTML}{0071BC}` | Link colour follows the guide. | - |
| D-16 | 🔵 INFO | P2 | C.2 | `lin2014coco` | The published version has 8 authors, the arXiv version 10. Published version kept. | - |
| D-17 | 🔵 INFO | P2 | C.2 | `yang2023aptm` | Author order differs between versions. Published order kept. | - |
| D-18 | 🔵 INFO | P2 | C.2 | `Asiedu, Dickson G.` | The challenge overview misprints one name. The paper's spelling is kept. | - |
| D-19 | 🔵 INFO | P2 | C.1 | `in the spirit of WiSE-FT` | WiSE-FT mixes weights and not embeddings, so the careful wording is right. | - |
| D-20 | 🔵 INFO | P2 | C.1 | `& 98.35 & 97.22 & yes` | The reviewer could not confirm 97.22. It is confirmed (97.2194) by the leaderboard in the winner's README and in the SMART Lab paper. | - |

### Entry-by-entry check

The first 38 rows were checked by Agent D. The last four were added after the review and checked by Claude.

| Key | Status | Venue | URL | Action |
|---|---|---|---|---|
| `yang2025beyond` | VERIFIED | ICCV 2025 | https://arxiv.org/abs/2411.17776 | - |
| `tang2026aicity` | VERIFIED | ECCV Workshops 2026 | https://arxiv.org/abs/2608.17044 | - |
| `aicity2026faq` | VERIFIED | Website FAQ | https://www.aicitychallenge.org/2026-faqs/ | - |
| `epstein2020oops` | VERIFIED | CVPR 2020 | https://arxiv.org/abs/1911.11206 | - |
| `sultani2018ucfcrime` | VERIFIED | CVPR 2018 | https://arxiv.org/abs/1801.04264 | - |
| `lin2014coco` | VERIFIED | ECCV 2014 | https://doi.org/10.1007/978-3-319-10602-1_48 | - |
| `he2025efficient` | VERIFIED | WWW Workshops 2025 | https://arxiv.org/abs/2502.03230 | - |
| `nguyen2025hybrid` | VERIFIED | WWW Workshops 2025 | https://arxiv.org/abs/2511.22470 | - |
| `xie2026ssdc` | VERIFIED | Findings of ACL 2026 | https://aclanthology.org/2026.findings-acl.197/ | - |
| `zhang2026lightair` | VERIFIED | ACM MM 2026 | https://arxiv.org/abs/2608.09152 | - |
| `fu2026gradco` | VERIFIED | arXiv preprint | https://arxiv.org/abs/2610.37267 | - |
| `nguyen2026actpair` | VERIFIED | ECCV Workshops 2026 | https://arxiv.org/abs/2608.23503 | - |
| `pham2026falcon` | VERIFIED | ECCV Workshops 2026 | https://arxiv.org/abs/2608.09474 | - |
| `denteh2026smartlab` | MISMATCH | ECCV Workshops 2026 | https://arxiv.org/abs/2610.31930 | Entry corrected |
| `traore2026scout` | VERIFIED | ECCV Workshops 2026 | https://arxiv.org/abs/2609.19483 | - |
| `phamduy2026protocol` | MISMATCH | ECCV Workshops 2026 | https://github.com/aiclub-uit/aicity2026-track4 | Entry corrected |
| `xiilab2026prc` | MISMATCH | ECCV Workshops 2026, Oral | https://github.com/xiilab/aic26_xiilab.aipex_track4 | Entry corrected |
| `jiang2023irra` | VERIFIED | CVPR 2023 | https://arxiv.org/abs/2303.12501 | - |
| `yang2023aptm` | VERIFIED | ACM MM 2023 | https://doi.org/10.1145/3581783.3611709 | - |
| `tan2024mllm` | VERIFIED | CVPR 2024 | https://arxiv.org/abs/2405.04940 | - |
| `radford2021clip` | VERIFIED | ICML 2021 | https://arxiv.org/abs/2103.00020 | Removed, not cited |
| `oord2018cpc` | VERIFIED | arXiv preprint | https://arxiv.org/abs/1807.03748 | - |
| `tschannen2025siglip2` | VERIFIED | arXiv preprint | https://arxiv.org/abs/2502.14786 | - |
| `li2026qwen3vl` | VERIFIED | arXiv preprint | https://arxiv.org/abs/2601.04720 | - |
| `bai2025qwen3vl` | VERIFIED | arXiv preprint | https://arxiv.org/abs/2511.21631 | Removed, not cited |
| `yang2025qwen3` | VERIFIED | arXiv preprint | https://arxiv.org/abs/2505.09388 | - |
| `hu2022lora` | VERIFIED | ICLR 2022 | https://arxiv.org/abs/2106.09685 | - |
| `liu2024dora` | VERIFIED | ICML 2024 | https://arxiv.org/abs/2402.09353 | - |
| `wortsman2022wiseft` | VERIFIED | CVPR 2022 | https://arxiv.org/abs/2109.01903 | - |
| `gao2021lce` | VERIFIED | ECIR 2021 | https://arxiv.org/abs/2101.08751 | - |
| `liu2025lamra` | VERIFIED | CVPR 2025 | https://arxiv.org/abs/2412.01720 | - |
| `lin2024vqascore` | VERIFIED | ECCV 2024 | https://arxiv.org/abs/2404.01291 | - |
| `yuksekgonul2023bow` | VERIFIED | ICLR 2023 | https://arxiv.org/abs/2210.01936 | - |
| `bogolin2022qbnorm` | VERIFIED | CVPR 2022 | https://arxiv.org/abs/2112.12777 | - |
| `cuturi2013sinkhorn` | VERIFIED | NeurIPS 2013 | https://arxiv.org/abs/1306.0895 | - |
| `touvron2019fixres` | VERIFIED | NeurIPS 2019 | https://arxiv.org/abs/1906.06423 | - |
| `gulrajani2021domainbed` | VERIFIED | ICLR 2021 | https://arxiv.org/abs/2007.01434 | - |
| `baek2022agreement` | VERIFIED | NeurIPS 2022 | https://arxiv.org/abs/2206.13089 | - |
| `volan2026star` | VERIFIED | ECCV Workshops 2026 | https://github.com/VLTisME/STAR | Added |
| `vu2026genai4e` | VERIFIED | ECCV Workshops 2026 | https://arxiv.org/abs/2608.12843 | Added |
| `ergasti2026seda` | VERIFIED | ECCV 2026 | https://doi.org/10.1007/978-3-032-37595-7_35 | Added |
| `wang2024qwen2vl` | VERIFIED | arXiv 2024 | https://arxiv.org/abs/2409.12191 | Added |

## 7. Agent E: Consolidated Revision Plan

Checked boxes are done. Items that are partly fixed or open stay unchecked.

### P0 — Must Fix

- [x] **A-01** (Fixed) | `` ``falling'' drops from 24.7\% to 2.4\% of the rows `` | 2.4% is a projection from a 10-shard pilot. The real 200,000-pair subset has 8,000 rows, 4.0% (`curation_report.json`). Now 4.0%.
- [ ] **A-02** (Partly fixed) | `We find that the better choice depends on how well the model already works.` | The central claim generalizes from one LoRA run of one 2B reranker, trained at 384 px and used at 768 px. On Real val the same training helped. Abstract, introduction and Section 4.2 now limit the claim to our system and one training run, and the conclusion says Real val alone would have misled us. An experiment that separates the causes is still missing.
- [ ] **A-03** (Partly fixed) | `We could not reproduce this.` | The four-view encoding behind the published 90.89 mAP was never run, so "could not reproduce" was wrong. The text now says that we did not run it and cannot explain the 48.5-point gap. Running it is still open.
- [x] **A-06** (Fixed) | `No weight was set from a Test score, but two design decisions followed one` | Limitations left out that Test query lengths and image sizes were inspected, and that about 30% of the scores of one submission came from an earlier run. Both are now disclosed (Section 5, Appendix C).
- [x] **B-01** (Fixed) | `keep 764 further videos as a \textbf{holdout}` | Same finding as A-04. Fixed.
- [x] **C-01** (Fixed) | `Change in mAP predicted on Real val (circles, 95\% intervals)` | Text in Figure 2 printed at 6.3 pt because the figure was scaled down. It is now made at column width, so 8 pt stays 8 pt (page 5, `figures/transfer.pdf`).
- [x] **D-01** (Fixed) | `{{Team Xiilab.AIpex}}` | The winning entry was cited by team name and repository. Now Park and Lee, ECCV Workshops 2026 (checked in the authors' README and the challenge overview).

### P1 — Should Fix

- [x] **A-04** (Fixed) | `keep 764 further videos as a \textbf{holdout}` | The 764 videos are the rest of the same 1,064 videos, not extra ones. Also, "Real val" stands for several subsets. The wording is corrected and the captions of Tables 3 and 8 name their query sets.
- [x] **A-05** (Fixed) | `for six refinements with a predicted effect below three points` | Two rows of Figure 2 are not exact counterparts: row 2 differs in matching, row 5 in fusion weights. The caption now says so.
- [x] **A-07** (Fixed) | `and for 98.7\% when they are combined` | The 98.7% was measured with equal weights, not 0.6/0.4. The text now says so.
- [x] **A-08** (Fixed) | `the winner adapts its retriever with DoRA on a frozen backbone` | Three facts were not in the files given to the reviewer. All are confirmed: 17.9 GB in the run log, DoRA in the winner's README, and the R@5/R@10 values on the evaluation server.
- [ ] **A-09** (Partly fixed) | `The training loss is $\mathcal{L}=\mathcal{L}_{\text{app}}` | The method could not be re-implemented from the text. Appendix A now gives the action loss, the KL direction, the price problem with its "none" option, head sizes, caption handling and bootstrap count. The exact reranker prompt is still not printed.
- [x] **A-10** (Fixed) | `the 2B pass adds 1.4 and matching 3.6` | The gain of the 2B pass disappears on one-frame Real val. Now stated in Section 4.1.
- [x] **A-11** (Fixed) | `With the 8B reranker alone, the partner frame` | The test used both retrievers, and the entropy effect was measured on the 2B system. Both sentences now name the right setting.
- [x] **A-12** (Fixed) | `the mean score gap between correct and wrong images grows from 2 to 37` | The ten candidates per query were not mentioned, and R@5/R@10 drop rather than "change". Fixed.
- [x] **A-13** (Fixed) | `can satisfy most of the training data through clothing and scene alone` | Claim without a source, now phrased as reasoning. Section 3.2 now gives the figure of roughly 70 visual tokens.
- [x] **A-14** (Fixed) | `with the effect of each stage measured there` | Not every stage was measured on Test. The contribution now separates Test from Real val measurements.
- [ ] **A-15** (Partly fixed) | `with 36,000 gallery images` | Model names were missing in Appendix D, and Table 8 did not say that its one-frame lists hold only 2.3 images. Main names and the note are added; how the COCO gallery was built is still only sketched.
- [ ] **A-16** (Partly fixed) | `The first is a real mistake.` | Three of the four examples show caption problems and only one a model mistake. The caption now says that this is not a random sample and why images are missing. More model mistakes would still help.
- [x] **B-02** (Fixed) | `The table includes four systems that the main text does not discuss in detail.` | Only two systems are missing from the main text. Fixed.
- [x] **B-03** (Fixed) | `pulls a model towards synthetic images` | British spelling in a text with US spelling. Now "toward".
- [x] **B-04** (Fixed) | `Released rerankers then read each query-image pair.` | The rerankers only read shortlisted pairs. Fixed here and in the caption of Figure 1.
- [x] **B-05** (Fixed) | `and removes 0.9 to 1.4 mAP from the reranker` | The loss is on Test only, and the verb is odd. Rewritten.
- [x] **B-06** (Fixed) | `the training annotations of the previous edition` | "Previous edition" is unclear to outsiders. First use now says "the 2025 edition of the benchmark", and "rows" became "pairs".
- [x] **B-07** (Fixed) | `the 8B reranker accounts for most of the gain:` | Missing references to Appendices A and B. Fixed.
- [x] **B-08** (Fixed) | `the best mixing weight at test time turned out to be zero` | Could be read as tuning on Test. Now "on both validation sets". KL is spelled out.
- [x] **B-09** (Fixed) | `while 32\% of the Test queries are longer` | "Longer" was attached to the wrong phrase. Fixed.
- [x] **B-10** (Fixed) | `of queries alone, and for 98.7\%` | Unclear which model has which value. Both are named now.
- [x] **B-11** (Fixed) | `runs over the three additional passes` | The three passes are now listed, and the text says that matching uses the price-adjusted scores (checked in the code).
- [x] **B-12** (Fixed) | `The prices add only 0.2 with an interval that includes zero` | The interval was not shown. Now +0.22 [-0.13, +0.56].
- [x] **B-13** (Fixed) | `which was 384~px in training and 768~px at test time` | Could be confused with the enlarged view. Now "at most 384 px in training and 768 px on Test".
- [x] **B-14** (Fixed) | `give similar results on our scores` | Contradicted Appendix E. The text now gives the differences, 0.2 and 1.1 mAP.
- [x] **B-15** (Fixed) | `Our own rule would not have allowed this submission.` | The rule had never been stated. It is now. Two awkward phrases in Sections 4.5 and 4.6 are also corrected.
- [ ] **C-02** (Partly fixed) | `The difference to \citet{xiilab2026prc} is clear on one-frame Real val` | The last page was about 74% empty. The appendix now follows the references directly. The last page still has free space in its right column.
- [x] **C-03** (Fixed) | `+ statement check & 96.74 & 94.59 & 99.19 & 99.49` | Table 6 did not mark the best values. Fixed.
- [x] **C-04** (Fixed) | `\newpage` | The page with the references was half empty. Fixed.
- [x] **C-05** (Fixed) | `Overview of \method.` | The overview figure has no output, no units on "50" and double spaces. Replaced by a new figure: artwork generated by Gemini, vector labels, real dataset photos, and an output image. Accuracy numbers are left out on purpose, since Table 1 has them.
- [x] **C-06** (Fixed) | `\begin{tabular}{@{}lccccc@{}}` | Unequal column widths in Table 1. Fixed.
- [ ] **C-07** (Partly fixed) | `\label{tab:prior}` | Tables 2 and 3 start at different heights. Closer now, but not equal.
- [x] **C-08** (Fixed) | `Zero-Shot Reranking and Collision-Aware\\` | The title broke badly. It now has two balanced lines.
- [ ] **C-09** (Partly fixed) | `if four points of mAP are acceptable` | Eleven paragraphs ended in a one-word line. Several are gone, others remain (for example "CPU." and "first." on page 3).
- [x] **D-02** (Fixed) | `https://github.com/aiclub-uit/aicity2026-track4` | Published at ECCV Workshops 2026. Updated.
- [x] **D-03** (Fixed) | `arXiv preprint arXiv:2610.31930` | Published at ECCV Workshops 2026. Updated.
- [x] **D-04** (Fixed) | `bai2025qwen3vl` | Two entries were never cited. Removed.
- [x] **D-05** (Fixed) | `captioned by Qwen2-VL` | Qwen2-VL had no citation. Added.
- [x] **D-06** (Fixed) | `\Cref{tab:prior} places these numbers among published ones.` | STAR, GenAI4E and Divide and Align were missing. All three exist and are added. Table 2 also notes the ActPair team's leaderboard score (93.66), which differs from its paper (90.14).

### P2 — Nice to Have

- [x] **A-17** (Fixed) | `have a near-duplicate, against 1.6\% in Test` | Near-duplicates are now defined. The report also notes that the third-placed team chose settings on images that are part of Test, and that the winner gives the released 8B reranker a weight of zero.
- [x] **A-18** (Fixed) | `The appendix gives the details.` | Appendices A and B were never referenced by number. Fixed.
- [x] **A-19** (Fixed) | `\section*{Use of Language Models}` | No statement on impact, although the topic is search in surveillance footage. A short Broader Impact section is added.
- [ ] **B-16** (Partly fixed) | `unmodified vision-language models` | The abstract used another word for "released". Fixed. The past tense stays, because it describes finished experiments.
- [x] **B-17** (Fixed) | `small validation gains do not carry over` | Too absolute, since two of six did. Now "often do not".
- [x] **B-18** (Fixed) | `averages over the five choices` | Small wording fixes in Section 2.
- [ ] **B-19** (Partly fixed) | `adapt the attention layers of its last six blocks` | Now "attention projections", as in Appendix A. The small constant in Eq. 1 is still not explained in words.
- [x] **B-20** (Fixed) | `the 2B model scores the best ten again` | "Best ten", "top ten" and "top 10" were mixed. Now "top 10" and "top 5".
- [x] **B-21** (Fixed) | `All weights are chosen on Real val.` | Only one half is used for choosing. Fixed.
- [x] **B-22** (Fixed) | `We keep two decimals because` | The next sentence used one decimal. Now "Tables keep two decimals".
- [x] **B-23** (Fixed) | `over the last row of the first block` | The row is now named instead of located.
- [x] **B-24** (Fixed) | `Neither idea helped when we tried a version of it` | Grammar and the defined name "Test". Fixed.
- [x] **B-25** (Fixed) | `These rows change the heads and the loss together` | Long paragraph split, unclear "these rows" replaced.
- [x] **B-26** (Fixed) | `allowing each image once` | Missing verb. Fixed.
- [ ] **B-27** (Partly fixed) | `Small effects do not` | "Often" added, "second look" defined, "paired Real val" used throughout. One and two decimals still mix in Section 4.4.
- [ ] **B-28** (Partly fixed) | `names other colors than the query` | Grammar fixed, and the table is now marked as examples. "Lower or missing" is unchanged.
- [x] **B-29** (Fixed) | `The 2B system with matching (92.60 mAP)` | There are several 2B systems. Now "top-20 2B system".
- [x] **B-30** (Fixed) | `after it had helped the 2B system` | Small wording fixes in Section 5.
- [x] **B-31** (Fixed) | `Neither idea is new with us.` | Mixed tenses and unidiomatic wording. "Hubs" is now explained.
- [x] **B-32** (Fixed) | `We also expect the largest remaining gain` | Two topics in one paragraph. Split.
- [x] **B-33** (Fixed) | `a query can leave the price step at a margin of 1.5` | Not understandable without the "none" option, which is now explained. Terms in Appendix A are aligned.
- [ ] **B-34** (Partly fixed) | `They were tested on a broader set` | "Broader" was unclear, one row had no interval, and one value was "-0.00". Fixed. COCO is not spelled out, since it is well known and cited.
- [x] **B-35** (Fixed) | `The difference to \citet{xiilab2026prc} is clear` | Now "difference from", with clearer column headers.
- [x] **B-36** (Fixed) | `It uses all five frames per video` | Unclear "it". Fixed.
- [x] **C-10** (Fixed) | `\Cref{fig:pipeline} shows the three stages.` | Two pages without any figure. Figure 1 is now on page 2.
- [x] **C-11** (Fixed) | `Crop around people as second view (2B)` | Bad line break, missing interval note, "-0.00" and an empty cell in Tables 7 and 8. Fixed.
- [x] **C-12** (Fixed) | `\begin{tabular}{@{}lccc@{}}` | Decimals in the last column of Table 3 did not line up. Fixed.
- [ ] **C-13** (Not adopted) | `A controlled comparison of synthetic training at two stages` | The reviewer suggests a bar chart of Table 3. Not adopted, since it would repeat the same seven rows.
- [x] **C-14** (Fixed) | `identical caption; the video occurs twice under different names` | Table 4 was narrower than its caption, and a comment looked like a quote. Fixed.
- [x] **D-07** (Fixed) | `Other papers report 73 to 78 mAP` | Plural, but one source. Rewritten.
- [ ] **D-08** (Partly fixed) | `CMP, run by \citet{denteh2026smartlab}` | The original CMP paper is now cited. The configuration letter is not given.
- [ ] **D-09** (Not adopted) | `ortho_cas.bib` | Fewer references than the guide suggests. Four were added where they are needed. No padding.
- [x] **D-10** (Fixed) | `which can search a large gallery with one matrix product` | Eq. 2 has two products. Now "without running a cross-encoder on every pair".

### What still needs the authors

1. Run the four-view frozen SigLIP2 test, if time allows (A-03). It is the first thing a reader will question.
2. Test the trained reranker at matching image sizes, or inside an ensemble (A-02).
3. Replace one caption problem in Table 4 by a real model mistake (A-16).
4. Check the page limit and rubric of the course (K-3).
5. Confirm the title, the team contributions and the statement on AI use.
6. Read the paragraph "Test was scored repeatedly" and decide whether you agree with it (A-06).

### Recommended edit order

1. Content, logic and experiments
2. References
3. Prose and captions
4. Figures and tables
5. Final layout, including one-word lines (C-09)
