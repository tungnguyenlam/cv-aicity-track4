# Writing Review (Round 2): ORTHO-CAS (v1.4)

- **Source:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.tex` (603 lines)
- **PDF:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.pdf` (11 pages, ICML 2026 template; all 11 pages inspected, plus pages 2 and 6 at high resolution)
- **Reference guide:** `/Volumes/HP_P900/Users/tungnguyen/.claude/skills/academic-paper-review/references/sources/writing-guide/README.md`
- **Audience assumed:** University computer vision instructor and classmates who know computer vision but not this benchmark
- **Independence note:** All scores, section grades, and primary observations were fixed before reading `writing_score_round1.md`.

---

## Overall Score: **7 / 10** *(mean of the eight subscores: 7.25 / 10)*

*(Anchors: 5 = typical student report, 7 = solid workshop paper, 9 = strong top-conference paper.)*

This is an unusually clear, restrained, and honest course report. It avoids hype, em-dashes, contractions, bloated related work, and hidden caveats; every key disclosure is present and easy to find; and it maintains a concrete narrative tension from abstract to conclusion. It sits solidly at workshop level rather than top-conference level because of three main issues: (1) small precision and completeness gaps force a first-time reader to pause and reread (an imprecise mAP definition, unexplained `holdout` and `2,640`-query subset sizes, `Sim2Real` undefined in the body, missing `second look` captioning model name, and a misleading Stage 2 arrow in Figure 1); (2) the prose carries a noticeably flattened, short-sentence cadence across long stretches; and (3) a few captions, table splits, and page breaks leave avoidable friction (`Table 4`, `Table 7`, `Figure 2`, page 1 to 2 split bullet, and several 1-to-2-word widow lines).

---

## 1. First-Time Reader Notes (Reading Start to Finish)

Places where I paused, reread, encountered an unexplained term, saw an unclear paragraph focus, or heard a mechanical cadence:

- **Title and running header:** `Sim2Real` appears in the title and on every running header, yet is never defined or used anywhere in the abstract or body.
- **Page 1 notice / footer:** The ICML notice reads `Report v1.4, Dec 29, 2026.` immediately above `Preprint. December 29, 2026.` (minor template redundancy).
- **Abstract:** `"Training improves the retriever... by more than 30 points... Training on the same data costs the reranker... about one point."` omits that the reranker drop is specifically on Test (on Real val it actually *improves*), and compresses a 60,000-query subset into `"the same data"`.
- **Page 1 to Page 2 break (PDF layout):** The second contribution bullet splits mid-sentence at the bottom of page 1 column 2, pushing the rest of bullet 2 and all of bullet 3 onto page 2 underneath Figure 1.
- **Figure 1 (`ortho_cas.pdf`, page 2 high-res):** Stage 2 draws an arrow from `original` only to `8B` and from `enlarged` only to `2B`, visually contradicting Section 3.2 (where both `8B` and `2B` score the enlarged view, and `2B` also scores the original view). In Stage 3, `"each bar is a query"` is slightly awkward for the three stacked rounded boxes containing thumbnail lines.
- **Section 2, `Task`:** `"which for a single correct image is the average of one divided by its rank"` is imprecise (it does not say averaged across *queries* or `0` outside the top ten). The paragraph also strings together seven short, uniform declarative sentences ending abruptly with `"The remaining images are distractors."`
- **Section 2, `Training data`:** `"the annotations of the 2025 edition of the benchmark"` lacks a local citation to `yang2025beyond` (though cited in the paragraph above). It also does not link the `99.2%` counterfactual coverage to the `0.75` similarity threshold mentioned only in Appendix A.
- **Section 2, `Validation data` / Table 1:** `holdout` shows `764` queries and `1,064` images without explaining why the gallery has 1,064 images instead of 764 or 5,320 (or which frame position is selected). In paragraph 4, `"report results on the other videos, the reported half"` is momentarily ambiguous against `"The other 764 videos"` two sentences later (it means the other 150 of the first 300 videos).
- **Section 3.1, `Training loss`:** `"During training, we average Equation (2) with the similarity of the released model, an idea inspired by the weight averaging of WiSE-FT"` omits the mixing weight used during training (Appendix A omits it too). Also cites `oord2018cpc` for a *symmetric* contrastive loss.
- **Section 3.1, `Text input`:** `"Without any training, these two changes together add 2.0 mAP on Real val and 4.6 on Synthetic val."` leaves ambiguous whether this was measured on the released model or after training without retraining.
- **Section 3.1, `Second retriever`:** Specifies `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)` for the shortlist, then quotes recall (`98.7%`) for an *equal-weight* sum. Ends with a two-word widow line (`finds 98.7%.`, PDF page 3).
- **Section 3.2, `Reranking`:** `"the best ten"` and `"the top ten images"` do not state whether those ten are selected by the 8B reranker alone or by an 8B-plus-shortlist fusion. `"about half of the gallery as only about 70 visual tokens"` repeats `"about"` in six words.
- **Section 3.3, `Assignment`:** `"It gives every query one image, uses no image twice, and minimizes the total cost."` contradicts the very next paragraph (which introduces a collision fallback allowing reuse) and uses the paper's only regular three-item Oxford comma. More importantly, the fallback cost `\Delta_0(1 - \hat{H}_q)` drops to `0` for the least certain query (`\hat{H}_q = 1`), appearing inverted relative to the preceding intuition (see Section 6 below).
- **Section 4, precision note:** States `"differences with one, or with two if they are below one point"`, yet Tables 4, 7, and 10 show all differences to two decimals, and Appendix C prose writes `+0.95`, `+1.45` (two decimals above one point).
- **Page 5 (PDF layout):** Section 4.1's final five lines wrap onto page 5 beneath Table 4, right before Section 4.2 begins.
- **Section 4.2 / Table 4:** Table 4 footnote `†` (text-input change) sits only on `Test`, leaving unclear whether `Real val` (`26.07` to `57.83`, `+31.76`) also includes the `+2.0` text-input change. Table 4's caption also omits that reranker `Real val` rows use the 750-query reported half without matching (disclosed only in Appendix A).
- **Section 4.2, `Baseline of the retriever`:** `"although with a much smaller gallery of 1,978 images"` works, though packing the baseline framing, 48.5-point gap, 2025 sanity check, and other single retrievers into one dense paragraph gives the reader four jumps in 11 lines.
- **Section 4.3, `Matching`:** Reports `"One performs about as well as ours, and the other is 1.1 points worse"` without the confidence intervals from Table 11 (`0.21 [-0.44, +0.02]` and `1.07 [-1.41, -0.74]`).
- **Section 4.4 / Figure 2:** `"For large effects they do... matching... each add more than three points on Real val"` matches Table 6 (`+3.60`), not Table 11 (`+2.42` all frames, `+0.48` one frame). The `"second look"` captioning model is never named, and the statement-check aggregation is only vaguely described in Appendix A. Figure 2's caption omits which rows use all frames vs. one-frame Real val and the two non-exact-match caveats. Ends with a two-word widow line (`ment check.`, PDF page 6).
- **Section 4.5 / Table 5:** Groups ranks 6 to 10 with missing (`"lower or missing for only 17"`), whereas stating `7` at ranks 6 to 10 and `10` outside the top ten (from R@10 = 99.49%) makes the shortlist-headroom argument exact. Table 5 shows `paired Real val` without clarifying why it switched from `one-frame Real val` and `holdout` (where the 87 errors were counted). Ends with a short widow (`ble 5).`, PDF page 6).
- **Section 5, `Limitations`:** Lists query length and image size as Test-input inspections, omitting the `1.6%` near-duplicate rate check from Section 2. Spills 2.5 lines onto page 7 beneath Table 5 before Related Work.
- **Section 7 / Back matter (PDF layout):** `ural next question.` is a three-word widow line on page 7. `Team Contributions` splits two lines onto page 8.
- **Appendix A (`ortho_cas.tex:486`):** `"The two values of w are nearly tied on the selection half (82.4 and 82.5 mAP)."` does not state which system/frame setup produced those numbers. Widow line `one H100.` on page 10.
- **Appendix C (`Tables 7 and 8`):** Table 7 shows `Enlarged view, 8B system: +0.48 [-0.05, +1.09]`, while Table 8 shows `96.61` to `97.02` (`+0.41`), without stating in Table 7's caption that Table 7 uses the *reported half* while Table 8 uses all 1,500 queries.
- **Appendix F (`Table 11`):** Reports `2,640` queries for one-frame Real val with no explanation anywhere in the paper of which videos produce `2,640` (`5 x 528`).
- **General prose cadence:** Very clean, hype-free, and readable, yet across 11 pages the repeated use of short, simple subject-verb-object sentences creates a slightly flattened, primer-like rhythm (most audible in Section 2 `Task`, Section 3.1 `Training loss`, Section 4.2, and Section 5).

---

## 2. Criterion Scores (1 to 10)

| Criterion | Score | Reason | Verbatim Evidence | What Keeps It from One Point Higher |
|---|---:|---|---|---|
| **(a) Story and motivation** | **8 / 10** | Strong tension right from the abstract and intro (synthetic-only training data vs. released VLMs, conflicting published evidence between Denteh et al. and Park & Lee, concrete query example showing appearance vs. action). Clear thesis tying system, ablation, and conclusion together. | `"Published results do not settle which option is better. \citet{denteh2026smartlab} gain from training an embedding model but lose from training a reranker, whereas the winning challenge entry \citep{xiilab2026prc} trains both."` | The narrative splits between two main findings (retriever vs. reranker synthetic training, and small validation gains failing to transfer) without weaving the validation-transfer problem into the opening tension, and the Introduction does not foreshadow the benchmark-specific matching vs. live-search tension. |
| **(b) Clarity for a first-time reader** | **7 / 10** | Unusually accessible for a CV course report: defines mAP, R@k, retriever vs. reranker, counterfactuals, and Real val variants in plain words with almost no unexplained jargon. | `"Real val has five frames of each video, and many of them look almost the same: 72\% of its images have a near-duplicate, compared with 1.6\% in Test. On the full set, most reranking errors only confuse frames of the correct video. We therefore introduced \textbf{one-frame Real val}, in which each video contributes one frame at a time, and use it for most later decisions."` | Fix the concrete gaps that force rereading: define `Sim2Real`, fix the imprecise mAP definition, explain `holdout`'s 764 queries / 1,064 images and Table 11's `2,640` queries, disambiguate `"the other videos"` in Section 2, clarify which model picks `"the top ten"` in Section 3.2, and name the `"second look"` captioning model, statement-check rule, and WiSE-FT mixing weight. |
| **(c) Paragraph structure and flow** | **7 / 10** | Almost every paragraph has one clear point, stays within 4 to 10 double-column lines, and follows a logical progression with Related Work placed before Conclusion (Writing Guide S.8). | `"The clearest failure is a \emph{second look} at uncertain queries. It rescores the 40\% least certain queries with the enlarged view and with a captioning model, whose score is the probability of generating the query text from the image. This gains 1.4 points on one-frame Real val and 1.0 on the holdout, but loses 0.15 on Test."` | Clean up the page-level breaks (contributions list split from page 1 to 2; end of Section 4.1 beneath Table 4; 2.5 lines of Section 5 on page 7; Team Contributions split across pages 7 and 8), remove the four 1-to-2-word widow lines, and tighten overloaded paragraphs such as Section 2 `Task` and Section 4.2 `Baseline of the retriever`. |
| **(d) Sentence quality and style** | **6 / 10** | Zero typos, zero contractions, zero em-dashes, and zero AI buzzwords (`delve`, `underscore`, `crucial`, `novel`). Sober, credible academic tone. | `"The first two stages rank the images for each query separately. In this benchmark, however, no image is the correct answer to two queries. If two queries place the same image first, at least one of them must be wrong. The third stage uses this property to correct such errors in two steps. Both run on a CPU and need no additional model."` | Vary sentence length and subordination to remove the choppy, primer-like short-sentence cadence across Sections 2 to 5, eliminate blunt tacked-on closers (`"The remaining images are distractors."`, `"Both run on a CPU and need no additional model."`), fix the repeated `"about"` in Section 3.2, and remove the stray Oxford comma in Section 3.3. |
| **(e) Concision** | **8 / 10** | Tight 11-page report (7 pages main body plus references and 2.5 pages appendix) with minimal filler, an abstract under 200 words, and three crisp Related Work paragraphs. | `"We do not claim these ideas as new. Our work adds a comparison of synthetic training between components and a study of which validation gains hold on Test."` | Trim repeated restatements of the `"weak retriever vs. strong reranker"` starting-point explanation across Abstract, Intro, Section 4.2, and Conclusion, and stop repeating in Section 4.1 prose numbers directly readable in adjacent Table 2. |
| **(f) Terminology and consistency** | **7 / 10** | Consistent naming of `Test`, `Synthetic val`, `Real val`, `one-frame Real val`, `paired Real val`, `holdout`, and `\method`; consistent sentence-case headers, lowercase after colons, clean `\citet`/`\citep` usage, and explicit precision policy. | `"We report scores with two decimals and differences with one, or with two if they are below one point. All differences are in points of mAP unless stated otherwise."` | Fix the small inconsistencies: `Sim2Real` appears only in title/header; `top 5`/`top 10` (tables) vs. `top five`/`top ten` (prose); precision rule broken in Tables 4, 7, 10 and Appendix C prose (`+0.95`, `+1.45`); Figure 2 labels (`enlarged view, 2B` / `8B and 2B`) vs. Table 7 (`2B system` / `8B system`); one stray Oxford comma; and inconsistent footnote symbols in Table 3. |
| **(g) Presentation of results and claims** | **8 / 10** | Unusually rigorous and transparent disclosures: single training runs, 16 submissions logged chronologically, Test-input inspection, 96.74 excluded from `\method`, unexplained 48.5-point gap, 30% earlier-run caveat on trained 2B top-50, and paired bootstrap CIs. | `"The resulting 96.74 mAP is our highest score. We still report 96.54 as the result of \method, because our validation data gave no reason to add the statement check."` | Scope Abstract/Intro's `+30 / -1` contrast to Test and note the 60k-query subset; clarify whether `Real val` `+31.76` in Table 4 includes text-input edits; quote recall for the actual `0.6/0.4` shortlist (not equal weights); narrow Section 4.4's `"more than three points"` for matching to the 8B all-frame setup; and verify the fallback cost `\Delta_0(1 - \hat{H}_q)` formula in Section 3.3. |
| **(h) Figure and table captions** | **7 / 10** | Figures 1 and 2 are crisp, legible, and publication-grade; tables use clean `booktabs` formatting and short informative captions that flag key caveats (e.g., Table 3 uncontrolled comparison). | `"Published results on Test. Systems marked ``joint'' match all queries together, and the others rank each query separately. The systems use different training data, so the comparison is not controlled."` | Fix Figure 1 Stage 2 arrows (contradicts Section 3.2) and `"each bar is a query"` wording; add active split/frame info and mismatch pointers to Figure 2, Table 4, Table 6, Table 7, and Table 8 captions; explain `paired Real val` in Table 5's caption; and explain `2,640` queries in Table 11's caption. |

---

## 3. Section-by-Section Scores

| Section | Score | Main Weakness | Best Passage |
|---|---:|---|---|
| **Abstract** | **8 / 10** | Does not specify `"on Test"` for the reranker drop (`-1` point) or note that the reranker uses a 60k-query subset rather than all 200k pairs. | `"Should a system train its models on these pairs, or use released models as they are? We compare both options in one system on the AI City Challenge 2026 Track~4 benchmark and find that the answer depends on the component."` |
| **1. Introduction** | **8 / 10** | Splits the contributions list mid-bullet across page 1 to 2, leaves `Sim2Real` and `"zero-shot reranking"` untied to the title, and omits foreshadowing the transfer finding in the opening tension. | `"Published results do not settle which option is better. \citet{denteh2026smartlab} gain from training an embedding model but lose from training a reranker, whereas the winning challenge entry \citep{xiilab2026prc} trains both."` |
| **2. Task and Data** | **6 / 10** | Imprecise mAP definition (`"average of one divided by its rank"`), ambiguous `"the other videos"`, unexplained `holdout` size (`764` queries / `1,064` images), missing local citation for 2025 annotations, and choppy `Task` paragraph. | `"Real val has five frames of each video, and many of them look almost the same: 72\% of its images have a near-duplicate, compared with 1.6\% in Test."` |
| **3. Method (3.1 to 3.3)** | **7 / 10** | Missing WiSE-FT mixing weight, ambiguous `"without any training"` and `"top ten"` selector, `0.6/0.4` vs. equal-weight recall mismatch, double `"about"`, stray Oxford comma, `"uses no image twice"` vs. fallback, and apparent inversion in `\Delta_0(1-\hat{H}_q)`. | `"When several queries want the same image, its price rises for all of them, so the query with the best alternative gives it up first."` |
| **4. Experiments (4.1 to 4.6)** | **7 / 10** | Repeats the starting-point explanation; omits `"second look"` captioning model name and statement-check weighting; packs four topics into `Baseline of the retriever`; drops Section 4.1's tail beneath Table 4; Table 5 switches to `paired Real val` without explanation; minor gaps in Table 4 caption and `R@10` breakdown. | `"The resulting 96.74 mAP is our highest score. We still report 96.54 as the result of \method, because our validation data gave no reason to add the statement check."` |
| **5. Limitations** | **8 / 10** | Omits mentioning the Test near-duplicate rate inspection (`1.6%` in Section 2) alongside query length and image size; spills 2.5 lines onto page 7. | `"We never set a weight from a Test score, but four decisions followed one."` |
| **6. Related Work** | **8 / 10** | Slightly loose attribution of symmetric contrastive loss to `oord2018cpc` (in Section 3.1) and dense closing transition in paragraph 3. | `"We do not claim these ideas as new. Our work adds a comparison of synthetic training between components and a study of which validation gains hold on Test."` |
| **7. Conclusion and Discussion** | **8 / 10** | Slightly formulaic `"Our second finding concerns validation."` opener and a three-word widow line (`ural next question.`). | `"A small set of real images with independently written captions would have helped us more than several of the refinements we built."` |
| **Back Matter** *(Team, Impact, LLM Use)* | **7 / 10** | `Team Contributions` splits two lines across pages 7 and 8. | `"At rank~1 our system still returns a wrong image for about one query in seventeen, so its results should be checked by a human and not used to identify anyone."` |
| **Appendix (A to F)** | **7 / 10** | Unexplained `2,640` queries in Table 11, unclear `82.4 and 82.5 mAP` context in Appendix A, missing `reported half` / mismatch captions in Tables 7 and 8, minor precision inconsistency in Appendix C prose (`+0.95`, `+1.45`), and widow line `one H100.`. | `"We fixed one condition before scoring it: it had to rank the second look below the 8B system, as Test does. It did not, so we used it only to study the matching."` |

---

## 4. Prioritized Improvements

Ordered by effect on the reader. Every replacement preserves all numbers, results, citations, disclosures, and claim strengths; uses plain academic English; avoids hype and dashes as punctuation in prose; and keeps `Test`, `Synthetic val`, and `Real val`.

### 1. [HIGH] Fix the inaccurate mAP definition and smooth the `Task` paragraph (`Section 2`, `ortho_cas.tex:92`)

- **Exact current text:**
```latex
\paragraph{Task.} The official test set, which we call \textbf{Test}, has 1,978 text queries and a gallery of 36,773 real images, with exactly one correct image per query. A system returns ten ranked images for each query. The main metric is mean average precision (mAP) over these ten images, which for a single correct image is the average of one divided by its rank. We also report recall at rank $k$ (R@$k$), the percentage of queries whose correct image is among the first $k$. The queries come from 989 videos of unintentional events \citep{epstein2020oops}. Since each video contributes one frame before and one frame after something goes wrong \citep{yang2025beyond}, every query has a closely related wrong image in the gallery: the other frame of its video. The remaining images are distractors.
```
- **What is wrong:** `"the average of one divided by its rank"` omits both what is averaged over (queries) and what happens when the correct image is not in the top ten (zero). Seven short, uniform sentences also create a choppy cadence ending abruptly with `"The remaining images are distractors."`
- **Replacement text:**
```latex
\paragraph{Task.} The official test set, which we call \textbf{Test}, contains 1,978 text queries and a gallery of 36,773 real images, with exactly one correct image per query. For each query, a system returns ten ranked images, scored by mean average precision (mAP) over those ten ranks: when there is a single correct image, each query receives $1/r$ if that image appears at rank $r \le 10$ and $0$ otherwise, and mAP averages this value across queries. We also report recall at rank $k$ (R@$k$), the percentage of queries whose correct image appears in the first $k$ ranks. Because the queries come from 989 videos of unintentional events \citep{epstein2020oops}, each contributing one frame before and one frame after something goes wrong \citep{yang2025beyond}, every query has a closely related wrong image in the gallery (the other frame of its video) alongside the remaining distractor images.
```

---

### 2. [HIGH] Scope the retriever vs. reranker headline in the Abstract to Test and a subset (`Abstract`, `ortho_cas.tex:54`)

- **Exact current text:**
```latex
Training improves the retriever, which selects candidate images, by more than 30 points of mean average precision (mAP). Training on the same data costs the reranker, which compares the query with each candidate, about one point.
```
- **What is wrong:** First-time readers expect the reranker to drop everywhere and are surprised in Table 4 when it *improves* on `Real val` (+1.45 and +2.62). `"the same data"` also compresses a 60,000-query subset (not all 200,000 pairs) and omits that the retriever's Test gain includes the text-input changes.
- **Replacement text:**
```latex
On the test set, training (with changes to text input) improves the retriever, which selects candidate images, by more than 30 points of mean average precision (mAP), whereas training on a subset of the same pairs costs the reranker, which compares the query with each candidate, about one point.
```

---

### 3. [HIGH] Align Figure 1's Stage 2 description and clarify its caption (`ortho_cas.tex:60` and `figures/overview.pdf`)

- **Exact current text:**
```latex
  \caption{Overview of \method. Only the SigLIP2 retriever is trained on synthetic data. In the third stage, each bar is a query. Two queries want the same image, and the dashed arrow leads one of them to its next choice. The example is illustrative. Photos: test set of the 2025 edition \citep{yang2025beyond} and UCF-Crime \citep{sultani2018ucfcrime}.}
```
- **What is wrong:** In `figures/overview.pdf` (page 2), `original` points only up to `8B` and `enlarged` points only up to `2B`, visually contradicting Section 3.2 (where both rerankers score the enlarged view and `2B` also scores the original view). In Stage 3, `"each bar is a query"` is awkward for the rounded boxes with thumbnail lines.
- **Replacement text (also add the two missing cross-arrows in `figures/overview.pdf` when editing):**
```latex
  \caption{Overview of \method. Only the SigLIP2 retriever is trained on synthetic data. In the second stage, the 8B reranker scores all 50 shortlisted images at their original size, and both the 8B and 2B rerankers score the top ten at both the original and enlarged sizes. In the third stage, each rounded box on the left represents a query; two queries prefer the same image, and the dashed arrow moves one to its next choice. The example is illustrative. Photos: test set of the 2025 edition \citep{yang2025beyond} and UCF-Crime \citep{sultani2018ucfcrime}.}
```

---

### 4. [HIGH] Disambiguate `"the other videos"`, explain `holdout` in Section 2, and cite 2025 annotations (`ortho_cas.tex:94`, `ortho_cas.tex:117`)

- **Exact current text (`ortho_cas.tex:117`):**
```latex
For reranking and assignment, we choose settings on every other one of the first 300 videos, the \emph{selection half}, and report results on the other videos, the \emph{reported half}. Results in brackets are 95\% confidence intervals from a paired bootstrap, which resamples the queries or videos and compares both systems on the same sample. The other 764 videos form a \textbf{holdout} that we use only to check a finished choice.
```
- **What is wrong:** `"the other videos"` momentarily reads as all remaining videos (including the 764 holdout videos introduced two sentences later) rather than the other 150 of the first 300 videos. Readers also wonder why Table 1 lists `holdout` as `764` queries against `1,064` images.
- **Replacement text (`ortho_cas.tex:117`):**
```latex
For reranking and assignment, we split the first 300 videos into two halves of 150 videos each by taking every other video: we choose settings on the \emph{selection half} and report results on the remaining 150 videos, the \emph{reported half}. Values in brackets are 95\% confidence intervals from a paired bootstrap, which resamples queries or videos and compares both systems on the same sample. The remaining 764 videos form a \textbf{holdout} used only to verify a finished choice (one query per video against 1,064 images, \cref{tab:sets}).
```
- **Exact current text (`ortho_cas.tex:94`):**
```latex
For a quarter of the subset, the annotations of the 2025 edition of the benchmark name such an image.
```
- **Replacement text (`ortho_cas.tex:94`):**
```latex
For a quarter of the subset, the annotations of the 2025 edition of the benchmark \citep{yang2025beyond} name such an image.
```

---

### 5. [HIGH] Add active splits and caveat pointers to Figure 2, Table 4, and Table 7 captions (`ortho_cas.tex:225`, `ortho_cas.tex:272`, `ortho_cas.tex:506`)

- **What is wrong:** Readers skimming Figure 2, Table 4, or Table 7 cannot tell which `Real val` subset is used (`5,320` vs. `750` reported half vs. `1,500` one-frame) or which rows are not exact matches across sets.
- **Exact current text (`ortho_cas.tex:272`, Figure 2):**
```latex
  \caption{Six small changes, as predicted on Real val (circles, with 95\% confidence intervals) and as measured on Test (diamonds). Four of the six change sign. \Cref{app:transfer} gives the details.}
```
- **Replacement text:**
```latex
  \caption{Six small changes, as predicted on the reported half of Real val (circles, with 95\% confidence intervals) and measured on Test (diamonds). The top three rows use all five frames per video; the bottom three use one-frame Real val. Four point estimates change sign, two with intervals excluding zero. \Cref{app:transfer} gives details and two non-exact-match caveats.}
```
- **Exact current text (`ortho_cas.tex:225`, Table 4):**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the retriever on both sets, but it helps the reranker only on Real val. Rows for the reranker give the length of the shortlist.}
```
- **Replacement text:**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the retriever on both sets, but helps the reranker only on Real val. Reranker rows give the shortlist length; on Real val, retriever rows use all 5,320 queries and reranker rows use the 750 reported-half queries without matching.}
```
- **Exact current text (`ortho_cas.tex:506`, Table 7):**
```latex
  \caption{Changes in mAP predicted on Real val, with 95\% confidence intervals, and measured on Test. The first three rows use all frames, and the last three use one-frame Real val.}
```
- **Replacement text:**
```latex
  \caption{Changes in mAP predicted on the reported half of Real val, with 95\% confidence intervals, and measured on Test. The first three rows use all frames, and the last three use one-frame Real val. Two rows are not exact matches across sets, and the first row uses the Test fusion weight rather than each model's own best weight (see text above).}
```

---

### 6. [MEDIUM] Define `Sim2Real` and tie `"zero-shot reranking"` to the title (`Introduction`, `ortho_cas.tex:72`)

- **Exact current text:**
```latex
The name refers to two of its parts: \emph{orthogonal} vectors for appearance and action in the trained retriever, and \emph{collision-aware assignment} in the third stage.
```
- **What is wrong:** `Sim2Real` sits in the title and running header on all 11 pages without ever being defined or used in the body, and the sentence explains only two of the three phrases in the title.
- **Replacement text:**
```latex
This synthetic-to-real (Sim2Real) system takes its name from its retriever's \emph{orthogonal} appearance and action vectors and its third stage's \emph{collision-aware assignment}, paired with \emph{zero-shot} reranking from released models.
```

---

### 7. [MEDIUM] Fix double `"about"` in Section 3.2 (`ortho_cas.tex:149`)

- **Exact current text:**
```latex
Many gallery images are small, with a median longer side of 296~px. The standard preprocessing shrinks large images but does not enlarge small ones, so the reranker receives about half of the gallery as only about 70 visual tokens. We therefore let both rerankers score the top ten images a second time, with the longer side enlarged to 768~px.
```
- **What is wrong:** Repeats `"about"` in six words and uses a slightly clunky `"as only about 70 visual tokens"` construction.
- **Replacement text:**
```latex
Many gallery images are small, with a median longer side of 296~px. Standard preprocessing shrinks large images without enlarging small ones, so roughly half of the gallery reaches the reranker as only about 70 visual tokens. We therefore run both rerankers a second time on the top ten images after enlarging their longer side to 768~px.
```

---

### 8. [MEDIUM] Fix `"uses no image twice"` contradiction and stray Oxford comma (`Section 3.3`, `ortho_cas.tex:171`)

- **Exact current text:**
```latex
\paragraph{One-to-one matching.} The second step selects the image at rank~1. It gives every query one image, uses no image twice, and minimizes the total cost.
```
- **What is wrong:** The next paragraph adds a fallback allowing a query to keep its favorite even if another query uses that image, so the solver does not strictly `"use no image twice"`. This is also the only standard three-item list in the paper with an Oxford comma.
- **Replacement text:**
```latex
\paragraph{One-to-one matching.} The second step selects the image at rank~1 by minimizing the total cost of assigning one image per query, preferring unique assignments unless the fallback below applies.
```

---

### 9. [MEDIUM] Reconcile the stated decimal-precision rule with Tables 4, 7, and 10 (`Section 4`, `ortho_cas.tex:185`)

- **Exact current text:**
```latex
We report scores with two decimals and differences with one, or with two if they are below one point. All differences are in points of mAP unless stated otherwise.
```
- **What is wrong:** Tables 4, 7, and 10 report all differences to two decimals (`+31.76`, `+35.71`, `+1.45`, `+2.62`), and Appendix C prose writes `+0.95` and `+1.45`, breaking the stated rule.
- **Replacement text:**
```latex
We report scores and table differences with two decimals, and in prose we round differences of one point or more to one decimal while keeping two decimals below one point. All differences are in points of mAP unless stated otherwise.
```
*(In Appendix C prose, also change `+1.45` to `+1.4` if matching the prose rounding rule strictly, or keep `+1.45` when directly quoting Table 4.)*

---

### 10. [MEDIUM] Separate ranks 6 to 10 from queries outside the top ten (`Section 4.5`, `ortho_cas.tex:291`)

- **Exact current text:**
```latex
\method usually finds the correct image even when it does not rank it first. According to its recall on Test, the correct image is at rank 1 for 1,864 of the 1,978 queries, at ranks 2 to 5 for 97, and lower or missing for only 17. A longer shortlist would therefore help little.
```
- **What is wrong:** Merging ranks 6 to 10 with missing queries obscures how many queries are actually outside the top ten (`R@10 = 99.49%` implies `1,968` in the top ten and `10` outside).
- **Replacement text:**
```latex
\method usually finds the correct image even when it misses rank~1. Its recall on Test places the correct image at rank~1 for 1,864 of the 1,978 queries, at ranks 2 to 5 for 97, at ranks 6 to 10 for 7, and outside the top ten for only 10. A longer shortlist would therefore help little.
```

---

### 11. [MEDIUM] Include the Test near-duplicate rate check in Limitations (`Section 5`, `ortho_cas.tex:323`)

- **Exact current text:**
```latex
We looked at the inputs of Test as well. The length of the queries motivated the sentence windows, and the size of the images motivated the enlarged view. Before some submissions, we counted how many rank-1 images had changed. A strict reading of the rules excludes such uses, and our later Test scores may be optimistic.
```
- **What is wrong:** Section 2 also reports computing the near-duplicate rate on Test inputs (`1.6%`), which motivated introducing `one-frame Real val`.
- **Replacement text:**
```latex
We looked at the inputs of Test as well: query lengths motivated the sentence windows, image sizes motivated the enlarged view, and the near-duplicate rate motivated one-frame Real val. Before some submissions, we also counted how many rank-1 images had changed. A strict reading of the rules excludes such uses, and our later Test scores may be optimistic.
```

---

### 12. [MEDIUM] Fix page-break splits and short widow lines (PDF layout)

- **Where:**
  - Page 1 to 2: contributions list splits mid-bullet 2, pushing half of bullet 2 and bullet 3 onto page 2.
  - Page 3 col 2: widow line `finds 98.7%.` (2 words).
  - Page 5 col 1: 5 lines of Section 4.1 wrap beneath Table 4.
  - Page 6 col 1: widow line `ment check.` (2 words).
  - Page 6 col 2: widow line `ble 5).` (1.5 words).
  - Page 6 to 7: 2.5 lines of Section 5 spill onto page 7 beneath Table 5.
  - Page 7 col 2: widow line `ural next question.` (3 words).
  - Page 7 to 8: `Team Contributions` splits 2 lines onto page 8.
  - Page 10 col 1: widow line `one H100.` (2 words).
- **What is wrong:** Mid-bullet and short trailing splits interrupt reading flow across columns and pages (Writing Guide LA.1 and LA.4).
- **Quick targeted fixes (examples):**
  - On page 3 col 2 (`ortho_cas.tex:140`), replace `but an equal-weight sum of both scores finds 98.7\%.` with `yet an equal-weight sum finds 98.7\%.` to pull back `finds 98.7%.`.
  - On page 10 col 1 (`ortho_cas.tex:489`), replace `We train for 3,750 steps, which takes 3.5~hours on one H100.` with `Training takes 3,750 steps (3.5~hours on one H100).` to pull back `one H100.`.
  - On page 1 to 2, trim two to three lines in Section 1 (or tighten `\vskip` slightly inside the ICML author block if allowed by course rules) so all three contribution bullets stay together on page 1.

---

### 13. [LOW] Separate the `STAR` and `ActPair` footnotes in Table 3 (`ortho_cas.tex:246`)

- **Exact current text:**
```latex
  \parbox{0.96\columnwidth}{\footnotesize $^{\dagger}$Measured by \citet{denteh2026smartlab}. $^{\ddagger}$From the challenge overview \citep{tang2026aicity} for STAR. The ActPair paper reports 90.14, and its team has 93.66 on the final leaderboard.}
```
- **What is wrong:** Both `ActPair` and `STAR` share `$^{\ddagger}$`, forcing readers to parse `"for STAR"` before reading the ActPair sentence.
- **Replacement text:** Give `ActPair` `$^{\S}$` in the table row and write:
```latex
  \parbox{0.96\columnwidth}{\footnotesize $^{\dagger}$Measured by \citet{denteh2026smartlab}. $^{\ddagger}$From the challenge overview \citep{tang2026aicity}. $^{\S}$The ActPair paper reports 90.14, and its team has 93.66 on the final leaderboard.}
```

---

### 14. [LOW] Add Table 11 confidence intervals to Section 4.3 prose (`ortho_cas.tex:267`)

- **Exact current text:**
```latex
One performs about as well as ours, and the other is 1.1 points worse (\cref{app:matching}).
```
- **What is wrong:** Readers do not see from the main body whether `"about as well"` means within noise and whether `1.1` excludes zero.
- **Replacement text:**
```latex
On one-frame Real val, one is within noise of ours (0.21 $[-0.44, +0.02]$ lower), and the other is 1.07 $[-1.41, -0.74]$ points worse (\cref{app:matching}).
```

---

### 15. [LOW] Explain why Table 5 switches to `paired Real val` (`ortho_cas.tex:294`)

- **Exact current text:**
```latex
  \caption{Examples of rank-1 errors on paired Real val, with shortened captions. Only the first is a clear mistake of the model. In the others, the captions give little or no information that separates the two images.}
```
- **What is wrong:** The paragraph directly above counts 87 errors on `one-frame Real val` and `holdout`, then cites Table 5 without noting that Table 5 draws from `paired Real val` (which mimics Test's two-frame-per-video structure).
- **Replacement text:**
```latex
  \caption{Examples of rank-1 errors on paired Real val (two frames per video, mirroring Test), with shortened captions. Only the first is a clear mistake of the model. In the others, the captions give little or no information that separates the two images.}
```

---

### 16. [LOW] Remove duplicate date notice on page 1 and tighten Table 6/Table 8 sample notes (`ortho_cas.tex:48`, `ortho_cas.tex:496`, `ortho_cas.tex:523`)

- Page 1 renders both `Report v1.4, Dec 29, 2026.` and `Preprint. December 29, 2026.` (shorten the notice to `Course project on AI City Challenge 2026 Track 4. Report v1.4.`).
- Table 6 caption (`ortho_cas.tex:496`): add `(750 queries, without the enlarged view)`.
- Table 8 caption (`ortho_cas.tex:523`): specify `all 1,500 queries of one-frame Real val` so it contrasts cleanly with Table 7 (`reported half`).
- Also align Figure 2 row labels (`enlarged view, 2B` and `enlarged view, 8B and 2B`) with Table 7 (`Enlarged view, 2B system` and `Enlarged view, 8B system`) and unify `top five`/`top ten` (prose) vs. `top 5`/`top 10` (tables).

---

### 17. [LOW] Tighten the opener of Section 4.2's `Baseline of the retriever` (`ortho_cas.tex:255`)

- **Exact current text:**
```latex
\paragraph{Baseline of the retriever.} The size of the retriever's gain depends on how strong the released model is. \citet{denteh2026smartlab} report 90.89 mAP on Test for a released SigLIP2 model that encodes four views of each image. This is 48.5 points above our score with a single view. We have not run their four-view encoding and cannot explain the gap. Our implementation does not appear to be broken: it reaches 76.9 mAP on the test queries of the 2025 edition, although with a much smaller gallery of 1,978 images. After training, our retriever is in the range of other single retrievers on this benchmark, which reach 73 to 78 mAP \citep{pham2026falcon} and 81.7 mAP \citep{nguyen2026actpair}.
```
- **What is wrong:** Four distinct facts sit in one string of short sentences. Tightening transitions helps the 48.5-point gap stand out cleanly.
- **Replacement text:**
```latex
\paragraph{Baseline of the retriever.} How large the retriever's gain appears depends on how strong the released model starts. \citet{denteh2026smartlab} report 90.89 mAP on Test for a released SigLIP2 model that encodes four views of each image, which is 48.5 points above our single-view score; we have not run their four-view encoding and cannot explain the gap. Our implementation does not appear to be broken, as it reaches 76.9 mAP on the test queries of the 2025 edition (albeit with a much smaller gallery of 1,978 images). After training, our retriever sits in the range of other single retrievers on this benchmark, which reach 73 to 78 mAP \citep{pham2026falcon} and 81.7 mAP \citep{nguyen2026actpair}.
```

---

## 5. Claims, Math, and Details That Appear Wrong, Ambiguous, or Worth Checking

*(Reported separately, not silently altered in any replacement text above.)*

1. **Fallback cost `\Delta_0(1 - \hat{H}_q)` appears inverted relative to the text's intuition (`Section 3.3`, `ortho_cas.tex:179`).** Equation (5) gives confident queries (`\hat{H}_q \approx 0`) a *higher* switching multiplier (`1.5 - \hat{H}_q \approx 1.5`) and uncertain queries (`\hat{H}_q \approx 1`) a *lower* multiplier (`0.5`). Yet letting a query keep its contested favorite costs `\Delta_0(1 - \hat{H}_q)`, which is `0` when `\hat{H}_q = 1` (so the *least* certain query can keep a contested favorite for free, whereas a confident query pays the full penalty `\Delta_0 = 3`). Check whether the code intentionally uses `1 - \hat{H}_q` or whether the paper formula has a typo relative to the implementation.
2. **Unexplained `2,640` queries in Table 11 (`Appendix F`, `ortho_cas.tex:585`).** Table 1 lists `Real val` as `5,320` (`5 x 1,064`), `first 300 videos` as `1,500`, `one-frame` as `5 x 300`, and `holdout` as `764`. `2,640` equals `5 x 528`, which is not explained anywhere in the paper.
3. **Unexplained discrepancy between Table 7 (`+0.48`) and Table 8 (`+0.41`) for `Enlarged view, 8B system` (`Appendix C`).** Table 8 (`all 1,500 queries` of one-frame Real val) goes from `96.61` to `97.02` (`+0.41`), while Table 7 reports `+0.48 [-0.05, +1.09]`. Likely because Table 7 uses the 750-query *reported half*, but neither Table 7's caption nor Appendix C states that explicitly. (Similarly, `statement check` is `-0.06` in Table 8 vs. `-0.07` in Table 7, likely rounding.)
4. **`0.6 / 0.4` shortlist weights vs. equal-weight recall statistic (`Section 3.1`, `ortho_cas.tex:140`).** The shortlist uses `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)`, while the very next sentence reports recall (`98.7%`) for an *equal-weight* sum.
5. **Footnote `†` missing on `Real val` in Table 4 (`ortho_cas.tex:233`).** Footnote `†` (noting that the change includes the new text input) is attached only to `Test`. Section 3.1 says lowercasing and sentence windows add `2.0 mAP` on `Real val` without training. Clarify whether `26.07` already includes those text-input changes; if not, training alone on Real val would be `+29.76` (just under `"more than 30 points"`).
6. **`"matching... each add more than three points on Real val"` (`Section 4.4`, `ortho_cas.tex:275`).** True for the 8B system with all frames in Table 6 (`+3.60`), but not for the 2B system in Table 11 (`+2.42` all frames, `+0.48` one frame).
7. **Missing reproducibility details.**
   - `Section 3.1` / `Appendix A`: training-time WiSE-FT mixing weight (and whether `"drop the released part at inference"` sets it to zero without retraining).
   - `Section 4.4`: name of the `"second look"` captioning model (important for evaluating the `"same model family"` hypothesis!) and the exact statement-check weighting formula.
   - `Section 3.2`: whether `"the best ten"` / `"the top ten"` candidates are chosen by the 8B reranker alone or by an 8B-plus-shortlist combination.
   - `Appendix A` (`ortho_cas.tex:486`): which system/frame setup gave `"82.4 and 82.5 mAP"` on the selection half.
   - `Section 3.1` (`ortho_cas.tex:138`): whether `"Without any training"` applies to the released SigLIP2 or to the trained retriever without retraining.
8. **Citation precision (`Section 3.1`, `ortho_cas.tex:134`).** `oord2018cpc` (CPC / InfoNCE) is cited for a *symmetric* contrastive loss; InfoNCE is unidirectional, so a symmetric image-text formulation is usually attributed to CLIP as well.
9. **Table 1 (`holdout`) gallery composition (`ortho_cas.tex:97`).** States `764` queries and `1,064` images without explaining which frame position is picked for the 764 queries or the 1,064-image gallery.
10. **Table 5 row 2 ellipses (`ortho_cas.tex:300`).** Both columns use `\ldots`, so readers cannot verify from the displayed text that the full captions omit any distinguishing detail.

---

## 6. Status of Round 1 Review Items

*(Checked **after** fixing all scores above; no score was changed because of Round 1.)*

| Round 1 Item | Status in Current v1.4 | Notes |
|---|---|---|
| **1. Unify seven `Real val` variants** | **Partly resolved** | Table 1 (`tab:sets`) now summarizes the main sets cleanly. `holdout` (`764` / `1,064`), `Real val + COCO` (Appendix E), and Table 11's `2,640` queries are still not explained there. |
| **2. Simplify Figure 2 caption** | **Resolved** | Down to three short sentences pointing to Appendix C. (Still missing top-3/bottom-3 split note and caveat pointers; see Improvement 5.) |
| **3. Rewrite `Strength of the frozen encoder`** | **Partly resolved** | Renamed `Baseline of the retriever`, `"for which"` fixed, and `"much smaller gallery of 1,978 images"` added. Still packs four points into one paragraph. |
| **4. Rewrite `We used Test more than once.` + add `paired Real val` disclosure** | **Resolved** | Now `Test influenced some decisions.` (two clean paragraphs, all four decisions listed including `paired Real val`, inline CIs removed). Minor omission: `1.6%` near-duplicate inspection (Improvement 11). |
| **5. Define `dual encoder`, `reranker`, and `ORTHO-CAS`** | **Partly resolved** | Retriever vs. reranker are now defined in both Abstract and Intro, and `ORTHO-CAS` maps to `orthogonal` and `collision-aware assignment`. `Sim2Real` and `"zero-shot reranking"` are still untied (Improvement 6). |
| **6. Align Table 3 `Joint = yes` vs. `no`, ActPair `93.66`, `late-interaction`** | **Resolved** | Table 3 separates non-joint and joint systems, adds `ORTHO-CAS, 2B, no matching`, fixes prose comparison, explains `90.14` vs. `93.66`, and defines `late-interaction retrievers`. |
| **7. Disambiguate `s_{qj}`, explain `1.5` and `entropic matching`** | **Resolved** | Uses `\tilde{s}_{qj}`, explains `1.5`, and replaces `entropic matching` with `smoothed matching problem`. (New finding: check `\Delta_0(1-\hat{H}_q)` inversion in Section 5.) |
| **8. Surface Table 4's 30% mixed-machine caveat & `Real val` row basis** | **Partly resolved** | Footnote `‡` now marks the 30% caveat right under Table 4. Caption still omits `750 reported-half queries without matching` (Improvement 5). |
| **9. Clarify `WiSE-FT` aside & reranker `"yes"` vs. `"no"` score** | **Partly resolved** | Reranker score is now exact (`logit("yes") - logit("no")`) and matches Related Work. Training-time WiSE-FT mixing weight is still missing. |
| **10. Cite 2025 annotations & clarify video vs. query split** | **Partly resolved** | Splitting is explicitly by video (`every other one of the first 300 videos`). Paragraph 2 of Section 2 still lacks a local `yang2025beyond` citation, and `"the other videos"` is ambiguous (Improvement 4). |
| **11. Clarify `second look` captioning-model score** | **Partly resolved** | Now explains `"probability of generating the query text from the image"` and splits the two examples into separate paragraphs. Model name and fusion rule are still missing. |
| **12. Smooth `Task` paragraph cadence** | **Partly resolved** | Opening sentence improved, but still seven short uniform sentences with the imprecise `"average of one divided by its rank"` definition (Improvement 1). |
| **13. Don't bold non-method row + dashes** | **Resolved** | Table 2 bolds only `ORTHO-CAS`, removes the `One-frame Real val` column (moved to Table 8), and excludes `+ statement check`. Table 9 appropriately bolds column maxima in the full 16-submission log. |
| **14. Section 4.5 analyzes `ORTHO-CAS` (not 8B without enlarged)** | **Resolved** | Now reports `1,864 / 97 / 17` for `ORTHO-CAS`, and Table 1 confirms `one-frame` (`first 300`) is disjoint from `holdout` (`764`). |
| **15. Fix Table 10 `"the system of that time"`** | **Resolved** | Caption now explicitly distinguishes 2B vs. 8B baselines. |
| **16. PDF layout blemishes & Figure 1 query mismatch** | **Partly resolved** | Page 11 is now full and well balanced, and Figure 1's query matches Abstract/Intro. However, page 1 to 2 splits a contribution bullet mid-sentence, and `Team Contributions` splits onto page 8 (Improvement 12). |
| **17.1 Abstract text edits & mAP expansion** | **Partly resolved** | `mAP` is now expanded; text-input edits are still folded into `"Training"` (Improvement 2). |
| **17.2 `0.6/0.4` vs. equal-weight recall** | **Open** | Still quotes `98.7%` for an equal-weight sum. |
| **17.3 Section 4.3 CIs & `0.06 to 0.22` setting** | **Partly resolved** | Setting (`Real val with the 2B system`) added; CIs are still only in Table 11 (Improvement 14). |
| **17.4 Related Work `"prob. of 'yes'"`** | **Resolved** | Now `"Scoring a match by the answer 'yes'"`. |
| **17.5 Conclusion `"on Test"`** | **Resolved** | Now `"reaches 96.54 mAP on Test"`. |
| **17.6 Table 11 `2,640` short-candidate explanation** | **Partly resolved** | Explains *how* short lists were built (same frame position), still does not explain why there are `2,640` queries. |
| **R1 Claim 1 (Synthetic training confounds)** | **Partly resolved** | Confounds stated clearly in Sections 4.2 and 5 and 30% caveat added to Table 4; Abstract/Intro still omit `"on Test"` and `"subset"` (Improvement 2). |
| **R1 Claim 2 (`four of the six` vs. CIs)** | **Resolved** | Now states `"In two of these four cases, the interval had excluded zero."` |
| **R1 Claim 3 (`+0.41` vs. `+0.48` delta)** | **Open** | Still `+0.41` in Table 8 vs. `+0.48` in Table 7 without explicitly labeling Table 7 as `reported half` vs. Table 8 `all 1,500`. |
| **R1 Claim 4 (`87 errors` overlap)** | **Resolved** | Disjoint sets confirmed in Table 1 (`300` vs. `764` videos) and split counts (`67` + `20`) given in prose. |
| **R1 Claim 5 (`76.9 mAP` gallery size)** | **Resolved** | Now notes `"much smaller gallery of 1,978 images"`. |
| **R1 Claim 6 (Joint vs. non-joint prose)** | **Resolved** | Fixed in Section 4.1 and Table 3. |
| **R1 Claim 7 (`paired Real val` in Limitations)** | **Resolved** | Added to Section 5. |
| **R1 Claim 8 (`2 to 37` logit gap)** | **Resolved** | Removed. |
| **R1 Claim 9 (Table 5 row 2 ellipses)** | **Open** | Still shortened with ellipses. |
| **R1 Claim 10 (`Test`-only runtime)** | **Open** | Still bundled with validation sets (explicitly disclosed as not timed separately). |
| **R1 Claim 11 (Lowercase sensitivity)** | **Resolved** | Now backed by `+2.0` / `+4.6` mAP and tokenizer explanation. |
