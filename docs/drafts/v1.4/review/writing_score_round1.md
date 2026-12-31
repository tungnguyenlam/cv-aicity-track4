# Writing Review: ORTHO-CAS (v1.4)

- **Source:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.tex` (511 lines)
- **PDF:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.pdf` (11 pages, ICML 2026 template)
- **Figures inspected:** `ortho_cas.pdf` pages 1 to 11, plus high-resolution page 2 (`figures/overview.pdf`), page 5, and `figures/transfer.pdf` directly
- **Reference guide:** Zhuang Liu Lab Writing Guide (`writing-guide/README.md`)
- **Audience assumed:** University computer vision instructor and classmates who know computer vision, not this benchmark

---

## Overall Score: **7.0 / 10**

*(Anchors: 5 = typical student report, 7 = solid workshop paper, 9 = strong top-conference paper.)*

This draft is genuinely readable and well structured compared with a typical student report. It fixes the classic failure modes of hype, em-dash clutter, bloated related work, and hidden limitations, and it carries a real tension ("train on synthetic data or use a released model as it is?") from the abstract through the conclusion. It falls short of an 8 or 9 for three reasons: (1) a first-time reader has to juggle **seven** different variants of `Real val`, several unexplained CV-retrieval terms, and an undecoded acronym (`ORTHO-CAS`); (2) captions in Figure 2, Table 2, and Table 3 reintroduce the "caveat on almost every number" density; and (3) a few claims are stated slightly more cleanly than the underlying evidence or comparisons warrant. The prose also has a mild, flat short-sentence drumbeat in Sections 2 and 4 that reads slightly AI-smoothed.

---

## 1. First-Time Reader Notes (Reading Start to Finish)

Places where I paused, reread, encountered an unexplained term, noticed a missing point, or heard a mechanical cadence:

- **Abstract (`ortho_cas.tex:50`):** `"SigLIP2 dual encoder"` and `"2B Qwen3-VL reranker"` arrive before the reader knows the functional difference between a dual encoder and a reranker (those are explained only in Sections 3.1 and 3.2). `"mAP"` and `"R@1"` also appear before expansion (expanded in Section 2).
- **Abstract (`ortho_cas.tex:50`):** `"Synthetic training improves our retriever, a SigLIP2 dual encoder, by more than 30 points to 78.08 mAP"` quietly folds lowercasing and sentence windows into "Synthetic training" (Table 3 notes that those text changes alone add 2.0 mAP on `Real val`).
- **Title and Intro (`ortho_cas.tex:34`, `ortho_cas.tex:66`):** The paper introduces the acronym `ORTHO-CAS` and expands it in the title (`Orthogonal Adaptation, Zero-Shot Reranking and Collision-Aware Assignment`), yet never connects those words to Equation 1, the released rerankers, or the assignment stage in the body.
- **Page 2 left column (PDF layout):** Two-word orphan line `"(Section 4.4)."` sitting alone at the top of page 2 column 1 after `Figure 1` (Writing Guide LA.1).
- **Figure 1 (`overview.pdf`):** Shows the query `"A person in a red shirt is falling on the street."`, whereas the Abstract and Introduction both use `"a man in a red jacket falls next to a parked car"`. Inside box 3, the stacked horizontal bars have no legend explaining they represent per-query ranked lists.
- **Section 2, Training data (`ortho_cas.tex:87`):** `"A quarter of these images come from the training annotations of the 2025 edition, and we find the others with frozen SigLIP2 features."` First mention of `"the 2025 edition"` without citing `\citet{yang2025beyond}` or stating what those annotations actually contain (paired real frames? synthetic pairs?).
- **Section 2, Validation data (`ortho_cas.tex:89-99`):** `"all 1,978 of its images appear again in the Test gallery"` is ambiguous because the previous edition's test set also had distractors; the text means its 1,978 query target images. Next paragraph: `"we take the queries of the first 300 videos and split them in half."` Split by *video* or by *query*? `"paired bootstrap"` appears without saying what is paired.
- **Section 2 cadence (`ortho_cas.tex:85`):** Seven consecutive short subject-verb-object sentences of nearly uniform length (`"The benchmark has..."`, `"Each query has..."`, `"A system returns..."`, `"We call this set Test."`, `"Its queries come..."`, `"Each video contributes..."`, `"Every query therefore..."`). Clear, but noticeably mechanical.
- **Section 3.1, Shortlist (`ortho_cas.tex:107`):** `"We address this by representing appearance and action as two separate vectors."` Separating two vectors does not by itself force one to capture action; the counterfactual loss in the next paragraph does. Readers briefly wonder why the split helps before seeing the loss.
- **Section 3.1, Training loss (`ortho_cas.tex:121`):** `"keeps the similarities close to those of the frozen model"` omits *how* (KL divergence over row/column softmax distributions in a batch, pushed to Appendix A). `"During training we also mix in the frozen embedding, in the spirit of WiSE-FT \citep{wortsman2022wiseft}. At inference the best mixing weight on both validation sets is zero, so \cref{eq:sim} omits it."` Confusing: WiSE-FT is weight-space interpolation *after* training, not embedding mixing *during* training, and readers are not told what mixing weight was used in training.
- **Section 3.1, Long queries (`ortho_cas.tex:123`):** `"SigLIP2 is also sensitive to capitalization, so we convert all text to lowercase."` No number or citation supports this claim.
- **Section 3.1, Second retriever (`ortho_cas.tex:125`):** Reports recall for adding SigLIP2 and Qwen3-VL-Embedding `"with equal weights"`, even though the sentence right before specifies `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)`.
- **Section 3.2, Reranking (`ortho_cas.tex:130`):** `"Its score is how much more likely it considers the answer 'yes' than 'no'."` Vague: logit difference (log-odds), probability difference, or probability ratio? Related Work later calls it `"the probability of 'yes'"`.
- **Section 3.3, Assignment (`ortho_cas.tex:176-184`):** `"dual variables of an entropic matching problem"` has no one-line intuition for classmates without optimal transport background. `"price-adjusted scores, which we again write as s_{qj}"` overloads `s_{qj}` across raw fusion score (Eq. 3) and price-adjusted score (Eq. 4). The constant `1.5` in `(1.5 - \hat{H}_q)` is unexplained (it prevents the weight from dropping to zero when `\hat{H}_q = 1`).
- **Section 4.1 (`ortho_cas.tex:220`):** `"late-interaction retrievers"` is never defined.
- **Table 1 (`ortho_cas.tex:144-169`):** Caption says `"A dash means not measured"`, leaving 6 of 10 rows blank in `One-frame Real val`. Also bolds the winning numbers on `+ statement check`, visually highlighting a row that the caption says is *not* part of `ORTHO-CAS`.
- **Table 2 (`ortho_cas.tex:196`):** Caption packs four separate notes, including `"The ActPair team has 93.66 mAP on the final leaderboard."` without saying why 90.14 is the number in the table.
- **Section 4.2 (`ortho_cas.tex:260`):** `"the average score gap between the correct image and the wrong ones grows from 2 to 37."` Unexplained units (raw logit gap?) and tiny sample (`20 Synthetic val queries`) used to explain behavior on real `Test`.
- **Section 4.2 (`ortho_cas.tex:262`):** `"in which the released 8B reranker has a weight of zero. Our result therefore applies to replacing a strong released reranker by a trained one, and not to fine-tuning in general."` Leaves the reader hanging: if the released 8B model got weight zero in the winning entry, why did their fine-tuned rerankers win while yours lost?
- **Section 4.2, Strength of the frozen encoder (`ortho_cas.tex:264`):** Four loosely connected points in one paragraph (Denteh et al. 90.89, unexplained 48.5 gap, 76.9 on previous edition without stating gallery size, other single retrievers at 73 to 78 and 81.7). Awkward phrasing: `"for which \citet{pham2026falcon} report..."`.
- **Section 4.3 (`ortho_cas.tex:273`):** `"the entropy weights in \cref{eq:cost} add only 0.06 to 0.22 mAP"` lacks the setting/range (which evaluation set? Table 8 does not show 0.06 or 0.22).
- **Section 4.4 / Figure 2 (`ortho_cas.tex:278-290`):** Figure 2 caption is five dense sentences of exceptions and cross-references (`"+0.95 instead of the +1.45 in Table 3"`). Note also that `transfer.pdf` itself renders all 6 blue dots cleanly (in PDF low-res previews row 2 looked faint, so always inspect `transfer.pdf` directly). `"a captioning model that measures how well the image predicts the query"` does not explain how (likely query log-probability / likelihood given the image).
- **Section 4.5 (`ortho_cas.tex:295`):** Analyzes `"the 8B system without the enlarged view"` instead of `ORTHO-CAS` itself. Also, `ortho_cas.tex:319` says `"87 rank-1 errors on one-frame Real val and the holdout"` without explaining whether the two sets overlap (see Claims section).
- **Section 4.6 (`ortho_cas.tex:323`):** `"The whole run, including validation, takes about 5.5 hours on one 48 GB A40."` Leaves `Test`-only inference time unknown.
- **Section 5, Limitations (`ortho_cas.tex:332`):** `"We used Test more than once."` reads like six stitched-together disclosures with inline CIs interrupting the flow. Meanwhile, the disclosure in Appendix A (`"We required in advance that it rank the second look below the simpler system, as Test does"`) is missing from Limitations!
- **Page 7 to 8 (PDF layout):** `"Use of Language Models"` spills 3 lines onto the top of page 8 column 1 before References.
- **Appendix E / Page 11 (`ortho_cas.tex:491`, PDF page 11):** Page 11 is roughly 75% empty (Writing Guide AP.2). Table 8 caption introduces a *seventh* `Real val` variant (`"2,640 queries with short candidate lists, 2.3 images on average"`) with no explanation of how it was built.

---

## 2. Criterion Scores (1 to 10)

| Criterion | Score | Reason | Verbatim Evidence |
|---|---:|---|---|
| **(a) Story and motivation** | **8/10** | The central tension (train on synthetic data vs. keep a released model) is concrete, compelling, and drives the abstract, intro, experiments, and conclusion. It loses points because the title advertises orthogonal adaptation and three stages while leaving validation-to-test transfer out, and the acronym `ORTHO-CAS` is never connected back to the method. | `"Each component of a search system therefore raises the same question: should we train it on synthetic data or use a released model as it is?"` (`ortho_cas.tex:50`) |
| **(b) Clarity for a first-time reader** | **6/10** | Plain vocabulary makes individual sentences easy to follow, which is strong for a course report. However, a CV classmate still hits repeated gaps: seven shifting `Real val` variants, unexplained terms (`dual encoder`, `reranker`, `late-interaction`, `entropic matching`, `WiSE-FT`), magic constant `1.5`, and unclear mechanics like how a captioning model scores a query. | `"The second is a late-interaction retriever (Ops-ColQwen3-4B) and its stricter reranker instruction."` (`ortho_cas.tex:460`) / `"with a captioning model that measures how well the image predicts the query."` (`ortho_cas.tex:288`) |
| **(c) Paragraph structure and flow** | **7/10** | Most paragraphs make one point, and placing Related Work before the Conclusion preserves narrative flow (Writing Guide S.8). The main flaws are a few overloaded paragraphs (`Strength of the frozen encoder`, `We used Test more than once`), an uneven Section 4 (4.2 has six paragraphs; 4.3 has two), and an almost empty page 11. | `"\paragraph{Strength of the frozen encoder.} The gain from training the encoder depends on the baseline. \citet{denteh2026smartlab} report 90.89 mAP on Test..."` (`ortho_cas.tex:264`) |
| **(d) Sentence quality and style** | **7/10** | Direct, hype-free academic English with consistent simple present tense, no contractions, and zero em-dashes in prose. Deductions for a flat, uniform short-sentence cadence in Sections 2 and 4 that reads mildly AI-smoothed, plus occasional vague phrasing (`"how much more likely"`, `"for which"`). | `"The benchmark has 1,978 text queries and a gallery of 36,773 real images. Each query has exactly one correct image. A system returns ten images per query..."` (`ortho_cas.tex:85`) |
| **(e) Concision** | **8/10** | Very tight overall: the main body finishes cleanly halfway down page 7, Related Work is three crisp paragraphs, and filler phrasing like "in order to" or "it is worth noting that" is rare. Small cuts remain in the zero-weight WiSE-FT aside and redundant disclaimers repeated across captions and body. | `"During training we also mix in the frozen embedding, in the spirit of WiSE-FT \citep{wortsman2022wiseft}. At inference the best mixing weight on both validation sets is zero, so \cref{eq:sim} omits it."` (`ortho_cas.tex:121`) |
| **(f) Terminology and consistency** | **6/10** | The biggest drag on precision: seven variants of `Real val` with shifting query/gallery definitions, `s_{qj}` reused for both raw and price-adjusted scores, `Figure 1` using a different query example than the text, `Test` vs. `"the test set"`, and 1-decimal vs. 2-decimal reporting mixed inside running text. | `"price-adjusted scores, which we again write as $s_{qj}$."` (`ortho_cas.tex:180`) / `"The one-frame column here uses 2,640 queries with short candidate lists, 2.3 images on average"` (`ortho_cas.tex:491`) |
| **(g) Presentation of results and claims** | **6/10** | Disclosures are unusually honest for a student report (16 submissions, single seed, unexplained 48.5 gap, 96.74 excluded). Still, several headlines outrun their tables: comparing a joint system against non-joint systems in Table 2, calling four point-estimate sign flips "opposite effect" when two have CIs crossing zero, omitting the 30% mixed-machine scores from Table 3, and analyzing the non-final 8B row in Section 4.5. | `"Its mAP is higher than that of every listed system that ranks each query separately, although part of this margin comes from matching."` (`ortho_cas.tex:220`) |
| **(h) Figure and table captions** | **6/10** | Captions are accurate and try to be self-contained, and Table 4's caption does a good job guiding the reader. However, Figure 2, Table 2, and Table 3 captions cram multiple unrelated caveats and cross-references together, Table 1 bolds the non-method row, Table 7 uses `"the system of that time"`, and Table 8 drops an unexplained `2,640`. | `"Two rows are not exact counterparts: the second compares Real val without matching to Test with matching, and the fifth also contains slightly different fusion weights on Test (\cref{sec:limitations}). The first row uses the fusion weight of the Test submission, so it shows +0.95 instead of the +1.45 in \cref{tab:synthetic}."` (`ortho_cas.tex:281`) |

### What 10/10 Would Look Like for the Lowest Three (plus Captions)

- **(b) Clarity for a first-time reader:** Every retrieval concept (`dual encoder`, `reranker`, `late-interaction`, `entropic matching`, `WiSE-FT`, `captioning-model scoring`) gets a plain half-sentence definition on first use; `ORTHO-CAS` is explicitly mapped to its three components when introduced; the `Real val` protocol is introduced once as a compact summary table (name, queries, gallery, frames/video, purpose) and referenced by exact name thereafter; and every magic number (`1.5`, `0.6/0.4`, `0.7/0.3`) gets a brief rationale.
- **(f) Terminology and consistency:** One running query example matches across Abstract, Intro, and Figure 1; `s_{qj}` and price-adjusted `\tilde{s}_{qj}` have distinct symbols; `Test`, `Synthetic val`, and `Real val` (plus its named subsets) are used identically everywhere; and decimal precision follows one explicit rule (e.g., 2 decimals in tables, 1 decimal for deltas in prose, except where 0.05 precision matters).
- **(g) Presentation of results and claims:** Headline claims match the exact controlled comparison (`ORTHO-CAS` vs. joint systems, or `2B no matching` vs. non-joint systems; "four point estimates flip sign, two with CIs excluding zero"); data-quality caveats like the 30% mixed-machine scores sit next to the affected Table 3 row; the Test-outcome check on `paired Real val` appears in Limitations; and Section 4.5 analyzes `ORTHO-CAS` (96.54) itself.
- **(h) Figure and table captions:** Each caption states the takeaway in one short sentence and explains only the visual encodings needed to read the plot/table, moving methodological caveats to one dedicated footnote or the matching subsection rather than piling four exceptions into a five-sentence caption.

---

## 3. Section-by-Section Scores

| Section | Score | Main Weakness | Best Sentence or Passage |
|---|---:|---|---|
| **Abstract** | **7.5/10** | Uses `dual encoder`, `reranker`, `mAP`, and `R@1` before explaining them, and folds lowercasing/sentence windows into "Synthetic training". | `"Each component of a search system therefore raises the same question: should we train it on synthetic data or use a released model as it is?"` |
| **1. Introduction** | **8/10** | Never decodes `ORTHO-CAS` or briefly contrasts how a retriever and reranker read inputs; slightly understates the validation-transfer theme compared to the abstract. | `"Clothing alone does not identify the correct image, because the same man may appear a few seconds earlier, walking normally past the same car."` |
| **2. Task and Data** | **6.5/10** | Uniform short-sentence cadence; ambiguous `"1,978 of its images"`, unexplained `"2025 edition"` annotations, and no clarity on video-level vs. query-level splitting of the first 300 videos. | `"Every query therefore has a closely related wrong image in the gallery, namely the other frame of the same video."` |
| **3. Method (3.1 to 3.3)** | **7/10** | Overloads `s_{qj}`; unexplained `1.5` constant and `entropic matching`; confusing `WiSE-FT` aside; `0.6/0.4` vs. equal-weight recall mismatch; vague reranker score definition. | `"In a random training batch, clothing and scene are often enough to find the correct image, so a standard contrastive loss gives the encoder little reason to represent the action."` |
| **4.1 Main Results** | **7/10** | Compares joint `ORTHO-CAS` against non-joint systems in prose; leaves `late-interaction retrievers` undefined and ActPair's `93.66` unexplained in Table 2. | `"It does not change R@10, because it only reorders images that are already among the top ten."` |
| **4.2 Effect of Synthetic Training** | **6/10** | Bloated to six paragraphs by two side topics (`Strength of the frozen encoder`, `Effect of the two heads`); unconvincing `2 to 37` logit-gap claim on 20 synthetic queries; omits why `xiilab2026prc` got weight 0 on the released 8B model. | `"Our result therefore applies to replacing a strong released reranker by a trained one, and not to fine-tuning in general."` |
| **4.3 Effect of One-to-One Matching** | **7.5/10** | Too brief/assertive on `"0.06 to 0.22 mAP"` without giving context, and slightly downplays the statistically significant `+1.07` gap over Greedy on one-frame `Real val`. | `"If one of the two queries is easy, it takes its own image, which leaves the correct image for the other query."` |
| **4.4 Validation Compared with Test** | **7/10** | Figure 2 caption is overloaded; `"four of the six"` does not distinguish point-estimate flips from CI-separated flips; unclear how the `"captioning model"` scores a query. | `"A confidence interval does not reveal this problem, because it only reflects the choice of queries within Real val and not the difference between Real val and Test."` |
| **4.5 Remaining Errors** | **7/10** | Analyzes the non-final 8B row (`1,857 / 99 / 22`) instead of `ORTHO-CAS` (`1,864 / 97 / 17`); potential overlap ambiguity between `one-frame Real val` and `holdout` in the 87-error count. | `"Other errors cannot be avoided, because the captions describe a black frame or are identical for two images."` |
| **4.6 Computational Cost** | **7.5/10** | Bundles validation into the 5.5-hour A40 inference runtime, so readers cannot tell `Test`-only runtime or retriever cost. | `"It reaches 92.60 mAP and is the better choice when compute is limited."` |
| **5. Limitations** | **6.5/10** | `"We used Test more than once."` reads like a flattened checklist; omits Appendix A's disclosure that `paired Real val` was gated on matching Test's `second look` sign. | `"Neither holds in a live search system, for which our results without matching are the relevant ones."` |
| **6. Related Work** | **8.5/10** | Almost nothing wrong; follows Writing Guide S.8 and S.9 cleanly. Minor: `"bank of queries"` could be one phrase clearer, and `"prob. of 'yes'"` conflicts slightly with Section 3.2's phrasing. | `"We do not claim these ideas as new. Our work adds a comparison of synthetic training between components and a study of which validation gains hold on the test set."` |
| **7. Conclusion** | **8.5/10** | Strong, goes beyond the abstract (Writing Guide S.10) with concrete advice and a forward-looking question. Very minor wobble: `"on the test set"` vs. `Test`. | `"A small set of real images with independently written captions would have helped us more than several of the refinements we built."` |
| **Appendix (A to E)** | **6/10** | Page 11 is 75% empty; Appendix E introduces an unexplained 2,640-query subset; Table 7 says `"the system of that time"`; Appendix A hides a key Test-use disclosure; Appendix C hides the 30% mixed-machine caveat affecting Table 3. | `"In general, a better shortlist no longer matters once the correct image is within reach of a strong reranker."` |

---

## 4. Prioritized Improvements

Ordered by effect on the reader. Every replacement preserves all numbers, citations, and disclosures, avoids dashes as punctuation in prose, avoids hype, and keeps `Test`, `Synthetic val`, and `Real val`.

### 1. [HIGH] Unify the seven `Real val` variants into a single reference summary (Structural + Missing Explanation)

- **Where:** `ortho_cas.tex:96-99` (Section 2) and `ortho_cas.tex:389` (Appendix A)
- **What is wrong:** Across the paper, a reader encounters seven different `Real val` setups: full (5,320 queries), one-frame (1,064/frame averaged over 5), selection/reported halves of the first 300 videos (1,500 queries total against 5,320 images), holdout (764 videos, gallery unstated), paired (2,128 queries), `"a second set of 1,064 Real val queries"` (Appendix D), and `"2,640 queries with short candidate lists"` (Appendix E). It is very hard to keep track of which numbers are comparable.
- **Exact current text (`ortho_cas.tex:389`):**
```latex
\paragraph{Real val variants.} Reranker decisions use the first 1,500 queries of Real val, which come from 300 videos, against all 5,320 images. One-frame Real val keeps, for each frame index, the queries and the 1,064 images with that index, and averages the five results. The holdout has one query from each of the other 764 videos. Intervals use 2,000 bootstrap samples, of queries for the first reranker experiments and of whole videos for one-frame, holdout and paired results. Two images count as near-duplicates if their $16\times16$ grayscale thumbnails have a cosine above 0.95. We also considered paired Real val (\cref{sec:matching}) for choosing settings. We required in advance that it rank the second look below the simpler system, as Test does. It did not, so we did not use it for this purpose.
```
- **Suggested action + replacement text:** Add a compact 7-row summary table right in Appendix A (`Real val variant | Queries | Gallery | Frames per video | Used in`) so readers can look up every variant at once, and rewrite the paragraph to point to it cleanly (while also moving the `paired Real val` Test-check sentence into Section 5, Limitations):
```latex
\paragraph{Real val variants.} We evaluate on several subsets of Real val to match different questions: full Real val (5,320 queries against 5,320 images, five frames per video) for encoder comparisons; the first 300 videos (1,500 queries against all 5,320 images), split in half into 750 selection and 750 reported queries, for early reranker decisions; one-frame Real val (1,064 queries against the 1,064 images sharing the same frame index, averaged across all five frame indices) to remove near-duplicates; the holdout (one query from each of the remaining 764 videos; gallery definition omitted in our notes [verify before finalizing]) as a second check; paired Real val (2,128 queries from the two least similar frames per video) to mimic same-video distractors; a second 1,064-query subset for \cref{tab:negative}; and a 2,640-query subset with short candidate lists (2.3 images on average) for \cref{tab:matching}. Confidence intervals use 2,000 bootstrap samples, resampling queries for the first reranker experiments and whole videos for one-frame, holdout and paired evaluations. Two images count as near-duplicates when their $16\times16$ grayscale thumbnails have cosine similarity above 0.95.
```
*(Note: replace the bracketed note `[verify before finalizing]` with the actual holdout gallery size before submission; I did not invent a number.)*

---

### 2. [HIGH] Fix the Figure 2 caption density and separate caveats cleanly

- **Where:** `ortho_cas.tex:281` (Figure 2 caption)
- **What is wrong:** Five dense sentences pile three different exception notes and a cross-reference to Table 3 into the caption, recreating the "caveat on almost every number" feel.
- **Exact current text (`ortho_cas.tex:281`):**
```latex
  \caption{Change in mAP predicted on Real val (circles, 95\% confidence intervals) and measured on Test (diamonds) for six refinements with a predicted effect below three points. Four of the six change sign. The last three rows use one-frame Real val. Two rows are not exact counterparts: the second compares Real val without matching to Test with matching, and the fifth also contains slightly different fusion weights on Test (\cref{sec:limitations}). The first row uses the fusion weight of the Test submission, so it shows +0.95 instead of the +1.45 in \cref{tab:synthetic}.}
```
- **Replacement text:**
```latex
  \caption{Predicted change in mAP on Real val (blue circles, 95\% confidence intervals) versus measured change on Test (orange diamonds) for six refinements predicted to move mAP by under three points. Four point estimates flip sign, though two of those Real val intervals include zero. The bottom three rows use one-frame Real val; the top three use the reported half with all frames. Exceptions: row 1 uses the Test fusion weight (+0.95 rather than +1.45 in \cref{tab:synthetic}), row 2 compares Real val without matching to Test with matching, and row 5 also changes fusion weights on Test (\cref{sec:limitations}).}
```

---

### 3. [HIGH] Rewrite `Strength of the frozen encoder` (Section 4.2) so it has one clear point and proper structure

- **Where:** `ortho_cas.tex:264`
- **What is wrong:** Four loosely stitched ideas sit inside one short paragraph (Denteh et al. baseline, unexplained 48.5-point gap, previous-edition sanity check without stating gallery size, and trained-encoder comparison to other single retrievers). Also, `"for which"` is awkward grammar.
- **Exact current text (`ortho_cas.tex:264`):**
```latex
\paragraph{Strength of the frozen encoder.} The gain from training the encoder depends on the baseline. \citet{denteh2026smartlab} report 90.89 mAP on Test for a frozen SigLIP2 that encodes four views of each image, which is 48.5 points above our frozen encoder with a single view. We have not run their four-view encoding and cannot explain this gap. Our frozen encoder does reach 76.9 mAP on the 1,978 images of the previous edition, which suggests that our implementation works. Our trained encoder is close to other single retrievers on this benchmark, for which \citet{pham2026falcon} report 73 to 78 mAP and \citet{nguyen2026actpair} report 81.7.
```
- **Replacement text:** *(also shown in Section 5 below as Full Rewrite #1)*
```latex
\paragraph{Baseline strength and the 48.5-point gap.} How much synthetic training appears to help depends on the starting point of the frozen encoder. Using a four-view frozen SigLIP2, \citet{denteh2026smartlab} report 90.89 mAP on Test, which is 48.5 points above our single-view frozen score of 42.37. We have not reproduced their four-view encoding and cannot explain this gap. On the 1,978 images of the previous edition, our frozen encoder reaches 76.9 mAP, which suggests that our implementation behaves reasonably there, although that set is much smaller than the 36,773-image Test gallery. After training, our single retriever reaches 78.08 mAP, in line with other single retrievers on this benchmark, where \citet{pham2026falcon} report 73 to 78 mAP and \citet{nguyen2026actpair} report 81.7.
```

---

### 4. [HIGH] Rewrite `We used Test more than once.` (Section 5) and add the missing `paired Real val` disclosure

- **Where:** `ortho_cas.tex:332` (plus relocating the last two sentences of `ortho_cas.tex:389`)
- **What is wrong:** Six disclosures sit in a breathless, choppy sequence with inline confidence intervals breaking the sentence flow. Worse, Appendix A hides a directly relevant disclosure: the authors rejected `paired Real val` for setting selection because it failed to match Test's ranking of `second look`.
- **Exact current text (`ortho_cas.tex:332`):**
```latex
\paragraph{We used Test more than once.} We submitted 16 different systems (\cref{app:submissions}). We never set a weight from a Test score, but two design decisions followed one: we dropped the trained reranker, and we kept the enlarged view for the 8B system after it had helped the 2B system. On the reported half of Real val, the gain of this second choice was not conclusive (+0.48 $[-0.05, +1.09]$), although the holdout supported it (+0.56 $[+0.07, +1.12]$). We also inspected Test inputs. The length of the queries and the size of the images motivated the sentence windows and the enlarged view, and before some submissions we counted how many rank-1 images had changed. A strict reading of the rules excludes such uses, and our later Test scores may be optimistic.
```
- **Replacement text:** *(also shown in Section 5 below as Full Rewrite #2)*
```latex
\paragraph{Repeated use of Test.} Over the course of the project we submitted 16 distinct systems to Test (\cref{app:submissions}). Although we never tuned a numerical weight against a Test score, Test outcomes shaped three choices. First, we dropped the fine-tuned 2B reranker after it underperformed on Test. Second, we kept the enlarged view for the 8B system after it helped the 2B system on Test, even though its gain on the reported half of Real val was inconclusive (+0.48 $[-0.05, +1.09]$; holdout +0.56 $[+0.07, +1.12]$). Third, we declined to use paired Real val for choosing settings because it failed a check requiring it to rank the second look below the simpler system, as Test did (\cref{app:settings}). We also inspected Test inputs directly: query lengths and image sizes motivated sentence windows and enlarged views, and before some submissions we counted how many rank-1 predictions changed. Under a strict reading of the challenge rules, these uses are disallowed, so our later Test scores may be optimistic.
```

---

### 5. [HIGH] Define `dual encoder`, `reranker`, and `ORTHO-CAS` where readers first meet them

- **Where:** `ortho_cas.tex:50` (Abstract) and `ortho_cas.tex:66` (Introduction)
- **What is wrong:** First-time readers outside retrieval do not immediately know why a `dual encoder` and a `reranker` behave differently until Section 3, and the acronym `ORTHO-CAS` is never mapped to its three components anywhere in the body.
- **Exact current text (`ortho_cas.tex:66`):**
```latex
Our system, \method, applies this rule in three stages (\cref{fig:pipeline}). First, the trained retriever and a released embedding model select 50 candidate images for each query. Second, released rerankers compare the query with each candidate in detail. Third, an assignment step resolves conflicts between queries that choose the same image, which is possible because each image in the benchmark answers at most one query.
```
- **Replacement text:**
```latex
Our system, \method, applies this rule in three stages (\cref{fig:pipeline}). First, a fast dual encoder trained with orthogonal appearance and action vectors combines with a released embedding model to shortlist 50 candidate images per query, embedding queries and images separately. Second, zero-shot released rerankers read each query and candidate image jointly to compare them in detail. Third, a collision-aware assignment step resolves conflicts whenever two queries pick the same image, using the benchmark rule that each image answers at most one query.
```

---

### 6. [HIGH] Align Table 2 caption and Section 4.1 comparison with `Joint = yes` vs. `Joint = no`

- **Where:** `ortho_cas.tex:196` and `ortho_cas.tex:220`
- **What is wrong:** Section 4.1 claims `"Its mAP is higher than that of every listed system that ranks each query separately"`, yet compares a `Joint = yes` score (96.54) against `Joint = no` systems (max 95.41, FaLCon, which even has a higher R@1 of 94.44). Also, Table 2's caption mentions ActPair's `93.66` with zero explanation of why `90.14` appears in the table, and `"late-interaction retrievers"` is undefined.
- **Exact current text (`ortho_cas.tex:196`):**
```latex
  \caption{Published results on Test. ``Joint'' marks systems that match all queries together. We submitted after the challenge closed, so our scores are not ranked entries. The systems use different training data, so this is not a controlled comparison. The ActPair team has 93.66 mAP on the final leaderboard. $^{\dagger}$Run by \citet{denteh2026smartlab}. $^{\ddagger}$From the challenge overview \citep{tang2026aicity}.}
```
- **Replacement text:**
```latex
  \caption{Published results on Test. ``Joint'' marks systems that match all queries together rather than ranking each query independently. Our scores are post-challenge submissions and are not officially ranked, and systems differ in training data, so comparisons are not controlled. The ActPair paper reports 90.14 mAP (listed here), while the same team reached 93.66 mAP on the final leaderboard. $^{\dagger}$Run by \citet{denteh2026smartlab}. $^{\ddagger}$From \citet{tang2026aicity}.}
```
- **Exact current text (`ortho_cas.tex:220`):**
```latex
\Cref{tab:prior} compares \method with published results. Its mAP is higher than that of every listed system that ranks each query separately, although part of this margin comes from matching. The two best entries also match queries jointly and are 1.8 and 2.8 mAP ahead of ours. One of them \citep{phamduy2026protocol} uses the same released 8B reranker, so its advantage must come from other parts. It combines three late-interaction retrievers and gives the reranker a stricter instruction. We tested versions of both ideas, but neither improved our system on validation data (\cref{app:negative}).
```
- **Replacement text:**
```latex
\Cref{tab:prior} places \method among published entries. Without matching, our only tested score on Test is the 2B baseline at 91.02 mAP, which falls behind the strongest independent-ranking systems such as FaLCon (95.41 mAP) and SMART Lab (94.78 mAP). With joint matching, \method reaches 96.54 mAP, sitting between STAR (93.67) and the two leading joint systems, which remain 1.8 and 2.8 mAP ahead (and FaLCon still leads \method in R@1 by 0.20 points). Because \citet{phamduy2026protocol} use the same released 8B reranker, their margin must come from other stages: they combine three late-interaction retrievers (which compare token-level embeddings rather than a single vector per image) and give the reranker a stricter instruction. Versions of both ideas failed to improve our validation scores (\cref{app:negative}).
```

---

### 7. [MEDIUM] Disambiguate `s_{qj}` and explain `1.5` and `entropic matching` in Section 3.3

- **Where:** `ortho_cas.tex:176-184`
- **What is wrong:** `s_{qj}` denotes both the raw fusion score (Eq. 3) and the price-adjusted score (Eq. 4). `"dual variables of an entropic matching problem"` is jargon without intuition, and `1.5` appears out of nowhere.
- **Exact current text (`ortho_cas.tex:176-184`):**
```latex
\paragraph{Image prices.} The first step makes popular images less attractive. Each image $j$ receives a price $\lambda_j\ge 0$, and each query ranks the images by $s_{qj}-t\lambda_j$, where $t$ is a temperature. An image that only one query wants keeps a price of zero. An image that several queries want becomes more expensive for all of them, so the query with the best alternative gives it up first. We obtain the prices as the dual variables of an entropic matching problem \citep{cuturi2013sinkhorn} in which each image can be used at most once (\cref{app:settings}).

\paragraph{One-to-one matching.} The second step selects the image at rank~1 for each query. We solve a minimum-cost matching on the price-adjusted scores, which we again write as $s_{qj}$. Giving image $j$ to query $q$ costs
\begin{equation}
  C_{qj} = \bigl(1.5-\hat{H}_q\bigr)\bigl(s_q^{\max}-s_{qj}\bigr),
  \label{eq:cost}
\end{equation}
where $s_q^{\max}$ is the best score of query $q$ and $\hat{H}_q\in[0,1]$ is the normalized entropy of the softmax over its top ten scores. The entropy is low when the query clearly prefers one image, so moving a confident query away from its first choice costs more. A query may also keep its first choice at a fixed cost $\Delta_0(1-\hat{H}_q)$, even if another query uses the same image, so that it is never forced onto an unrelated image. The matched image moves to rank~1, and the other images keep their order.
```
- **Replacement text:**
```latex
\paragraph{Image prices.} The first step discourages popular images from dominating multiple queries. Each image $j$ receives a price $\lambda_j\ge 0$, giving adjusted scores $\tilde{s}_{qj}=s_{qj}-t\lambda_j$, where $t$ is a temperature. Images desired by only one query keep price zero, while contested images become costlier so the query with the strongest alternative yields first. The prices are computed as the Lagrange multipliers (dual variables) of a smoothed optimal-transport problem \citep{cuturi2013sinkhorn} that caps total assignment to each image at one (\cref{app:settings}).

\paragraph{One-to-one matching.} The second step picks the rank-1 image for each query via minimum-cost matching on the adjusted scores $\tilde{s}_{qj}$. Assigning image $j$ to query $q$ costs
\begin{equation}
  C_{qj} = \bigl(1.5-\hat{H}_q\bigr)\bigl(\tilde{s}_q^{\max}-\tilde{s}_{qj}\bigr),
  \label{eq:cost}
\end{equation}
where $\tilde{s}_q^{\max}$ is the top adjusted score for query $q$ and $\hat{H}_q\in[0,1]$ is the normalized entropy of the softmax over its top ten scores. Confident queries have low entropy and therefore pay more to move off their first choice; the offset $1.5$ keeps the multiplier positive (at least $0.5$) even for a flat score distribution. A query may also stay on its first choice at a fixed slack cost $\Delta_0(1-\hat{H}_q)$, even if another query takes that image, to avoid forcing it onto an unrelated candidate. The matched image is placed at rank~1, preserving the relative order of the rest.
```

---

### 8. [MEDIUM] Surface Table 3's 30% mixed-machine caveat and clarify the `Real val` row basis

- **Where:** `ortho_cas.tex:228` (Table 3 caption)
- **What is wrong:** Appendix C discloses that for `Trained 2B, top 50`, `"about 30% of the scores came from an earlier run of the same model on another machine"`, yet Table 3 (which reports `-0.93` from that exact run) omits it. Also, the caption does not note that `Real val` here uses all five frames per video, unlike Table 1's `one-frame Real val`.
- **Exact current text (`ortho_cas.tex:228`):**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the encoder on both sets, but it helps the reranker only on Real val. On Test, the change for the encoder also includes lowercasing and sentence windows, which alone add 2.0 mAP on Real val. Real val results use all 5,320 queries for the encoder and the 750 queries of the reported half, without matching, for the reranker.}
```
- **Replacement text:**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the encoder on both sets, but helps the reranker only on Real val. On Test, the encoder delta also includes lowercasing and sentence windows (+2.0 mAP on Real val alone). Real val uses all five frames per video here (5,320 queries for the encoder; 750 reported-half queries without matching for the reranker), unlike Table~\ref{tab:ladder}. For ``Test, top 50, matching,'' roughly 30\% of trained-reranker scores came from an earlier run on a different machine (\cref{app:submissions}).}
```

---

### 9. [MEDIUM] Clarify reranker scoring (`yes` vs. `no`) and the `WiSE-FT` aside in Section 3

- **Where:** `ortho_cas.tex:121` and `ortho_cas.tex:130`
- **What is wrong:** In `ortho_cas.tex:121`, `"in the spirit of WiSE-FT"` misstates what WiSE-FT does (post-hoc weight interpolation, not training-time embedding mixing) and gives no mixing weight. In `ortho_cas.tex:130`, `"how much more likely"` leaves ambiguous whether the score is a probability difference, ratio, or log-odds (logit difference).
- **Exact current text (`ortho_cas.tex:121`):**
```latex
During training we also mix in the frozen embedding, in the spirit of WiSE-FT \citep{wortsman2022wiseft}. At inference the best mixing weight on both validation sets is zero, so \cref{eq:sim} omits it.
```
- **Replacement text:**
```latex
During training we also interpolate the adapted embedding with the frozen embedding (analogous in output space to WiSE-FT \citep{wortsman2022wiseft}); because the best inference mixing weight is zero on both validation sets, \cref{eq:sim} omits it.
```
*(Verify exact training mixing weight or schedule if you want it stated here.)*
- **Exact current text (`ortho_cas.tex:130`):**
```latex
Its score is how much more likely it considers the answer ``yes'' than ``no''.
```
- **Replacement text:**
```latex
Its score is the model's preference for the token ``yes'' over ``no'' (following \citet{lin2024vqascore}; see implementation note for exact logit vs.\ probability scaling).
```
*(State explicitly whether it is `logit(yes) - logit(no)` or `P(yes) - P(no)`, and match Related Work `ortho_cas.tex:343`, which currently says `"probability of 'yes'"`.)*

---

### 10. [MEDIUM] Clarify `"2025 edition"` annotations and video- vs. query-level split in Section 2

- **Where:** `ortho_cas.tex:87` and `ortho_cas.tex:99`
- **What is wrong:** `"the training annotations of the 2025 edition"` lacks a citation and does not clarify what those annotations supply. `"split them in half"` omits whether the split groups frames by video (important given the 72% near-duplicate rate).
- **Exact current text (`ortho_cas.tex:87`):**
```latex
A quarter of these images come from the training annotations of the 2025 edition, and we find the others with frozen SigLIP2 features.
```
- **Replacement text:**
```latex
A quarter of these counterfactual images come directly from the training annotations of the 2025 edition of the benchmark \citep{yang2025beyond}, and we mine the remaining three quarters using frozen SigLIP2 similarity (\cref{app:settings}).
```
- **Exact current text (`ortho_cas.tex:99`):**
```latex
To choose settings for the reranking and assignment stages, we take the queries of the first 300 videos and split them in half. We select settings on one half and report results on the other half, with 95\% confidence intervals from a paired bootstrap.
```
- **Replacement text:**
```latex
To choose settings for the reranking and assignment stages, we take the 1,500 queries from the first 300 videos and split them into two halves (750 queries each). We tune settings on one half and report results on the other, with 95\% confidence intervals from a paired bootstrap that resamples queries or videos together with both compared systems (\cref{app:settings}).
```
*(Confirm whether the 1,500 queries were split by video or by query, and specify explicitly.)*

---

### 11. [MEDIUM] Clarify the captioning-model score in Section 4.4 and separate the two ideas cleanly

- **Where:** `ortho_cas.tex:288`
- **What is wrong:** `"a captioning model that measures how well the image predicts the query"` is opaque; readers do not know what signal is computed. Also, the paragraph switches abruptly into statement check without tying the two opposite-sign errors back to the lesson.
- **Exact current text (`ortho_cas.tex:288`):**
```latex
Two examples show errors in both directions. The first is a \emph{second look} at the 40\% least certain queries. It rescores them with the enlarged view and with a captioning model that measures how well the image predicts the query. It gains 1.4 mAP on one-frame Real val and 1.0 on the holdout, but loses 0.15 on Test. The second is a \emph{statement check}, in which Qwen3-8B \citep{yang2025qwen3} splits the query into five or six short statements, such as ``a person in a red shirt is walking''. The 8B reranker then scores each statement on the top five images. It loses 0.07 mAP $[-0.33, +0.13]$ on one-frame Real val and 0.33 $[-0.65, -0.07]$ on the holdout, but gains 0.20 on Test. This gives 96.74 mAP, our highest score. We do not include the statement check in \method, because our validation data gave no reason to choose it.
```
- **Replacement text:**
```latex
Two refinements illustrate prediction errors in opposite directions. A \emph{second look} revisits the 40\% least certain queries, rescoring them with the enlarged view and a captioning model's score for how well the image accounts for the query text. That refinement gains 1.4 mAP on one-frame Real val and 1.0 on the holdout, yet loses 0.15 on Test. Conversely, a \emph{statement check} uses Qwen3-8B \citep{yang2025qwen3} to split each query into five or six short statements (such as ``a person in a red shirt is walking'') and asks the 8B reranker to score every statement on the top five candidates. It loses 0.07 mAP $[-0.33, +0.13]$ on one-frame Real val and 0.33 $[-0.65, -0.07]$ on the holdout, yet gains 0.20 on Test to reach 96.74 mAP, our highest Test score. We exclude the statement check from \method because validation provided no basis to adopt it.
```

---

### 12. [MEDIUM] Smooth the flat short-sentence drumbeat in Section 2 (`Task`)

- **Where:** `ortho_cas.tex:85`
- **What is wrong:** Seven short declarative sentences in a row create a stiff, primer-like rhythm.
- **Exact current text (`ortho_cas.tex:85`):**
```latex
\paragraph{Task.} The benchmark has 1,978 text queries and a gallery of 36,773 real images. Each query has exactly one correct image. A system returns ten images per query and is evaluated by mean average precision (mAP) over these ten images and by recall at rank $k$ (R@$k$). We call this set \textbf{Test}. Its queries come from 989 videos of unintentional events \citep{epstein2020oops}. Each video contributes two images, one before and one after something goes wrong \citep{yang2025beyond}, and all other gallery images are distractors. Every query therefore has a closely related wrong image in the gallery, namely the other frame of the same video.
```
- **Replacement text:**
```latex
\paragraph{Task.} The evaluation split, which we call \textbf{Test}, contains 1,978 text queries paired with a gallery of 36,773 real images, with exactly one correct image per query. Systems return ten ranked images per query and are scored by mean average precision over those ten ranks (mAP) and recall at rank $k$ (R@$k$). The queries come from 989 videos of unintentional events \citep{epstein2020oops}, each contributing one frame before and one frame after the anomaly \citep{yang2025beyond}; the remaining gallery images are distractors. As a result, every query faces a hard wrong image depicting the same person and scene in the paired frame of the same video.
```

---

### 13. [MEDIUM] Stop bolding the non-method row in Table 1 and specify why `One-frame Real val` has dashes

- **Where:** `ortho_cas.tex:144-169`
- **What is wrong:** Boldface on `96.74`, `94.59`, `99.19` makes `+ statement check` visually look like the paper's headline result, contradicting the caption (`"The last row is not part of ORTHO-CAS"`). Also, `tab:submissions` has the same visual clash (`ortho_cas.tex:445-450`).
- **Exact current text (`ortho_cas.tex:144`):**
```latex
  \caption{Results on Test. Within each block, every row adds one step to the row above. The second block starts from a new shortlist and a new reranker. A dash means not measured. The last row is not part of \method (\cref{sec:transfer}).}
```
- **Replacement text:**
```latex
  \caption{Results on Test. Within each block, every row adds one step to the row above; the second block switches to the two-retriever shortlist and the 8B reranker. Dashes indicate configurations not evaluated on one-frame Real val. Bold marks \method; the final row is shown for completeness and is excluded from \method (\cref{sec:transfer}).}
```
*(In the table body, move `\textbf{...}` onto the `\method` row or drop column-wise bolding on `+ statement check`.)*

---

### 14. [MEDIUM] Update Section 4.5 to break down `ORTHO-CAS` rather than the non-final 8B row

- **Where:** `ortho_cas.tex:295`
- **What is wrong:** Readers expect the error breakdown to describe the final system (`ORTHO-CAS`: 94.24 R@1, 99.14 R@5, 99.49 R@10), not the intermediate row above it (`8B without enlarged view`).
- **Exact current text (`ortho_cas.tex:295`):**
```latex
Most remaining errors on Test are confusions between a few similar images. For the 8B system without the enlarged view, the reported recall values imply that the correct image is at rank 1 for 1,857 of the 1,978 queries, at ranks 2 to 5 for 99, and lower or missing for only 22. A longer shortlist would therefore help little.
```
- **Replacement text:**
```latex
Most remaining errors on Test are confusions among a few high-ranked images. For \method (94.24 R@1, 99.14 R@5, 99.49 R@10), the reported recalls imply that out of 1,978 queries, the correct image appears at rank~1 for 1,864, at ranks 2 to 5 for 97, at ranks 6 to 10 for 7, and outside the top ten for only 10. A longer shortlist would therefore offer little headroom.
```
*(Double-check exact rounding against raw unrounded counts: `1978 * 0.9424 = 1864.07`, `1978 * 0.9914 = 1960.99`, `1978 * 0.9949 = 1967.91`.)*

---

### 15. [LOW] Fix Table 7's vague baseline label (`"the system of that time"`)

- **Where:** `ortho_cas.tex:463`
- **What is wrong:** `"against the system of that time"` forces the reader to guess which row of Table 1 or Table 6 was the reference baseline for each idea.
- **Exact current text (`ortho_cas.tex:463`):**
```latex
  \caption{Ideas tested on validation data only. Changes are in mAP on the reported half, with 95\% intervals, against the system of that time. No interval was computed for listwise reranking.}
```
- **Replacement text:**
```latex
  \caption{Ideas tested on validation data only. Deltas are in mAP on the reported half of Real val (with 95\% confidence intervals) relative to the active system at the time each idea was tested (2B rows compare against the 2B pipeline; remaining rows compare against the 8B pipeline). No interval was computed for listwise reranking.}
```

---

### 16. [LOW] Fix PDF layout blemishes (orphan, column spill, almost-empty page 11) and Figure 1 query mismatch

- **Where:** `ortho_cas.tex:54` (Figure 1), `ortho_cas.tex:75` (page 2 orphan), `ortho_cas.tex:355` (page 8 spillover), `ortho_cas.tex:486-508` (page 11)
- **What is wrong:**
  1. Page 2 top-left has a 2-word orphan `"(Section 4.4)."`.
  2. Page 8 top-left has a 3-line spillover from `"Use of Language Models"`.
  3. Page 11 is ~75% empty with only Appendix E (Writing Guide AP.2).
  4. `figures/overview.pdf` uses `"A person in a red shirt is falling on the street."`, differing from the Abstract/Intro's `"a man in a red jacket falls next to a parked car"`.
- **Suggested fix:** Pull Appendix E onto page 10 by slightly tightening `\vskip` / `[ht]` placement and `\setlength{\tabcolsep}` in Appendices B to D (or combining Tables 5 and 8 side-by-side if appropriate), trim 1 to 2 words in the last bullet of Intro to absorb `"(Section 4.4)."`, and either update Figure 1's query text or note in the caption that it is a separate example.

---

### 17. [LOW] Minor polish edits (consistency & phrasing)

1. **`ortho_cas.tex:50` (Abstract):** Mention text-input edits alongside synthetic training: `"Synthetic training (with lowercasing and sentence windows) improves our retriever, a SigLIP2 dual encoder, by more than 30 points to 78.08 mAP"` (and expand `mean average precision` / `recall at 1` if space permits).
2. **`ortho_cas.tex:125` (Second retriever):** Note why recall is reported for equal weights (`0.5/0.5`) rather than the `0.6/0.4` weights used in the pipeline, or report `0.6/0.4` recall.
3. **`ortho_cas.tex:273` (Section 4.3):** Replace `"score only 0.2 and 1.1 mAP lower than ours"` with `"score 0.21 $[-0.44, +0.02]$ and 1.07 $[-1.41, -0.74]$ mAP lower than ours"` so readers see the latter gap excludes zero, and specify what setting `"0.06 to 0.22 mAP"` spans.
4. **`ortho_cas.tex:343` (Related Work):** Align `"Using the probability of 'yes' as a matching score"` with Section 3.2's exact score definition.
5. **`ortho_cas.tex:347` (Conclusion):** `"on the test set"` -> `"on Test"` for consistency with Section 2 onward.
6. **`ortho_cas.tex:491` (Table 8 caption):** Briefly explain how the 2,640-query subset and 2.3-image short candidate lists were constructed.

---

## 5. Full Rewrites of the Two Weakest Paragraphs

### Rewrite 1: Section 4.2, `Strength of the frozen encoder` (`ortho_cas.tex:264`)

**Original:**
> **Strength of the frozen encoder.** The gain from training the encoder depends on the baseline. Denteh et al. (2026) report 90.89 mAP on Test for a frozen SigLIP2 that encodes four views of each image, which is 48.5 points above our frozen encoder with a single view. We have not run their four-view encoding and cannot explain this gap. Our frozen encoder does reach 76.9 mAP on the 1,978 images of the previous edition, which suggests that our implementation works. Our trained encoder is close to other single retrievers on this benchmark, for which Pham et al. (2026) report 73 to 78 mAP and Nguyen et al. (2026) report 81.7.

**Rewrite:**
> **Baseline strength and the 48.5-point gap.** How much synthetic training appears to help depends on the starting point of the frozen encoder. Using a four-view frozen SigLIP2, Denteh et al. (2026) report 90.89 mAP on Test, which is 48.5 points above our single-view frozen score of 42.37. We have not reproduced their four-view encoding and cannot explain this gap. On the 1,978 images of the previous edition, our frozen encoder reaches 76.9 mAP, which suggests that our implementation behaves reasonably there, although that set is much smaller than the 36,773-image Test gallery. After training, our single retriever reaches 78.08 mAP, in line with other single retrievers on this benchmark, where Pham et al. (2026) report 73 to 78 mAP and Nguyen et al. (2026) report 81.7.

### Rewrite 2: Section 5, `We used Test more than once.` (`ortho_cas.tex:332`)

**Original:**
> **We used Test more than once.** We submitted 16 different systems (Appendix C). We never set a weight from a Test score, but two design decisions followed one: we dropped the trained reranker, and we kept the enlarged view for the 8B system after it had helped the 2B system. On the reported half of Real val, the gain of this second choice was not conclusive (+0.48 [-0.05, +1.09]), although the holdout supported it (+0.56 [+0.07, +1.12]). We also inspected Test inputs. The length of the queries and the size of the images motivated the sentence windows and the enlarged view, and before some submissions we counted how many rank-1 images had changed. A strict reading of the rules excludes such uses, and our later Test scores may be optimistic.

**Rewrite:**
> **Repeated use of Test.** Over the course of the project we submitted 16 distinct systems to Test (Appendix C). Although we never tuned a numerical weight against a Test score, Test outcomes shaped three choices. First, we dropped the fine-tuned 2B reranker after it underperformed on Test. Second, we kept the enlarged view for the 8B system after it helped the 2B system on Test, even though its gain on the reported half of Real val was inconclusive (+0.48 [-0.05, +1.09]; holdout +0.56 [+0.07, +1.12]). Third, we declined to use paired Real val for choosing settings because it failed a check requiring it to rank the second look below the simpler system, as Test did (Appendix A). We also inspected Test inputs directly: query lengths and image sizes motivated sentence windows and enlarged views, and before some submissions we counted how many rank-1 predictions changed. Under a strict reading of the challenge rules, these uses are disallowed, so our later Test scores may be optimistic.

---

## 6. Claims That Appear Wrong, Confounded, or Unsupported

*(Reported separately per instructions; not silently rewritten in any suggestion above.)*

1. **"Synthetic training ... helps the retriever and hurts the reranker" as a general component-level contrast (`Abstract`, `Intro`, `Sec 4.2`, `Sec 7`).** Several confounds remain unresolved: (a) the two models differ in family, size, and training recipe (SigLIP2 SO400M encoder trained on 200k pairs with DoRA on the last 6 blocks vs. Qwen3-VL-2B reranker trained on 60k queries with LM-only LoRA at at most 384 px); (b) the 384 px vs. up to 768 px resolution mismatch noted in Limitations affects the reranker even before the enlarged view (since 296 px is only the *median* gallery side); (c) the trained 2B reranker *improved* on `Real val` (+1.45, +2.62), so the drop is specific to `Test`, not uniform; and (d) for `Test, top 50, matching`, roughly 30% of the trained reranker's scores came from an earlier run on another machine (disclosed only in Appendix C).
2. **"four of the six had the opposite effect on the test set" (`Abstract`, `Sec 4.4`, `Fig 2`).** True of the *point estimates* (`trained 2B top 20`, `trained 2B top 50`, `second look`, `statement check`), as verified in `figures/transfer.pdf`. However, two of those four (`trained 2B top 20` and `statement check`) have 95% confidence intervals on `Real val` that straddle zero, and a third (`trained 2B top 50`) compares `Real val` *without* matching to `Test` *with* matching (plus the 30% mixed-machine caveat above). Only `second look` (+1.4 vs. -0.15) is a clean, CI-separated sign flip.
3. **`Real val` delta for `enlarged view, 8B and 2B` differs slightly between Table 1 and Figure 2/Section 5.** Table 1 shows `One-frame Real val` rising from 96.61 to 97.02 (+0.41), whereas Figure 2 (whose caption says `"The last three rows use one-frame Real val"`) and Section 5 report +0.48 `[-0.05, +1.09]`. Clarify whether +0.48 is on a different subset (e.g., reported half of one-frame `Real val` vs. all 1,064 videos). Similarly, `statement check` on `One-frame Real val` drops from 97.02 to 96.96 (-0.06), while Section 4.4 reports `-0.07 [-0.33, +0.13]` (likely unrounded means, worth confirming).
4. **"`ORTHO-CAS` makes 87 rank-1 errors on one-frame Real val and the holdout" (`Sec 4.5`).** `One-frame Real val` uses all 1,064 videos (5 frames each, averaged), which *already contains* the 764 holdout videos. Clarify whether those 87 errors are counted across a union with duplicate videos, on one specific frame index, or on `300 + 764` disjoint videos.
5. **"Our frozen encoder does reach 76.9 mAP on the 1,978 images of the previous edition, which suggests that our implementation works" (`Sec 4.2`).** Retrieving among 1,978 images is 18.6x smaller than the 36,773-image `Test` gallery, so 76.9 mAP there does not rule out preprocessing or evaluation issues on `Test` (and it does not clarify whether the previous edition's distractors were excluded).
6. **"Its mAP is higher than that of every listed system that ranks each query separately" (`Sec 4.1`).** Comparing `ORTHO-CAS` (`Joint = yes`, 96.54 mAP) against `Joint = no` entries (max 95.41, FaLCon) blurs the effect of matching; the only non-joint `ORTHO-CAS` score reported on `Test` is 91.02 (4.39 points below FaLCon). Also, FaLCon's R@1 (94.44) still beats `ORTHO-CAS`'s R@1 (94.24).
7. **Missing disclosure in Limitations (`Sec 5` vs. `Appendix A`).** Appendix A reveals that `paired Real val` was gated on reproducing Test's ranking of `second look` (`"We required in advance that it rank the second look below the simpler system, as Test does. It did not, so we did not use it"`). That is a use of a Test outcome to screen a validation set and belongs in Section 5 (`Limitations`).
8. **Tiny/weakly linked evidence for reranker overconfidence (`Sec 4.2`).** `"In a sample of 20 Synthetic val queries, the average score gap between the correct image and the wrong ones grows from 2 to 37."` Twenty queries on *Synthetic* val with unstated score units cannot establish that overconfidence causes the ~1-point loss on real `Test` images.
9. **Table 4 row 2 (`"Same video, same content"`) cannot be verified as shortened (`Sec 4.5`).** Both sides use ellipses (`"..."`), so the reader cannot verify from the displayed text that the full captions actually lack a distinguishing detail.
10. **Unclear `Test`-only runtime (`Sec 4.6`).** `"The whole run, including validation, takes about 5.5 hours"` mixes `Test` and validation runtimes.
11. **Minor claim/evidence mismatch on lowercase sensitivity (`Sec 3.1`).** `"SigLIP2 is also sensitive to capitalization, so we convert all text to lowercase"` provides no quantitative result or citation.
