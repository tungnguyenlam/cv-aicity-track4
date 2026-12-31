# Writing Review (Round 4): ORTHO-CAS (v1.4)

- **Source:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.tex` (595 lines)
- **PDF:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.pdf` (11 pages, ICML 2026 template; all 11 pages inspected, plus pages 2, 6, and 11 at high resolution)
- **Reference guide:** `/Volumes/HP_P900/Users/tungnguyen/.claude/skills/academic-paper-review/references/sources/writing-guide/README.md`
- **Audience assumed:** University computer vision instructor and classmates who know computer vision but not this benchmark
- **Independence note:** All scores, section grades, reader notes, and claim checks were fixed before reading `writing_score_round3.md`. No score was changed afterward.

---

## Overall Score: **7.5 / 10** *(mean of the eight subscores: 7.63 / 10)*

*(Anchors: 5 = typical student report, 7 = solid workshop paper, 9 = strong top-conference paper.)*

This is an unusually clear, plain-spoken, and intellectually honest report. Surface prose is remarkably clean: zero contractions, zero prose em-dashes, zero AI-cliché or hype words (`delve`, `underscore`, `crucial`, `novel`, `leverage`, etc.), zero internal code names, accurate `\citet`/`\citep` usage, balanced pages, clean figures, and thorough disclosures (single runs, 16 test submissions, inspection of Test inputs, 96.74 not claimed, unexplained 48.52-point gap, and confounded/inexact comparisons). It reads above a typical workshop paper overall and stops short of 8/10 mainly because of a cluster of small technical clarity gaps, imprecise labels (`Orthogonal Adaptation` vs. orthogonal vectors, bare `SigLIP2` switching between released and trained, incomplete `8B system` and `Table 2` labels, unstated `z(\cdot)` scope and rank 11–50 handling), a couple of small overstatements or ambiguities (`Above 90 mAP, only small improvements remain`, `up to 768 px on Test`, `76.56` vs. `75.31`, `2,640` filtered queries), and Table 11's cramped right margin.

---

## 1. First-Time Reader Notes (Reading Start to Finish)

Places where I paused, reread, encountered an unexplained term, or noticed a structural or stylistic snag:

- **Title (L34):** Reads cleanly, but `"Orthogonal Adaptation"` suggests orthogonal weight adaptation (such as OFT) rather than DoRA on backbone weights plus orthogonalized appearance/action output vectors.
- **Abstract (L53):** Strong tension and concrete opening example. Slight asymmetry: `"On real images, synthetic training improves our retriever ... by more than 30 points ... It costs our reranker ... about one point on the test set."` omits that on `Real val` (also real images) synthetic training *improved* the reranker (+1.45 to +2.62), which directly links Question 1 to Question 2. Also says `"assigns images to queries one-to-one"` without noting the fallback, and omits `"on Test"` after `"96.54 mAP"` (clear by implication, easy to tighten).
- **Figure 1 (`overview.pdf`, p. 2 high-res, L60):** Very readable diagram with a clear color legend (`trained`, `released`, `no model`). The caption says `"added (+)"` for what is a weighted sum of standardized scores (`0.6 z + 0.4 z`), and says `"the candidates at their original size and the best ones also at an enlarged size"` without giving the counts (`50` original for 8B, `top 10` original for 2B, `top 10` enlarged for both).
- **Section 1, Introduction (L64–L82):** Smooth, well-motivated flow with no premature method details. Minor flat phrasing: `"and any other real images differ from the test set."` Repeats the same retriever/reranker asymmetry as the abstract. Contribution bullets are now in ascending section order (4.1, 4.2, 4.4).
- **Section 2, `Task` (L85):** Crisp, exact definition of mAP, MRR, and R@$k$. Clear explanation of the 989 videos and two frames per video.
- **Section 2, `Training data` (L87):** Mentions `"features of the released SigLIP2 model"` before SigLIP2 is introduced or cited (that happens in Section 3.1). Also leaves unstated what happens for the remaining 0.8% without a counterfactual image, and refers to `"the 2025 edition"` without stating what it is an edition of.
- **Section 2, `Validation data` (L110–L120):** Table 1 is clean and self-contained. Good explanation of why 2025 test images cannot be used, how the halves are split, and what `one-frame`, `holdout`, and `paired` are. However, L120 (`"Brackets give 95\% confidence intervals from a paired bootstrap over queries or videos."`) is a standalone 1-sentence orphan paragraph (less than 3 lines) that does not say when queries vs. videos are resampled.
- **Section 3, opening (L125):** Defines `$z(\cdot)$` as shifting and scaling `"within each query to zero mean and unit variance"`, without stating over *which* candidate set (full gallery for retrievers, top 50 for 8B, top 10 for 2B/enlarged passes).
- **Section 3.1, `Appearance and action vectors` (L132–L141):** Opening sentence is 49 words long. Defines DoRA and LoRA cleanly, says residual heads output `"two unit vectors"`, yet Eq. (1) divides by `\|a\|_2^2 + \epsilon` (numerical safeguard, mildly surprising right after calling `a` a unit vector).
- **Section 3.1, `Training loss` (L143–L145):** `"It ignores the counterfactual"` could be misread as dropping the query; it means not using the counterfactual as a negative. WiSE-FT paragraph says `"the similarity in training is the equal-weight average of Equation (2) and the similarity of the released model"` without stating whether that applies only to `\mathcal{L}_{\text{app}}` or to all terms.
- **Section 3.1, `Text input` (L147):** Clear and properly scoped (`"All other models read the original text."`). Minor pause: `"windows of whole sentences"` does not give window size or overlap.
- **Section 3.1, `Second retriever` (L149):** Quotes `96.0%` for bare `"SigLIP2"` (must mean trained, not released) and `98.7%` for `"already a plain sum of their scores"` right before using `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)`. `"already"` feels slightly informal/translationese.
- **Section 3.2, `Reranking` (L154–L162):** `"top 10 according to the 8B and shortlist scores combined"` omits the weights. `"median longer side of 296 px"` does not say on which set (Test). Eq. (3) never says what happens to ranks 11 to 50, which are not scored by the 2B or enlarged passes.
- **Section 3.3, `Assignment` (L165–L184):** Very clear intuition. Minor fillers: `"Technically,"` (L175) and `"which we simply call matching"` (L177). In the fallback paragraph (L184), `"keep its favorite at a fixed cost \Delta_0(1-\hat{H}_q), even if another query uses the same image"` takes one quick reread because Eq. (5) gives the favorite cost 0; adding that the penalty applies to bypass the one-to-one constraint makes it instantaneous.
- **Section 4, lead-in (L189):** `"an 8B system uses the 8B model first"` undersells what the bundle contains (two retrievers, 8B on top 50, 2B on top 10, prices, and matching).
- **Section 4.1, `Table 2` & `Table 3` (L191–L257):** Table 2 caption says `"starts again with a new shortlist and an 8B reranker"`, omitting the 2B reranker, prices, and matching, and does not flag the two rows that also change `$w$` in Eq. (3) (disclosed later in Section 5). Table 3 labels `2B system, no matching (ours)` without specifying `top 20`. Paragraph L257 splits the Pham Duy et al. sentence cleanly and hedges nicely (`"Two of its other parts could explain this"`).
- **Section 4.2, `Table 4` & prose (L261–L300):** Table 4 is super clean and honest (footnotes `†` and `‡`). Missing cross-reference: `Real val, top 20` is `+1.45` here, whereas Figure 2 and Table 7 show `+0.95` (explained only in Appendix C). In `Strength of the released retriever` (L300), precision shifts from two decimals everywhere else to one decimal (`76.9`, `73 and 78`, `81.7`). Also `"other single retrievers"` would be sharper as `"other single trained retrievers"` (since Denteh's single *released* SigLIP2 reportedly hit 90.89).
- **Section 4.3, `Matching` (L303–L307):** `"Without matching, the 8B reranker prefers the other frame"` (system vs. single reranker, and rank-1 vs. pairwise preference). Next paragraph says `"on our validation sets"` without naming which sets or pointing to any table, and `"When only candidates at the same frame position compete"` compares Pham Duy and Park & Lee rules without stating in that sentence that these are **2B** scores (not ORTHO-CAS's 8B scores).
- **Section 4.4, `Transfer` & Figure 2 (`transfer.pdf`, p. 6 high-res, L311–L326):** Figure 2 is outstanding and now has a crisp dashed horizontal line separating `reported half` and `one-frame`! Caption still omits sample sizes (`750` vs. `1,500`) and which two pairs are inexact. Text L320 has an awkward phrase: `"two of them although the interval excluded zero"`. Text L322 does not define how `"the 40% least certain queries"` are measured. Text L326 says `"reworded the captions of the holdout"` without saying how.
- **Section 4.5, `Errors` & `Table 5` (L328–L355):** Rank counts (`1,864`, `97`, `7`, `10`) are exact and crystal clear. Mild transition jump from 87 errors on one-frame Real val + holdout to Table 5 examples from `paired Real val`.
- **Section 4.6, `Computational Cost` (L361):** Zeugma: `"Training the retriever takes 2.7 hours on one A100 GPU and 20.3 GB of memory."` (`uses` is missing before `20.3 GB`).
- **Section 5, `Limitations` (L363–L372):** Exceptional candor and structure. One clarity snag: `"saw images of at most 384 px in training but up to 768 px on Test"` clashes with Section 3.2, where `768 px` was only introduced as the *enlarged view*, whereas Table 4's trained 2B Test comparisons do not use the enlarged view.
- **Section 6, `Related Work` (L374–L380):** Right length (3 paragraphs), right placement (before Conclusion), clean citations. Tiny nit: `(Pham Duy et al., 2026; Park & Lee, 2026; Vo-Lan et al., 2026)` puts `Park & Lee` after `Pham Duy`.
- **Section 7, `Conclusion and Discussion` (L382–L389):** Goes beyond the abstract. Slight overstatement: `"Above 90 mAP, only small improvements remain"` ignores Table 2's own +1.58 and +2.37 Test jumps (>3 on Real val) above 90 mAP.
- **End matter (p. 8):** Clean, concise, accurate (`one query in seventeen` = 114 / 1,978 = 1 in 17.35).
- **Appendix A–F (p. 10–11):**
  - Appendix A (`L410`): `"DoRA uses rank 16 and scale 32"` (ambiguous vs. LoRA `alpha` and Eq. (2)'s `\alpha(T)`). (`L412`): `\mathcal{L}_{\text{app}}` and `\mathrm{CE}(T,I)` still do not specify which similarity matrix they take. (`L430`): `paired Real val` links to `\cref{sec:matching}` instead of `\cref{sec:data}` where it is defined.
  - Appendix B (`L435`): `"removing it changes mAP by only +0.05 [-0.32, +0.45]"` has ambiguous sign wording (readers pause to check if removing helps or hurts).
  - Appendix C (`L459`–`L460`): Splits mid-sentence across the page break (`"the second"` on p. 10 col 2 / `"look is best on Real val and worst on Test."` on p. 11 col 1 under Table 7). Also `"The second look is compared there without the 2B reranker."` uses slightly vague `"there"`.
  - Appendix D (`L510`–`L541`): Clean and transparent; all 16 submissions verified.
  - Appendix E (`L545`–`L568`): Table 10 caption says `"on the half of each set that was not used for selection"`, slightly loose for the last four rows on the separate 36,000-image set.
  - Appendix F (`L572`–`L592`): `"filtered shortlists"` cleanly avoids colliding with `one-frame Real val`. However, text says `"We exclude the queries used for selection and the few whose shortlist became empty"` without explaining why 2,640 remain out of 5,320 (instead of ~4,570 if selection were the 750-query half). Visually, on p. 11 high-res, the rightmost brackets (`−0.19]`, `−0.74]`, `+0.02]`) in Table 11 sit flush against the right rule edge with zero visual slack.

---

## 2. Criterion Scores (1 to 10)

| Criterion | Score | Reason | Verbatim Evidence | What Keeps It from One Point Higher |
|---|---:|---|---|---|
| **(a) Story and motivation** | **8 / 10** | Sharp two-question conflict grounded in published disagreement (`denteh2026smartlab` vs. `xiilab2026prc`), carried by a concrete running example and an honest, memorable rule. | `"Published results do not settle which option is better: \citet{denteh2026smartlab} gain from training an embedding model but lose from training a reranker, whereas the winning challenge entry \citep{xiilab2026prc} trains both."` | The abstract hides the key twist linking Question 1 to Question 2 (that synthetic training *helped* the reranker on `Real val` while costing it on `Test`), and the title's `"Orthogonal Adaptation"` mislabels a method that orthogonalizes output vectors rather than adapting weights orthogonally. |
| **(b) Clarity for a first-time reader** | **7 / 10** | Plain vocabulary, minimal jargon, and intuitive glosses around equations make the main pipeline easy to follow without benchmark background. | `"Because the labels of Test are hidden, we choose settings on other data (\cref{tab:sets}). The labeled test images of the 2025 edition would be the obvious choice, but all 1,978 of them appear again in the gallery of Test."` | Several small mechanics are left unstated on first read: `SigLIP2` appears uncited in Section 2, `$z(\cdot)$` scope and Eq. (3) handling of ranks 11 to 50 are missing, `"768 px on Test"` in Section 5 conflicts with Section 3.2's enlarged-view definition, and the fallback penalty, 40% uncertainty metric, and holdout rewording method take rereading or guessing. |
| **(c) Paragraph structure and flow** | **8 / 10** | Strong single-point paragraph discipline (S.1), compact double-column length, Related Work before Conclusion (S.8), and no subsubsections or lone subsections (S.12). | `"The two components react in opposite ways (\cref{tab:synthetic}). While the retriever gains more than 30 points on both Real val and Test, the reranker improves only on Real val. On Test, it loses 0.93 to 1.41 points in all three settings."` | Section 2 ends with a 1-sentence orphan paragraph (`Brackets give 95% confidence intervals...`), Section 4.5 jumps abruptly from one-frame/holdout error counts to paired Real val examples in Table 5, and Appendix C splits mid-sentence across pages 10 and 11 beneath Table 7. |
| **(d) Sentence quality and style** | **8 / 10** | Unusually clean academic prose: zero contractions, zero prose em-dashes, zero AI-slop buzzwords, consistent simple present tense, and natural sentence variation. | `"An image that only one query wants keeps a price of zero, while the price of a contested image rises for all queries, so the query with the best alternative gives it up first."` | A few awkward or ambiguous phrasings remain (`"two of them although the interval excluded zero"`, `"takes 2.7 hours on one A100 GPU and 20.3 GB of memory"`, `"already a plain sum"`, `"removing it changes mAP by only +0.05"`), along with a 49-word opener in Section 3.1 and occasional clipped, checklist-like cadence in Appendix A. |
| **(e) Concision** | **8 / 10** | Tight, information-dense 11-page report with no throat-clearing, crisp abstract, and focused 3-paragraph related work. | `"We do not claim these ideas as new. Our work adds a comparison of synthetic training between components and a study of which validation gains hold on Test."` | Minor trimmable wording (`"which we simply call matching"`, `"An explanation that we have not tested is that"`, `"According to its recall on Test"`) sits alongside a couple of spots where concision slightly over-compressed necessary context (e.g., Eq. (3) ranks 11 to 50, Section 4.3's `"2B"` scope). |
| **(f) Terminology and consistency** | **7 / 10** | `Test`, `Synthetic val`, `Real val`, `mAP`, `R@k`, and `\citet`/`\citep` are consistent and accurately formatted throughout. | `"With the released SigLIP2, these two changes together add 1.96 mAP on Real val and 4.62 on Synthetic val."` | `"Orthogonal Adaptation"` clashes with `"orthogonal vectors"`; bare `"SigLIP2"` flips between released and trained; `8B system` and Table 3's `"2B system, no matching"` omit components; Section 4.2 drops from two decimals to one (`76.9`, `73 and 78`, `81.7`); and Appendix A writes `"scale 32"` for LoRA/DoRA `alpha`. |
| **(g) Presentation of results and claims** | **8 / 10** | Exemplary transparency: single seeds, 16 submissions, Test-input inspection, non-claimed 96.74, unexplained 48.52-point gap, inexact pairs, and exact rank/error arithmetic. | `"Although this loses 0.07 points $[-0.33, +0.13]$ on one-frame Real val and 0.33 $[-0.65, -0.07]$ on the holdout, it gains 0.20 on Test and gives our highest score, 96.74 mAP. We still report 96.54 as the result of \method, because adding a step that fails on validation data would mean choosing it by its Test score."` | Table 2 hides two `$w$` changes until Section 5; Table 4 does not cross-reference the `+1.45` vs. `+0.95` gap in Figure 2 / Table 7; Section 7 overstates `"Above 90 mAP, only small improvements remain"`; and Section 4.3 omits `"2B"` scores and which validation sets showed the `0.06 to 0.22` entropy-factor gain. |
| **(h) Figure and table captions** | **7 / 10** | Figure 1 and Figure 2 are crisp, legible, and immediately informative; tables use clean `booktabs` styling and disclose key caveats. | `"Examples of rank-1 errors on paired Real val, which has two frames per video like Test. Captions are shortened. Only the first is a clear mistake of the model. In the others, the captions give little or no information that separates the two images."` | Figure 1's caption says `"added (+)"` and `"the best ones"` instead of weighted sum and exact candidate counts (`50`/`top 10`); Table 2's caption omits that `8B system` includes 2B, prices, and matching and hides `$w$` changes; Table 4 lacks a pointer for `+1.45` vs. `+0.95`; Figure 2 lacks `750`/`1,500` counts; and Table 11's rightmost brackets sit flush against the right rule edge on page 11. |

---

## 3. Section-by-Section Scores

| Section | Score | Main Weakness | Best Passage |
|---|---:|---|---|
| **Abstract** | **8 / 10** | Slightly asymmetric framing: omits that synthetic training *helped* the reranker on `Real val`, and omits `"on Test"` after `96.54 mAP`. | `"A system builder therefore faces two questions: which models to train on the synthetic pairs, and how to tell whether a change will help on real test images whose labels are hidden."` |
| **1. Introduction** | **8 / 10** | Same mild retriever/reranker asymmetry as abstract; `"any other real images differ from the test set"` is slightly vague. | `"This suggests a simple rule: train the component that is weak on real images, and keep a strong one as released."` |
| **2. Task and Data** | **7.5 / 10** | Cites `SigLIP2` before introducing it; leaves `"the 2025 edition"` unexplained; ends with a 1-sentence orphan bootstrap paragraph. | `"The labeled test images of the 2025 edition would be the obvious choice, but all 1,978 of them appear again in the gallery of Test."` |
| **3. Method (3.1 to 3.3)** | **7 / 10** | Unstated `$z(\cdot)$` scope and Eq. (3) handling of ranks 11 to 50; bare `"SigLIP2"` ambiguity; unstated sentence-window size and `"median longer side of 296 px"` set; mildly opaque fallback sentence. | `"An image that only one query wants keeps a price of zero, while the price of a contested image rises for all queries, so the query with the best alternative gives it up first."` |
| **4. Experiments (4.1 to 4.6)** | **7.5 / 10** | Incomplete `Table 2` / `Table 3` labels; unexplained `Table 4` vs. `Figure 2` gap (`+1.45` vs. `+0.95`); missing `"2B"` and subset qualifiers in Section 4.3; `76.9`/`81.7` decimal shift; `"two of them although..."`; A100/memory zeugma. | `"Matching reduces this rate to 2.9\% and raises mAP from 91.46 to 95.64: if one of the two queries is easy, it takes its own image and leaves the correct one for the other."` |
| **5. Limitations** | **8.5 / 10** | `"up to 768 px on Test"` conflicts with Section 3.2 introducing 768 px only as the enlarged view. Otherwise exemplary candor and precision. | `"We also looked at the inputs of Test. The length of the queries motivated the sentence windows, the size of the images motivated the enlarged view, and the low rate of near-duplicates motivated one-frame Real val."` |
| **6. Related Work** | **8.5 / 10** | Tiny citation-order nit (`Pham Duy` before `Park & Lee`, both 2026) and minor `oord2018cpc` attribution scope. Ideal length and placement. | `"Our two heads also separate action from appearance, but within a retriever, which can search a large gallery without processing every query-image pair jointly."` |
| **7. Conclusion and Discussion** | **8 / 10** | `"Above 90 mAP, only small improvements remain"` slightly overstates given the +1.58 and +2.37 Test gains above 90 mAP. Strong forward-looking close. | `"Even a small set of real images with captions written by people would have been more useful to us than further refinements of the system."` |
| **End Matter** *(Team, Impact, LLM Use)* | **9 / 10** | Clean, concise, and mathematically accurate (`one query in seventeen`). | `"At rank~1 our system still returns a wrong image for about one query in seventeen, so its results should be checked by a human and not used to identify anyone."` |
| **Appendix (A to F)** | **7 / 10** | `"scale 32"` ambiguity; missing similarity arguments in `L_app`/`CE`; sign ambiguity in Appendix B (`+0.05`); mid-sentence page split in Appendix C; unexplained `2,640` vs. `4,570` in Appendix F; cramped right margin in Table 11. | `"We fixed one condition before scoring it: it had to rank the second look below the 8B system, as Test does. It did not, so we used it only to study the matching."` |

---

## 4. Prioritized Improvements

Ordered by effect on the reader. Every replacement preserves all numbers, results, citations, disclosures, and claim strengths; uses plain academic English; avoids hype, placeholders, and dashes as punctuation in prose; and keeps the names `Test`, `Synthetic val`, and `Real val`.

### 1. [HIGH] Specify `z(\cdot)` scope, `SigLIP2` introduction, and how ranks 11 to 50 are handled in Eq. (3)

- **What is wrong:** A first-time reader hits `SigLIP2` in Section 2 without citation or description, reads about `$z(\cdot)$` in Section 3 without knowing which candidate set is standardized, and sees Eq. (3) sum passes that only exist for the top 10 without saying what happens to candidates 11 to 50.

- **Exact current text (`ortho_cas.tex:87`, Section 2):**
```latex
For the rest, we search the subset for the most similar image with a different action label, using features of the released SigLIP2 model.
```
- **Replacement text:**
```latex
For the rest, we search the subset for the most similar image with a different action label, using features of the released SigLIP2 image-text encoder \citep{tschannen2025siglip2}.
```

- **Exact current text (`ortho_cas.tex:125`, Section 3):**
```latex
Several steps add scores from different models, whose scales are not comparable. We therefore shift and scale the scores of each model within each query to zero mean and unit variance, which we write as $z(\cdot)$.
```
- **Replacement text:**
```latex
Several steps add scores from different models, whose scales are not comparable. We therefore shift and scale each model's scores within each query, across the candidates scored by that pass, to zero mean and unit variance, which we write as $z(\cdot)$.
```
*(Verify in code whether `$z(s_{\text{SigLIP2}})$` and `$z(s_{\text{Qwen}})$` span the full gallery and whether `$z(p)$` spans the top 50 or top 10; if all passes use a different fixed set, state that exact set instead.)*

- **Exact current text (`ortho_cas.tex:156`–`162`, Section 3.2):**
```latex
\paragraph{Enlarged view.} Many gallery images are small, with a median longer side of 296~px. Since the standard preprocessing shrinks large images but does not enlarge small ones, half of the gallery reaches the reranker as only about 70 visual tokens. We therefore let both rerankers score the top 10 a second time, with the longer side of each image enlarged to 768~px.

\paragraph{Combined score.} The final score of image $j$ for query $q$ adds up all passes:
\begin{equation}
  s_{qj} = w\,z(r^{\text{8B}}_{qj}) + (1-w)\,z(p_{qj}) + \sum_{m}\gamma_m\, z(r^{m}_{qj}),
  \label{eq:fuse}
\end{equation}
where $r^{\text{8B}}$ is the score of the 8B model on the original image and $p$ is the shortlist score. The sum over $m$ covers the other three passes: 2B on the original image, 8B on the enlarged image, and 2B on the enlarged image. We choose the weights $w$ and $\gamma_m$ on the selection half.
```
- **Replacement text:**
```latex
\paragraph{Enlarged view.} Many gallery images in Test are small, with a median longer side of 296~px. Since the standard preprocessing shrinks large images but does not enlarge small ones, half of the gallery reaches the reranker as only about 70 visual tokens. We therefore let both rerankers score the same top 10 candidates a second time, with the longer side of each image enlarged to 768~px.

\paragraph{Combined score.} For the top 10 candidates, the final score of image $j$ for query $q$ adds up all passes:
\begin{equation}
  s_{qj} = w\,z(r^{\text{8B}}_{qj}) + (1-w)\,z(p_{qj}) + \sum_{m}\gamma_m\, z(r^{m}_{qj}),
  \label{eq:fuse}
\end{equation}
where $r^{\text{8B}}$ is the score of the 8B model on the original image and $p$ is the shortlist score. The sum over $m$ covers the other three passes: 2B on the original image, 8B on the enlarged image, and 2B on the enlarged image. We choose the weights $w$ and $\gamma_m$ on the selection half.
```
*(Verify how candidates ranked 11 to 50 are ordered relative to the top 10 and add one clause stating it, e.g., kept below the top 10 in their `8B` plus shortlist order or assigned `r^m = 0`.)*

---

### 2. [HIGH] Fix the `Table 2` / `Table 3` / `8B system` labels and disclose `$w$` changes where readers see them

- **What is wrong:** Section 4 defines `8B system` only as `"uses the 8B model first"`, omitting the second retriever, 2B reranker, prices, and matching. Table 2 claims `"Each row adds one step to the row above"`, hiding both that `8B system` bundles four changes and that two steps change `$w$` in Eq. (3) (not disclosed until Section 5). Table 3 lists `"2B system, no matching (ours)"` without saying `top 20`.

- **Exact current text (`ortho_cas.tex:189`, Section 4):**
```latex
Differences are in points of mAP unless stated otherwise. A \emph{2B system} reranks only with the 2B model, and an \emph{8B system} uses the 8B model first.
```
- **Replacement text:**
```latex
Differences are in points of mAP unless stated otherwise. A \emph{2B system} shortlists with the trained SigLIP2 retriever and reranks only with the 2B model. An \emph{8B system} shortlists with both retrievers, reranks the top 50 with the 8B model and the top 10 with the 2B model, and applies image prices before matching.
```

- **Exact current text (`ortho_cas.tex:192`, Table 2 caption):**
```latex
  \caption{From the released retriever to the full system, on Test. Each row adds one step to the row above, except for the first row of the second block, which starts again with a new shortlist and an 8B reranker.}
```
- **Replacement text:**
```latex
  \caption{From the released retriever to the full system, on Test. Each row adds one step to the row above, except that two steps also change the fusion weight $w$ (\cref{sec:limitations}) and the first row of the second block switches to the 8B system (two retrievers, 8B and 2B rerankers, prices, and matching).}
```

- **Exact current text (`ortho_cas.tex:241`, Table 3 row):**
```latex
    2B system, no matching (ours) & 91.02 & 86.35 & \\
```
- **Replacement text:**
```latex
    2B system, top 20, no matching (ours) & 91.02 & 86.35 & \\
```

---

### 3. [HIGH] Fix the abstract/intro asymmetry and Conclusion overstatement

- **What is wrong:** Both the abstract and introduction say synthetic training improves the retriever `"on real images"` by more than 30 points and costs the reranker `"about one point on the test set"`, omitting the twist that synthetic training *improved* the reranker on `Real val` (+1.45 to +2.62). The conclusion says `"Above 90 mAP, only small improvements remain"`, contradicting Table 2's +1.58 and +2.37 Test jumps (>3 on Real val) above 90 mAP.

- **Exact current text (`ortho_cas.tex:53`, Abstract):**
```latex
On real images, synthetic training improves our retriever, which selects candidate images, by more than 30 points of mean average precision (mAP). It costs our reranker, which compares the query with each candidate, about one point on the test set. Our system, \method, therefore trains only the retriever. It also assigns images to queries one-to-one, because no image in the benchmark answers two queries, and reaches 96.54 mAP.
```
- **Replacement text:**
```latex
On real images, synthetic training improves our retriever, which selects candidate images, by more than 30 points of mean average precision (mAP). For our reranker, which compares the query with each candidate, it improves real validation scores yet costs about one point on Test. Our system, \method, therefore trains only the retriever. It also assigns images to queries one-to-one with a fallback for uncertain queries, because no image in the benchmark answers two queries, and reaches 96.54 mAP on Test.
```

- **Exact current text (`ortho_cas.tex:387`, Section 7):**
```latex
Above 90 mAP, only small improvements remain, and choosing between them requires validation data close to the test set.
```
- **Replacement text:**
```latex
Once a strong reranker is in place, most remaining improvements are small, and choosing between them requires validation data close to the test set.
```

---

### 4. [HIGH] Clarify `"2B"` scope, validation set, and Table 4 vs. Figure 2 discrepancy

- **What is wrong:** Section 4.3 reports the matching-rule comparison without stating that it used **2B** scores (not 8B/ORTHO-CAS), and cites `"our validation sets"` for `0.06 to 0.22` without naming them. Table 4 shows `Real val, top 20` as `+1.45`, while Figure 2 and Table 7 show `+0.95`, with no pointer in Table 4 explaining why.

- **Exact current text (`ortho_cas.tex:263`, Table 4 caption):**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the retriever on both sets, but it helps the reranker only on Real val. The trained retriever includes the appearance and action heads. Real val means all 5,320 queries for the retriever, and the reported half without matching for the reranker.}
```
- **Replacement text:**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the retriever on both sets, but it helps the reranker only on Real val. The trained retriever includes the appearance and action heads. Real val means all 5,320 queries for the retriever, and the reported half without matching for the reranker. \Cref{app:transfer} explains why the Real val top-20 change differs from \cref{fig:transfer} (+0.95).}
```

- **Exact current text (`ortho_cas.tex:307`, Section 4.3):**
```latex
The one-to-one constraint matters more than the details of the cost. For a 2B system, the entropy factor in \cref{eq:cost} adds only 0.06 to 0.22 points on our validation sets. We also applied the matching rules of the two best entries to our own scores. When only candidates at the same frame position compete, the rule of \citet{phamduy2026protocol} is 0.21 points below ours $[-0.44, +0.02]$, which is within noise, and that of \citet{xiilab2026prc} is 1.07 points below $[-1.41, -0.74]$ (\cref{app:matching}).
```
- **Replacement text:**
```latex
The one-to-one constraint matters more than the details of the cost. For a 2B system, the entropy factor in \cref{eq:cost} adds only 0.06 to 0.22 points on our validation sets. We also applied the matching rules of the two best entries to the same 2B scores. On filtered shortlists that keep only candidates at the same frame position, the rule of \citet{phamduy2026protocol} is 0.21 points below ours $[-0.44, +0.02]$, which is within noise, and that of \citet{xiilab2026prc} is 1.07 points below $[-1.41, -0.74]$ (\cref{app:matching}).
```
*(In a separate pass, name the exact validation sets behind `0.06 to 0.22`.)*

---

### 5. [MEDIUM] Tighten Figure 1 and Figure 2 captions

- **What is wrong:** Figure 1's caption says `"added (+)"` for a weighted sum of standardized scores and `"the best ones"` instead of `top 10` (and omits `50` for 8B). Figure 2's caption omits sample sizes (`750` vs. `1,500`).

- **Exact current text (`ortho_cas.tex:60`, Figure 1 caption):**
```latex
  \caption{Overview of \method. (1)~The scores of a trained and a released retriever are added ($+$) to select 50 images. (2)~A released 8B reranker and its 2B version score the candidates at their original size and the best ones also at an enlarged size. (3)~Boxes on the left are queries. Two of them want the same image, so its price rises, and the dashed arrow leads one query to its next choice. The example is illustrative. Photos: test set of the 2025 edition \citep{yang2025beyond} and UCF-Crime \citep{sultani2018ucfcrime}.}
```
- **Replacement text:**
```latex
  \caption{Overview of \method. (1)~The standardized scores of a trained and a released retriever are combined ($+$) to select 50 images. (2)~A released 8B reranker scores all 50 candidates at their original size, the 2B version scores the top 10, and both score the top 10 at an enlarged size. (3)~Boxes on the left are queries. Two of them want the same image, so its price rises, and the dashed arrow leads one query to its next choice. The example is illustrative. Photos: test set of the 2025 edition \citep{yang2025beyond} and UCF-Crime \citep{sultani2018ucfcrime}.}
```

- **Exact current text (`ortho_cas.tex:316`, Figure 2 caption):**
```latex
  \caption{Small changes in mAP, as predicted on Real val (circles, with 95\% confidence intervals) and as measured on Test (diamonds). Four of the six change sign. Predictions above the dashed line use the reported half, and those below it use one-frame Real val. \Cref{app:transfer} lists the numbers and two inexact comparisons.}
```
- **Replacement text:**
```latex
  \caption{Small changes in mAP, as predicted on Real val (circles, with 95\% confidence intervals) and as measured on Test (diamonds). Four of the six change sign. Predictions above the dashed line use the reported half (750 queries), and those below it use one-frame Real val (1,500 queries for second look, 750 for the others). \Cref{app:transfer} lists the numbers and explains the two inexact comparisons (trained 2B top 50, and enlarged view for the 8B system).}
```

---

### 6. [MEDIUM] Smooth awkward phrasing, bare `"SigLIP2"`, fallback sentence, and Appendix B sign ambiguity

- **What is wrong:** Five small spots force a quick reread: `"already a plain sum"` and bare `"SigLIP2"` in Section 3.1, the fallback sentence in Section 3.3, `"two of them although the interval excluded zero"` in Section 4.4, `"takes 2.7 hours on one A100 GPU and 20.3 GB of memory"` in Section 4.6, and `"removing it changes mAP by only +0.05"` in Appendix B.

- **Exact current text (`ortho_cas.tex:149`, Section 3.1):**
```latex
On Real val, SigLIP2 has the correct image in its top 50 for 96.0\% of the queries and Qwen3-VL-Embedding for 96.6\%, but already a plain sum of their scores reaches 98.7\%.
```
- **Replacement text:**
```latex
On Real val, the trained SigLIP2 model has the correct image in its top 50 for 96.0\% of the queries and Qwen3-VL-Embedding for 96.6\%, while an equal-weight sum of their scores reaches 98.7\%.
```

- **Exact current text (`ortho_cas.tex:184`, Section 3.3):**
```latex
As a fallback, a query may therefore keep its favorite at a fixed cost $\Delta_0(1-\hat{H}_q)$, even if another query uses the same image.
```
- **Replacement text:**
```latex
As a fallback, a query may therefore bypass the one-to-one constraint and keep its favorite at a fixed penalty $\Delta_0(1-\hat{H}_q)$, even if another query uses the same image.
```

- **Exact current text (`ortho_cas.tex:320`, Section 4.4):**
```latex
Four of them moved Test in the opposite direction, two of them although the interval excluded zero.
```
- **Replacement text:**
```latex
Four of them moved Test in the opposite direction, including two whose confidence intervals excluded zero.
```

- **Exact current text (`ortho_cas.tex:361`, Section 4.6):**
```latex
Training the retriever takes 2.7~hours on one A100 GPU and 20.3~GB of memory.
```
- **Replacement text:**
```latex
Training the retriever takes 2.7~hours and uses 20.3~GB of memory on one A100 GPU.
```

- **Exact current text (`ortho_cas.tex:435`, Appendix B):**
```latex
On one-frame Real val, removing it changes mAP by only +0.05 $[-0.32, +0.45]$, so its gain in the table comes from telling neighboring frames apart.
```
- **Replacement text:**
```latex
On one-frame Real val, mAP is 0.05 points higher without it $[-0.32, +0.45]$, so its gain in the table comes from telling neighboring frames apart.
```
*(Verify the sign: if `+0.05` is with-minus-without rather than without-minus-with, replace `"higher without it"` with `"higher with it"`.)*

---

### 7. [MEDIUM] Clarify `"768 px on Test"` in Limitations and the orphan bootstrap paragraph in Section 2

- **What is wrong:** Section 5 mentions `"up to 768 px on Test"` without noting that standard preprocessing (not just the enlarged view) can deliver images above 384 px. Section 2 ends with a 1-sentence orphan paragraph (`L120`).

- **Exact current text (`ortho_cas.tex:118`–`120`, Section 2):**
```latex
\textbf{Paired Real val} keeps the two least similar frames of each video to imitate the frame pairs of Test.

Brackets give 95\% confidence intervals from a paired bootstrap over queries or videos.
```
- **Replacement text:**
```latex
\textbf{Paired Real val} keeps the two least similar frames of each video to imitate the frame pairs of Test. Throughout the paper, brackets give 95\% confidence intervals from a paired bootstrap over queries or videos (\cref{app:settings}).
```

- **Exact current text (`ortho_cas.tex:372`, Section 5):**
```latex
The trained reranker saw images of at most 384~px in training but up to 768~px on Test, which may explain part of its loss \citep{touvron2019fixres}.
```
- **Replacement text:**
```latex
The trained reranker saw images of at most 384~px in training, whereas standard preprocessing can pass larger Test images (up to 768~px) at inference, which may explain part of its loss \citep{touvron2019fixres}.
```
*(Confirm that standard preprocessing truly caps at 768 px; if it uses a different cap, adjust only after verifying the code.)*

---

### 8. [LOW] Fix minor prose, formatting, and precision nits

- **Clarify `"It ignores the counterfactual"` (`ortho_cas.tex:143`, Section 3.1):**
  - Exact current text: `It ignores the counterfactual, which is expected to match the query in appearance.`
  - Replacement text: `It does not use the counterfactual as a negative, because the counterfactual is expected to match the query in appearance.`
- **Trim `"Technically,"` and `"which we simply call matching"` (`ortho_cas.tex:175` & `177`, Section 3.3):**
  - Exact current text (`L175`): `Technically, the prices are the dual variables of a smoothed matching problem \citep{cuturi2013sinkhorn}`
  - Replacement text: `Formally, the prices are the dual variables of a smoothed matching problem \citep{cuturi2013sinkhorn}`
  - Exact current text (`L177`): `The second step, which we simply call matching, fixes the image at rank~1. It gives each query its own image such that the total cost is minimal,`
  - Replacement text: `The second step, which we call matching, fixes the image at rank~1. It gives each query its own image to minimize the total cost,`
- **Split the 49-word opening sentence of `Appearance and action vectors` (`ortho_cas.tex:132`, Section 3.1):**
  - Exact current text: `We start from SigLIP2 SO400M at 384~px \citep{tschannen2025siglip2}, a contrastive model that encodes images and texts separately, and adapt the attention projections of its last six blocks with DoRA \citep{liu2024dora}, a variant of low-rank adaptation (LoRA) \citep{hu2022lora} that also learns the magnitude of the weights.`
  - Replacement text: `We start from SigLIP2 SO400M at 384~px \citep{tschannen2025siglip2}, a contrastive model that encodes images and texts separately. We adapt the attention projections of its last six blocks with DoRA \citep{liu2024dora}, a variant of low-rank adaptation (LoRA) \citep{hu2022lora} that also learns weight magnitudes.`
- **Clarify `"other single retrievers"` (`ortho_cas.tex:300`, Section 4.2):**
  - Exact current text: `After training, our retriever is in the range of other single retrievers on Test,`
  - Replacement text: `After training, our retriever is in the range of other single trained retrievers on Test,`
- **Smooth `Table 5` transition (`ortho_cas.tex:355`, Section 4.5):**
  - Exact current text: `\Cref{tab:failures} shows examples from paired Real val.`
  - Replacement text: `\Cref{tab:failures} shows examples from paired Real val, where image pairs resemble Test.`
- **Trim `"An explanation that we have not tested is that"` (`ortho_cas.tex:326`, Section 4.4):**
  - Exact current text: `An explanation that we have not tested is that the captions of Real val were written by a Qwen model,`
  - Replacement text: `One untested explanation is that the captions of Real val were written by a Qwen model,`
- **Tighten `Table 11` column spacing on page 11 (`ortho_cas.tex:581`):**
  - Add `\setlength{\tabcolsep}{2.5pt}` (or use `\small` with slightly narrower spacing) so the rightmost closing brackets `−0.19]`, `−0.74]`, `+0.02]` do not sit flush against the right rule edge.
- **Fix `paired Real val` cross-reference in Appendix A (`ortho_cas.tex:430`):**
  - Exact current text: `We built paired Real val (\cref{sec:matching})`
  - Replacement text: `We built paired Real val (\cref{sec:data})`
- **Fix `"the second look"` page-break split in Appendix C (`ortho_cas.tex:459`–`460`):**
  - Move Table 7 slightly (e.g., `[t]`) or tighten prose by one line so `"the second / look is best on Real val and worst on Test."` does not strand a single line under Table 7 on page 11.
- **Minor citation order in Section 6 (`ortho_cas.tex:378`):**
  - Order `(Park & Lee, 2026; Pham Duy et al., 2026; Vo-Lan et al., 2026)` alphabetically when all share the same year.
- **Trim `"According to its recall on Test"` (`ortho_cas.tex:331`, Section 4.5):**
  - Exact current text: `According to its recall on Test, the correct image is at rank 1 for 1,864 of the 1,978 queries,`
  - Replacement text: `On Test, the correct image is at rank 1 for 1,864 of the 1,978 queries,`

---

## 5. Claims, Math, and Details That Appear Wrong, Ambiguous, or Worth Checking

*(Reported separately; no number, citation, or claim strength was altered in the replacements above.)*

1. **`"Above 90 mAP, only small improvements remain"` (`Section 7, L387`) vs. Table 2 (`L202`–`L209`).** In Table 2, matching adds `+1.58` (91.02 to 92.60) and switching to the 8B system adds `+2.37` (93.80 to 96.17) on Test, all above 90 mAP; Section 4.4 also notes that `"the move to 8B models"` adds `"more than three points on the reported half"`.
2. **`"up to 768 px on Test"` (`Section 5, L372`) vs. Table 4 (`L276`–`L278`) and Section 3.2 (`L156`).** All three Test comparisons of the trained 2B reranker in Table 4 are *without* the enlarged view, which is the only place `768 px` is defined in Section 3.2. Verify whether standard preprocessing itself passes images up to 768 px (and state that in Section 3.2 if so).
3. **`76.56` (`Table 4, L274`) vs. `75.31` (`Table 11, L586`).** Both purport to show a released 2B reranker without matching on the reported half of Real val, yet they differ by 1.25 mAP. If they differ in shortlist (e.g., trained SigLIP2 vs. two retrievers) or fusion weight `$w$`, neither caption says so.
4. **`2,640 queries` in Appendix F (`L574`, `L577`).** Appendix F says `"We exclude the queries used for selection and the few whose shortlist became empty."` If `"selection"` is the 750-query selection half defined in Section 2, `5,320 - 750 = 4,570` would remain, not `2,640` (which looks like half of all 5,320 minus ~20 empty). Clarify which split was used for selection in Appendix F.
5. **Title (`"Orthogonal Adaptation"`, `L34`) vs. body (`"orthogonal vectors"`, `L72`).** The method adapts backbone weights with standard DoRA and applies Gram-Schmidt orthogonalization to the output vectors `$a$` and `$c$`.
6. **Appendix A (`"DoRA uses rank 16 and scale 32"`, `L410`).** Clarify whether `32` is LoRA/DoRA `alpha` (giving scaling factor `32/16 = 2`) rather than a literal `32x` multiplier.
7. **Appendix B sign ambiguity (`"removing it changes mAP by only +0.05 [-0.32, +0.45]"`, `L435`).** Reads literally as if removing the 2B reranker *improves* mAP by `0.05`. Verify the intended sign.
8. **Missing equation details in Appendix A (`L412`) and Section 3.1 (`L145`).** Appendix A leaves `\mathcal{L}_{\text{app}}` in prose without naming which similarity matrix it uses (and whether the WiSE-FT blend applies only to `\mathcal{L}_{\text{app}}` or also to `\mathcal{L}_{\text{act}}` and `\mathcal{L}_{\text{KL}}`), and does not specify what similarity `\mathrm{CE}(T,I)` takes in `\mathcal{L}_{\text{act}}`.
9. **Missing reproducibility details (`Section 3.1 L147`, `Section 3.2 L154`, `Section 4.4 L322 & L326`, `Appendix A L421`).** Window size/overlap for sentence windows; weights used to select the top 10 for the 2B reranker; the uncertainty metric defining `"the 40% least certain queries"` in `second look`; how holdout captions were reworded; and the `$w$` values for the 2B system with and without matching.
10. **Abstract/Intro retriever vs. reranker asymmetry (`L53`, `L70`) and Table 4 `†`.** `"On real images, synthetic training improves our retriever ... by more than 30 points"` does not flag that on Test that jump includes text-input changes, and does not mention that on `Real val` the reranker *gained* `+1.45` to `+2.62`.
11. **`0.6/0.4` shortlist vs. equal-weight `98.7%` (`Section 3.1 L149`).** Quotes top-50 recall for an equal-weight sum right before defining the shortlist as `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)`.
12. **Citation scope (`Section 3.1 L143`).** Cites only `oord2018cpc` (unidirectional InfoNCE) for a bidirectional image-text contrastive loss.
13. **Precision drift in Section 4.2 (`L300`).** Uses one decimal (`76.9 mAP`, `73 and 78 mAP`, `81.7 mAP`) where the rest of the paper uses two.

---

## 6. Status of Round 3 Review Items

*(Checked **after** fixing all scores above; no score was changed because of Round 3.)*

| Round 3 Item | Status in Current v1.4 | Notes |
|---|---|---|
| **1. [HIGH] Specify which `Real val` subset is used (Sec 4.1, 4.3, 4.4, Fig. 2)** | **Partly resolved** | Fixed in Sec 4.1 (`reported half`) and Sec 4.4 (`all of Real val` vs. `reported half`). Fig. 2 now names `reported half` and `one-frame Real val`, though it still omits `750` vs. `1,500` and which two pairs mismatch. Sec 4.3 (`0.06 to 0.22`) still says `"on our validation sets"` (open). |
| **2. [HIGH] Rename `"one frame"` in Appendix F** | **Resolved** | Now called `Filtered` / `filtered shortlists` throughout Appendix F and Table 11. (Note: why `2,640` remain out of `5,320` is still unexplained.) |
| **3. [HIGH] Define `paired` and foreshadow `2B`/`8B` in Table 1** | **Resolved** | `paired` is now defined in Section 2 prose, and Table 1 no longer mentions `2B system` or `8B system`. |
| **4. [MEDIUM] Clarify Figure 1 caption** | **Partly resolved** | Now names trained/released retrievers, 8B/2B rerankers, `+`, `price`, and `dashed arrow`. Still says `"added (+)"` instead of weighted sum and `"the best ones"` instead of exact `50`/`top 10` counts. |
| **5. [MEDIUM] Clarify lowercasing scope, `SigLIP2`, and `Assignment` naming** | **Resolved** | Section 3.1 defines SigLIP2 as a contrastive encoder and states `"All other models read the original text."` Section 3.3 explicitly notes `"which we simply call matching"`. |
| **6. [MEDIUM] Reorder Introduction's contribution list** | **Resolved** | Now ordered `sec:ladder` (4.1), `sec:synthetic` (4.2), `sec:transfer` (4.4). |
| **7. [MEDIUM] Clarify Table 4 `Trained` retriever rows and `second look` holdout tension** | **Resolved** | Table 4 caption explicitly states `"The trained retriever includes the appearance and action heads."` Section 4.4 now explicitly states wording was ruled out on the holdout. |
| **8. [MEDIUM] Remove four 1-word widow lines and add Figure 2 divider** | **Resolved** | None of `video.`, `help.`, `general.`, or `little.` remain, and Figure 2 now has a labeled dashed divider (`reported half` / `one-frame`). |
| **9. [LOW] Minor prose, citation, consistency, and placement nits** | **Partly resolved** | Resolved: `"in this respect"`, 44-word sentence in Sec 4.1, `"more than some refinements"`, Appendix C `+1.45` discrepancy (rounding rule dropped), misplaced lowercasing sentence moved to Sec 3.1, Oxford commas. Partly resolved: writes `"mean reciprocal rank"` (without `MRR@10`) and `"between 73 and 78 mAP in one paper ... and 81.7 mAP in another"` (1-decimal drift remains). |
| **R3 Claim 1 (Test retriever gain bundled with text input)** | **Partly resolved** | Still disclosed in Table 4 footnote `†`; Abstract and Intro still say `>30 points` without mentioning text input. |
| **R3 Claim 2 (Residual zero-init vs. orthogonal projection)** | **Resolved** | Appendix A now explicitly adds the parallel-vector safeguard (`"Whenever the two are parallel, we use a fixed direction orthogonal to a for \tilde{c} instead."`). |
| **R3 Claim 3 (`second look` holdout tension)** | **Resolved** | Section 4.4 now treats wording as ruled out and Qwen-family prediction as an untested hypothesis. |
| **R3 Claim 4 (`Pham Duy et al.` over-narrowing)** | **Resolved** | Now hedged as `"Two of its other parts could explain this:"`. |
| **R3 Claim 5 (Sec 4.4 vs. Sec 5 framing asymmetry)** | **Resolved** | Section 4.4 now says `"because adding a step that fails on validation data would mean choosing it by its Test score"`. |
| **R3 Claim 6 (Ambiguous `"in this respect"`)** | **Resolved** | Removed. |
| **R3 Claim 7 (`0.6/0.4` vs. equal-weight `98.7%`)** | **Open** | Still quotes `98.7%` for `"a plain sum of their scores"` before `0.6 z + 0.4 z`. |
| **R3 Claim 8 (Missing `L_app` formula and unstated `H_q` input)** | **Partly resolved** | `H_q` is now specified as `"top 10 adjusted scores"`. `L_app` and `CE(T,I)` similarity arguments are still unstated in Appendix A. |
| **R3 Claim 9 (`oord2018cpc` for symmetric contrastive loss)** | **Open** | Still cites only `oord2018cpc`. |
