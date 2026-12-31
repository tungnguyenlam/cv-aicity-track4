# Writing Review (Round 3): ORTHO-CAS (v1.4)

- **Source:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.tex` (592 lines)
- **PDF:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.pdf` (11 pages, ICML 2026 template; all 11 pages inspected, plus pages 2 and 6 at high resolution)
- **Reference guide:** `/Volumes/HP_P900/Users/tungnguyen/.claude/skills/academic-paper-review/references/sources/writing-guide/README.md`
- **Audience assumed:** University computer vision instructor and classmates who know computer vision but not this benchmark
- **Independence note:** All scores, section grades, reader notes, and claim observations were fixed before reading `writing_score_round2.md`. No score was changed afterward.

---

## Overall Score: **7.5 / 10** *(mean of the eight subscores: 7.50 / 10)*

*(Anchors: 5 = typical student report, 7 = solid workshop paper, 9 = strong top-conference paper.)*

This is an unusually clear, restrained, and honest course report. It contains zero contractions, zero hype or AI-cliché vocabulary (`delve`, `underscore`, `crucial`, `novel`, `leverage`), zero em-dashes in prose, balanced page layouts (including a nearly full page 11), and exemplary transparency about limitations, single runs, 16 test submissions, Test-input inspection, the non-claimed 96.74 score, and the unexplained 48.5-point gap. It sits solidly above typical workshop-level writing discipline and just short of 8/10 because of recurring small friction points: (1) `Real val` quietly shifts across four or more distinct subsets (and Appendix F reuses `"one frame"` for a completely different 2,640-query filtered-shortlist slice), (2) a few terms and system bundles appear before they are defined (`paired`, `2B system`, `8B system`, `"both rerankers"` in Figure 1), (3) minor math, caption, and precision ambiguities remain (residual zero-init vs. orthogonal projection, lowercasing scope, `0.93 to 1.4` mixed precision, four 1-word widow lines, and Figure 2's unlabeled split between upper and lower rows).

---

## 1. First-Time Reader Notes (Reading Start to Finish)

Places where I paused, reread, encountered an unexplained term, noticed an unclear focus, or spotted rough cadence:

- **Abstract (L53):** Clean, vivid opening example and tension. Slightly dense at the end (20 lines in double column), and `"training improves our retriever, which selects candidate images, by more than 30 points"` does not flag that the Test measurement also includes the text-input changes (disclosed in Table 4 footnote `†`).
- **Figure 1 (`overview.pdf`, page 2 high-res, L60):** Very crisp overall. In Stage 2, a shared horizontal bus line now connects both `original` and `enlarged` to both `8B` and `2B`, which is accurate at high resolution though subtle. However, the caption says `"both rerankers"` before explaining there are two (8B and 2B), omits what the `+` circle merges, and never mentions the red `price` tag floating beside Stage 3's contested photo.
- **Introduction (L76 to L80):** Contribution bullets reference `(\cref{sec:synthetic})`, `(\cref{sec:ladder})`, and `(\cref{sec:transfer})` (Sections 4.2, 4.1, 4.4) out of order.
- **Section 2, `Task` (L85):** Clear and exact formula (`1/r` for `r <= 10`, zero otherwise). A CV reader immediately wonders `"isn't that MRR@10?"`; adding one short parenthetical removes that pause. Ends with a 1-word widow line (`video.` on PDF page 2 col 1).
- **Section 2, `Training data` (L87):** Mentions selecting 200,000 pairs and capping frequent actions (`"falling"` drops from 24.7% to 4.0%), without briefly noting why 200,000 was chosen.
- **Section 2, `Table 1` (L102 to L105):** Introduces `2B system`, `8B system`, and `paired` on page 2 with no explanation in Section 2's prose (`2B`/`8B` rerankers arrive in Section 3.2, `8B system` in Section 4.1, and `paired` only in Section 4.3).
- **Section 3.1, `Appearance and action vectors` (L129 to L138):** Writes `"SigLIP2 SO400M at 384 px"` without briefly identifying SigLIP2 as a contrastive image-text encoder or clarifying whether `a` is normalized to unit length before Eq. (2). Paired with Appendix A (L409: `"Each head is a residual two-layer network with 512 hidden units whose last layer starts at zero"`), a careful reader wonders what happens to `c - proj_a(c)` at step 0 if both residual heads start at zero (see Section 5 below).
- **Section 3.1, `Training loss` (L140 to L142):** Clean intuition. The WiSE-FT paragraph (`"During training, we average Equation (2) with equal weight..."`) drops in slightly abruptly without linking back to keeping released knowledge on real images. Appendix A omits an explicit formula for `L_app` and does not state what `"action temperature of 0.07"` applies to.
- **Section 3.1, `Text input` (L144):** `"We also convert all text to lowercase"` leaves readers assuming rerankers also read lowercased text until Appendix A (L421) reveals they do not.
- **Section 3.1, `Second retriever` (L146):** Gives `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)` for the shortlist, while quoting top-50 recall (`98.7%`) for an *equal-weight* sum.
- **Section 3.2, `Reranking` (L151 to L160):** Clear and readable. Good explanation of enlarged view (`296 px` median, `~70` visual tokens, enlarged to `768 px`).
- **Section 3.3, `Assignment` (L165 to L181):** Titled `"Assignment"`, while Tables 1, 2, 6, 8, 9, and prose call this step `"matching"`. Eq. (5) says `"the normalized entropy of the softmax over the top 10 scores"` without specifying whether those are priced scores `\tilde{s}_{qj}` or unpriced `s_{qj}`. Also, the first sentence of `One-to-one matching` states `"It assigns a different image to each query"` before the next paragraph adds a fallback allowing reuse.
- **Section 4, precision note (L185):** `"In the text, we round differences of one point or more to one decimal."` This rule produces mixed precision inside one range in Section 4.2 (`"0.93 to 1.4 points"`) and is broken in Appendix C prose (`"+1.45"`).
- **Section 4.1 (L220):** `"we separate them on Real val (Appendix B)"` does not say `"reported half, all frames (750 queries)"`. Ends with a 1-word widow line (`help.` on PDF page 4 col 2).
- **Section 4.1, `Table 3` (L233 to L241) and prose (L254):** Mixes system names (`CMP`, `SCOUT`, `ActPair`) with author citations (`Pham Duy et al. (2026)`, `Park & Lee (2026)`). The final sentence of L254 is 44 words and writes `"its advantage must come from other parts"`, slightly narrowing possible causes (resolution, preprocessing, fusion, matching).
- **Section 4.2 (L291 to L297):** Writes `"0.93 to 1.4 points"`. Ends the fourth paragraph with a 1-word widow line (`general.` on PDF page 5 col 2). In `Strength of the released retriever`, `"which reach 73 to 78 mAP (Pham et al., 2026) and 81.7 mAP (Nguyen et al., 2026)"` reads slightly awkwardly (putting `81.7` right after a range).
- **Section 4.3 (L302 to L304):** `"On Real val with a 2B system, the entropy factor in Equation (5) adds only 0.06 to 0.22 points."` does not specify which Real val subset or frame setup was used.
- **Section 4.4 and Figure 2 (`transfer.pdf`, page 6 high-res, L313 to L323):**
  - `"Training the retriever, reranking, matching and moving to 8B models each add more than three points on Real val with all frames"` mixes full 5,320 (`retriever`) with 750 reported half (`reranking`, `matching`, `8B`).
  - Figure 2's caption says `"The upper three use all frames of Real val, and the lower three use one-frame Real val"`, yet the plot itself has no horizontal divider separating the two groups, omits sample sizes (`750` vs. `1,500`), and does not name which two pairs do not match exactly.
  - `second look` gains `+1.4` on one-frame Real val and `+1.0` on the holdout `"with reworded captions"` (unexplained who/how reworded), right before the next paragraph argues `"92% begin with 'the image shows'"` as a likely cause of failure.
- **Section 4.5 (L328 to L353):** Ends the first paragraph with a 1-word widow line (`little.` on PDF page 6 col 2). The last sentence (`"Table 5 shows examples from paired Real val, which resembles Test most closely in this respect."`) places `"in this respect"` right after a sentence about black frames and identical captions, rather than two frames per video.
- **Section 5, `Limitations` (L365):** `"Although we never set a weight from a Test score, four decisions followed one."` Honest and crisp, though `"followed one"` is slightly terse, and there is a minor framing tension between L321 (`"our validation data gave no reason to add this step"`) and dropping `second look` after it won on validation (`+1.42`).
- **Section 6, `Related Work` (L374 to L378):** Excellent length, placement (before Conclusion), and citation balance.
- **Section 7, `Conclusion and Discussion` (L382 to L386):** Goes clearly beyond the abstract. `"more than some refinements"` is slightly vague.
- **Appendix A (L421):** `"Rerankers read the original captions, not the lowercased ones."` sits at the end of `Fusion and matching`, unrelated to fusion or matching.
- **Appendix C (L456):** Quotes `+1.45` in prose despite Section 4's rounding rule for differences of one point or more.
- **Appendix F (`tab:matching`, L571 to L574):** Reuses `"one frame"` for a 2,640-query filtered-shortlist slice (average 2.3 candidates per query across all 1,064 videos), colliding directly with `one-frame Real val` (`5 x 300`, 1,064-image gallery) defined in Table 1.

---

## 2. Criterion Scores (1 to 10)

| Criterion | Score | Reason | Verbatim Evidence | What Keeps It from One Point Higher |
|---|---:|---|---|---|
| **(a) Story and motivation** | **8 / 10** | Strong central conflict (train on synthetic pairs vs. keep released VLMs), grounded in published disagreement and a concrete example, carried cleanly from abstract to conclusion. | `"Published results do not settle which option is better: \citet{denteh2026smartlab} gain from training an embedding model but lose from training a reranker, whereas the winning challenge entry \citep{xiilab2026prc} trains both."` | The second theme (validation transfer) arrives slightly tacked onto the end of the abstract and introduction rather than woven into the opening dilemma, and the benchmark-specific one-to-one matching constraint enters only as a brief clause instead of part of the opening design tension. |
| **(b) Clarity for a first-time reader** | **7 / 10** | Concrete examples and plain phrasing make the architecture, prices, and error analysis easy to follow without benchmark background. | `"Because the labels of Test are hidden, we choose settings on other data (\cref{tab:sets}). The labeled test images of the 2025 edition would be the obvious choice, but all 1,978 of them appear again in the gallery of Test."` | Forward references (`paired`, `2B system`, `8B system` in Table 1; `"both rerankers"` in Figure 1), shifting meanings of `"Real val"`, missing MRR@10 note, unexplained `"reworded captions"`, and the unstated scope of lowercasing in Section 3.1 still force rereading. |
| **(c) Paragraph structure and flow** | **8 / 10** | Nearly every paragraph carries one clear point, stays short (5 to 10 double-column lines), and follows a clean narrative arc with Related Work placed before Conclusion. | `"The clearest failure is a \emph{second look} at uncertain queries. It rescores the 40\% least certain queries with the enlarged view and with Qwen3-VL-8B-Instruct, a captioning model, whose score is the probability of generating the query text from the image. This gains 1.4 points on one-frame Real val and 1.0 on the holdout with reworded captions, but loses 0.15 on Test."` | Contribution bullets reference Sections 4.2, 4.1, and 4.4 out of order; `"Rerankers read the original captions"` sits inside Appendix A's `Fusion and matching` paragraph; the WiSE-FT paragraph enters abruptly after the loss; and four 1-word widow lines remain (`video.`, `help.`, `general.`, `little.`). |
| **(d) Sentence quality and style** | **8 / 10** | Plain, disciplined academic English: zero contractions, zero AI-slop hype words, zero prose em-dashes, consistent simple present tense, and almost no bloated sentences. | `"Matching reduces this rate to 2.9\% and raises mAP from 91.46 to 95.64: if one of the two queries is easy, it takes its own image, which leaves the correct image for the other query."` | Minor stylistic friction remains: mixed decimal precision inside one range (`"0.93 to 1.4 points"`), six missing Oxford commas against 43 Oxford-comma matches, one awkward range (`"73 to 78 mAP and 81.7 mAP"`), one 44-word sentence in Section 4.1, and occasional over-terse transitions. |
| **(e) Concision** | **8 / 10** | Zero filler or throat-clearing. Tight 11-page report (about 7 pages main body plus references and 2.5 pages appendix) where prose interprets tables instead of echoing every row. | `"We do not claim these ideas as new. Our work adds a comparison of synthetic training between components and a study of which validation gains hold on Test."` | Minor repetition of Real val vs. Test caveats across Sections 4.1, 4.2, 4.4, and Appendix C, and a 20-line double-column abstract whose final two sentences could be tightened slightly without losing information. |
| **(f) Terminology and consistency** | **6 / 10** | Core names (`Test`, `Synthetic val`, `Real val`, `\method`, `released`) and `\citet`/`\citep` usage are generally solid and accurate. | `"We also convert all text to lowercase, because the SigLIP2 tokenizer treats uppercase and lowercase words as different tokens."` | `"Real val"` covers at least four distinct subsets without always stating which; `"one frame"` in Appendix F (`2,640` filtered shortlists) collides with `one-frame Real val`; `"Assignment"` (Section 3.3) vs. `"matching"` (Tables 1 and 2); `"test set"` (lowercase) vs. `Test`; mixed rounding (`0.93 to 1.4`, `+1.45` in Appendix C prose); and Table 3 mixes method names with author citations. |
| **(g) Presentation of results and claims** | **8 / 10** | Exceptionally rigorous and candid disclosures (single runs, 16 submissions, Test-input inspection, non-claimed 96.74, unexplained 48.5-point gap, 30% earlier-run caveat, bootstrap CIs). | `"Although this loses 0.07 points $[-0.33, +0.13]$ on one-frame Real val and 0.33 $[-0.65, -0.07]$ on the holdout, it gains 0.20 on Test and gives our highest score, 96.74 mAP. We still report 96.54 as the result of \method, because our validation data gave no reason to add this step."` | Small gaps between exact phrasing and evidence: Test retriever gain (`>30 points`) is not isolated from text input on Test; `second look`'s `"the image shows"` explanation sits in unremarked tension with its `+1.0` gain on reworded holdout captions; `"must come from other parts"` narrows causes too sharply for `Pham Duy et al. (2026)`; and `"in this respect"` at the end of Section 4.5 points ambiguously toward black frames and duplicate captions. |
| **(h) Figure and table captions** | **7 / 10** | Figures 1 and 2 are crisp and legible, tables use clean `booktabs` formatting, and captions highlight key caveats (`not controlled`, `Two pairs do not match exactly`, `Only the first is a clear mistake`). | `"Examples of rank-1 errors on paired Real val, which has two frames per video like Test. Captions are shortened. Only the first is a clear mistake of the model. In the others, the captions give little or no information that separates the two images."` | Figure 1's caption refers to `"both rerankers"` without naming 8B/2B or explaining the `price` tag and `+` merge; Figure 2 separates upper three and lower three rows in text with no divider line in the plot and omits sample sizes and which two pairs mismatch; and Table 4 leaves implicit whether Real val `Trained` includes the two heads. |

---

## 3. Section-by-Section Scores

| Section | Score | Main Weakness | Best Passage |
|---|---:|---|---|
| **Abstract** | **8 / 10** | Slightly long (20 double-column lines); folds text-input edits into the Test retriever training gain without a brief qualifier. | `"Should a system train its models on these pairs, or use released models as they are? We compare both options on the AI City Challenge 2026 Track~4 benchmark and find that the answer depends on the component."` |
| **1. Introduction** | **8 / 10** | Contribution bullets cite Sections 4.2, 4.1, and 4.4 out of ascending order, and the validation-transfer theme enters abruptly. | `"Published results do not settle which option is better: \citet{denteh2026smartlab} gain from training an embedding model but lose from training a reranker, whereas the winning challenge entry \citep{xiilab2026prc} trains both."` |
| **2. Task and Data** | **7 / 10** | Table 1 introduces `2B system`, `8B system`, and `paired` before they are defined; omits MRR@10 equivalence; ends `Task` with a 1-word widow (`video.`). | `"Real val has five frames of each video, and many of them look almost the same: 72\% of its images have a near-duplicate, compared with 1.6\% in Test."` |
| **3. Method (3.1 to 3.3)** | **7 / 10** | Ambiguous lowercasing scope in Section 3.1; residual zero-init vs. orthogonal projection curiosity; equal-weight recall quoted for `0.6/0.4` shortlist; `Assignment` vs. `matching` naming split; unstated whether `H_q` uses priced or unpriced scores. | `"An image that only one query wants keeps a price of zero, while the price of a contested image rises for all queries, so the query with the best alternative gives it up first."` |
| **4. Experiments (4.1 to 4.6)** | **7.5 / 10** | Shifts which slice `"Real val"` refers to without always naming it; mixes `0.93 to 1.4` precision; Figure 2 lacks a visual row divider and pair names; minor tension in `second look` caption-style explanation; `"in this respect"` ambiguity in Section 4.5; three 1-word widow lines (`help.`, `general.`, `little.`). | `"Although this loses 0.07 points $[-0.33, +0.13]$ on one-frame Real val and 0.33 $[-0.65, -0.07]$ on the holdout, it gains 0.20 on Test and gives our highest score, 96.74 mAP. We still report 96.54 as the result of \method, because our validation data gave no reason to add this step."` |
| **5. Limitations** | **9 / 10** | Only minor phrasing nit (`"four decisions followed one"`). Exceptionally candid, concise, and well structured. | `"Although we never set a weight from a Test score, four decisions followed one."` |
| **6. Related Work** | **8 / 10** | Minor attribution point (`oord2018cpc` for bidirectional contrastive loss in Section 3.1) and slight Oxford-comma inconsistency. | `"We do not claim these ideas as new. Our work adds a comparison of synthetic training between components and a study of which validation gains hold on Test."` |
| **7. Conclusion and Discussion** | **8 / 10** | `"more than some refinements"` is slightly vague. Strong forward-looking takeaway that goes beyond the abstract. | `"A small set of real images with independently written captions would have helped us more than some refinements."` |
| **End Matter** *(Team, Impact, LLM Use)* | **8 / 10** | Minor missing Oxford commas in parallel lists (`"analysis, preprocessing and core-set"`, `"draft, review and edit"`). | `"At rank~1 our system still returns a wrong image for about one query in seventeen, so its results should be checked by a human and not used to identify anyone."` |
| **Appendix (A to F)** | **7 / 10** | Reuses `"one frame"` in Appendix F for a 2,640-query filtered-shortlist slice; misplaces `"Rerankers read the original captions"` under `Fusion and matching`; omits explicit `L_app` formula in Appendix A; quotes `+1.45` in Appendix C prose against Section 4's rounding rule. | `"We fixed one condition before scoring it: it had to rank the second look below the 8B system, as Test does. It did not, so we used it only to study the matching."` |

---

## 4. Prioritized Improvements

Ordered by effect on the reader. Every replacement preserves all numbers, results, citations, disclosures, and claim strengths; uses plain academic English; contains no hype and no dashes as punctuation in prose; and keeps the names `Test`, `Synthetic val`, and `Real val`.

### 1. [HIGH] Specify which `Real val` subset is used across Sections 4.1, 4.3, 4.4, and Figure 2

- **What is wrong:** Table 1 defines five slices of `Real val` (`5,320`, `1,500`, `5x300`, `764`, `2,128`), yet prose and Figure 2 repeatedly write `"Real val"` or `"all frames of Real val"` without stating whether the score uses all 5,320 queries, 1,500 queries, or the 750-query reported half. Readers have to flip back to Appendix B and Appendix C to be sure.

- **Exact current text (`ortho_cas.tex:220`, Section 4.1):**
```latex
Since several parts change at once, we separate them on Real val (\cref{app:parts}).
```
- **Replacement text:**
```latex
Since several parts change at once, we separate them on the 750 queries of the reported half of Real val with all frames (\cref{app:parts}).
```

- **Exact current text (`ortho_cas.tex:304`, Section 4.3):**
```latex
On Real val with a 2B system, the entropy factor in \cref{eq:cost} adds only 0.06 to 0.22 points.
```
- **Replacement text:**
```latex
On the reported half of Real val with a 2B system and all frames, the entropy factor in \cref{eq:cost} adds only 0.06 to 0.22 points.
```
*(Verify that 0.06 to 0.22 was measured on the reported half with all frames; if measured on a different slice, substitute that slice name.)*

- **Exact current text (`ortho_cas.tex:317`, Section 4.4):**
```latex
Training the retriever, reranking, matching and moving to 8B models each add more than three points on Real val with all frames, and all of them improve Test.
```
- **Replacement text:**
```latex
Training the retriever (on all 5,320 queries of Real val), as well as reranking, matching, and moving to 8B models (on the 750 queries of the reported half with all frames), each add more than three points, and all of them improve Test.
```

- **Exact current text (`ortho_cas.tex:313`, Figure 2 caption):**
```latex
  \caption{Six small changes in mAP, as predicted on Real val (circles, with 95\% confidence intervals) and as measured on Test (diamonds). Four of the six change sign. The upper three use all frames of Real val, and the lower three use one-frame Real val. Two pairs do not match exactly (\cref{app:transfer}).}
```
- **Replacement text:**
```latex
  \caption{Six small changes in mAP, as predicted on Real val (circles, with 95\% confidence intervals) and as measured on Test (diamonds). Four of the six change sign. The upper three use all frames of the reported half of Real val (750 queries), and the lower three use one-frame Real val (1,500 queries for second look, 750 for the other two). Two pairs (trained 2B, top 50; enlarged view, 8B system) do not match exactly (\cref{app:transfer}).}
```

---

### 2. [HIGH] Rename `"one frame"` in Appendix F so it does not collide with `one-frame Real val`

- **What is wrong:** Table 1 defines `one-frame` (`one-frame Real val`) as `5 x 300` queries against a `1,064`-image single-frame gallery. Appendix F reuses `"one frame"` for `2,640` queries across all `1,064` videos whose precomputed top-10 shortlists are filtered down to an average of `2.3` images. Readers naturally mistake the two sets for the same benchmark.

- **Exact current text (`ortho_cas.tex:571`, Appendix F):**
```latex
With one frame per video, the rule of \citet{xiilab2026prc} is clearly worse, while the difference from \citet{phamduy2026protocol} is within noise. We did not repeat this test with the 8B scores or with the prices. The one-frame column covers all videos of Real val, not only the first 300. For it, we reused existing shortlists of ten images and kept only those with the same frame position as the query.
```
- **Replacement text:**
```latex
On filtered single-frame shortlists, the rule of \citet{xiilab2026prc} is clearly worse, while the difference from \citet{phamduy2026protocol} is within noise. We did not repeat this test with the 8B scores or with the prices. The filtered column covers all videos of Real val, not only the first 300: we reused existing shortlists of ten images and kept only candidates with the same frame position as the query.
```

- **Exact current text (`ortho_cas.tex:574`, Table 11 caption):**
```latex
  \caption{Matching rules applied to the same scores, in mAP on Real val with all frames (750 queries) and with one frame (2,640 queries). ``Greedy'' is the rule of \citet{xiilab2026prc} and ``slack'' that of \citet{phamduy2026protocol}. The last column gives the difference from our rule on one frame, with 95\% confidence intervals.}
```
- **Replacement text:**
```latex
  \caption{Matching rules applied to the same 2B scores, in mAP on Real val with all frames (750 queries) and on filtered single-frame shortlists (2,640 queries, average 2.3 candidates each). ``Greedy'' is the rule of \citet{xiilab2026prc} and ``slack'' that of \citet{phamduy2026protocol}. The last column gives the difference from our rule on the filtered column, with 95\% confidence intervals.}
```
*(Also rename the column header `One frame` in Table 11 to `Filtered` to match.)*

---

### 3. [HIGH] Define `paired` and foreshadow `2B system` / `8B system` where Table 1 uses them

- **What is wrong:** A first-time reader encounters `2B system`, `8B system`, and `paired` in Table 1 on page 2 with zero explanation in Section 2 (`paired` is not defined until page 5; `2B`/`8B` rerankers appear on page 3).

- **Exact current text (`ortho_cas.tex:117`, Section 2):**
```latex
For reranking and assignment, we work with the first 300 videos of Real val and split them into two halves by taking every other video. We choose settings on the \emph{selection half} and report results on the \emph{reported half}. The remaining 764 videos form a \textbf{holdout}, on which we only check finished choices. Each of them contributes one query, and the gallery holds all 1,064 images with the same frame position. Values in brackets are 95\% confidence intervals from a paired bootstrap, which compares two systems on the same resampled queries or videos.
```
- **Replacement text:**
```latex
For reranking and assignment (tested with our smaller 2B and larger 8B rerankers, \cref{sec:stage2}), we work with the first 300 videos of Real val and split them into two halves by taking every other video. We choose settings on the \emph{selection half} and report results on the \emph{reported half}. The remaining 764 videos form a \textbf{holdout}, on which we only check finished choices. Each of them contributes one query, and the gallery holds all 1,064 images with the same frame position. We also form \textbf{paired} Real val by keeping the two least similar frames of each video to study matching (\cref{sec:matching}). Values in brackets are 95\% confidence intervals from a paired bootstrap, which compares two systems on the same resampled queries or videos.
```

---

### 4. [MEDIUM] Clarify Figure 1's caption so Stage 1, Stage 2, and Stage 3 stand alone

- **What is wrong:** Figure 1's caption says `"both rerankers"` before explaining there are two (8B and 2B), does not explain what the `+` circle combines, and never mentions the red `price` tag next to the contested image in Stage 3.

- **Exact current text (`ortho_cas.tex:60`, Figure 1 caption):**
```latex
  \caption{Overview of \method. Only the SigLIP2 retriever is trained on synthetic data. In the second stage, both rerankers see the original and the enlarged image. In the third stage, the boxes on the left are queries. Two of them want the same image, and the dashed arrow leads one of them to its next choice. The example is illustrative. Photos: test set of the 2025 edition \citep{yang2025beyond} and UCF-Crime \citep{sultani2018ucfcrime}.}
```
- **Replacement text:**
```latex
  \caption{Overview of \method. Only the SigLIP2 retriever is trained on synthetic data; its appearance and action scores are summed with the released Qwen3-VL-Embedding-8B retriever at the ``+'' node to keep the top 50 images. In the second stage, the released 8B reranker and then the 2B reranker both see the original and the enlarged image. In the third stage, the boxes on the left are queries, the ``price'' tag lowers the score of a contested image, and the dashed arrow moves one conflicting query to its next choice. The example is illustrative. Photos: test set of the 2025 edition \citep{yang2025beyond} and UCF-Crime \citep{sultani2018ucfcrime}.}
```

---

### 5. [MEDIUM] Clarify lowercasing scope, `SigLIP2`, and `Assignment` naming in Section 3

- **What is wrong:** Section 3.1 writes `"We also convert all text to lowercase"`, leaving readers thinking rerankers also read lowercased queries until Appendix A. Section 3.1 also assumes readers know SigLIP2 is a contrastive image-text encoder, and Section 3.3 uses `"Assignment"` while Tables 1 and 2 say `"matching"`.

- **Exact current text (`ortho_cas.tex:129`, Section 3.1):**
```latex
\paragraph{Appearance and action vectors.} We start from SigLIP2 SO400M at 384~px \citep{tschannen2025siglip2} and adapt the attention projections of its last six blocks with DoRA \citep{liu2024dora}, a variant of low-rank adaptation (LoRA) \citep{hu2022lora} that also learns the magnitude of the weights.
```
- **Replacement text:**
```latex
\paragraph{Appearance and action vectors.} We start from SigLIP2 SO400M at 384~px \citep{tschannen2025siglip2}, a contrastive image-text encoder, and adapt the attention projections of its last six blocks with DoRA \citep{liu2024dora}, a variant of low-rank adaptation (LoRA) \citep{hu2022lora} that also learns the magnitude of the weights.
```

- **Exact current text (`ortho_cas.tex:144`, Section 3.1):**
```latex
We also convert all text to lowercase, because the SigLIP2 tokenizer treats uppercase and lowercase words as different tokens.
```
- **Replacement text:**
```latex
We also convert all text to lowercase for SigLIP2, because its tokenizer treats uppercase and lowercase words as different tokens; the rerankers keep the original capitalization.
```

- **Exact current text (`ortho_cas.tex:179`, Section 3.3):**
```latex
A strict matching could force a query onto an unrelated image. As a fallback, a query may therefore keep its favorite at a fixed cost $\Delta_0(1-\hat{H}_q)$, even if another query uses the same image. This cost is lowest for uncertain queries, whose scores give no good reason to move them to a particular other image. The selected image moves to rank~1, and the other images keep their order.
```
- **Replacement text:**
```latex
A strict matching could force a query onto an unrelated image. As a fallback, a query may therefore keep its favorite at a fixed cost $\Delta_0(1-\hat{H}_q)$, even if another query uses the same image. This cost is lowest for uncertain queries, whose scores give no good reason to move them to a particular other image. The selected image moves to rank~1, and the other images keep their order. In the tables and experiments below, we refer to this step as \emph{matching}.
```

---

### 6. [MEDIUM] Reorder the Introduction's contribution list to match section order

- **What is wrong:** The three bullets point to `Section 4.2`, `Section 4.1`, and `Section 4.4` out of ascending order.

- **Exact current text (`ortho_cas.tex:75` to `L80`, Introduction):**
```latex
\begin{itemize}
  \setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}\setlength{\topsep}{1pt}
  \item a comparison of synthetic training for two components of one system, the retriever and the reranker (\cref{sec:synthetic});
  \item a complete system that reaches 96.54 mAP on the official test set, with the gain of each main step (\cref{sec:ladder});
  \item evidence that small validation gains often do not hold on the test set (\cref{sec:transfer}).
\end{itemize}
```
- **Replacement text:**
```latex
\begin{itemize}
  \setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}\setlength{\topsep}{1pt}
  \item a complete system that reaches 96.54 mAP on the official test set, with the gain of each main step (\cref{sec:ladder});
  \item a comparison of synthetic training for two components of one system, the retriever and the reranker (\cref{sec:synthetic});
  \item evidence that small validation gains often do not hold on the test set (\cref{sec:transfer}).
\end{itemize}
```

---

### 7. [MEDIUM] Clarify Table 4's `Trained` retriever rows and acknowledge the `second look` holdout tension

- **What is wrong:** Table 4 footnote `†` explains the text-input difference on Test, but does not confirm that `Trained` means the version with appearance and action heads (`78.08` vs. `76.69` without heads in Table 2). In Section 4.4, `second look` gains `+1.0` on the holdout with `"reworded captions"` (unexplained), yet the next paragraph offers `"92% begin with 'the image shows'"` as a likely cause without noting that tension.

- **Exact current text (`ortho_cas.tex:261`, Table 4 caption):**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the retriever on both sets, but it helps the reranker only on Real val. Real val uses all 5,320 queries for the retriever, and the 750 queries of the reported half without matching for the reranker.}
```
- **Replacement text:**
```latex
  \caption{Effect of synthetic training on mAP. Training (including the appearance and action heads for SigLIP2) helps the retriever on both sets, but it helps the reranker only on Real val. Real val uses all 5,320 queries for the retriever, and the 750 queries of the reported half without matching for the reranker.}
```

- **Exact current text (`ortho_cas.tex:323`, Section 4.4):**
```latex
One likely cause lies in the captions of Real val. A Qwen model wrote them, and 92\% begin with ``the image shows'', whereas the Test queries vary in style. Rerankers from the same model family may find such text unusually easy. A confidence interval does not reveal this problem, because it reflects the choice of queries within Real val and not the difference between Real val and Test.
```
- **Replacement text:**
```latex
One likely cause lies in the captions of Real val. A Qwen model wrote them, and 92\% begin with ``the image shows'', whereas the Test queries vary in style. Rerankers from the same model family may find such text unusually easy, though rewording the holdout captions did not remove the gain of second look. A confidence interval does not reveal this problem, because it reflects the choice of queries within Real val and not the difference between Real val and Test.
```

---

### 8. [MEDIUM] Remove the four 1-word widow lines and add a visual divider to Figure 2

- **What is wrong:** Four paragraphs in the main body end with a single orphaned word: `video.` (PDF p. 2 col 1), `help.` (PDF p. 4 col 2), `general.` (PDF p. 5 col 2), and `little.` (PDF p. 6 col 2). In `figures/transfer.pdf`, adding a light horizontal dashed divider between the third and fourth rows makes the caption's `"upper three"` vs. `"lower three"` immediately visible.

- **Exact current text (`ortho_cas.tex:85`, p. 2 `video.`):**
```latex
Besides many unrelated distractors, the gallery therefore contains one closely related wrong image for every query: the other frame of its video.
```
- **Replacement text:**
```latex
Besides many unrelated distractors, every query therefore has one closely related wrong image in the gallery: the other frame of the same video.
```

- **Exact current text (`ortho_cas.tex:220`, p. 4 `help.`):**
```latex
The prices add only 0.22 $[-0.13, +0.56]$, so we cannot say that they help.
```
- **Replacement text:**
```latex
The prices add only 0.22 $[-0.13, +0.56]$, so their benefit is inconclusive.
```

- **Exact current text (`ortho_cas.tex:295`, p. 5 `general.`):**
```latex
Our result is therefore about replacing one strong released reranker by a trained version of itself. It does not show that training rerankers fails in general.
```
- **Replacement text:**
```latex
Our result is therefore about replacing one strong released reranker with a trained version of itself, not a claim that reranker training fails in general.
```

- **Exact current text (`ortho_cas.tex:328`, p. 6 `little.`):**
```latex
A longer shortlist would therefore help little.
```
- **Replacement text:**
```latex
A longer shortlist would help little.
```

---

### 9. [LOW] Fix minor prose, citation, consistency, and placement nits

- **Note MRR@10 equivalence (`ortho_cas.tex:85`, Section 2):**
  - Exact current text: `and the average over all queries is the mean average precision (mAP), our main metric.`
  - Replacement text: `and the average over all queries is the mean average precision (mAP, equivalent here to mean reciprocal rank, MRR@10), our main metric.`
- **Fix ambiguous `"in this respect"` (`ortho_cas.tex:353`, Section 4.5):**
  - Exact current text: `\Cref{tab:failures} shows examples from paired Real val, which resembles Test most closely in this respect.`
  - Replacement text: `\Cref{tab:failures} shows examples from paired Real val, which resembles Test in having two frames per video.`
- **Split the 44-word sentence in Section 4.1 (`ortho_cas.tex:254`):**
  - Exact current text: `The second-best entry \citep{phamduy2026protocol} uses the same released 8B reranker as we do, so its advantage must come from other parts, such as its three late-interaction retrievers, which compare a query and an image token by token, or its stricter instruction for the reranker.`
  - Replacement text: `The second-best entry \citep{phamduy2026protocol} uses the same released 8B reranker as we do. Its advantage must therefore come from other parts, such as its stricter reranker instruction or its three late-interaction retrievers, which compare a query and an image token by token.`
- **Smooth `"73 to 78 mAP and 81.7 mAP"` (`ortho_cas.tex:297`, Section 4.2):**
  - Exact current text: `which reach 73 to 78 mAP \citep{pham2026falcon} and 81.7 mAP \citep{nguyen2026actpair}.`
  - Replacement text: `which reach 73 to 78 mAP \citep{pham2026falcon} and up to 81.7 mAP \citep{nguyen2026actpair}.`
- **Clarify `"more than some refinements"` (`ortho_cas.tex:384`, Conclusion):**
  - Exact current text: `A small set of real images with independently written captions would have helped us more than some refinements.`
  - Replacement text: `A small set of real images with independently written captions would have helped us more than most of the small refinements we tested.`
- **Fix Appendix C rounding discrepancy (`ortho_cas.tex:456`) and move misplaced sentence in Appendix A (`ortho_cas.tex:421`):**
  - In `ortho_cas.tex:456`, write `and +1.45 in \cref{tab:synthetic}` only if noting you quote the exact table value, or clarify Section 4's rule applies to `"differences of one point or more in the main text"`.
  - Move `"Rerankers read the original captions, not the lowercased ones."` from the end of `Fusion and matching` (L421) to the end of `Reranker training` (L423) or Section 3.1 `Text input` (L144).
- **Harmonize Oxford commas across the six exceptions** (`L220`, `L317`, `L390`, `L395`, `L407`) if aiming for full typographic consistency (the paper uses Oxford commas 43 times vs. 6 omissions).

---

## 5. Claims, Math, and Details That Appear Wrong, Ambiguous, or Worth Checking

*(Reported separately; no number, citation, or claim strength was altered in the replacement texts above.)*

1. **Test retriever gain (`">30 points"`) is not isolated from text-input changes (`Abstract L53`, `Intro L70`).** On `Real val`, both released and trained SigLIP2 use the new text input, isolating training at `+31.76` (Table 4). On `Test`, however, `Released SigLIP2 + text input` was never run alone; Table 2 jumps from `42.37` to `76.69` (`+34.32`, training plus text input) and `78.08` (`+1.39`, heads). Table 4 footnote `†` honestly discloses this, and text input added only `+2.0` on Real val and `+4.6` on Synthetic val, so training almost certainly accounts for 30+ points on Test too. Still, the Test attribution is inferred rather than directly isolated.
2. **Residual zero-init vs. orthogonal projection (`Section 3.1 L129 to L133`, `Appendix A L409`).** Section 3.1 says `"Two small residual heads then map each image or text embedding to an appearance vector a and an action vector c"`, and Appendix A says `"Each head is a residual two-layer network with 512 hidden units whose last layer starts at zero"`. If both heads literally output `x + g(x)` with `g(x) = 0` at initialization, then `a = c = x`, so Eq. (1) computes `c - (<c, a> / (||a||^2 + eps)) * a = (eps / (||x||^2 + eps)) * x`, which is parallel to `a` and gets rescaled by `norm` to unit length parallel to `a` until asymmetry breaks it. Verify against the code whether one head is initialized differently or not residual around the same vector.
3. **`second look` holdout tension (`Section 4.4 L319 and L323`).** L319 states that `second look` gains `+1.4` on one-frame Real val and `+1.0` on the holdout `"with reworded captions"`. L323 then proposes `"92% begin with 'the image shows'"` as a likely cause of why Qwen rerankers find Real val unusually easy. If rewording removed `"the image shows"` and the gain remained `+1.0`, phrasing alone does not explain the transfer failure (unless the rewording kept Qwen style or the gain comes from image/domain properties). Also clarify who/how the holdout captions were reworded.
4. **Slight over-narrowing on `Pham Duy et al. (2026)` (`Section 4.1 L254`).** `"uses the same released 8B reranker as we do, so its advantage must come from other parts, such as its three late-interaction retrievers ... or its stricter instruction for the reranker."` That is fine broadly, though image resolution, preprocessing, prompt formatting, score calibration/fusion, and matching differences are also unexamined possibilities beyond the two ideas tested in Appendix E.
5. **Minor framing asymmetry between Section 4.4 (`L321`) and Section 5 (`L365`).** L321 says `"We still report 96.54 as the result of ORTHO-CAS, because our validation data gave no reason to add this step."` Meanwhile, Section 5 candidly discloses that `second look` was dropped despite winning on validation (`+1.42`) and `enlarged view` was kept for 8B after an inconclusive validation CI (`[-0.05, +1.09]`). Both facts are true and disclosed, but the actual rule applied was `"do not add a change that failed validation, and drop changes that failed Test"`.
6. **Ambiguous `"in this respect"` for Table 5 (`Section 4.5 L353`).** Immediately after saying some errors cannot be avoided because `"the caption describes a black frame or is identical for two images"`, the text says `"Table 5 shows examples from paired Real val, which resembles Test most closely in this respect."` There is no evidence in the paper that Test contains black frames or duplicate videos (Section 2 notes Test has only `1.6%` near-duplicates vs. `72%` in Real val). The intended referent is `"two frames per video"`.
7. **Shortlist recall statistic vs. actual weights (`Section 3.1 L146`).** Still quotes `98.7%` top-50 recall for an *equal-weight* sum right before defining the shortlist with `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)`.
8. **Missing `L_app` formula and unstated `H_q` input (`Appendix A L409`, `Section 3.3 L179`).** Appendix A defines `L_act` and `L_KL` explicitly, leaves `L_app` prose-only, and does not clarify whether `action temperature of 0.07` applies to `CE(T, I)` or `L_app`, nor whether `H_q` in Eq. (5) uses priced scores `\tilde{s}_{qj}` or unpriced `s_{qj}`.
9. **Citation precision (`Section 3.1 L140`).** Cites only `oord2018cpc` (unidirectional InfoNCE) for a bidirectional image-text contrastive loss.

---

## 6. Status of Round 2 Review Items

*(Checked **after** fixing all scores above; no score was changed because of Round 2.)*

| Round 2 Item | Status in Current v1.4 | Notes |
|---|---|---|
| **1. [HIGH] Fix mAP definition and smooth `Task` paragraph** | **Resolved** | Now states `1/r` for `r <= 10`, zero otherwise, averaged over queries; smooth ending. (Optional MRR@10 note left as LOW polish.) |
| **2. [HIGH] Scope Abstract retriever vs. reranker to Test & subset** | **Partly resolved** | Now scoped to `"On the test set"`. Still does not mention the text-input edit bundled into the Test retriever gain or the 60k-query subset for reranker training. |
| **3. [HIGH] Align Figure 1 Stage 2 arrows & clarify caption** | **Partly resolved** | Shared horizontal bus line now connects both `original` and `enlarged` to both `8B` and `2B`, and `"the boxes on the left are queries"` replaces `"each bar is a query"`. Caption still omits naming `8B`/`2B` roles, `+`, and the `price` tag (Improvement 4). |
| **4. [HIGH] Disambiguate `"the other videos"`, explain `holdout`, cite 2025 annotations** | **Resolved** | All three fixed cleanly in Section 2 (`L87`, `L117`). |
| **5. [HIGH] Add active splits and caveat pointers to Fig. 2, Table 4, Table 7 captions** | **Partly resolved** | Tables 4 and 7 are resolved. Figure 2 still omits `"reported half"`, sample sizes (`750` vs. `1,500`), which two pairs do not match, and a plot divider (Improvements 1 and 8). |
| **6. [MEDIUM] Define `Sim2Real` and tie `"zero-shot reranking"` to title** | **Resolved** | Both defined explicitly in the Introduction (`L68`, `L72`). |
| **7. [MEDIUM] Fix double `"about"` in Section 3.2** | **Resolved** | Now reads `"half of the gallery reaches the reranker as only about 70 visual tokens."` |
| **8. [MEDIUM] Fix `"uses no image twice"` contradiction and stray Oxford comma** | **Resolved** | Rephrased cleanly without the stray Oxford comma; fallback follows immediately. |
| **9. [MEDIUM] Reconcile decimal-precision rule with Tables 4, 7, 10** | **Partly resolved** | Section 4 now restricts rounding to prose (`"In the text"`). Appendix C prose still writes `+1.45` and Section 4.2 writes `"0.93 to 1.4"`. |
| **10. [MEDIUM] Separate ranks 6 to 10 from queries outside top ten** | **Resolved** | Now gives exact breakdown: `1,864`, `97`, `7`, and `10`. |
| **11. [MEDIUM] Include Test near-duplicate rate check in Limitations** | **Resolved** | Explicitly included at `L367`. |
| **12. [MEDIUM] Fix page-break splits and short widow lines** | **Partly resolved** | Major splits on p. 1 to 2 and p. 7 to 8 are fixed, plus `finds 98.7%.` and `one H100.`. Four 1-word widow lines remain: `video.` (p. 2), `help.` (p. 4), `general.` (p. 5), `little.` (p. 6). |
| **13. [LOW] Separate `STAR` and `ActPair` footnotes in Table 3** | **Resolved** | Uses `‡` and `§`. |
| **14. [LOW] Add Table 11 CIs to Section 4.3 prose** | **Resolved** | Inline CIs `[-0.44, +0.02]` and `[-1.41, -0.74]` included. |
| **15. [LOW] Explain why Table 5 switches to `paired Real val`** | **Resolved** | Caption explicitly notes `"which has two frames per video like Test"`. |
| **16. [LOW] Duplicate date notice, Table 6/8 notes, Fig. 2 labels, `top 5`/`top 10`** | **Resolved** | Notice shortened to `Report v1.4.`; Table 6 (`750 queries`) and Table 8 (`all 1,500 queries`) clarified; Figure 2 labels match Table 7; `top 5`/`top 10` unified. |
| **17. [LOW] Tighten opener of `Baseline of the retriever`** | **Resolved** | Renamed `Strength of the released retriever` and smoothed. |
| **R2 Claim 1 (`\Delta_0(1-\hat{H}_q)` inversion)** | **Partly resolved** | Now explained in prose as intentional (`"lowest for uncertain queries, whose scores give no good reason to move them to a particular other image"`). |
| **R2 Claim 2 (`2,640` queries in Table 11)** | **Resolved** | Explained in Appendix F (half of 5,320 minus empty filtered shortlists). |
| **R2 Claim 3 (Table 7 `+0.48` vs. Table 8 `+0.41`)** | **Resolved** | Appendix C clarifies reported half vs. all 1,500 queries. |
| **R2 Claim 4 (`0.6/0.4` vs. equal-weight `98.7%`)** | **Open** | Still quotes `98.7%` for equal weights before defining `0.6/0.4`. |
| **R2 Claim 5 (Table 4 `Real val` text-input footnote)** | **Resolved** | Footnote `†` explicitly notes both models already use the new text input on Real val. |
| **R2 Claim 6 (`"matching ... more than three points on Real val"`)** | **Partly resolved** | Narrowed to `"on Real val with all frames"` (holds for 8B `+3.60` in Table 6, still not for 2B `+2.42` in Table 11). |
| **R2 Claim 7 (Missing reproducibility details)** | **Partly resolved** | Resolved: WiSE-FT (`equal weight`), `second look` model (`Qwen3-VL-8B-Instruct`), `top 10` selector (`8B and shortlist scores combined`), `82.4/82.5` context removed, `"For the released model"` clarified. Still open: exact `second look` fusion weight and `L_app` formula. |
| **R2 Claim 8 (`oord2018cpc` for symmetric contrastive loss)** | **Open** | Still cites only `oord2018cpc`. |
| **R2 Claim 9 (Table 1 `holdout` gallery composition)** | **Resolved** | Explained in Section 2 (`L117`). |
| **R2 Claim 10 (Table 5 row 2 ellipses)** | **Open** | Captions remain shortened with ellipses (noted in caption). |
| **R1 Claim 10 (`Test`-only runtime)** | **Open** | Still bundled with validation sets (explicitly disclosed as not timed separately). |
