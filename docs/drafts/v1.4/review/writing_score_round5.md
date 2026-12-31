# Writing Review (Round 5): ORTHO-CAS (v1.4)

- **Source:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.tex` (594 lines)
- **PDF:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.pdf` (11 pages, ICML 2026 template; all 11 pages inspected, plus pages 2 and 6 at high resolution)
- **Reference guide:** `/Volumes/HP_P900/Users/tungnguyen/.claude/skills/academic-paper-review/references/sources/writing-guide/README.md`
- **Audience assumed:** University computer vision instructor and classmates who know computer vision but not this benchmark
- **Independence note:** All scores, section grades, reader notes, and claim checks were fixed before reading `writing_score_round4.md`. No score was changed afterward.

---

## Overall Score: **7.4 / 10** *(mean of the eight subscores: 7.38 / 10)*

*(Anchors: 5 = typical student report, 7 = solid workshop paper, 9 = strong top-conference paper.)*

This is a remarkably clear, plain-spoken, and honest course report. The prose has zero contractions, zero prose em-dashes, zero hype or AI-cliché phrasing, accurate `\citet`/`\citep` usage, balanced 11-page layout, crisp figures, and thorough disclosures (single runs, 16 test submissions, Test-input inspection, 96.74 not claimed as \method's result, unexplained 48.52-point gap, and the 384 vs. 768 px confound). It reads comfortably above a solid workshop paper in transparency and structure, and sits below an 8 mainly because of a handful of cross-reference and precision gaps (Table 4 `+1.45` vs. Figure 2 `+0.95`, `"matching ... more than three points"` holding for 8B but not 2B, `"mean reciprocal rank"` vs. truncated `MRR@10`, `"the larger of two tests"` in Section 4.3, missing context in Appendices E and F) and a slightly choppy, over-compressed sentence rhythm in several paragraphs.

---

## 1. First-Time Reader Notes (Reading Start to Finish)

Places where I paused, reread, met an unexplained term, or noticed a structural or stylistic snag:

- **Abstract (line 53):** Clear two-question tension and concrete example. Minor subject shift: `"Our reranker, which compares the query with each candidate, also improves on real validation images but loses about one point on the test set."` reads literally as if the reranker improved on its own rather than *synthetic training* improving it. Also omits the second (released) retriever and the fallback option of matching (reasonable compression for an abstract, though slightly surprising when Figure 1 immediately shows two retrievers).
- **Figure 1 (`overview.pdf`, p. 2 high-res, line 60):** Clean, legible, colorblind-friendly, accurate caption. Small visual ambiguity: inside Panel 1, `appearance` and `action` arrows merge right beside the `+` circle that combines SigLIP2 and Qwen3-VL-Embedding-8B, whereas `+` is the inter-retriever weighted sum (and the caption explains `+` clearly).
- **Section 1, Introduction (lines 64–81):** Strong story and published conflict (`denteh2026smartlab` vs. `xiilab2026prc`). Minor vagueness in `"how to choose when the test labels are hidden"` (choose models, settings, or changes?). `"Synthetic training improves our retriever by more than 30 points"` repeats the abstract's phrasing closely and omits `"mAP"` on first mention in the body. `"adapted retriever"` introduces a synonym for `"trained retriever"`.
- **Section 2, `Task.` (line 85):** Crisp, clear definition. Imprecision: because scores are zero for $r > 10$, `"equals the mean reciprocal rank"` should specify truncated at rank 10 (`MRR@10`).
- **Section 2, `Training data.` (line 87):** Very readable. Does not briefly say *how* the 200,000 subset caps frequent action-scene combinations (uniform cap? stratified?), and `"features of the released SigLIP2 image-text model"` would be slightly clearer as `"image features"`.
- **Section 2, `Validation data.` (lines 89–118) & Table 1:** Excellent explanation of why the 2025 test set cannot be used and why near-duplicates distort Real val. Minor clipped sentence: `"It only checks finished choices."` Also, `"72% of the images have a near-duplicate"` relies on a definition in Appendix A with no inline pointer there. Later in Figure 2 / Table 7, `"one-frame Real val, with 1,500 queries for the second look and 750 for the others"` appears without stating which 750 queries those are (presumably the reported half).
- **Section 3, opening (line 123):** Clear definition of `$z(\cdot)$` (`"standardized to zero mean and unit variance over all images scored for the query"`).
- **Section 3.1, `Appearance and action vectors.` (lines 129–139):** Clean DoRA/LoRA gloss. Minor math redundancy: `a` and `c` are called `"two unit vectors"`, yet Eq. (1) divides by `\|a\|_2^2 + \epsilon` (numerical safeguard, easy to notice). Also, `\alpha(T)` is described as `"predicted from the text"`, leaving readers surprised when Appendix A reveals it is trained *only* through the KL term.
- **Section 3.1, `Training loss.` (lines 141–143):** `InfoNCE` is not expanded/glossed briefly, and `WiSE-FT` is cited without a short clause explaining what it does (interpolates a fine-tuned model with the released one). `"any weight on the released model lowered the mAP"` could say `"any weight we tested"`.
- **Section 3.1, `Text input.` (line 145):** Very clear. Says `"1.96 points on Real val and by 4.62 on Synthetic val"` before Section 4 introduces `"Differences are in points of mAP unless stated otherwise."`
- **Section 3.1, `Second retriever.` (line 147):** Gives the top-50 recall of an equal-weight sum (`98.7%`), then switches immediately to `0.6 z(s_SigLIP2) + 0.4 z(s_Qwen)` with no reason and no recall for `0.6/0.4`.
- **Section 3.2, `Enlarged view.` (line 154):** `"half of the gallery reaches the reranker as only about 70 visual tokens"` (`"at most about 70"` fits a median of 296 px better).
- **Section 3.2, `Combined score.` (lines 156–162):** Clear Eq. (3), explicitly explains zero-imputation outside the top 10. Minor omission: Appendix A never lists the fusion weight `$w$` used for the `2B system`.
- **Section 3.3, `Assignment.` (lines 165–183):** Very clear intuition for both image prices and matching fallback.
- **Section 4, lead-in & 4.1 `Main Results` (lines 188–255):** Clear definitions of `2B system` and `8B system`. Table 2 footnote `$^\dagger$` honestly flags the `$w$` changes. Minor stiff phrasing: `"Without matching, we have scored only a 2B system"` (`"we scored only"`). Minor overstatement: `"neither improved our system (\cref{app:negative})"` when Table 10 shows `Stricter instruction, Real val: +0.25 [+0.00, +0.60]`.
- **Section 4.2, `Synthetic Training Helps the Retriever, Not the Reranker` (lines 259–298):** Strong finding and exemplary restraint. One major reader snag: Table 4 reports `Real val, top 20` as `+1.45`, while Figure 2 (next page) and Table 7 report `+0.95`, with **no pointer in Table 4 or the main text** (only Appendix C explains the different fusion weight `$w$`). Also, `"Our implementation does not appear to be broken, since it reaches 76.90 mAP on the test queries of the 2025 edition, although with a much smaller gallery of 1,978 images"` is honestly hedged, though a small-gallery check does not fully rule out an indexing issue on the 36,773-image gallery.
- **Section 4.3, `Matching Separates Frames of the Same Video` (lines 300–305):** Abrupt jumps: Paragraph 1 uses `paired Real val` (8B); Paragraph 2 jumps to `all of Real val` and `its first 300 videos` (2B, no CI or table for `0.22` and `0.06`), then references `"the larger of two tests"` without naming what that test is (`filtered shortlists`, 2,640 queries, Appendix F).
- **Section 4.4, `Small Validation Gains Often Do Not Hold` & Figure 2 (lines 307–324):** Compelling section and crisp, readable Figure 2 (p. 6 high-res). Imprecision in paragraph 1: `"Reranking, matching, and the move to 8B models each add more than three points on the reported half."` holds for 8B matching (`+3.60`, Table 6), not 2B matching (`+2.42`, Table 11). Paragraph 4 says `"we rewrote 80% of the holdout captions in other styles, and the gain remained"` and `"Paired Real val includes it and still prefers the second look"` without giving either number or saying how the captions were rewritten.
- **Section 4.5, `Most Remaining Errors Are Near Misses` & Table 5 (lines 326–354):** Exact Test counts (`1,864 + 97 + 7 + 10 = 1,978`). Minor logical slip: `"outside the top 10 for only 10, so a longer shortlist would bring little."` conflates the top-10 output count with the 50-image shortlist length. Slightly terse phrasing: `"names different colors from the query"`. Table 5 row 1 (`"One attribute is wrong"`) actually differs in posture and wall too (`"leaning against a brick wall"` vs. `"standing near the car"`).
- **Section 4.6, `Computational Cost` (line 356–359):** Clean, exact pair counts (`158,240`, `118,680`, `39,560`). Does not report peak VRAM for the 8B inference run (only the 48 GB GPU size).
- **Section 5, `Limitations` (lines 361–370):** Exemplary candor. Covers matching assumptions, rules ambiguity, 16 Test submissions, 4 Test-influenced decisions, Test-input inspection, single runs, unisolated effects, 384 vs. 768 px, and `$w$` changes. Minor ambiguity: `"saw images of at most 384 px in training and on Real val"` does not say whether the *released* reranker was also evaluated at 384 px on Real val.
- **Section 6, `Related Work` (lines 372–378):** Ideal placement (before Conclusion), ideal length (3 paragraphs). Tiny citation-order nit: same-year citations are out of alphabetical order in two spots (`phamduy2026protocol,xiilab2026prc,volan2026star` and `zhang2026lightair,ergasti2026seda,fu2026gradco`).
- **Section 7, `Conclusion and Discussion` (lines 380–387):** Goes cleanly beyond the abstract with a practical rule, candid reflection on human-captioned validation data, and a sharp next question.
- **End matter & References (pp. 8–9):** Clean, honest, accurate (`one query in seventeen`). One tiny layout widow: top of page 8 column 2 begins with `2022.` alone from `Baek et al.`
- **Appendix A–F (pp. 10–11):**
  - Appendix A (lines 408–428): Clear and compact. Omits the `$w$` value for the `2B system`; `\mathrm{CE}(T,I)` hides temperature `0.07` and negative `I^-`.
  - Appendix B (lines 430–451): Clean; prose does not note that adding prices drops R@1 slightly (`83.20` to `83.07`) in Table 6.
  - Appendix C (lines 453–505): Splits mid-sentence across pages 10 and 11 (`"Most pairs measure the same change"` on p. 10 col 2 / `"on both sets, but two do not match exactly."` on p. 11 col 1). Slightly ambiguous `"there"` in `"The second look was tested there without the 2B reranker."`
  - Appendix D (lines 507–540): Transparent log of all 16 submissions; numbers match Tables 2, 4, and 8 exactly.
  - Appendix E (lines 542–567): Does not say where the other ~33,936 images in the 36,000-image gallery came from, or what `"Listwise reranking"` did / why it has no interval. Table 10 caption says `"on the half of each set not used for selection"` (slightly loose relative to `"reported half"`). Title `"Ideas That Did Not Help"` sits over `+0.25 [+0.00, +0.60]` (`Stricter instruction, Real val`).
  - Appendix F (lines 569–592): `"2.3 of ten"` mixes numeral and word. `"There, the full version of the rule..."` is slightly stiff. `"The reranking run differs from that of Table 4."` does not say how it differs (to explain `75.31` vs. `76.56`).

---

## 2. Criterion Scores (1 to 10)

| Criterion | Score | Reason | Verbatim Evidence | What Keeps It from One Point Higher |
|---|---:|---|---|---|
| **(a) Story and motivation** | **8 / 10** | Sharp two-question conflict rooted in published disagreement (`denteh2026smartlab` vs. `xiilab2026prc`), concrete running example, and a conclusion that goes beyond the abstract. | `"Published results do not settle which option is better: \citet{denteh2026smartlab} gain from training an embedding model but lose from training a reranker, whereas the winning challenge entry \citep{xiilab2026prc} trains both."` | The story splits slightly between "which component to train" and "when validation transfers" without tying the orthogonal heads and second retriever as tightly to the main thread; the abstract also omits the second released retriever and shifts the subject onto `"Our reranker"` instead of synthetic training. |
| **(b) Clarity for a first-time reader** | **7 / 10** | Plain vocabulary, minimal jargon, clear definitions of `retriever`, `reranker`, `DoRA`, `LoRA`, `mAP`, `R@k`, and the evaluation splits make the core paper easy to follow. | `"The labeled test images of the 2025 edition would be the obvious choice, but all 1,978 of them appear again in the gallery of Test."` | Several small unexplained jumps force rereading: Table 4 (`+1.45`) vs. Figure 2 (`+0.95`) with no main-text pointer; Section 4.3's `"the larger of two tests"` and un-tabled `0.22`/`0.06`; `0.6/0.4` after reporting equal-weight `98.7%`; unglossed `InfoNCE` and `WiSE-FT`; unspecified `"750 for the others"` on one-frame Real val; missing `2B` `$w$` and Appendix E's 36,000-image distractor source. |
| **(c) Paragraph structure and flow** | **8 / 10** | Single-point paragraphs of disciplined length, Related Work before Conclusion (S.8), three `\paragraph{}` blocks (S.9), and descriptive findings-based section titles in Section 4 (S.11). | `"The two components react in opposite ways (\cref{tab:synthetic}). While the retriever gains more than 30 points on both Real val and Test, the reranker improves only on Real val. On Test, it loses 0.93 to 1.41 points in all three settings."` | Section 4.3 jumps abruptly across three evaluation setups (`paired Real val`, `all of Real val`/`first 300 videos`, and Appendix F's filtered shortlists) in two short paragraphs; Section 4.4 paragraph 4 packs two ruled-out explanations, an untested hypothesis, and a note on bootstrap CIs together; Appendix C breaks mid-sentence across pages 10 and 11. |
| **(d) Sentence quality and style** | **7 / 10** | Exceptionally clean, sober academic English: zero contractions, zero prose em-dashes, zero AI clichés or hype, accurate `\citet`/`\citep`, and consistent present tense. | `"An image that only one query wants keeps a price of zero, while the price of a contested image rises for all queries, so the query with the best alternative gives it up first."` | Aggressive trimming creates a choppy, staccato rhythm of back-to-back short declaratives in places, alongside a few stiff or awkward phrasings (`"Without matching, we have scored only a 2B system"`, `"It only checks finished choices"`, `"different colors from the query"`, `"Our reranker ... also improves"`, `"There, the full version of the rule of"`). |
| **(e) Concision** | **8 / 10** | Tight 11-page report with no filler, a compact 16-line double-column abstract, balanced appendix pages, and every table earning its space. | `"We do not claim these ideas as new. Our work adds a comparison of synthetic training between components and a study of which validation gains hold on Test."` | Minor repetition coexists with slight over-compression: the intro repeats the abstract's core numbers (`"more than 30 points"`, `"about one point on the test set"`) nearly verbatim, while tight cuts in Appendices C, E, and F omit small bits of context needed to interpret Tables 10 and 11 (`"differs from that of Table 4"`, where 33,936 extra images came from). |
| **(f) Terminology and consistency** | **8 / 10** | `Test`, `Synthetic val`, and `Real val` are consistent everywhere; two-decimal precision, `~px`, bracketed CIs, `$-$`, `\method`, bolding, and capitalization are uniform. | `"For the rest, we search the subset for the most similar image with a different action label, using features of the released SigLIP2 image-text model \citep{tschannen2025siglip2}."` | Small inconsistencies remain: `"points"` vs. `"points of mAP"` before Section 4 (`Text input`); `"2.3 of ten"` mixing numeral and word; `"adapted retriever"` vs. `"trained retriever"`; `8B system, enlarged view` vs. `\method` in Table 9; `"half of each set not used for selection"` vs. `"reported half"`; and non-alphabetical same-year citations in Section 6. |
| **(g) Presentation of results and claims** | **8 / 10** | Exemplary transparency: single seeds, 16 submissions, 4 Test-influenced decisions, Test-input inspection, non-claimed 96.74, unexplained 48.52-point gap, 384 vs. 768 px confound, `$w$` changes in Table 2, and exact arithmetic across all tables. | `"Although this loses 0.07 points $[-0.33, +0.13]$ on one-frame Real val and 0.33 $[-0.65, -0.07]$ on the holdout, it gains 0.20 on Test and gives our highest score, 96.74 mAP. We still report 96.54 as the result of \method, because adding a step that fails on validation data would mean choosing it by its Test score."` | Five precision gaps keep it from a 9: `"mean reciprocal rank"` instead of truncated `MRR@10`; `"matching ... more than three points on the reported half"` (true for 8B `+3.60`, not 2B `+2.42`); `"neither improved our system"` / `"Ideas That Did Not Help"` vs. `Stricter instruction` (`+0.25 [+0.00, +0.60]`); `"outside the top 10 for only 10, so a longer shortlist would bring little"`; and missing numbers for the rewritten-holdout and paired-Real-val second-look checks. |
| **(h) Figure and table captions** | **7 / 10** | Figures 1 and 2 are sharp, colorblind-safe, and visually clear; captions generally state the takeaway (`"Four of the six change sign."`, `"Only the first is a clear mistake of the model."`); footnotes disclose key caveats. | `"Overview of \method. (1)~A weighted sum ($+$) of the scores of a trained and a released retriever selects 50 images. (2)~The released 8B reranker scores all 50, and the 2B reranker scores the top 10. Both score the top 10 again at an enlarged size."` | Several captions leave small ambiguities: Table 4 does not point to Figure 2/Table 7 for `+1.45` vs. `+0.95`; Table 1 and Figure 2 do not clarify which 750 queries are used on one-frame Real val; Figure 1's caption does not note the `appearance`/`action` split inside Panel 1; Table 10 does not explain how `"half of each set"` maps to the 36,000-image gallery; and Table 11 does not clarify how its reranking run differs from Table 4. |

---

## 3. Section-by-Section Scores

| Section | Score | Main Weakness | Best Passage |
|---|---:|---|---|
| **Abstract** | **8 / 10** | Shifted subject in `"Our reranker ... also improves"` and no mention of the second (released) retriever. | `"Our validation data predicted the large gains but not the small ones: of six small changes, four moved the test score in the opposite direction."` |
| **1. Introduction** | **8 / 10** | Slightly repeats the abstract's core numbers and leaves `"how to choose"` slightly bare. | `"Published results do not settle which option is better: \citet{denteh2026smartlab} gain from training an embedding model but lose from training a reranker, whereas the winning challenge entry \citep{xiilab2026prc} trains both."` |
| **2. Task and Data** | **7.5 / 10** | Defines mAP as untruncated MRR; omits how the 200k subset caps frequent classes; `"It only checks finished choices"` is clipped. | `"The labeled test images of the 2025 edition would be the obvious choice, but all 1,978 of them appear again in the gallery of Test."` |
| **3. Method (3.1 to 3.3)** | **7.5 / 10** | Switches from equal-weight `98.7%` to `0.6/0.4` without explanation; unglossed `InfoNCE`/`WiSE-FT`; `\alpha(T)` training mechanism deferred to Appendix A. | `"An image that only one query wants keeps a price of zero, while the price of a contested image rises for all queries, so the query with the best alternative gives it up first."` |
| **4. Experiments (4.1 to 4.6)** | **7.5 / 10** | No cross-reference in Table 4 for `+1.45` vs. `+0.95`; `"larger of two tests"` and un-tabled `0.22`/`0.06` in Sec 4.3; `"matching ... >3 points"` overbroad for 2B; missing deltas in Sec 4.4 para 4; top-10 vs. shortlist-50 slip in Sec 4.5. | `"Matching reduces this rate to 2.9\% and raises mAP from 91.46 to 95.64: if one of the two queries is easy, it takes its own image and leaves the correct one for the other."` |
| **5. Limitations** | **8.5 / 10** | Minor ambiguity on whether the *released* reranker also used 384 px on Real val. Otherwise exemplary candor. | `"We fixed all settings of the matching on Real val, but the matching itself reads all Test queries together."` |
| **6. Related Work** | **8.5 / 10** | Two non-alphabetical same-year citation groups. Right length, right placement, crisp positioning. | `"Our two heads also separate action from appearance, but within a retriever, which can search a large gallery without processing every query-image pair jointly."` |
| **7. Conclusion and Discussion** | **8.5 / 10** | Very minor echo of `96.54`; otherwise sharp, reflective, and forward-looking. | `"Even a small set of real images with captions written by people would have helped us more than further refinements."` |
| **End Matter** *(Team, Impact, LLM Use)* | **9 / 10** | Clean, concise, and mathematically accurate (`one query in seventeen`). | `"At rank~1 our system still returns a wrong image for about one query in seventeen, so its results should be checked by a human and not used to identify anyone."` |
| **Appendix (A to F)** | **7 / 10** | Mid-sentence page split in Appendix C; missing `2B` `$w$` (App A), 36k distractor source and `Listwise` explanation (App E), and why Table 11's reranking run differs from Table 4 (App F); `"2.3 of ten"`. | `"We fixed one condition before scoring it: it had to rank the second look below the 8B system, as Test does. It did not, so we used it only to study the matching."` |

---

## 4. Prioritized Improvements

Ordered by effect on the reader. Every replacement preserves all numbers, results, citations, disclosures, and claim strengths; uses plain academic English; avoids placeholders, hype, internal code names, and dashes as punctuation in prose; and keeps the names `Test`, `Synthetic val`, and `Real val`.

### 1. [HIGH] Cross-reference the `+1.45` vs. `+0.95` difference between Table 4 and Figure 2

- **What is wrong:** A reader turning from Table 4 (p. 5, `Real val, top 20: +1.45`) to Figure 2 (p. 6, `trained 2B reranker, top 20: +0.95`) sees two different numbers for what looks like the same experiment, with no explanation until Appendix C (p. 10).
- **Exact current text (`ortho_cas.tex:261`, Table 4 caption):**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the retriever on both sets, but it helps the reranker only on Real val. The trained retriever includes the appearance and action heads. Real val means all 5,320 queries for the retriever, and the reported half for the reranker, without matching and with the best $w$ for each model.}
```
- **Replacement text:**
```latex
  \caption{Effect of synthetic training on mAP. Training helps the retriever on both sets, but it helps the reranker only on Real val. The trained retriever includes the appearance and action heads. Real val means all 5,320 queries for the retriever, and the reported half without matching for the reranker. Each reranker uses its own best $w$, so the top-20 change (+1.45) differs from \cref{fig:transfer} (+0.95), which uses the $w$ of the Test submission (\cref{app:transfer}).}
```

### 2. [HIGH] Name `"the larger of two tests"` in Section 4.3 instead of making the reader jump to Appendix F

- **What is wrong:** Section 4.3 compares matching rules `"On the larger of two tests"` without explaining what that test is (filtered shortlists of 2,640 queries, no cross-frame confusers) or why its result differs from the reported half.
- **Exact current text (`ortho_cas.tex:305`, Section 4.3):**
```latex
The one-to-one constraint matters more than the details of the cost. In a 2B system, the entropy factor in \cref{eq:cost} adds only 0.22 points on all of Real val and 0.06 on its first 300 videos. We also compared our rule with those of the two best entries on the same 2B scores (\cref{app:matching}). On the larger of two tests, the rule of \citet{phamduy2026protocol} is within noise of ours, and that of \citet{xiilab2026prc} is 1.07 points worse $[-1.41, -0.74]$.
```
- **Replacement text:**
```latex
The one-to-one constraint matters more than the details of the cost. In a 2B system, the entropy factor in \cref{eq:cost} adds only 0.22 points on all of Real val and 0.06 on its first 300 videos. We also compared our rule with those of the two best entries on the same 2B scores (\cref{app:matching}). On the larger test with filtered shortlists (2,640 queries, only images from the query's frame position), the full rule of \citet{phamduy2026protocol} is within noise of ours, and that of \citet{xiilab2026prc} is 1.07 points worse $[-1.41, -0.74]$.
```

### 3. [HIGH] Qualify `"matching"` in Section 4.4's three-point rule

- **What is wrong:** `"Reranking, matching, and the move to 8B models each add more than three points on the reported half."` is true for matching in the 8B system (`+3.60`, Table 6) but not in the 2B system (`+2.42`, Table 11).
- **Exact current text (`ortho_cas.tex:318`, Section 4.4):**
```latex
Training the retriever adds more than 30 points on all of Real val. Reranking, matching, and the move to 8B models each add more than three points on the reported half. All four improve Test.
```
- **Replacement text:**
```latex
Training the retriever adds more than 30 points on all of Real val. Reranking, matching in the 8B system, and the move to 8B models each add more than three points on the reported half. All four improve Test.
```

### 4. [HIGH] Specify truncated `MRR@10` in Section 2's metric definition

- **What is wrong:** Because a query scores zero if its correct image is ranked below 10, the metric equals mean reciprocal rank *truncated at rank 10* (`MRR@10`), not standard untruncated MRR.
- **Exact current text (`ortho_cas.tex:85`, Section 2):**
```latex
A query scores $1/r$ if its correct image is at rank $r\le 10$ and zero otherwise, and the average over all queries is the mean average precision (mAP), our main metric. With one correct image per query, it equals the mean reciprocal rank.
```
- **Replacement text:**
```latex
A query scores $1/r$ if its correct image is at rank $r\le 10$ and zero otherwise, and the average over all queries is the mean average precision (mAP), our main metric. With one correct image per query, it equals the mean reciprocal rank truncated at rank 10.
```

### 5. [MEDIUM] Fix the shifted subject in the Abstract

- **What is wrong:** `"Our reranker ... also improves"` shifts the grammatical subject away from synthetic training, making the sentence momentarily read as if the reranker improved on its own.
- **Exact current text (`ortho_cas.tex:53`, Abstract):**
```latex
On real images, synthetic training improves our retriever, which selects candidate images, by more than 30 points of mean average precision (mAP). Our reranker, which compares the query with each candidate, also improves on real validation images but loses about one point on the test set. Our system, \method, therefore trains only the retriever.
```
- **Replacement text:**
```latex
On real images, synthetic training improves our retriever, which selects candidate images, by more than 30 points of mean average precision (mAP). For our reranker, which compares the query with each candidate, synthetic training also improves real validation scores but costs about one point on the test set. Our system, \method, therefore trains only the retriever.
```

### 6. [MEDIUM] Soften `"neither improved our system"` in Section 4.1 to match Table 10

- **What is wrong:** Table 10 shows `Stricter instruction, Real val: +0.25 [+0.00, +0.60]` and `COCO: 0.00 [-0.62, +0.64]`. Saying `"neither improved our system"` reads like zero or negative on both sets.
- **Exact current text (`ortho_cas.tex:255`, Section 4.1):**
```latex
We tested a version of each on validation data, but neither improved our system (\cref{app:negative}).
```
- **Replacement text:**
```latex
We tested a version of each on validation data, but neither showed a clear gain (\cref{app:negative}).
```

### 7. [MEDIUM] Separate top-10 misses from shortlist length in Section 4.5

- **What is wrong:** `"outside the top 10 for only 10, so a longer shortlist would bring little"` mixes up the final top-10 output count with the 50-image shortlist length (if the 10 missed images were already in ranks 11 to 50 of the shortlist, a longer shortlist would not recover them).
- **Exact current text (`ortho_cas.tex:329`, Section 4.5):**
```latex
On Test, the correct image is at rank 1 for 1,864 of the 1,978 queries, at ranks 2 to 5 for 97, at ranks 6 to 10 for 7, and outside the top 10 for only 10, so a longer shortlist would bring little.
```
- **Replacement text:**
```latex
On Test, the correct image is at rank 1 for 1,864 of the 1,978 queries, at ranks 2 to 5 for 97, at ranks 6 to 10 for 7, and outside the top 10 for only 10. A longer shortlist can therefore affect at most 10 queries (0.5\% of Test).
```

### 8. [MEDIUM] Smooth the transition from equal-weight recall (`98.7%`) to `0.6/0.4` in Section 3.1

- **What is wrong:** Reporting the top-50 recall of an equal-weight sum (`98.7%`) and then switching straight to `0.6/0.4` with no explanation makes readers pause to ask whether `98.7%` applies to the final weights.
- **Exact current text (`ortho_cas.tex:147`, Section 3.1):**
```latex
On Real val, the correct image is in the top 50 of the trained SigLIP2 for 96.0\% of the queries and in that of Qwen3-VL-Embedding for 96.6\%. An equal-weight sum of their scores reaches 98.7\%. Our final weights favor the trained model slightly: the shortlist contains the 50 images with the highest $0.6\,z(s_{\text{SigLIP2}})+0.4\,z(s_{\text{Qwen}})$.
```
- **Replacement text:**
```latex
On Real val, the correct image is in the top 50 of the trained SigLIP2 for 96.0\% of the queries and in that of Qwen3-VL-Embedding for 96.6\%, and an equal-weight sum of their standardized scores reaches 98.7\%. In our final shortlist, we slightly favor the trained model and keep the 50 images with the highest $0.6\,z(s_{\text{SigLIP2}})+0.4\,z(s_{\text{Qwen}})$.
```

### 9. [MEDIUM] Add brief glosses for `InfoNCE`, `WiSE-FT`, and `"points of mAP"` in Section 3.1

- **What is wrong:** A classmate who knows computer vision but not these specific papers meets `InfoNCE` and `WiSE-FT` without a short gloss, and sees `"1.96 points ... 4.62"` before Section 4 declares that `"points"` means mAP.
- **Exact current text (`ortho_cas.tex:141`, Section 3.1):**
```latex
The appearance term is the InfoNCE contrastive loss \citep{oord2018cpc}, applied from text to image and from image to text.
```
- **Replacement text:**
```latex
The appearance term is the InfoNCE contrastive loss \citep{oord2018cpc}, which pulls matched pairs together and pushes mismatched pairs apart, applied from text to image and from image to text.
```
- **Exact current text (`ortho_cas.tex:143`, Section 3.1):**
```latex
Inspired by WiSE-FT \citep{wortsman2022wiseft}, it does not constrain \cref{eq:sim} directly but its equal-weight average with the similarity of the released model. At inference, we use \cref{eq:sim} alone, because any weight on the released model lowered the mAP on both validation sets.
```
- **Replacement text:**
```latex
Inspired by WiSE-FT \citep{wortsman2022wiseft}, which blends a fine-tuned model with the released one, it does not constrain \cref{eq:sim} directly but its equal-weight average with the similarity of the released model. At inference, we use \cref{eq:sim} alone, because any weight we tested on the released model lowered the mAP on both validation sets.
```
- **Exact current text (`ortho_cas.tex:145`, Section 3.1):**
```latex
Together, these two changes improve the released SigLIP2 by 1.96 points on Real val and by 4.62 on Synthetic val.
```
- **Replacement text:**
```latex
Together, these two changes improve the released SigLIP2 by 1.96 points of mAP on Real val and by 4.62 on Synthetic val.
```

### 10. [MEDIUM] Clarify `"there"` in Appendix C and `"2.3 of ten"` / `"There,"` in Appendix F

- **What is wrong:** `"there"` in Appendix C is slightly ambiguous (holdout vs. 8B system), `"2.3 of ten"` mixes a digit and a spelled-out number, and `"There, the full version..."` reads stiffly.
- **Exact current text (`ortho_cas.tex:457`, Appendix C):**
```latex
On the holdout, the enlarged view gains 0.56 $[+0.07, +1.12]$ in the 8B system. The second look was tested there without the 2B reranker.
```
- **Replacement text:**
```latex
On the holdout, the enlarged view gains 0.56 $[+0.07, +1.12]$ in the 8B system. On that same split, the second look was tested without the 2B reranker.
```
- **Exact current text (`ortho_cas.tex:572`, Appendix F):**
```latex
Its \emph{filtered shortlists} keep only images at the frame position of the query, 2.3 of ten on average. There, the full version of the rule of \citet{phamduy2026protocol} is practically equal to ours.
```
- **Replacement text:**
```latex
Its \emph{filtered shortlists} keep only images at the frame position of the query, 2.3 of 10 on average. On those filtered shortlists, the full rule of \citet{phamduy2026protocol} is practically equal to ours.
```

### 11. [LOW] Smooth minor awkward phrasings, citation order, and layout details

- **Clipped sentence in Section 2 (`ortho_cas.tex:118`):**
  - Exact current text: `It only checks finished choices.`
  - Replacement text: `We use it only to check finished choices.`
- **Terseness in Section 3.2 (`ortho_cas.tex:154`):**
  - Exact current text: `so half of the gallery reaches the reranker as only about 70 visual tokens.`
  - Replacement text: `so half of the gallery reaches the reranker as at most about 70 visual tokens.`
- **Tense/style in Section 4.1 (`ortho_cas.tex:255`):**
  - Exact current text: `Without matching, we have scored only a 2B system, which stays behind the two strongest entries of that group.`
  - Replacement text: `Without matching, we scored only a 2B system, which stays behind the two strongest entries of that group.`
- **Natural phrasing in Section 4.5 (`ortho_cas.tex:354`):**
  - Exact current text: `In 39, the caption of the chosen image names different colors from the query, such as a red jacket instead of a dark one.`
  - Replacement text: `In 39, the caption of the chosen image names different colors than the query, such as a red jacket instead of a dark one.`
- **Same-year citation order in Section 6 (`ortho_cas.tex:374` & `376`):**
  - Exact current text (`line 374`): `\citep{zhang2026lightair,ergasti2026seda,fu2026gradco}`
  - Replacement text: `\citep{ergasti2026seda,fu2026gradco,zhang2026lightair}`
  - Exact current text (`line 376`): `\citep{phamduy2026protocol,xiilab2026prc,volan2026star}`
  - Replacement text: `\citep{xiilab2026prc,phamduy2026protocol,volan2026star}`
  *(Park & Lee 2026, Pham Duy et al. 2026, Vo-Lan et al. 2026.)*
- **Note the `appearance`/`action` split in Figure 1 caption (`ortho_cas.tex:60`):**
  - Exact current text: `(1)~A weighted sum ($+$) of the scores of a trained and a released retriever selects 50 images.`
  - Replacement text: `(1)~A trained retriever with appearance and action vectors and a released retriever are combined by a weighted sum ($+$) to select 50 images.`
- **Tiny wording tweak in Table 10 caption (`ortho_cas.tex:547`):**
  - Exact current text: `Changes in mAP on the half of each set not used for selection.`
  - Replacement text: `Changes in mAP on the reported half of each set.`
- **Layout polish (pp. 8 and 10–11):**
  - Page 8 col 1–2 has a 1-word reference widow (`2022.` alone at top of col 2 from `Baek et al.`). A tiny `\enlargethispage{1\baselineskip}` or adjusting bibliography spacing fixes it.
  - Appendix C starts near the bottom of page 10 col 2 and splits `"Most pairs measure the same change / on both sets"` across pages 10 and 11. Pushing `\section{Details of the Validation Study}` to the top of page 11 keeps it intact without leaving excessive whitespace.

---

## 5. Claims, Math, and Details That Appear Wrong, Ambiguous, or Worth Checking

*(Reported separately; no number, citation, or claim strength was changed in the replacements above.)*

1. **`"equals the mean reciprocal rank"` (`Section 2, line 85`).** Since scores are zero for $r > 10$, it equals **truncated** MRR (`MRR@10`), not standard untruncated MRR.
2. **`"Reranking, matching, and the move to 8B models each add more than three points on the reported half."` (`Section 4.4, line 318`).** Matching adds `+3.60` in the 8B system (`Table 6`: `85.15` to `88.75`), but only `+2.42` in the 2B system (`Table 11`: `75.31` to `77.73`).
3. **`"neither improved our system"` (`Section 4.1, line 255`) and `"Ideas That Did Not Help"` (`Appendix E, line 542`).** In Table 10, `Stricter instruction, Real val` is `+0.25 [+0.00, +0.60]` (point estimate positive, lower CI bound `+0.00`, COCO `0.00 [-0.62, +0.64]`), and `People crop as second view (2B)` is `+0.57 [-0.61, +1.66]`. Those are inconclusive rather than strictly non-improving.
4. **`"outside the top 10 for only 10, so a longer shortlist would bring little."` (`Section 4.5, line 329`).** The shortlist already holds 50 images, and the paper does not report recall@50 on Test. Those 10 queries might be outside top 50 or dropped from ranks 11–50 by the reranker.
5. **Small-gallery sanity check (`Section 4.2, line 298`).** Reaching `76.90` mAP on the 2025 edition's 1,978-image gallery confirms the encoder works on a small gallery, but does not completely rule out a bug specific to extracting or indexing the 36,773-image Test gallery (already softened by `"does not appear to be broken"` and `"although with a much smaller gallery"`).
6. **Holdout test of `second look` (`Section 4.4, line 320` vs. `Appendix C, line 457`).** Section 4.4 cites `1.00 [+0.33, +1.75]` on the holdout right after the `8B system` second look, while Appendix C notes `"The second look was tested there without the 2B reranker."` So the holdout did not test the exact same system as Test / one-frame Real val.
7. **Missing numbers and reproducibility details:**
   - The `w` fusion weight used for the `2B system` in Tables 2, 4, and 11 is never reported in Appendix A.
   - `0.6/0.4` shortlist weights are introduced right after reporting the top-50 recall (`98.7%`) of an equal-weight sum (`Section 3.1, line 147`), with no recall or rationale for `0.6/0.4`.
   - Section 4.4 (`line 324`) omits both the rewritten-holdout gain and the paired-Real-val delta for the second look, and does not state how the captions were rewritten.
   - Appendix E (`line 544`) does not explain where the remaining ~33,936 images in the 36,000-image gallery came from, or what `"Listwise reranking of the top 5 (2B)"` did / why it has no CI.
   - Appendix F (`line 572`) says `"The reranking run differs from that of Table 4."` without explaining how (`75.31` vs. `76.56`).
   - Figure 2 / Table 7 say `"750 for the others"` on one-frame Real val without explicitly stating which 750 queries (presumably the reported half).
   - Appendix B prose does not mention that adding prices drops R@1 slightly (`83.20` to `83.07`) in Table 6.
   - Section 3.1 (`line 141`) cites only `oord2018cpc` (unidirectional InfoNCE) for a bidirectional image-text contrastive loss.
   - Section 5 (`line 370`) says the trained reranker saw `"at most 384 px in training and on Real val"`, leaving slightly ambiguous whether the *released* reranker was also evaluated at 384 px on Real val.

---

## 6. Status of Round 4 Review Items

*(Checked **after** fixing all scores above; no score was changed because of Round 4.)*

| Round 4 Item | Status in Current v1.4 | Notes |
|---|---|---|
| **1. [HIGH] `z(\cdot)` scope, `SigLIP2` in Sec 2, Eq. (3) ranks 11–50** | **Resolved** | Sec 2 cites `SigLIP2` (`tschannen2025siglip2`); Sec 3 defines `z(\cdot)` over `"all images scored for the query"`; Sec 3.2 specifies `"images outside the top 10 receive zero, the average of z"` and specifies `Test` for the 296 px median. |
| **2. [HIGH] `Table 2` / `Table 3` / `8B system` labels and `$w$` disclosure** | **Resolved** | Sec 4 defines `8B system` fully; Table 2 marks `$^\dagger$` for steps changing `$w$`; Table 3 reads `2B, top 20, no matching (ours)`. |
| **3. [HIGH] Abstract/intro asymmetry & Conclusion overstatement** | **Resolved** | Abstract now mentions that the reranker `"also improves on real validation images"` and ends with `"on the test set"`. Conclusion now reads `"Once a strong system is in place, most further improvements are small"`. *(New minor phrasing nit noted in Round 5 #5.)* |
| **4. [HIGH] Sec 4.3 `"2B"` scope & Table 4 vs. Fig. 2 discrepancy** | **Partly resolved** | Sec 4.3 now names `"all of Real val"`, `"its first 300 videos"`, and `"the same 2B scores"`. However, Table 4 still lacks a cross-reference explaining `+1.45` vs. Fig. 2's `+0.95` (open). |
| **5. [MEDIUM] Figure 1 and Figure 2 captions** | **Resolved** | Figure 1 now says `"weighted sum (+)"` and gives exact `50`/`top 10` counts. Figure 2 now states `750` and `1,500` queries. *(Minor Round 5 suggestions remain.)* |
| **6. [MEDIUM] Awkward phrasing, bare `SigLIP2`, fallback, App B sign** | **Resolved** | All five spots fixed cleanly (`"trained SigLIP2"` / `"equal-weight sum"`, fallback penalty wording, `"including two whose intervals excluded zero"`, `"takes 2.7 hours and 20.3 GB of memory on one A100 GPU"`, `"mAP is 0.05 points higher without it"`). |
| **7. [MEDIUM] `"768 px on Test"` in Sec 5 & orphan bootstrap paragraph** | **Resolved** | Sec 2 merges bootstrap into `Paired Real val` with `(\cref{app:settings})`; Sec 3.2 clarifies standard preprocessing `"limits the longer side to 768 px"`. |
| **8. [LOW] Minor prose, formatting, and layout nits** | **Partly resolved** | Resolved: `"does not use the counterfactual as a wrong image"`, `"Formally,"`, `"which we call matching"`, split 49-word opener in Sec 3.1, `"other trained single retrievers"`, Table 5 transition, `"One untested explanation"`, App A `\cref{sec:data}`, `"On Test, the correct image is at rank 1..."`, Table 11 spacing. Open/partly open: Appendix C still splits mid-sentence across pages 10–11, and Sec 6 citation order (`phamduy2026protocol,xiilab2026prc,volan2026star`) is still non-alphabetical. |
| **R4 Claim 1 (`Above 90 mAP` overstatement)** | **Resolved** | Reworded cleanly in Section 7. |
| **R4 Claim 2 (`up to 768 px on Test` vs. Sec 3.2)** | **Resolved** | Standard preprocessing cap of 768 px now stated in Section 3.2. |
| **R4 Claim 3 (`76.56` vs. `75.31` in Table 4 vs. Table 11)** | **Partly resolved** | Appendix F notes `"The reranking run differs from that of Table 4."` but does not say how. |
| **R4 Claim 4 (`2,640` queries in Appendix F)** | **Resolved** | Appendix F now explains it covers `"all videos of Real val, half of them for selection"` (`5,320 / 2 = 2,660`, minus ~20 empty). |
| **R4 Claim 5 (Title `"Orthogonal Adaptation"`)** | **Open** | Title still reads `Orthogonal Adaptation`. |
| **R4 Claim 6 (`DoRA` `"scale 32"`)** | **Resolved** | Now states `"rank 16 and a scaling factor of 2"`. |
| **R4 Claim 7 (Appendix B `+0.05` sign)** | **Resolved** | Now says `"mAP is 0.05 points higher without it"`. |
| **R4 Claim 8 (Missing `L_app`/`CE`/`WiSE-FT` details in App A)** | **Partly resolved** | `L_app`, `L_act` similarities, and `p_avg` for `L_KL` are now specified; `\mathrm{CE}(T,I)` still leaves temperature `0.07` and `I^-` implicit. |
| **R4 Claim 9 (Missing reproducibility details)** | **Partly resolved** | `40%` gap metric now specified. Top-10 fusion weights for 2B reranker, `2B` `$w$` values, sentence-window overlap, and holdout rewrite method remain omitted. |
| **R4 Claim 10 (Abstract/Intro asymmetry & text-input bundling)** | **Partly resolved** | Reranker `Real val` twist is now in the abstract; Test retriever gain still does not mention text-input bundling in Abstract/Intro (disclosed in Table 2 and Table 4 footnote `†`). |
| **R4 Claim 11 (`0.6/0.4` vs. equal-weight `98.7%`)** | **Open** | Still quotes `98.7%` for equal-weight sum before switching to `0.6/0.4`. |
| **R4 Claim 12 (`oord2018cpc` for bidirectional InfoNCE)** | **Open** | Still cites only `oord2018cpc`. |
| **R4 Claim 13 (Precision drift in Sec 4.2)** | **Partly resolved** | `76.90` fixed; `"73 to 78"` and `"81.7"` remain (likely matching cited papers). |
