# Writing Review (Round 6): ORTHO-CAS (v1.4, Readability Rewrite)

- **Source:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.tex` (686 lines)
- **PDF:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.pdf` (15 pages, ICML 2026 template; all 15 pages inspected, plus pages 2, 5, 6, and 10 at high resolution)
- **Anchors:** 5 = typical student report, 7 = solid workshop paper, 9 = strong top-conference paper

---

## A. Verdicts on Objections 1 to 8

1. **Concision and style double-counted one cause.**
   - **Verdict: CONCEDE.**
   - *Reason:* Fair criticism. In Round 5 I penalized style for choppy rhythm from trimming and also penalized concision for tight cuts that omitted context, while proposing fixes that added words. Concision should measure unnecessary filler or redundancy, not missing context.

2. **"The intro repeats the abstract's core numbers" is standard practice.**
   - **Verdict: CONCEDE.**
   - *Reason:* Right. Many readers read only the abstract or only the introduction, so restating the headline findings (`>30`, `~1`, `96.54`) in both is standard and helpful, not a defect.

3. **Clarity 7 rested on appendix-level reproducibility details.**
   - **Verdict: PARTLY.**
   - *Reason:* You are right about `w` of the 2B system, sentence-window overlap, and how holdout captions were rewritten: a first-time reader does not stumble over parameters the main text never mentions, so those are completeness points, not clarity points. I keep a partial hold for two items that *did* interrupt first-time reading directly: the unexplained Table 4 `+1.45` vs. Figure 2 `+0.95` clash, and `"the larger of two tests"` in Section 4.3 (both of which you fixed well).

4. **Epsilon in Eq. (1) is a real numerical safeguard, not redundancy.**
   - **Verdict: CONCEDE.**
   - *Reason:* Fair. If the code divides by `\|a\|_2^2 + \epsilon` to prevent division by zero, keeping `\epsilon` faithfully describes what was run, and the new prose explains it cleanly.

5. **Same-year citation order and a one-word reference widow are typesetting nits.**
   - **Verdict: CONCEDE.**
   - *Reason:* Right. Neither should affect a writing score.

6. **Captions 7 relied on details already in nearby text or another table.**
   - **Verdict: PARTLY.**
   - *Reason:* Fair for setup details already explained in nearby prose; captions should stay concise and readable. Two points still apply because readers scan visuals *before* reading prose: captions should reconcile conflicting numbers across adjacent visuals (Table 4 `+1.45` vs. Figure 2 `+0.95`, now fixed) and avoid misleading visual encodings (like `appearance`/`action` arrows merging next to `+` in Figure 2).

7. **The title `"Orthogonal Adaptation"` is the authors' choice.**
   - **Verdict: PARTLY.**
   - *Reason:* It is your choice to keep it, and the introduction now explains both halves clearly (`"the orthogonal vectors that keep appearance and action apart"` and `"collision-aware assignment"`). Still, `"Orthogonal Adaptation"` can suggest orthogonal weight adaptation (such as OFT) to readers who know parameter-efficient fine-tuning, so it remains a minor caveat rather than a major flaw.

8. **Experimental gaps (single runs, no four-view test) should not lower writing scores.**
   - **Verdict: CONCEDE.**
   - *Reason:* Agreed. Disclosing single seeds, no four-view test, and the unexplained 48.52-point gap is a *strength* of the writing, not a penalty. None of my Round 6 scores deduct for experimental gaps.

---

## B. Round 6 Scores

### Overall Score: **8.3 / 10** *(mean of all 10 criteria; mean of the original 8 criteria `(a)`–`(h)`: 8.25 / 10, up from 7.38 / 10 in Round 5)*

*(Anchors: 5 = typical student report, 7 = solid workshop paper, 9 = strong top-conference paper. Every score below 9 cites exact verbatim passages that cost the points.)*

| Criterion | Score | Verbatim Passages Costing Points (for scores < 9) | Why This Score |
|---|---:|---|---|
| **(a) Story and motivation** | **9 / 10** | *(None — meets 9.)* | Compelling opening scenario, visual task figure (`Figure 1`), crisp final-exam/practice-exam conflict, published disagreement, and a conclusion that translates findings into advice and a next question. |
| **(b) Clarity for a first-time reader** | **8 / 10** | (1) `ortho_cas.tex:221`: `"The reranker divides an image into patches and reads one unit per patch, so it receives little information about a small image, at most about 70 units for half of the gallery. We therefore enlarge the best 10 images to 768 pixels on the longer side and let both rerankers score them again."` (drops the standard 768 px cap, leaving Section 5's `"up to 768 pixels on Test"` unexplained).<br>(2) `ortho_cas.tex:257`: `"It uses $\hat{H}_q$, the normalized entropy of the scores, which is close to 0 if a query clearly prefers one image and close to 1 if it is undecided."` (omits `"softmax"` and `"top 10 adjusted"`, leaving unclear how negative standardized scores yield an entropy).<br>(3) `ortho_cas.tex:214`: `"and for 98.7\% when we add their scores with equal weight. In the final system, we give slightly more weight to the model that we trained, and keep the 50 images with the highest $0.6\,z(s_{\text{SigLIP2}})+0.4\,z(s_{\text{Qwen}})$."` (no reason for shifting from 0.5/0.5 to 0.6/0.4).<br>(4) `ortho_cas.tex:369`: `"adds at most 0.22 points in a 2B system on Real val."` (no subset or pointer). | Huge improvement from `Table 1`, `Figures 1–4, 6`, and the `"about 40 of the 1,978"` mAP intuition. Four small technical hops keep it just below 9. |
| **(c) Paragraph structure and flow** | **8 / 10** | (1) Page 5 col 2 float placement: `Figure 3` (Stage 3 matching) sits *above* `Combined score.` (`eq:fuse`, end of Stage 2), interrupting Stage 2.<br>(2) `ortho_cas.tex:394`: `"A third explanation remains untested. ... A confidence interval cannot reveal this kind of problem. It tells us how much a result depends on the choice of queries within Real val, but not how much Real val differs from Test."` (packs the untested Qwen-family explanation and the general bootstrap limitation into one paragraph).<br>(3) Page 13–14 split: `"and the second look is compared with an 8B system that also lacks the"` / `"2B reranker."` (2-word line stranded above `Table 7`). | Strong single-point paragraphs, crisp roadmaps, and `Example 1` / `Example 2` framing. Main drag is the page 5 float interrupting Stage 2. |
| **(d) Sentence quality and style** | **8 / 10** | (1) `ortho_cas.tex:80`: `"The correct answers of the test are hidden, much like the questions of a final exam."` (answers are like an answer key, not questions).<br>(2) `ortho_cas.tex:264`: `"In between, we look at why the matching helps (\cref{sec:matching}), and at the end at the remaining errors and the cost."` (awkward `"at the end at"`).<br>(3) `ortho_cas.tex:413`: `"the description of the chosen image names other colors than the query"` (`"different colors from"` is more natural). | Warm, plain, varied, zero hype, zero AI clichés, zero contractions, zero prose dashes. Three small phrasing snags hold it just under 9. |
| **(e) Concision** | **8 / 10** | (1) `Section 2` repeats definitions already given in `Table 1`: `"We also report R@$k$, the percentage of queries whose correct image is among the first $k$ results."` (and the `mAP` / `Test` / `Real val` restatements immediately below `Table 1`).<br>(2) `ortho_cas.tex:80`: `"The second question is how to recognize an improvement. The correct answers of the test are hidden, much like the questions of a final exam. Developers therefore compare versions of their system on other images with known answers, called validation data, which play the role of a practice exam."` (slightly wordy, though friendly). | Very tight overall with almost zero filler, judged strictly on redundancy rather than omitted detail. Mild overlap between `Table 1` and `Section 2` keeps it at 8. |
| **(f) Terminology and consistency** | **8 / 10** | (1) `best k` vs. `top k` drift: `ortho_cas.tex:214` (`"among the top 50"`), `Figure 2` artwork (`"top 50"`, `"top 10"` inside the diagram vs. `"best 50"`, `"best 10"` in its caption), `Table 6` (`"top 50"`, `"top 10"`), `Table 10` (`"top 5"`, `"Top two"`), `Appendix A` (`"top 10 images"`, `"top 5 images"`) vs. `Table 5` (`"best 20"`, `"best 50"`), `Section 4.5` (`"best 5"`, `"best 10"`).<br>(2) `ortho_cas.tex:212`: `"improve the released SigLIP2 by 1.96 points on Real val and by 4.62 on Synthetic val"` (uses `"points"` before Section 4 states `"All differences are in points of mAP"`).<br>(3) Title `"Orthogonal Adaptation"` vs. `"orthogonal vectors"` in body (minor, noted per Objection 7). | `Test`, `Synthetic val`, `Real val`, `\method`, precision, and formatting are rock-solid. The main new inconsistency is `best` vs. `top` introduced by the rewrite. |
| **(g) Presentation of results and claims** | **8 / 10** | (1) `ortho_cas.tex:386`: `"Three other steps, for which we did not compute an interval, gained about 2.5 points each on Real val and also improved Test, by 0.41 to 1.58 points. These are the separate vectors for appearance and action, the matching in the 2B system, and the longer shortlist of 50 images."` (Table 4 shows `78.28 - 76.56 = +1.72` for 50 vs. 20 without matching, not `"about 2.5 points"`).<br>(2) `ortho_cas.tex:362`: `"it reaches 76.89 mAP on the test queries of the 2025 edition"` (changed from `76.90` in Round 5 without note).<br>(3) `ortho_cas.tex:390` vs. `ortho_cas.tex:549`: `"At the same time, the second look drops the 2B reranker."` (unconditional in main text) vs. `"On the holdout, ... the second look is compared with an 8B system that also lacks the 2B reranker."` (ambiguous scope). | Exemplary candor; every Round 5 claim fix landed cleanly (`MRR@10`, `8B` vs. `2B` matching, `+1.45` vs. `+0.95`, `"neither showed a clear gain"`, longer-shortlist logic, plus `+0.79` `$^\dagger$` added to Table 5!). The `+1.72` vs. `"about 2.5"` slip is the one real numerical overstatement. |
| **(h) Figure and table captions** | **9 / 10** | *(None — meets 9.)* | Every caption (`Figures 1–6`, `Tables 1–11`) is self-contained, crisp, and states what to notice (`"Four of the six change sign."`, `"Only (a) is a clear mistake of the model."`, Table 4 reconciles `+1.45` vs. `+0.95`). |
| **(i) Readability and flow** *(new)* | **8 / 10** | (1) Page 5 col 2: `Figure 3` (Stage 3) interrupts Stage 2 (`Combined score.` sits below `Figure 3`).<br>(2) Page 15: `Table 11` sits alone on page 15 with ~75% blank page.<br>(3) `ortho_cas.tex:264`: `"In between, we look at why the matching helps (\cref{sec:matching}), and at the end at the remaining errors and the cost."` | Dramatic leap from Round 5. Q&A section titles, visual examples (`Figures 1, 3, 4, 6`), and clear transitions make it genuinely pleasant to read cover to cover. |
| **(j) Understandability for a non-technical reader** *(new)* | **9 / 10** | *(None — meets 9.)* | A smart non-CV undergraduate can follow the entire argument: why Sim2Real matters, what retrievers/rerankers/counterfactuals/prices/matching do, what `+1` mAP point means in real queries (`~40 of 1,978`), and why small validation gains cannot be trusted. Separating technical recipes into the clearly labeled Appendix works very well. |

---

## C. Technical Losses, Distortions, or Discrepancies Introduced by the Rewrite

Checking every simplified passage against the Round 5 version (`ortho_cas.tex` prior draft):

1. **Number changed without explanation (`76.90` → `76.89`):**
   - Round 5 (`Sec 4.2`): `"it reaches 76.90 mAP on the test queries of the 2025 edition"`
   - Round 6 (`ortho_cas.tex:362`): `"it reaches 76.89 mAP on the test queries of the 2025 edition, although this gallery is much smaller (1,978 images)."`
   - *Action:* Confirm which value is exact from the evaluation script.

2. **`"about 2.5 points each"` overstates the 50-vs-20 shortlist gain on Real val (`ortho_cas.tex:386`):**
   - Quote: `"Three other steps, for which we did not compute an interval, gained about 2.5 points each on Real val and also improved Test, by 0.41 to 1.58 points. These are the separate vectors for appearance and action, the matching in the 2B system, and the longer shortlist of 50 images."`
   - *Check:* Separate vectors = `+2.52` (`Sec 4.1`); 2B matching = `77.73 - 75.31 = +2.42` (`Table 11`); 50 vs. 20 = `78.28 - 76.56 = +1.72` (`Table 4`, without matching). `1.72` is notably below `"about 2.5"` (unless a different, unreported with-matching Real val comparison gave ~2.5).

3. **Dropped standard 768 px preprocessing cap in Section 3.2 (`ortho_cas.tex:221`):**
   - Round 5 (`Sec 3.2`): `"Our standard preprocessing limits the longer side to 768~px but does not enlarge small images, so half of the gallery reaches the reranker as only about 70 visual tokens."`
   - Round 6 (`ortho_cas.tex:221`): `"The reranker divides an image into patches and reads one unit per patch, so it receives little information about a small image, at most about 70 units for half of the gallery. We therefore enlarge the best 10 images to 768 pixels on the longer side and let both rerankers score them again."`
   - *Effect:* Readers now see `"of up to 768 pixels on Test"` in Section 5 (`Limitations`) without having been told in Section 3.2 that standard preprocessing already passes large images up to 768 px.

4. **Dropped `"softmax"` and `"top 10 adjusted"` from `\hat{H}_q` in Section 3.3 (`ortho_cas.tex:257`):**
   - Round 5 (`Sec 3.3`): `"the normalized entropy of the softmax over the top 10 adjusted scores"`
   - Round 6 (`ortho_cas.tex:257`): `"the normalized entropy of the scores"`
   - *Effect:* Standardized scores can be negative, so entropy requires the softmax probabilities; and `"adjusted"` matters because prices (`Eq. 4`) are subtracted before computing `\hat{H}_q`.

5. **Ambiguous scope of `"drops the 2B reranker"` in `second look` (`ortho_cas.tex:390` vs. `549`):**
   - `ortho_cas.tex:390` (main text): `"At the same time, the second look drops the 2B reranker."`
   - `ortho_cas.tex:549` (Appendix C): `"On the holdout, the enlarged view gains 0.56 $[+0.07, +1.12]$ in the 8B system, and the second look is compared with an 8B system that also lacks the 2B reranker."`
   - *Check:* Clarify whether `second look` dropped the 2B reranker in all evaluations (including Test and one-frame Real val) or only on the holdout, and whether the baseline it was compared against always kept the 2B reranker.

6. **Dropped `"0.22 ... and 0.06"` detail (`ortho_cas.tex:369`):**
   - Round 5 (`Sec 4.3`): `"adds only 0.22 points on all of Real val and 0.06 on its first 300 videos."`
   - Round 6 (`ortho_cas.tex:369`): `"adds at most 0.22 points in a 2B system on Real val."`
   - *Effect:* Accurate (`max(0.22, 0.06) = 0.22`), just drops the second number and subset name.

7. **Minor simplification in `Figure 3` (`matching.pdf`) vs. `Eq. (5)`:**
   - `Figure 3` illustrates maximizing total score (`3.98 + 2.51 = 6.49` vs. `2.20 + 2.90 = 5.10`) without noting that the actual rule (`Eq. 5`) subtracts image prices first and weights each query's loss by `(1.5 - \hat{H}_q)`. (That is good intuition for a non-technical reader and mathematically aligned when prices are 0 and confidences are similar; just confirm whether the four displayed numbers `3.98, 2.20, 2.90, 2.51` are pre-price `s_{qj}`.)

8. **Minor simplification in `Section 3.1` `"Handling long queries."` (`ortho_cas.tex:212`):**
   - Quote: `"because SigLIP2 treats ``Red'' and ``red'' as different words."` (Technically different *tokens*, though tokens were defined two sentences earlier; minor, clear in spirit.)

9. **Things moved to Appendix A cleanly (NO technical loss!):**
   - `0.7 mean + 0.3 max`, WiSE-FT KL average, `alpha(T)` trained only through KL, `2B` fusion weights `w` (`0.85`, `0.7`, `0.8`), and `Table 5` now properly flags all three `$w$` changes with `$^\dagger$` (`+1.58`, `+0.79`, `+0.37`). All great!

---

## D. Prioritized Fixes (10 Fixes, Most Helpful First)

*(Plain words, no dashes as punctuation, no placeholders, preserving every number, claim strength, citation, and caveat.)*

### 1. Fix `"about 2.5 points each"` in Section 4.4 (`ortho_cas.tex:386`)
- **Current text:**
```latex
Three other steps, for which we did not compute an interval, gained about 2.5 points each on Real val and also improved Test, by 0.41 to 1.58 points. These are the separate vectors for appearance and action, the matching in the 2B system, and the longer shortlist of 50 images.
```
- **Replacement text:**
```latex
Three other steps, for which we did not compute an interval, gained between 1.72 and 2.52 points on Real val and also improved Test, by 0.41 to 1.58 points. These are the separate vectors for appearance and action (+2.52), the matching in the 2B system (+2.42), and the longer shortlist of 50 images (+1.72 without matching, \cref{tab:synthetic}).
```

### 2. Restore the 768 px standard preprocessing cap in Section 3.2 (`ortho_cas.tex:221`)
- **Current text:**
```latex
\paragraph{Enlarged view.} Many images of Test are small: for half of them, the longer side has at most 296 pixels. The reranker divides an image into patches and reads one unit per patch, so it receives little information about a small image, at most about 70 units for half of the gallery. We therefore enlarge the best 10 images to 768 pixels on the longer side and let both rerankers score them again. Enlarging adds no new detail, but it lets the model examine the image in finer steps.
```
- **Replacement text:**
```latex
\paragraph{Enlarged view.} Many images of Test are small: for half of them, the longer side has at most 296 pixels. Standard preprocessing shrinks images above 768 pixels on the longer side but does not enlarge small ones. The reranker divides an image into patches and reads one unit per patch, so it receives little information about a small image, at most about 70 units for half of the gallery. We therefore enlarge the best 10 images to 768 pixels on the longer side and let both rerankers score them again. Enlarging adds no new detail, but it lets the model examine the image in finer steps.
```

### 3. Restore `"softmax"` and `"top 10 adjusted"` in `\hat{H}_q` (`ortho_cas.tex:257`)
- **Current text:**
```latex
It uses $\hat{H}_q$, the normalized entropy of the scores, which is close to 0 if a query clearly prefers one image and close to 1 if it is undecided.
```
- **Replacement text:**
```latex
It uses $\hat{H}_q$, the normalized entropy of a softmax over the top 10 adjusted scores, which is close to 0 if a query clearly prefers one image and close to 1 if it is undecided.
```

### 4. Fix the final-exam metaphor in Section 1 (`ortho_cas.tex:80`)
- **Current text:**
```latex
The correct answers of the test are hidden, much like the questions of a final exam. Developers therefore compare versions of their system on other images with known answers, called validation data, which play the role of a practice exam.
```
- **Replacement text:**
```latex
The correct answers of the test are hidden, much like the answer key of a final exam. Developers therefore compare versions of their system on other images with known answers, called validation data, which play the role of a practice exam.
```

### 5. Move `Figure 3` (`matching.pdf`) after `Combined score.` so Stage 3 does not interrupt Stage 2 (p. 5)
- **Fix:** Place `\begin{figure}[t]...\label{fig:matching}\end{figure}` inside Section 3.3 (`\subsection{Stage 3: Assign}`), right after `\paragraph{An example.}` or after the opening paragraph, so `Combined score.` (`eq:fuse`) appears right after `Enlarged view.` on page 5 column 2 before Stage 3 begins.

### 6. Smooth `"at the end at"` in Section 4 (`ortho_cas.tex:264`)
- **Current text:**
```latex
In between, we look at why the matching helps (\cref{sec:matching}), and at the end at the remaining errors and the cost.
```
- **Replacement text:**
```latex
In between, we look at why the matching helps (\cref{sec:matching}), and we close with the remaining errors and the computational cost.
```

### 7. Standardize `top` vs. `best` in prose (keeping `Figure 2` artwork consistent)
- **Current text (`ortho_cas.tex:214`):**
```latex
On Real val, the correct image is among the top 50 for 96.0\% of the queries with the trained SigLIP2, for 96.6\% with the Qwen model, and for 98.7\% when we add their scores with equal weight.
```
- **Replacement text:**
```latex
On Real val, the correct image is among the best 50 for 96.0\% of the queries with the trained SigLIP2, for 96.6\% with the Qwen model, and for 98.7\% when we add their scores with equal weight.
```
- *(Apply the same alignment in `Figure 2` caption or diagram, `Table 6`, `Table 10`, and `Appendix A`, picking either `top` or `best` throughout.)*

### 8. Clarify `"0.6/0.4"` after equal-weight `98.7%` (`ortho_cas.tex:214`)
- **Current text:**
```latex
In the final system, we give slightly more weight to the model that we trained, and keep the 50 images with the highest $0.6\,z(s_{\text{SigLIP2}})+0.4\,z(s_{\text{Qwen}})$.
```
- **Replacement text:**
```latex
In the final system, we slightly favor the trained model over the released one and keep the 50 images with the highest $0.6\,z(s_{\text{SigLIP2}})+0.4\,z(s_{\text{Qwen}})$.
```

### 9. Add `"of mAP"` on the first `"points"` mention in Section 3.1 (`ortho_cas.tex:212`) and polish `"other colors than"` (`ortho_cas.tex:413`)
- **Current text (`ortho_cas.tex:212`):**
```latex
These two changes alone improve the released SigLIP2 by 1.96 points on Real val and by 4.62 on Synthetic val.
```
- **Replacement text:**
```latex
These two changes alone improve the released SigLIP2 by 1.96 points of mAP on Real val and by 4.62 on Synthetic val.
```
- **Current text (`ortho_cas.tex:413`):**
```latex
In 39 of the 87 cases, the description of the chosen image names other colors than the query, such as a red jacket instead of a dark one.
```
- **Replacement text:**
```latex
In 39 of the 87 cases, the description of the chosen image names different colors from the query, such as a red jacket instead of a dark one.
```

### 10. Clean up the trailing page 15 (`Table 11`) and the 2-word Appendix C split (pp. 13–14)
- **Fix:** Either place a `\clearpage` before `\section{Comparison of Matching Rules}` so Appendix F prose and `Table 11` share page 15 cleanly, or tighten table padding slightly in `Tables 9–10` so `Table 11` fits onto page 14 column 2 (ending the PDF cleanly on 14 full pages). Also tighten one line or float placement in Appendix C so `"2B reranker."` does not orphan at the top of page 14 column 1 above `Table 7`.
