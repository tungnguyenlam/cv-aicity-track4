# Lay Reader Test: `ortho_cas.pdf` (v1.4)

Reader persona: intelligent non-technical reader (history teacher or journalist; comfortable with percentages, no machine learning, no linear algebra). Main text only (pages 1–10; stopped before References, skipped Appendix). Pages were rendered to images so all figures were inspected visually.

---

## 1. Reading Log

### Abstract — **mostly**
- `"Our system, ORTHO-CAS, works in three stages: a fast search selects 50 candidate images, a slower but more careful model puts them in order, and a final step resolves conflicts between queries that choose the same image."` — Missing reason: does not say why two queries choosing the same image is a conflict (no image is the correct answer to two queries).
- `"Training on synthetic images improved the model behind the fast search by more than 30 points on a 100-point scale (mean average precision, mAP)."` — Undefined term: "mean average precision" is named without explaining how the score works (and "the model behind the fast search" is clunkier than "the fast model").
- `"Of six small changes that we measured with confidence intervals, four had the opposite effect on the test set."` — Undefined term: "confidence intervals" is used before it is explained in Table 1 and Section 2.

### Section 1: Introduction — **mostly**
- `"Denteh et al. (2026) report that synthetic training helped one of their models and harmed another, whereas the winning challenge entry (Park & Lee, 2026) trains models of both types."` — Forward reference: the two types of models (retriever and reranker) are not introduced until two paragraphs later.
- `"The name ORTHO-CAS refers to two of these ideas, the orthogonal vectors that keep appearance and action apart in our retriever (Section 3.1) and the collision-aware assignment of images to queries (Section 3.3)."` — Undefined words: "orthogonal" and "vectors" are linear-algebra terms dropped before either is explained (and neither is in Table 1).

### Table 1 — **yes**
- Clear plain-English glossary. Minor gap: `"2B, 8B"` defines "parameters" as "adjustable numbers," which works well, but the table omits `vector`, `orthogonal`, and `counterfactual`, which appear as early as Sections 1–2.

### Section 2: Task and Data — **mostly**
- `"For the rest, we search our selection for the most similar image with a different action label, where similarity is measured by the released SigLIP2 model (Tschannen et al., 2025)."` — Forward reference / undefined name: SigLIP2 has not been introduced yet, so the reader does not know what kind of tool it is.
- `"We therefore repeat many comparisons on 2,000 random redraws of the queries or videos (a paired bootstrap, Appendix A)."` — Unclear mechanism: "random redraws" is slightly terse; a lay reader may wonder how redrawing from the same queries changes the result (no hint that queries are picked with replacement).
- Minor note on `Scoring`: Footnote 1 (`"mean reciprocal rank cut off at rank 10"`) uses specialist jargon, though skippable.

### Table 2 — **mostly**
- `"one-frame | 5 × 300 | 1,064 | compare late changes"` — Unexplained notation: the reader has to infer that `5 × 300` means 5 queries from each of 300 videos (1,500 queries total), while `holdout` just says `764`.
- Lists `one-frame`, `holdout`, and `paired` before Section 2's text on page 4 explains what they are.

### Section 3: Method (intro) — **yes**
- `"We therefore convert them first, so that for each query the scores of a model have an average of zero and the same spread. We write z(·) for this standard conversion."` — Clear analogy (grades from two teachers), though it appears before any step that actually adds scores from two models.

### Section 3.1: Stage 1: Shortlist — **mostly**
- `"A retriever turns every text and every image into a list of numbers, called a vector. It is trained so that a text and a matching image receive vectors that point in similar directions."` — Missing bridge (no linear algebra): a reader does not automatically see how a "list of numbers" can "point in a direction" without an arrow/map analogy.
- `"The weight α(T) lies between 0 and 1 and is predicted from the text, so the balance between appearance and action can differ from query to query."` — Missing concrete example: does not briefly illustrate *when* appearance matters more vs. when action matters more.
- `"DoRA (Liu et al., 2024), a variant of the widely used LoRA method (Hu et al., 2022), adds a small number of new parameters to its last six layers and trains only these, together with the small networks that produce a, c, and α."` — Too many undefined terms at once: `DoRA`, `LoRA` (never referenced again), `layers`, and `networks` (first occurrence in the paper).
- `"the vector a of a text should be closer to its own image than to the other images in the training batch."` — Undefined term: "training batch" (earlier text called it "a random group of training images").
- `"In technical terms, we minimize L = Lapp + λ1Lact + λ2LKL. The first two terms are contrastive losses (van den Oord et al., 2018), and the third is a Kullback–Leibler divergence."` — Specialist jargon (`contrastive losses`, `Kullback–Leibler divergence`, `λ1`, `λ2`), though skippable because the three bullets above explain the same three goals in plain words.
- `"We split them into groups of whole sentences that fit the limit, score each group, and combine the scores."` — Minor missing detail: does not say *how* the group scores are combined (average? highest?).
- `"On Real val, the correct image is among the top 50 for 96.0% of the queries with the trained SigLIP2, for 96.6% with the Qwen model, and for 98.7% when we add their scores with equal weight. In the final system, we give slightly more weight to the model that we trained, and keep the 50 images with the highest 0.6 z(sSigLIP2) + 0.4 z(sQwen)."` — Missing reason: switches from equal weights (50/50, 98.7%) to 60/40 without saying why or whether 60/40 did better.

### Section 3.2: Stage 2: Rerank — **mostly**
- `"It is asked whether an image matches the query, and its score is the strength of the answer “yes” minus the strength of the answer “no”."` — Mildly abstract: "strength of the answer" works, though a lay reader may wonder how a yes/no answer has a continuous strength.
- `"The reranker divides an image into patches and reads one unit per patch, so it receives little information about a small image, at most about 70 units for half of the gallery."` — Number without comparison: "70 units" has no anchor (how many units does the enlarged 768-pixel image get?), and "unit" is vague. Also "296 pixels" is never contrasted with a familiar photo size.
- `"The first term is the score of the 8B reranker and the second is the shortlist score p from Stage 1. The sum adds the three extra scores rm of the best 10 images: 2B at the original size, 8B enlarged, and 2B enlarged. Images outside the best 10 receive zero for these three, which is the average value. We choose the weights w and γm on the selection half of Real val."` — Too many symbols and a distant callback: `p` and `γm` are not previously introduced, and "zero... which is the average value" relies on remembering `z(·)` from page 4 (and leaves a careful reader wondering why an image ranked 11–50 gets an *average* bonus instead of zero raw effect, while bad images in the top 10 can get a negative score).

### Section 3.3: Stage 3: Assign — **mostly**
- `"The second step decides which image each query ranks first. It looks for the assignment with the lowest total cost, where giving image j to query q costs Cqj = (1.5 − Ĥq)(s̃qmax − s̃qj)."` — Formula itself is explained in words, **except** the magic number `1.5` has no explanation (why 1.5 instead of 1 or 2?).
- `"It uses Ĥq, the normalized entropy of the scores, which is close to 0 if a query clearly prefers one image and close to 1 if it is undecided."` — Jargon label ("normalized entropy"), though immediately explained in plain words.
- `"We therefore allow a query to keep its favorite even if another query uses it too, at a fixed penalty of ∆0(1 − Ĥq). The penalty is lowest for undecided queries, since their scores give no good reason to move them to a particular other image."` — Undefined constant (`∆0`) and confusing logic: earlier (Figure 3 / Section 4.3), the *less sure* query gives way so the *sure* query keeps its favorite; reading that the penalty for keeping its favorite (colliding) is *lowest* for undecided queries makes a careful reader stop and think that sounds backwards.

### Section 4: Experiments (intro) — **yes**
- Clear roadmap. Minor note: the definitions of "2B system" and "8B system" leave out candidate count (20 vs. 50) and enlarged view, which later vary across Figure 4, Table 3, Table 4, and Section 4.6.

### Section 4.1: How Good Is the System, and What Helps Most? — **mostly**
- `"Matching adds 1.58 points and raises R@1 by 2.98."` — Minor unit mismatch: "1.58 points" means mAP points, while "2.98" means percentage points of R@1 (Table 1).
- `"Most of the gain comes from the 8B reranker itself, which raises the mAP of the shortlist from 70.64 to 83.78."` — Confusing phrase: Stage 1 makes the shortlist, not Stage 2's reranker; the reader cannot tell whether `70.64` is the shortlist *before* reranking or the 2B reranker's score on that shortlist.
- `"The entry of Pham Duy et al. (2026) is especially informative, because it uses the same released 8B reranker and still scores higher than ours. Two of its other parts could explain the difference: it gives the reranker a stricter instruction, and it adds three retrievers that compare text and image piece by piece instead of using one summary."` — Minor missing detail: "a stricter instruction" does not hint *what* the instruction is stricter about.

### Table 3 — **yes**
- Very readable. Minor footnote clutter (`§`: `"The same team has 93.66 on the final leaderboard."` — makes the reader wonder why the paper and leaderboard differ, though not essential).

### Section 4.2: Should Both Models Learn from Synthetic Images? — **mostly**
- `"The retriever gains more than 30 points on both Real val and Test."` — Slight overstatement/omission: Table 4 footnote `†` notes the Test gain (`+35.71`) *includes* the long-text fix, not just synthetic training.
- `"Most of the loss happens at the top of the list, because R@5 and R@10 fall by less than one point."` — Slightly confusing wording: mAP in one row (`−0.93`) is *also* less than one point, and Table 4 does not report R@1 to contrast directly with R@5/R@10.
- `"Denteh et al. (2026) report 90.89 mAP on Test for a released SigLIP2 model that looks at four views of each image. This is 48.52 points above our score with a single view. We have not repeated their four-view setup and cannot explain the gap."` — Reader stops hard: a 48.52-point unexplained gap with the *same released model* destabilizes the core thesis ("the released retriever is weak"). Also "four views" is undefined (four crops? four resized copies? four zoomed corners?). Honest caveat, but leaves a huge open question.

### Table 4 — **yes**
- Clear numbers and layout. Minor reader friction: the `Real val, best 20` row shows `+1.45`, while Figure 5 plots `+0.95` for the same row (explained in Table 4's caption, requires careful cross-checking).

### Section 4.3: Why Does Matching Help? — **mostly**
- `"In the larger of our two tests, with 2,640 queries, the full rule of Pham Duy et al. (2026) performs as well as ours, and the rule of Park & Lee (2026) is 1.07 points worse [−1.41, −0.74]."` — Missing definition: no dataset in Table 2 has `2,640` queries, and "our two tests" are not identified in the main text.

### Section 4.4: Can We Trust Small Gains on Validation Data? — **mostly**
- Overall one of the clearest sections in the report.
- `"Three other steps, for which we did not compute an interval, gained about 2.5 points each on Real val and also improved Test, by 0.41 to 1.58 points."` — Minor missing numbers: only one of those three Real val gains (`2.52`) was actually shown earlier (Section 4.1).
- `"However, we had rewritten 80% of the holdout descriptions in other styles before we measured the gain above."` — Surprise / missing context: the reader was never told in Section 2 that 80% of the holdout captions were rewritten (or by whom/what).
- Minor grammar slip: `"On one-frame Real val, this loses 0.07 points [−0.33, +0.13], and on the holdout 0.33 [−0.65, −0.07]."` — Readers pause briefly on the omitted verb "loses" before "0.33".

### Section 4.5: Which Errors Remain? — **yes**
- `"Other errors cannot be avoided at all, because the description belongs to a black image or is identical for two images."` — Minor abruptness: "a black image" leaves a lay reader guessing why a surveillance photo would be completely black (a blank/corrupted frame?).

### Section 4.6: How Much Computation Does It Need? — **yes**
- Concrete hours, pair counts, and memory. Minor context gap: a non-technical reader does not know what an `A100`, `A40`, or `L4` graphics card costs or how they compare (datacenter cards vs. a home computer).

### Section 5: Limitations — **mostly**
- `"Before some submissions, we also counted how many first-ranked images had changed."` — Unclear "changed": compared to what (an earlier submission?), and why does counting changes matter under the rules?
- `"The trained reranker saw images of at most 384 pixels in training and on Real val but of up to 768 pixels on Test, which may explain part of its loss (Touvron et al., 2019)."` — Mild confusion: Section 3.2 said half of Test images are at most 296 pixels (and only the top 10 are enlarged to 768 pixels), so readers may wonder why Test also had "up to 768 pixels" even in Table 4's non-enlarged `best 20` runs.
- `"Finally, three steps of Table 5 also change the weight w in Equation (3), so their gains mix both effects: the matching in the 2B system (+1.58) and the two enlarged views (+0.79 and +0.37)."` — Broken reference: there is no `Table 5` in the main text (only Tables 1–4); it should say Appendix.

### Section 6: Related Work — **yes**
- Unusually clear for a Related Work section. Minor pauses: citation chains slow reading rhythm slightly, and `"The agreement between models can help to predict accuracy in this situation (Baek et al., 2022), but this requires test outputs, which the challenge does not allow us to use."` — Slightly vague ("agreement" on what?) and raises a minor question about the boundary between banned "test outputs" and the allowed/used test scores inside Stage 3 matching.

### Section 7: Conclusion (+ Team Contributions & Broader Impact) — **yes**
- Crisp, concrete, honest, and easy to follow. Broader Impact's `"about one query in seventeen"` is an excellent plain-English translation of `94.24%` R@1.

### Figures (summary; detailed critique in Section 4)
- **Figure 1** — **yes**. Instantaneous visual contrast of synthetic vs. real and counterfactual vs. before/after.
- **Figure 2** — **mostly / no** on first pass. Box 2 arrows visually contradict Section 3.2 (`original → 8B`, `enlarged → 2B`); Box 3 reuses the `no model` coral color on the top query box and leaves queries unlabeled.
- **Figure 3** — **yes**. Arithmetic is crystal clear; photos are slightly small to tell apart, and score scale lacks `(higher = better)`.
- **Figure 4** — **yes**. Jumps stand out immediately. Caption cites `Table 5` without `(Appendix)`.
- **Figure 5** — **mostly**. Clear once the caption explains the zero line and blue dot vs. orange diamond.
- **Figure 6** — **mostly / no** for panel (a). Panels (b) and (c) are instant; panel (a) claims `"The person on the right wears a red jacket"`, which cannot be seen in the dark thumbnail.

---

## 2. Comprehension Test

Answered in everyday words without looking back at the text, then checked against the PDF.

- **(a) What does the system do?**
  It takes a written description of a person and something unusual happening to them (like falling off a bike) and searches a big collection of surveillance photos to find the right image. First, two fast models pick 50 likely photos. Next, two slower models look closely at those candidates (and re-check the top 10 enlarged). Last, a matching step stops two descriptions from claiming the same photo as their top answer.
  - **Check: Right.** (Matches Abstract, Section 1, Section 3.)

- **(b) Why is falling harder to find than a red shirt?**
  Because the photo collection often contains another photo of the very same person in the same clothes and place just a moment before or after the fall. A system that only matches colors, clothes, or background will mix up the two moments. It has to recognize the action itself, not just appearance.
  - **Check: Right.** (Matches Section 1, Figure 1, Section 2 Task.)

- **(c) What is the difference between a retriever and a reranker?**
  A retriever summarizes every photo and every description separately into lists of numbers and compares the summaries quickly, so it can search the whole collection. A reranker reads a description and one photo together at the same time, so it can check fine details, which is more accurate but too slow to run on tens of thousands of images.
  - **Check: Right.** (Matches Section 1, Table 1, Sections 3.1–3.2.)

- **(d) What happened when each was trained on computer-generated images, and what is the authors' guess why?**
  Training on computer-generated images improved the retriever massively (by over 30 points on both validation and test). Training the 2B reranker improved it slightly on validation images, but hurt it on the real test (about 1 point lower across three setups). The authors guess that the retriever started out weak and had a lot to learn, whereas the reranker was already strong and learning from artificial images cost it some skill on real ones, though they say their test does not prove that guess.
  - **Check: Partly right.** Two nuances misled me slightly: (1) on Real val, the trained 2B reranker gained up to `+2.62` (not just "slightly"), and (2) the retriever's `+35.71` jump on Test *also* includes the long-text fix (noted only in Table 4's footnote `†`, not repeated in Section 4.2's summary sentence `"The retriever gains more than 30 points on both Real val and Test."`).

- **(e) What does the last stage do, and why does it help?**
  The last stage considers all 1,978 queries together and enforces the rule that no image is the right answer to two queries. It first gives popular images a "price" to discourage crowding, then assigns one image per query (with a penalty option to avoid forcing a query onto an unrelated image). It helps when two queries describe different moments of the same video and both pick the same frame: the surer query keeps its favorite and leaves the other frame to the less sure query.
  - **Check: Partly right.** The main idea is right, but Section 3.3 Step 2 (`"The penalty is lowest for undecided queries, since their scores give no good reason to move them to a particular other image"`) misled me on how the exception works, sounding at odds with the intuition in Figure 3 and Section 4.3 that the *less sure* query moves away. (Also, the authors have no proof the image-price step itself helps: `+0.22 [−0.13, +0.56]`.)

- **(f) Why did the authors not trust small improvements on their own validation images?**
  Because their validation set (`Real val`) predicted large gains (over 3 points) accurately, but frequently pointed the wrong way on small changes. Out of six small changes checked with confidence intervals, four went in the opposite direction on Test, including two whose confidence intervals did not even contain zero. A confidence interval only measures sensitivity to picking queries inside `Real val`, not how much `Real val` differs from Test (for example, `Real val` descriptions were written by a Qwen model, which might favor Qwen-family models).
  - **Check: Right.** (Matches Section 4.4 and Figure 5.)

- **(g) How good is the final system, and how does it compare with the best one?**
  ORTHO-CAS reaches 96.54 mAP out of 100 on Test and puts the correct image first for 94% of queries (1,864 of 1,978). Because it was submitted after the challenge closed, it is not on the official ranking, but among systems that look at all queries together it places third, behind two systems at 98.35 and 99.30 (1.81 and 2.76 points behind).
  - **Check: Right.** (Matches Abstract, Section 4.1, Table 3, Section 4.5.)

- **(h) What are the main weaknesses that the authors admit?**
  The one-to-one matching wouldn't work for a live search (where users search one at a time and may want the same event), and challenge rules might forbid using all test queries together. They submitted 16 versions to Test and let Test scores influence four decisions (and looked at Test image sizes, query lengths, and duplicates), which may make later scores optimistic. They trained each model once, did not isolate every component (orthogonal separation, counterfactuals, memory loss, or weight `w` changes mixed into three steps), the trained reranker saw different image resolutions in training/val vs. Test, their system still gets rank 1 wrong about 1 time in 17 (often wrong color), and they cannot explain a 48.52-point gap vs. Denteh et al.'s four-view released SigLIP2.
  - **Check: Right.** (Matches Sections 4.1, 4.2, 4.5, 5, and Broader Impact.)

---

## 3. Flow

Reading only the first sentence of every paragraph in order shows a mostly smooth progression. The few breaks and out-of-order answers are:

1. **Section 1, P1 → P2:** Jumps from a human remembering an accident (`"After an accident..."`) to `"Modern search systems learn from examples..."` without a bridging phrase linking the search problem to training a model.
2. **Section 1, P3:** Mentions `"models of both types"` before P5 (`"Our approach."`) introduces retrievers and rerankers.
3. **Section 1, P5 → P6 → P7:** Moves swiftly from defining retrievers/rerankers to announcing the headline finding (`"We find that the two types react differently..."`) and then dropping `"orthogonal vectors"` before Section 3.1 explains why there are two vectors.
4. **Section 3, P2:** `"Several steps add up scores from different models."` — answers how to normalize scores (`z(·)`) *before* the reader has seen any step that adds up two models' scores.
5. **Section 3.1, P6 → P7:** Shifts from the training loss (`"In technical terms, we minimize L..."`) directly to `"SigLIP2 can read at most 64 tokens..."` — an input-length quirk placed awkwardly between training and adding the second retriever.
6. **Section 4, P1 (structure):** Announces Question 1 (`4.2`) and Question 2 (`4.4`), with `"why the matching helps"` (`4.3`) inserted in between, splitting the two headline questions.
7. **Section 4.2, P5 → P6:** Shifts abruptly from `"Other results agree only in part"` (about *rerankers*) to `"The large gain of our retriever also depends on its low starting point"` (about the *retriever* gap vs. Denteh et al.).
8. **Section 4.4, P7:** Answers why the second look failed by revealing a previously unmentioned edit (`"we had rewritten 80% of the holdout descriptions"`).
9. **Broken forward reference in Section 5, P4 (and Figure 4 caption):** Refers to `"Table 5"`, which is not in the main text (it must be in the Appendix).

---

## 4. Figures

- **Figure 1 (`The task`, p. 2) — Self-explanatory in 10s? Yes.**
  Instant contrast between computer-generated training pairs and real test images, and between the correct fall image and the "moment earlier" decoy.
  *What to change:* Add tiny `✓` / `✗` icons (or thicker borders) next to the green/red outlines for color-blind accessibility.

- **Figure 2 (`How ORTHO-CAS finds an image`, p. 2) — Self-explanatory in 10s? No / Mostly.**
  It is visually clean, but too dense for page 2 before Section 3, and has **two visual errors/confusions**:
  1. In **2. Rerank**, the bottom arrows point `original → 8B` and `enlarged → 2B`, which visually tells the reader that 8B only sees original size and 2B only sees enlarged images — contradicting Section 3.2 (both models score the top 10 enlarged images, and 8B scores all 50 originals).
  2. In **3. Assign**, the three boxes on the left are unlabeled (`queries`), and the top query box uses the same coral/pink tint as the `price` pill and the `no model` legend swatch.
  *What to change:* Label the query boxes in Stage 3 and give `price` a neutral color; route the query arrow into Stage 2 too; label `+` as `"combine scores"`; redraw Stage 2 arrows so both `8B` and `2B` connect to `original` and `enlarged` (e.g., annotate `"8B: all 50 orig., top 10 enlarged; 2B: top 10 both"`).

- **Figure 3 (`Why matching helps`, p. 5) — Self-explanatory in 10s? Yes.**
  The 2×2 grid and arithmetic (`6.49` vs. `5.10`) click within five seconds.
  *What to change:* Add `"(higher = better match)"` next to the scores so readers do not confuse `3.98` with the 0–100 mAP scale, and circle/zoom the small differences between Image 1 and Image 2 (the two surveillance thumbnails look almost identical at page size).

- **Figure 4 (`How the score on Test grows`, p. 6) — Self-explanatory in 10s? Yes.**
  The two big blue bars (`+34.32` and `+12.94`) immediately tell the story of the whole project.
  *What to change:* Label the top block `"2B system"` and bottom block `"8B system"` (with a small `"+2.37 vs. best 2B"` note across the dashed line), and change `"Table 5 gives the other metrics."` to `"Table 5 in the Appendix gives the other metrics."`

- **Figure 5 (`Did Real val predict the effect on Test?`, p. 8) — Self-explanatory in 10s? Mostly.**
  Once the reader spots the vertical zero line and checks blue circle vs. orange diamond, the pattern is clear (maybe 15 seconds rather than 10).
  *What to change:* Put `"← worse"` and `"better →"` labels above the horizontal axis, and add tiny `disagrees` / `agrees` markers (or light row tint) on the right side so the 4-of-6 mismatch jumps off the page without checking every row by eye.

- **Figure 6 (`Three typical errors`, p. 10) — Self-explanatory in 10s? Mostly (No for panel a).**
  Panels (b) and (c) are instant and illuminating. In **panel (a)**, the caption under the photos says `"The person on the right wears a red jacket"`, but the thumbnail is dark and blurry — the red jacket is not actually visible to the reader.
  *What to change:* Add a zoomed-in crop inset on the person in the red jacket (or replace panel (a) with a brighter color-mismatch example).

---

## 5. Scores (1 to 10, general reader)

Anchors: `5` = only specialists can follow; `7` = a motivated lay reader gets the main points; `9` = as clear as a very good popular-science article while remaining a correct technical report.

| Dimension | Score | Reason |
|---|---:|---|
| Readability of sentences | **8 / 10** | Short, direct, plain-English prose with almost no filler; a few jargon-heavy spots (`DoRA`/`LoRA`/layers/networks, Eq. 3 prose, Related Work citations) and one minor omitted verb hold it back from 9. |
| Flow | **7 / 10** | Good section-level signposting, but hurt by forward references (`models of both types`, `orthogonal vectors`, `SigLIP2`, `Table 2` variants), `z(·)` before any sum appears, `4.3` splitting `4.2` and `4.4`, and late surprises (`80%` rewritten holdout, `2,640`-query test, missing `Table 5`). |
| Understandability for non-technical readers | **7 / 10** | A motivated lay reader genuinely gets the main points and numbers; pulled down from 8 by the backwards-sounding collision penalty text, `"mAP of the shortlist"`, the unexplained 48.52-point SigLIP2 gap, `vector`→direction jump, and undefined `∆0` / `2,640` / `Table 5`. |
| Usefulness of figures | **7 / 10** | Figures 1, 3, and 4 are strong (8–9 range), and Figure 5 is good once parsed; pulled down to 7 by Figure 2's misleading Stage 2 arrows and Stage 3 color/label collision, plus Figure 6(a)'s invisible red jacket. |

---

## 6. Fixes (15, ordered by reader impact)

1. **Section 5, p. 9 (broken `Table 5` reference)**
   - Current: `Finally, three steps of Table 5 also change the weight w in Equation (3), so their gains mix both effects: the matching in the 2B system (+1.58) and the two enlarged views (+0.79 and +0.37).`
   - Replacement: `Finally, three steps in Table 5 (Appendix) also change the weight w in Equation (3), so their gains mix both effects: the matching in the 2B system (+1.58) and the two enlarged views (+0.79 and +0.37).`

2. **Section 4.3, p. 8 (undefined `2,640` query test missing from Table 2)**
   - Current: `In the larger of our two tests, with 2,640 queries, the full rule of Pham Duy et al. (2026) performs as well as ours, and the rule of Park & Lee (2026) is 1.07 points worse [−1.41, −0.74].`
   - Replacement: `In the larger of our two tests (2,640 queries, defined in Appendix F), the full rule of Pham Duy et al. (2026) performs as well as ours, and the rule of Park & Lee (2026) is 1.07 points worse [−1.41, −0.74].`

3. **Section 4.1, p. 6 (misleading `"mAP of the shortlist"` phrasing)**
   - Current: `Most of the gain comes from the 8B reranker itself, which raises the mAP of the shortlist from 70.64 to 83.78.`
   - Replacement: `Most of the gain comes from the 8B reranker itself, which raises the mAP on the shortlisted candidates from 70.64 to 83.78 (Appendix B).`

4. **Section 3.3, Step 2, p. 6 (undefined `∆0` and confusing penalty phrasing)**
   - Current: `We therefore allow a query to keep its favorite even if another query uses it too, at a fixed penalty of ∆0(1 − Ĥq). The penalty is lowest for undecided queries, since their scores give no good reason to move them to a particular other image.`
   - Replacement: `We therefore allow a query to keep its favorite even if another query uses it too, at a penalty of ∆0(1 − Ĥq), where ∆0 is a fixed cost. The penalty is lowest for undecided queries (Ĥq near 1), since their scores give no good reason to prefer one other image over another.`

5. **Section 3.1, Training, p. 4 (too many undefined ML terms in one sentence)**
   - Current: `DoRA (Liu et al., 2024), a variant of the widely used LoRA method (Hu et al., 2022), adds a small number of new parameters to its last six layers and trains only these, together with the small networks that produce a, c, and α.`
   - Replacement: `Instead, we use DoRA (Liu et al., 2024), a variant of the LoRA method (Hu et al., 2022). It leaves the released model unchanged except for a small set of new adjustable numbers added to its final six processing steps, and trains only those numbers along with the small components that produce a, c, and α.`

6. **Section 4.2, p. 7 (omitted long-text caveat in Test retriever gain)**
   - Current: `The retriever gains more than 30 points on both Real val and Test.`
   - Replacement: `The retriever gains more than 30 points on both Real val and Test (on Test, this includes the long-text fix from Section 3.1).`

7. **Section 1, p. 2 (undefined `"orthogonal vectors"`)**
   - Current: `The name ORTHO-CAS refers to two of these ideas, the orthogonal vectors that keep appearance and action apart in our retriever (Section 3.1) and the collision-aware assignment of images to queries (Section 3.3).`
   - Replacement: `The name ORTHO-CAS refers to two of these ideas: keeping the appearance and action summaries mathematically independent (orthogonal) in our retriever (Section 3.1), and avoiding clashes when assigning images to queries (Section 3.3).`

8. **Section 1, p. 1 (forward reference to `"models of both types"`)**
   - Current: `Denteh et al. (2026) report that synthetic training helped one of their models and harmed another, whereas the winning challenge entry (Park & Lee, 2026) trains models of both types.`
   - Replacement: `Denteh et al. (2026) report that synthetic training helped one of their models and harmed another, whereas the winning challenge entry (Park & Lee, 2026) trains both fast search models and careful reranking models.`

9. **Section 3.1, `"How a retriever works"`, p. 4 (jump from list of numbers to direction)**
   - Current: `A retriever turns every text and every image into a list of numbers, called a vector. It is trained so that a text and a matching image receive vectors that point in similar directions.`
   - Replacement: `A retriever turns every text and every image into a list of numbers, called a vector, which you can picture as an arrow in space. It is trained so that a text and a matching image receive arrows pointing in similar directions.`

10. **Section 3.2, `"Combined score"`, p. 5 (unexplained `γm` and callback to `z(·)`)**
    - Current: `The first term is the score of the 8B reranker and the second is the shortlist score p from Stage 1. The sum adds the three extra scores rm of the best 10 images: 2B at the original size, 8B enlarged, and 2B enlarged. Images outside the best 10 receive zero for these three, which is the average value. We choose the weights w and γm on the selection half of Real val.`
    - Replacement: `The first term is the score of the 8B reranker, and the second is the Stage 1 shortlist score p. The sum adds three extra scores rm for the best 10 images only: 2B at the original size, 8B enlarged, and 2B enlarged. Images outside the best 10 receive zero for these three scores, because the conversion z(·) sets every average score to zero. We choose the weights w and γm (one weight per extra score) on the selection half of Real val.`

11. **Abstract, p. 1 (missing reason for query conflict)**
    - Current: `and a final step resolves conflicts between queries that choose the same image.`
    - Replacement: `and a final step settles ties when two descriptions pick the same image, since each image is the right answer to at most one description.`

12. **Abstract, p. 1 (undefined `"confidence intervals"`)**
    - Current: `Of six small changes that we measured with confidence intervals, four had the opposite effect on the test set.`
    - Replacement: `Of six small changes whose results we checked against random variation in the queries (using confidence intervals), four had the opposite effect on the test set.`

13. **Section 2, `"Training data"`, p. 3 (`SigLIP2` named before introduction)**
    - Current: `where similarity is measured by the released SigLIP2 model (Tschannen et al., 2025).`
    - Replacement: `where similarity is measured by SigLIP2 (Tschannen et al., 2025), a released image and text search model described in Section 3.1.`

14. **Section 4.2, p. 7 (unclear `"loss happens at the top"` sentence)**
    - Current: `Most of the loss happens at the top of the list, because R@5 and R@10 fall by less than one point.`
    - Replacement: `Most of the loss happens at the very top of the list (rank 1), because R@5 and R@10 fall by less than one percentage point.`

15. **Section 5, p. 9 (unclear `"had changed"` baseline)**
    - Current: `Before some submissions, we also counted how many first-ranked images had changed.`
    - Replacement: `Before some submissions, we also counted how many first-ranked images changed compared with an earlier submission.`
