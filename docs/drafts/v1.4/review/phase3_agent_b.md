# Phase 3 — Agent B Review & Writing Help (`ortho_cas.tex` v1.4)

- **Paper:** `/Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/drafts/v1.4/ortho_cas.tex` (481 lines; 10 PDF pages; course project report, ICML 2026 `[preprint]` template, no page limit)
- **Mode:** Read-only on paper; output only to this file
- **Rules checked:** `S.1–S.4`, `S.8–S.9`, `S.11–S.12`, `L.1–L.10`, `F.1–F.7`, `AP.1`, `AP.4–AP.8`, `P.3`, `SUB.2–SUB.3`, `C.3` / `C.5` / `C.8` / `C.9` (cross-check)
- **Target venue precedence:** ICML 2026 uses Title Case for `\section` and `\subsection` headings and sentence case for `\paragraph` headings; this overrides ZLab `F.4` for section/subsection titles. The paper is a course report on a 2026 challenge track, so 38 BibTeX entries (`C.3`) is flagged as `INFO`, not `FAIL`.

## Summary Counts

| Severity | Count | Breakdown |
|---|---|---|
| **FAIL** | 2 | 2 × `P0` / `P1` factual-clarity bugs where text actively misleads readers (`764 further videos`, `four systems that the main text does not discuss in detail`) |
| **WARN** | 34 | 13 × `P1` (should fix for accuracy, clarity, grammar, cross-refs, terminology), 21 × `P2` (polish, consistency, precision, minor grammar) |
| **PASS** | 12 | Rules explicitly verified clean |
| **INFO** | 11 | Notes, venue-precedence overrides, optional polish |

---

## Cross-Check of `phase2_results.md`

`phase2_results.md` reported `FAIL: 0 | WARN: 0 | INFO: 1` (`P.2`: single `.tex` file `ortho_cas.tex`) and `38` BibTeX entries (`C.3`). Manual and script inspection confirms and extends it:

- **`P.2` (`INFO` / `PASS`):** Confirmed single `.tex` file (`ortho_cas.tex`). ZLab suggests naming it `main.tex`; not worth renaming for v1.4.
- **`C.3` (`INFO`):** Confirmed 38 BibTeX entries. Below ZLab's 60+ guideline, acceptable for a focused course report.
- **Missed by Phase 2:**
  - `towards` (British spelling vs US English elsewhere, `L.3` / `F.1`).
  - `one-to-one` vs `one to one`, `best ten`/`best five` vs `top 10`/`top 5`/`top ten`/`top five` (`F.1`).
  - `$-$0.00` in Table 7 (`tab:negative`, `L446`) and missing 95% CI on row 3 (`L442`).
  - 1-decimal vs 2-decimal precision mixing in prose right after stating a 2-decimal rule (`F.6`, `L183`; `L272` vs `L274`).
  - Missing `\cref` links to `app:settings` (`L82`) and `app:parts` (`L185`) (`AP.4`).
  - Unexpanded acronyms (`Sim2Real`, `KL`, `WiSE-FT`, `DoRA`, `LoRA`, `COCO`, `UCF-Crime`, `SO400M`; `L.9`).
  - Misleading wording `"764 further videos"` (`L82` vs `L359`), `"includes four systems"` (`L390`), `"score every query-image pair"` (`L59`, `L88`), `"names other colors than"` (`L306`), `"difference to"` (`L458`, `L461`), `"Neither idea is new with us"` (`L327`).
  - `SUB.3`: Confirmed clean (0 LaTeX comments, 0 TODO/FIXME/XXX, 0 author-comment macros).

---

## Canonical Terminology Audit

| Term | Defined? | Where used / drift found | Status |
|---|---|---|---|
| **Test** | Yes (`L72`, `\textbf{Test}`) | Also `"test set"` (`L50`, `L65`, `L188`), `"test outputs"` (`L318`) | `WARN` (`P2`) — use `Test` consistently after definition |
| **Real val** | Yes (`L80`, `\textbf{Real val}`) | Sometimes leaves implicit whether it means 5-frame, reported half, or 1,500-query subset (`L129`, `L185`, `L220`, `L306`, `L428`) | `WARN` (`P1`) — qualify variant when ambiguous |
| **one-frame Real val** | Yes (`L82`, `\textbf{one-frame Real val}`) | Consistent everywhere except `tab:matching` caption (`"with one frame"`, `L461`) | `WARN` (`P2`) |
| **holdout** | Yes (`L82`, `\textbf{holdout}`) | Misleadingly introduced as `"764 further videos"` instead of remaining 764 videos of Real val (`L359`) | `FAIL` (`P0`) |
| **enlarged view** | Yes (`L124`, `\emph{enlarged view}`) | Used consistently; `"The enlarged view"` in `L274` doesn't specify 2B vs 8B | `WARN` (`P1`) |
| **statement check** | Yes (`L131`, `\emph{statement check}`) | Abstract says `"check of single statements"` (fine, avoids jargon before definition); body consistent | `PASS` |
| **matching** | Partially (`L138`–`L140`, not emphasized) | Also `"one-to-one matching"` (`L165`), `"one to one"` (`L327`), `"joint matching"` (`L214`, `L316`), `"assignment"` (`L59`, `L88`, `L133`) | `WARN` (`P2`) — distinguish `assignment` (both steps) from `matching` (step 2) |
| **prices** | Implicit (`L138`, not emphasized) | `"price step"` (`L355`, `L458`) — consistent, though `"a price"` is unemphasized on first use unlike `counterfactual`/`enlarged view`/`statement check` | `INFO` |
| **second look** | **No** (`L272` uses plain `"a second look"`) | Used in `L272`, `L276`, `L413` without italicizing/defining as a named refinement | `WARN` (`P2`) |
| *Other drift:* `released` vs `unmodified` vs `frozen` | Implicit | Abstract uses `"unmodified"` (`L50`) where rest of paper says `"released"`; Intro uses `"frozen"` (`L64`) before defining it | `WARN` (`P2`) |
| *Other drift:* `correct image` vs `true image` / `right image` | Implicit | `"true image"` (`L113`), `"right image"` (`L284`) vs `"correct image"` everywhere else | `WARN` (`P2`) |
| *Other drift:* `top N` vs `best N` | Implicit | `"best ten"` (`L122`, `L124`), `"best five"` (`L131`), `"ten best"` (`L140`) vs `"top 10"`/`"top 5"`/`"top five"`/`"top ten"` | `WARN` (`P2`) |

---

## Part 1 — Exhaustive Review Findings

### Structural, Venue & Formatting Checks (`PASS` / `INFO`)

1. **`PASS` | `S.3` | Abstract (`L49–51`)** — Search: `\begin{abstract}` — 185 words, 24 double-column lines (~12 single-column equivalent lines), under the 18 single-column line cap.
2. **`PASS` | `S.4` | Introduction (`L53–67`)** — Search: `\section{Introduction}` — Keeps hyperparameters and implementation specifics out of the intro; high-level design only.
3. **`PASS` | `S.8` & `S.9` | Related Work (`L322–330`)** — Search: `\section{Related Work}` — Placed before Conclusion; 3 solid paragraphs (~8.6, 8.6, 10.4 double-column lines), each starting with `\paragraph{}`.
4. **`PASS` | `S.10` | Conclusion (`L331–336`)** — Search: `\section{Conclusion and Discussion}` — Titled "Conclusion and Discussion"; adds practical advice, validation lessons, and future direction beyond the abstract.
5. **`PASS` | `S.11` & `S.12` | Headings (`L69–455`)** — Search: `\section{Train the Weak Stage, Keep the Strong One}` — Zero `\subsubsection`s, zero lone `\subsection`s, informative question/action titles in Method and Experiments.
6. **`PASS` | `F.5` | Paragraph titles (`L22`)** — Search: `\renewcommand{\paragraph}[1]{\vspace{1.25mm}\noindent\textbf{#1}}` — Exact MAE-style command, sentence case with period consistently used.
7. **`PASS` | `L.6` & `L.8` | Clichés & contractions (full file)** — Search: `(full file scan)` — 0 contractions (`isn't`, `don't`, etc.) and 0 AI clichés (`delve`, `underscore`, `novel`, `critical`, `great`, etc.).
8. **`PASS` | `L.10` | `i.e.` / `e.g.` (full file)** — Search: `(full file scan)` — Neither appears, so 0 punctuation errors or italicization mismatches.
9. **`PASS` | `P.3` | Method-name macro (`L20`, body)** — Search: `\newcommand{\method}{ORTHO-CAS\xspace}` — Used consistently throughout the body (0 literal `ORTHO-CAS` occurrences in prose).
10. **`PASS` | `SUB.3` | Comments & TODOs (full file)** — Search: `(full file scan)` — 0 LaTeX comments, 0 TODO/FIXME/XXX, 0 author-comment macros.
11. **`PASS` | `AP.5`–`AP.8` | Appendix standards (`L348–480`)** — Search: `\section*{\Large Appendix}` — Correct heading ("Appendix"), 2 pages long (no TOC needed), every section has substantive prose (4–11 lines), 0 empty/orphan sections.
12. **`PASS` | `C.5`, `C.8`, `C.9` | Citation syntax, spacing, ordering (full file)** — Search: `(full file scan)` — Every `\citet`/`\citep` passes the grammatical removal test, all have leading spaces, all multi-citations are in chronological order (`2023; 2024`, `2025; 2025`, `2026; 2026`).
13. **`INFO` | `F.4` (Venue override) | Section/subsection capitalization (`L31–455`)** — Search: `\section{Task, Data and Evaluation Sets}` — Uses Title Case per ICML 2026 convention; overrides ZLab `F.4` for headings. Table headers and `\paragraph{}` titles already use sentence case.
14. **`INFO` | `F.2` | En-dashes in tables (`L161–167`, `L414`)** — Search: `Frozen SigLIP2 & -- &` / `ranks 51--100` — Zero em/en-dashes in body prose. The 5 `--` placeholders in `tab:ladder` and 1 range `51--100` in `tab:submissions` are standard LaTeX table typography, not style violations.
15. **`INFO` | `C.3` | Reference count (`ortho_cas.bib`)** — Search: `phase2_results.md` — 38 references vs ZLab's 60+ rule of thumb; reasonable for a focused course report.
16. **`INFO` | `SUB.2` | Submission hygiene (`L50`, `L47`)** — Search: `\method therefore trains only` — Before pasting the abstract into OpenReview/arXiv, expand `\method` to `ORTHO-CAS` and replace `~` with a regular space. Also notice `L47` prints `Dec 29, 2026` right next to `icml2026.sty`'s `December 29, 2026` (minor date-format mismatch).
17. **`INFO` | `AP.1` / `AP.2` / `LA.1` | Appendix page split (PDF pp. 9–10)** — Search: `ference to Team Xiilab.AIpex` — Appendix E paragraph splits across pages 9–10, and page 10 holds Tables 7–8 with substantial whitespace. Defer layout tweak to Agent C / final pass.
18. **`INFO` | `L.9` | GPU/standard abbreviations (`L47`, `L80`, `L102`, `L136`, `L311`, `L357`)** — Search: `one A100`, `SO400M`, `UCF-Crime`, `CPU`, `GB`, `px` — Standard CV hardware/unit tokens; adding `GPU` once (`one A100 GPU`) is optional. Also `ORTHO-CAS` is expanded in the title (`L31–32`) but not in the body, which is fine under `G.1`.
19. **`INFO` | `F.3` | Inline `\textbf` and `tab:ladder` (`L72`, `L79–82`, `L170`)** — Search: `\textbf{\method}` — Inline `\textbf{}` for dataset definitions (5 terms) is helpful and restrained. In `tab:ladder`, bolding `\textbf{\method}` in the text column deviates slightly from `FG.T3` (bold best numeric value per column). Also `99.49` is bolded in two rows for the tie (acceptable).
20. **`INFO` | `F.1` | Notation reuse (`L109`, `L117`, `L126`)** — Search: `s_{qj} =` — Symbol `s` denotes dual-encoder similarity in Eq. (2) and `L117`, then fused reranker score in Eq. (3) and `L138`/`L142`. Consider documenting or using distinct notation in a future revision.
21. **`INFO` | `L.3` | `eq:gs` / `eq:cost` minor math clarity (`L104–110`, `L246`, `L257`)** — Search: `\norm\!\left(` / `grows from 2 to 37` / `least similar frames` — `\norm` and `\epsilon` in Eq. (1) are not explicitly explained in prose (e.g., L2 norm, small constant); score units (`2 to 37`) in `L246` and similarity metric (`least similar frames`) in `L257` are unstated.
22. **`INFO` | `L.3` | Title and running title (`L26`, `L31–32`)** — Search: `for Sim2Real Text-Based Person Anomaly Search` — `Sim2Real` is unexpanded and never appears anywhere in the body (`G.1`, `L.9`). `Zero-Shot Reranking` and `Collision-Aware Assignment` are fine for unpacking the acronym, though the body uses plainer terms (`released rerankers`, `prices`, `matching`).
23. **`INFO` | `L.3` | Unspecified `"predicted"` / `"damage"` / `"fails"` (`L268`, `L333`, `L335`)** — Search: `predicted on Real val` / `If it fails` / `without the damage` — `"predicted on Real val"` is understandable in context (Real val predicts Test) but `"estimated on Real val"` is more precise; `"fails"`/`"damage"` are slightly strong words for 42.4 mAP / 0.9–1.4 mAP drop, though clear and honest.

---

### `FAIL` Findings (Must Fix)

1. **`FAIL` | `P0` | `L.3` / `G.1` | Section 2, Validation data (`L82`)**
   - **Search:** `and keep 764 further videos as a \textbf{holdout}.`
   - **Issue:** Readers infer `1,064 + 764 = 1,828` videos. Appendix A (`L359`) reveals that reranker decisions use the first 1,500 queries from **300** of the 1,064 Real val videos, and the holdout is the **remaining 764** of those same 1,064 videos (`300 + 764 = 1,064`). This actively misleads readers about dataset size. Also `"one half of the queries"` does not say which queries (the 1,500 from 300 videos).
   - **Fix:** State `300 videos (1,500 queries)` and `"the remaining 764 videos of Real val"` explicitly (see Part 2).

2. **`FAIL` | `P1` | `AP.4` / `L.3` | Appendix C (`L390`)**
   - **Search:** `The table includes four systems that the main text does not discuss in detail.`
   - **Issue:** Count mismatch. Of the 16 rows in `tab:submissions`, 10 appear in `tab:ladder` and 3 appear in `tab:synthetic` (`Trained 2B` rows). That leaves **3** rows not in Tables 1 or 3 (`8B system, second look`, `2B, enlarged, ranks 51--100`, `8B system, more image tokens`), and `second look` *is* discussed in `sec:transfer` (`L272`) — so only **2** are not discussed in the main text. (Verify which rows were intended before changing the number.)

---

### `WARN` Findings — `P1` (Should Fix)

3. **`WARN` | `P1` | `L.3` / `F.1` | Introduction (`L57`)**
   - **Search:** `pulls a model towards synthetic images.`
   - **Issue:** British spelling `towards` (only British spelling in the paper; use US `toward`).

4. **`WARN` | `P1` | `L.3` / Accuracy | Introduction (`L59`) & Fig. 1 caption (`L88`)**
   - **Search:** `Released rerankers then read each query-image pair.` / `released rerankers score every query-image pair,`
   - **Issue:** Misleading scope — the rerankers do not score every gallery pair; the 8B model scores the 50 shortlisted pairs and the 2B model scores the top 10.

5. **`WARN` | `P1` | `L.3` / Scope | Introduction (`L64`)**
   - **Search:** `and removes 0.9 to 1.4 mAP from the reranker (\cref{sec:synthetic}).`
   - **Issue:** Odd verb (`removes`) and missing qualifier (`on Test`): on Real val the trained reranker actually *gains* +1.45 and +2.62 mAP (`tab:synthetic`). Also `"frozen"` is introduced here before being explained.

6. **`WARN` | `P1` | `L.3` / Context | Section 2, Training data (`L74`) & Section 4.2 (`L250`)**
   - **Search:** `the training annotations of the previous edition` / `1,978 images of the previous edition`
   - **Issue:** Outside readers do not know what "the previous edition" refers to (2025 edition, cited as `yang2025beyond`?). Also `"of the rows"` (`L74`) is table jargon; use `"of the pairs"` or `"of the subset"`.

7. **`WARN` | `P1` | `AP.4` | Section 2 (`L82`) & Section 4.1 (`L185`)**
   - **Search:** `The appendix gives the details.` / `the 8B reranker accounts for most of the gain:`
   - **Issue:** `app:settings` and `app:parts` are never explicitly referenced with `\cref` in the main text (`L82` says `"The appendix"` generically; `L185` cites Real val numbers from `tab:parts` with no link).

8. **`WARN` | `P1` | `L.3` / `L.9` | Section 3.1 (`L113`)**
   - **Search:** `the best mixing weight at test time turned out to be zero`
   - **Issue:** `"at test time"` risks reading as tuned on Test, contradicting Section 2 (`"never choose a setting on Test"`). Authors should clarify whether it was selected on validation/at inference. Same paragraph leaves `KL` and `WiSE-FT` unexpanded (`L.9`) and uses `"true image"` instead of `"correct image"`.

9. **`WARN` | `P1` | `L.3` | Section 3.1 (`L115`)**
   - **Search:** `SigLIP2 reads at most 64 tokens and distinguishes upper from lower case, while 32\% of the Test queries are longer.`
   - **Issue:** Misattached modifier — `"longer"` follows `"upper from lower case"` instead of `"64 tokens"`. Also `"upper from lower case"` vs `"lowercase"` in the next sentence (`F.1`).

10. **`WARN` | `P1` | `L.3` | Section 3.1 (`L117`)**
    - **Search:** `for 96.0\% and 96.6\% of queries alone, and for 98.7\% when they are combined.`
    - **Issue:** Dangling modifier (`"queries alone"` instead of `"models alone"`) and unlabelled order — authors should state explicitly which model gets 96.0% and which gets 96.6%.

11. **`WARN` | `P1` | `L.3` / Clarity | Section 3.2 (`L129`) & Section 3.3 (`L140`, `L142`)**
    - **Search:** `runs over the three additional passes.` / `over the ten best scores of query $q$`
    - **Issue:** (a) Eq. (3) leaves readers counting backwards to identify `"the three additional passes"` (plain 2B, enlarged 8B, enlarged 2B). (b) Eq. (4) writes `s_{qj}`, leaving unclear whether matching uses raw fused scores (`eq:fuse`) or price-adjusted scores (`s_{qj} - t\lambda_j`) from step 1.

12. **`WARN` | `P1` | `G.4` / Evidence link | Section 4.1 (`L185`)**
    - **Search:** `The prices add only 0.2 with an interval that includes zero, so their benefit is not established.`
    - **Issue:** The confidence interval for the `+0.2` price gain does not appear in `tab:parts` (`L379`) or anywhere else in the paper.

13. **`WARN` | `P1` | `L.3` / Cross-check | Section 4.2 (`L248`)**
    - **Search:** `which was 384~px in training and 768~px at test time \citep{touvron2019fixres}.`
    - **Issue:** `tab:synthetic` (`L236–238`) evaluates the plain 2B reranker *without* enlarged view, yet `L248` says `"768 px at test time"`. Clarify whether 768 px refers to Qwen3-VL's default preprocessing limit rather than the enlarged view.

14. **`WARN` | `P1` | `L.3` / Consistency | Section 4.3 (`L259`) vs Appendix E (`L458`, `tab:matching`)**
    - **Search:** `The matching rules published by the two best entries give similar results on our scores (\cref{app:matching}).`
    - **Issue:** In tension with `L458` (`"The difference to Team Xiilab.AIpex (2026) is clear on one-frame Real val"`) and `tab:matching` (`Greedy` is `$-$1.07` `[$-$1.41, $-$0.74]` below `Ours` on one-frame and `$-$1.02` below on all-frame Real val).

15. **`WARN` | `P1` | `L.3` | Section 4.4 (`L274`), Section 4.5 (`L306`), Section 4.6 (`L311`)**
    - **Search:** `Our own rule would not have allowed this submission.` / `names other colors than the query` / `if four points of mAP are acceptable.`
    - **Issue:** Three clarity/grammar bugs: (a) `"Our own rule"` was never stated beforehand, and `"The enlarged view"` right after doesn't say 2B vs 8B; (b) `"other colors than"` is unidiomatic English (`"different colors from"`); (c) `"if four points of mAP are acceptable"` omits `"a four-point drop in mAP"` / `"giving up four points"`.

---

### `WARN` Findings — `P2` (Nice to Have)

16. **`WARN` | `P2` | `F.1` / `L.7` | Abstract (`L50`)**
    - **Search:** `unmodified vision-language models` / `only two kept their sign`
    - **Issue:** Uses `"unmodified"` instead of `"released"` (paper's term). `"validated ... kept"` shifts to past tense inside a simple-present abstract (minor; keep consistent or mark completed check). Also `"uses the fact that"` is wordy (`L.1`), and `"already works"` is vague.

17. **`WARN` | `P2` | `L.3` / `G.2` | Introduction (`L65–66`)**
    - **Search:** `with the effect of each stage measured there` / `small validation gains do not carry over`
    - **Issue:** Bullet 2 slightly overstates: `tab:ladder` block 2 swaps shortlist+reranker together and does not isolate prices on Test. Bullet 3 says `"do not carry over"` unconditionally, whereas Abstract says 2 of 6 kept their sign (`"often do not"` is more exact).

18. **`WARN` | `P2` | `L.3` / `L.1` | Section 2 (`L72`, `L82`)**
    - **Search:** `against 1.6\% in Test.` / `averages over the five choices.`
    - **Issue:** `"compared with"` is cleaner US English than `"against"`; `"five frame choices"` or `"five frame indices"` matches `L359`.

19. **`WARN` | `P2` | `L.3` / `L.4` | Section 3.1 (`L95`, `L100`, `L102`)**
    - **Search:** `can satisfy most of the training data` / `attention layers` (vs `attention projections` in `L353`)
    - **Issue:** `"data"` are not `"satisfied"` — `"lower the training loss"` or `"match most training pairs"` is clearer. Also align `"attention layers"` / `"attention projections"` and define `\norm` / `\epsilon`.

20. **`WARN` | `P2` | `F.1` | Sections 3.2, 3.3, 4.5, Appendix A (`L122`, `L124`, `L131`, `L140`, `L306`, `L355`)**
    - **Search:** `the best ten` / `the best five` / `the ten best scores` / `top five` / `top ten`
    - **Issue:** Mixes `"best ten"`, `"ten best"`, `"top ten"`, `"top 10"`, `"top five"`, `"top 5"`, `"top 20"`, `"top 50"`. Standardize to `"top 5"`, `"top 10"`, `"top 20"`, `"top 50"` (and spell out `"min-cost"` as `"minimum-cost"` in `L140`).

21. **`WARN` | `P2` | `L.3` | Section 3.2 (`L129`)**
    - **Search:** `All weights are chosen on Real val.`
    - **Issue:** Slightly imprecise — weights are chosen on one half of the 1,500-query subset (`L82`, `L355`), not all of Real val.

22. **`WARN` | `P2` | `F.6` | Section 4.1 (`L183`)**
    - **Search:** `We keep two decimals because several steps differ by a few tenths of a point. The two largest gains come from training the encoder (+34.3 mAP`
    - **Issue:** Says `"We keep two decimals"`, then immediately uses 1 decimal (`+34.3`, `+12.9`, `1.6`, `3.0`). Clarify `"Tables keep two decimals"` so prose rounding reads intentionally. Also `"images that were already found"` is slightly imprecise (`"images already in the top 10"`).

23. **`WARN` | `P2` | `L.3` / Clarity | Section 4.1 (`L185`)**
    - **Search:** `over the last row of the first block.` / `the 2B pass adds 1.4 and matching 3.6.`
    - **Issue:** Naming `"the enlarged-view 2B system (93.80 mAP)"` avoids forcing readers to look up the row. Ellipsis `"and matching 3.6"` is slightly clipped.

24. **`WARN` | `P2` | `L.3` / `F.1` | Table 2 caption (`L188`) & Section 4.1 (`L214`)**
    - **Search:** `on the same test set.` / `Neither idea helped when we tried a version of it`
    - **Issue:** Use `"Test"` consistently. `"Neither idea"` (two items) paired with singular `"a version of it"` is grammatically awkward; `"versions of them"` or `"either idea"` fixes it. Also `"a stricter instruction"` -> `"a stricter reranker instruction"`.

25. **`WARN` | `P2` | `L.3` / `S.2` | Table 3 caption (`L220`) & Section 4.2 (`L246`, `L250`, `L252`)**
    - **Search:** `the reported half of 1,500 queries` / `These rows change the heads and the loss together`
    - **Issue:** `"the reported half of 1,500 queries"` is slightly ambiguous (`"of the 1,500 Real val queries"`). `L246` is 124 words (~13.1 lines, near `S.2` cap — consider splitting). `L250` `"which is closer"` has ambiguous antecedent. `L252` `"These rows"` references values (`2.5`, `2.6`) not shown in `tab:ladder`!

26. **`WARN` | `P2` | `L.3` | Section 4.3 (`L257`, `L259`)**
    - **Search:** `pairs of frames of the same video` / `allowing each image once`
    - **Issue:** Preposition (`"from the same video"`), omitted verb (`"allowing each image to be used at most once"`), and slightly formal `"thereby"`.

27. **`WARN` | `P2` | `F.6` / `F.1` | Section 4.4 (`L272`, `L274`, `L276`) & Fig. 2 caption (`L268`)**
    - **Search:** `Small effects do not` / `gains 1.4 mAP ... gains 1.0 ... loses 0.15` / `the paired set`
    - **Issue:** `"Small effects do not"` slightly contradicts `"only the two enlarged views keep their sign"` (`"often do not"`). Same subsection mixes 1 decimal (`1.4`, `1.0`) and 2 decimals (`0.15`, `0.07`, `0.33`, `0.20`, `0.48`, `0.56`). Also define `\emph{second look}` on first use (`L272`), fix missing comma before `and 92\%` (`L276`), replace `"the paired set"` with `"paired Real val"`, and replace `"first image"` with `"rank-1 image"`.

28. **`WARN` | `P2` | `L.3` / Clarity | Section 4.5 (`L281`, `L284`, `L306`)**
    - **Search:** `lower or missing for 22.` / `paired Real val set` / `right image` / `for example a red jacket`
    - **Issue:** `"lower or missing"` leaves unclear whether `"missing"` means outside top 10 or top 50. `L284` uses `"right image"` instead of `"correct image"`. `L306` misses comma after `"for example"` and uses `"the final system"` instead of `"\method"`; also clarify that `tab:failures` shows examples from *paired* Real val while the count of 87 is on *one-frame Real val and the holdout*.

29. **`WARN` | `P2` | `L.3` / Clarity | Section 4.6 (`L311`)**
    - **Search:** `The 2B system with matching (92.60 mAP)` / `fits a 24~GB card`
    - **Issue:** Distinguish from the 93.01 and 93.80 mAP 2B systems (`"top-20 2B system"`). Minor polish: `"peaking at"`, `"4.8~GB of memory"`, `"On an L4,"`, `"fits on a 24~GB card"`.

30. **`WARN` | `P2` | `L.3` / `L.7` | Section 5, Limitations (`L316`, `L318`, `L320`)**
    - **Search:** `after it had helped` / `the first image on Test` / `the regularizer`
    - **Issue:** Minor polish: `"after it helped"`, `"rank-1 image"`, `"Test outputs"`, `"the KL regularizer"`, `"its +0.37 mAP gain"`, and remove comma before `"and should be compared"`.

31. **`WARN` | `P2` | `L.7` / `F.1` / `L.3` | Section 6, Related Work (`L325`, `L327`, `L329`)**
    - **Search:** `matches ... and found` / `one to one` / `Neither idea is new with us.` / `hubs`
    - **Issue:** `L325` mixes present and past tense in the same sentence (`L.7`). `L327` writes `"one to one"` vs `"one-to-one"` in `tab:ladder` (`F.1`), and `"Neither idea is new with us."` is unidiomatic. `L329` puts `"hubs"` in the heading without ever using/defining the word in the text.

32. **`WARN` | `P2` | `S.1` | Section 7, Conclusion (`L335`)**
    - **Search:** `The results also change how we would run such a project again. ... We also expect the largest remaining gain`
    - **Issue:** Two distinct points in one 12.5-line paragraph (1: validation lessons; 2: future work on synthetic minimal pairs). Split before `"We also expect"`.

33. **`WARN` | `P2` | `L.3` / `L.9` | Appendix A (`L353`, `L355`, `L357`, `L359`)**
    - **Search:** `effective batch of 128` / `cosine of at least 0.75` / `leave the price step at a margin of 1.5` / `two versions of $w$` / `Each step holds`
    - **Issue:** Use `"effective batch size"`, `"cosine similarity"`, `"two values of $w$"`, `"both the image and text encoders"` (instead of `"both towers"`), `"Each step uses"`, `"Confidence intervals"`. Also clarify what `"leave the price step at a margin of 1.5"` means (not defined in Sec. 3.3).

34. **`WARN` | `P2` | `L.3` / `L.9` | Appendix D (`L428`, `tab:negative` `L442`, `L446`)**
    - **Search:** `COCO` / `a broader set of 1,064 Real val queries` / `behaved alike` / `$-$0.50` / `$-$0.00`
    - **Issue:** `COCO` unexpanded (`L.9`). `1,064` queries is *fewer* queries than `1,500` (though more videos — clarify!). `"behaved alike"` is awkward. Row 3 (`L442`) is the only row missing a 95% CI (explain in caption). Row 7 (`L446`) prints negative zero `$-$0.00` (change to `0.00`).

35. **`WARN` | `P2` | `L.3` / `F.1` | Appendix E (`L458`, `L461`, `tab:matching` `L468`)**
    - **Search:** `difference to \citet{xiilab2026prc}` / `difference to our rule` / `Rule & All & One & Difference`
    - **Issue:** `"difference to"` is non-standard US English (`"difference from"`). Use `"on one-frame Real val"` in caption. Expand column headers `"All"`/`"One"` to `"All frames"`/`"One frame"`.

36. **`WARN` | `P2` | `L.3` | Appendix B (`L364`)**
    - **Search:** `It uses all five frames per video`
    - **Issue:** Slightly vague `"It"` (`"This evaluation"`) and echo `"the reported half of Real val"` from the caption of `tab:parts`.

---

## Part 2 — Writing Help (OLD / NEW LaTeX Pairs)

Constraints checked for every `NEW` block: **no number, citation key, label, equation, or scientific claim changed; no hedge strengthened; no fact added.** Every `OLD` block is verbatim and unique in `ortho_cas.tex`.

### Title & Running Title
No change required in body style (note `INFO` above on `Sim2Real` if the authors choose to expand or drop it).

### Abstract (`L50`)

1. **OLD:**
   ```latex
   Text-based person anomaly search retrieves a real image from a sentence that says who is present and what they are doing, but the only task-specific training data are synthetic. One can either adapt a model on the synthetic pairs or use a large released model as it is. We find that the better choice depends on how well the model already works. On the AI City Challenge 2026 Track~4 test set, synthetic training lifts a SigLIP2 dual encoder by more than 30 points to 78.08 mAP, while the same data lower a released Qwen3-VL reranker by about one point. \method therefore trains only the encoder, reranks its shortlist with unmodified vision-language models, and uses the fact that no image answers two queries to settle conflicts between them. It reaches 96.54 mAP and 94.24 R@1. An additional check of single statements scores 96.74 mAP on the test set but loses on our validation data, so we do not count it as an improvement. This disagreement is common: of six small refinements that we validated with confidence intervals, only two kept their sign on the test set.
   ```
   **NEW:**
   ```latex
   Text-based person anomaly search retrieves a real image from a sentence that says who is present and what they are doing, but the only task-specific training data are synthetic. We can either adapt a model on the synthetic pairs or use a large released model unchanged. We find that the better choice depends on how well the model already performs. On the AI City Challenge 2026 Track~4 test set, synthetic training lifts a SigLIP2 dual encoder by more than 30 mAP to 78.08 mAP, while the same data lower a released Qwen3-VL reranker by about one mAP. \method therefore trains only the encoder, reranks its shortlist with released vision-language models, and settles conflicts between queries using the rule that no image answers two queries. It reaches 96.54 mAP and 94.24 R@1. An additional check of single statements scores 96.74 mAP on the test set but loses on our validation data, so we do not count it as an improvement. This disagreement is common: of six small refinements validated with confidence intervals, only two keep their sign on the test set.
   ```
   **Why:** Replaces `"unmodified"` with `"released"`, cuts wordy phrasing, aligns `"mAP"` units, keeps simple present tense (`"keep"`).

### Section 1: Introduction (`L55–66`)

*Paragraph 1 (`L55`):* Needs no change.

2. **OLD:**
   ```latex
   Training on the synthetic pairs teaches the task but also pulls a model towards synthetic images. Using a large released vision-language model avoids that risk but ignores the only data made for the task. Published results point both ways. \citet{denteh2026smartlab} gain from adapting an embedding model yet lose when they adapt an 8B reranker, and the winning challenge entry \citep{xiilab2026prc} trains both.
   ```
   **NEW:**
   ```latex
   Training on the synthetic pairs teaches the task but also pulls a model toward synthetic images. Using a large released vision-language model avoids that risk but ignores the only data made for the task. Published results point both ways. \citet{denteh2026smartlab} gain from adapting an embedding model but lose when they adapt an 8B reranker, and the winning challenge entry \citep{xiilab2026prc} trains both.
   ```
   **Why:** US spelling (`toward`) and plainer conjunction (`but`).

3. **OLD:**
   ```latex
   We study this question inside one retrieval system, \method, and reach a simple rule: train the part that is weak on real images and leave the strong part alone. The system has three stages. A dual encoder, adapted on synthetic pairs with separate appearance and action directions, produces a shortlist together with a released embedding model. Released rerankers then read each query-image pair. Finally, an assignment step compares queries with each other, because in this benchmark an image answers at most one query.
   ```
   **NEW:**
   ```latex
   We study this choice inside one retrieval system, \method, and reach a simple rule: train the part that is weak on real images and leave the strong part alone. The system has three stages. A dual encoder, adapted on synthetic pairs with separate appearance and action directions, produces a shortlist together with a released embedding model. Released rerankers then read each shortlisted query-image pair. Finally, an assignment step compares queries with each other, because in this benchmark an image answers at most one query.
   ```
   **Why:** Fixes scope accuracy (`shortlisted` pairs, not the whole gallery) and cleaner antecedent (`this choice`).

4. **OLD:**
   ```latex
  \item A controlled comparison of synthetic training at two stages of the same system. It adds more than 30 mAP to the frozen dual encoder and removes 0.9 to 1.4 mAP from the reranker (\cref{sec:synthetic}).
  \item A complete system that reaches 96.54 mAP on the official test set, with the effect of each stage measured there (\cref{sec:ladder}).
  \item Evidence that small validation gains do not carry over in this setting, including negative results that we submitted and report in full (\cref{sec:transfer}).
   ```
   **NEW:**
   ```latex
  \item A controlled comparison of synthetic training at two stages of the same system. It adds more than 30 mAP to the frozen dual encoder and lowers the reranker by 0.9 to 1.4 mAP on Test (\cref{sec:synthetic}).
  \item A complete system that reaches 96.54 mAP on the official test set, with stage-by-stage results reported there (\cref{sec:ladder}).
  \item Evidence that small validation gains often do not carry over in this setting, including negative results submitted to the server and reported in full (\cref{sec:transfer}).
   ```
   **Why:** Fixes `"removes"` and adds `"on Test"`; matches `tab:ladder` block 2 and the 2-of-6 finding honestly.

### Section 2: Task, Data and Evaluation Sets (`L72–88`)

5. **OLD:**
   ```latex
   A method returns ten images per query, and the server reports mean average precision (mAP) over these ten and recall at rank $k$ (R@$k$).
   ```
   **NEW:**
   ```latex
   A method returns ten images per query, and the server reports mean average precision (mAP) over these ten images and recall at rank $k$ (R@$k$).
   ```
   **Why:** Clearer noun after `"these ten"`.

6. **OLD:**
   ```latex
   ``falling'' drops from 24.7\% to 2.4\% of the rows. For 99.2\% of the subset we also have a \emph{counterfactual} image, which looks similar but shows a different action. A quarter of these come from the training annotations of the previous edition, and we mine the rest with frozen SigLIP2 features.
   ```
   **NEW:**
   ```latex
   ``falling'' drops from 24.7\% to 2.4\% of the pairs. For 99.2\% of the subset we also include a \emph{counterfactual} image, which looks similar but shows a different action. A quarter of these come from the training annotations of the previous edition, and we mine the rest with frozen SigLIP2 features.
   ```
   **Why:** Removes `"rows"` table jargon; slightly crisper verb (`include`). (Authors should also verify whether `"the previous edition"` can be written `"the 2025 edition"`.)

7. **OLD:**
   ```latex
   Real val has five frames per video, and 72\% of its images have a near-duplicate, against 1.6\% in Test. We therefore also use \textbf{one-frame Real val}, which keeps a single frame per video and averages over the five choices. For all later reranking decisions we choose settings on one half of the queries, report the other half with a paired bootstrap 95\% confidence interval, and keep 764 further videos as a \textbf{holdout}. The appendix gives the details.
   ```
   **NEW:**
   ```latex
   Real val has five frames per video, and 72\% of its images have a near-duplicate, compared with 1.6\% in Test. We therefore also use \textbf{one-frame Real val}, which keeps a single frame per video and averages over the five frame choices. For all later reranking decisions, we use the first 1,500 Real val queries (from 300 videos): we choose settings on one half and report the other half with a paired bootstrap 95\% confidence interval. We keep the remaining 764 videos of Real val as a \textbf{holdout} (\cref{app:settings}).
   ```
   **Why:** Fixes `FAIL` bug (`764 further videos` -> remaining 764 of 1,064, matching `L359`), clarifies 1,500/300 split, adds `\cref{app:settings}`.

8. **OLD (Fig. 1 caption, `L88`):**
   ```latex
   Overview of \method. Two retrievers propose 50 images per query, released rerankers score every query-image pair, and an assignment step lets queries that want the same image compete for it. Only the SigLIP2 encoder is trained on synthetic data.
   ```
   **NEW:**
   ```latex
   Overview of \method. Two retrievers propose 50 images per query, released rerankers score each shortlisted query-image pair, and an assignment step lets queries that want the same image compete for it. Only the SigLIP2 encoder is trained on synthetic data.
   ```
   **Why:** Accuracy — rerankers only score shortlisted pairs, not every pair in the gallery.

### Section 3: Train the Weak Stage, Keep the Strong One (`L95–145`)

9. **OLD (`L95`):**
   ```latex
   We write $z(\cdot)$ for standardizing scores within one query to zero mean and unit variance, which lets us add scores from different models.
   ```
   **NEW:**
   ```latex
   We write $z(\cdot)$ for standardizing a model's scores within one query to zero mean and unit variance, so we can add scores from different models.
   ```
   **Why:** Clarifies per-model standardization and cuts `"which"`.

#### 3.1 Shortlist: Separate Appearance from Action (`L100–117`)

10. **OLD (`L100`):**
    ```latex
    A single embedding trained with a contrastive loss can satisfy most of the training data through clothing and scene alone.
    ```
    **NEW:**
    ```latex
    A single embedding trained with a contrastive loss can match most training pairs through clothing and scene alone.
    ```
    **Why:** More natural English than `"satisfy most of the training data"`.

11. **OLD (`L102`):**
    ```latex
    We start from SigLIP2 SO400M at 384~px \citep{tschannen2025siglip2} and adapt the attention layers of its last six blocks with DoRA \citep{liu2024dora}, a low-rank update \citep{hu2022lora} that also learns weight magnitudes.
    ```
    **NEW:**
    ```latex
    We start from SigLIP2 SO400M at 384~px \citep{tschannen2025siglip2} and adapt the attention projections of its last six blocks with DoRA \citep{liu2024dora}, a low-rank update \citep{hu2022lora} that also learns weight magnitudes.
    ```
    **Why:** Aligns `"attention projections"` with Appendix A (`L353`).

12. **OLD (`L113`):**
    ```latex
    The action term does the opposite: it adds the counterfactual as an extra negative and requires a margin between it and the true image. The last term keeps the similarities close to those of the frozen model. During training we also mix in the frozen embedding in the spirit of WiSE-FT \citep{wortsman2022wiseft}, but the best mixing weight at test time turned out to be zero, so \cref{eq:sim} omits it.
    ```
    **NEW:**
    ```latex
    The action term does the opposite: it adds the counterfactual as an extra negative and requires a margin between it and the correct image. The last term (a Kullback--Leibler divergence regularizer) keeps the similarities close to those of the frozen model. During training we also mix in the frozen embedding in the spirit of WiSE-FT \citep{wortsman2022wiseft}, but the best mixing weight at inference is zero, so \cref{eq:sim} omits it.
    ```
    **Why:** Uses `"correct image"`, expands `KL`, links to `"regularizer"` in Limitations (`L320`), avoids `"at test time"` confusion, keeps present tense. *(Note: `--` here is an en-dash inside a proper hyphenated name; acceptable per `F.2`.)*

13. **OLD (`L115`):**
    ```latex
    SigLIP2 reads at most 64 tokens and distinguishes upper from lower case, while 32\% of the Test queries are longer. We lowercase all text, split long queries into sentence windows, and combine the window scores as $0.7\,\text{mean}+0.3\,\max$.
    ```
    **NEW:**
    ```latex
    SigLIP2 distinguishes uppercase from lowercase and reads at most 64 tokens, while 32\% of the Test queries are longer than 64 tokens. We lowercase all text, split long queries into sentence windows, and combine the window scores as $0.7\,\text{mean}+0.3\,\max$.
    ```
    **Why:** Fixes misattached `"longer"` and aligns `"lowercase"` spelling.

14. **OLD (`L117`):**
    ```latex
    The two models miss different images: on Real val the correct image is among the top 50 for 96.0\% and 96.6\% of queries alone, and for 98.7\% when they are combined.
    ```
    **NEW:**
    ```latex
    The two models miss different images: on Real val, the correct image is in the top 50 for 96.0\% and 96.6\% of queries using each model alone, and for 98.7\% when they are combined.
    ```
    **Why:** Fixes dangling `"queries alone"` without guessing which model has 96.0% vs 96.6%. *(Authors should name each model explicitly.)*

#### 3.2 Reranking: Released Models, Two Image Sizes (`L122–131`)

15. **OLD (`L122`):**
    ```latex
    The 8B model scores all 50 images, and the 2B model scores the best ten again.
    ```
    **NEW:**
    ```latex
    The 8B model scores all 50 images, and the 2B model scores the top 10 again.
    ```
    **Why:** Standardizes `"top 10"` across the paper.

16. **OLD (`L124`):**
    ```latex
    The standard preprocessing only shrinks images, so these reach the model as very few visual tokens. Both rerankers therefore score the best ten a second time on an \emph{enlarged view}, with the longer side scaled to 768~px.
    ```
    **NEW:**
    ```latex
    The standard preprocessing only shrinks images, so small images reach the model as very few visual tokens. Both rerankers therefore score the top 10 a second time on an \emph{enlarged view}, with the longer side scaled to 768~px.
    ```
    **Why:** Clearer antecedent (`small images`) and consistent `"top 10"`.

17. **OLD (`L129`):**
    ```latex
    where $p$ is the shortlist score and $m$ runs over the three additional passes. All weights are chosen on Real val.
    ```
    **NEW:**
    ```latex
    where $p$ is the shortlist score and $m$ runs over the three additional passes (plain 2B, enlarged 8B and enlarged 2B). All weights are chosen on the selection half of Real val.
    ```
    **Why:** Names the three passes so Eq. (3) is self-contained; matches `L82`/`L355`.

18. **OLD (`L131`):**
    ```latex
    The 8B reranker scores each statement on the best five images, and statements that separate these images more get a larger weight. The result enters \cref{eq:fuse} as one more pass. It is not part of \method, for the reason given in \cref{sec:transfer}.
    ```
    **NEW:**
    ```latex
    The 8B reranker scores each statement on the top 5 images, and statements that separate these images more get a larger weight. The result enters \cref{eq:fuse} as one more pass. It is not part of \method, as explained in \cref{sec:transfer}.
    ```
    **Why:** Consistent `"top 5"` and smoother cross-reference phrase.

#### 3.3 Assignment: Let Queries Compete for Images (`L136–145`)

19. **OLD (`L136`):**
    ```latex
    We use this in two steps, both computed on a CPU.
    ```
    **NEW:**
    ```latex
    We use this rule in two steps, both computed on a CPU.
    ```
    **Why:** Clearer noun than bare `"this"`.

20. **OLD (`L140`):**
    ```latex
    Second, a min-cost matching picks the image at rank~1. Let $\hat{H}_q\in[0,1]$ be the normalized entropy of the softmax over the ten best scores of query $q$, and let $s_q^{\max}$ be the best of them. Giving image $j$ to query $q$ costs
    ```
    **NEW:**
    ```latex
    Second, a minimum-cost matching picks the image at rank~1. Let $\hat{H}_q\in[0,1]$ be the normalized entropy of the softmax over the top 10 scores of query $q$, and let $s_q^{\max}$ be the best of them. Giving image $j$ to query $q$ costs
    ```
    **Why:** Spells out `"minimum-cost"` and standardizes `"top 10"`. *(Authors should also state whether these scores are price-adjusted or raw fused scores.)*

21. **OLD (`L145`):**
    ```latex
    This avoids forcing a query onto an unrelated image. The matched image moves to rank~1 and the other images keep their order.
    ```
    **NEW:**
    ```latex
    This option avoids forcing a query onto an unrelated image. The matched image moves to rank~1, and the other images keep their relative order.
    ```
    **Why:** Clearer subject (`This option`), comma between independent clauses, clearer `"relative order"`.

### Section 4: Experiments (`L151–311`)

22. **OLD (Table 1 caption, `L151`):**
    ```latex
    One-frame Real val is given where it was measured.
    ```
    **NEW:**
    ```latex
    One-frame Real val is given where measured.
    ```
    **Why:** Tighter (`L.1`).

#### 4.1 How Far Does Each Stage Go? (`L183–214`)

23. **OLD (`L183`):**
    ```latex
    \Cref{tab:ladder} follows the system from a frozen encoder to the final version. We keep two decimals because several steps differ by a few tenths of a point. The two largest gains come from training the encoder (+34.3 mAP, including the changes to the text input) and from reranking its shortlist (+12.9). Matching adds 1.6 mAP and 3.0 points of R@1 without another model, and leaves R@10 unchanged because it only reorders images that were already found.
    ```
    **NEW:**
    ```latex
    \Cref{tab:ladder} tracks the system from a frozen encoder to the final version. Tables keep two decimals because several steps differ by a few tenths of a point. The two largest gains come from training the encoder (+34.3 mAP, including the changes to the text input) and from reranking its shortlist (+12.9). Matching adds 1.6 mAP and 3.0 points of R@1 without adding a model, and leaves R@10 unchanged because it only reorders images already in the top 10.
    ```
    **Why:** Explains table vs prose precision (`F.6`), fixes `"already found"` to `"already in the top 10"`, clearer verbs.

24. **OLD (`L185`):**
    ```latex
    Moving to 8B models adds another 2.4 mAP over the last row of the first block. This step changes several parts at once. On Real val, where we can separate them, the 8B reranker accounts for most of the gain: it lifts the new shortlist from 70.6 to 83.8 mAP, the 2B pass adds 1.4 and matching 3.6. The prices add only 0.2 with an interval that includes zero, so their benefit is not established.
    ```
    **NEW:**
    ```latex
    Moving to 8B models adds another 2.4 mAP over the enlarged-view 2B system (93.80 mAP). This step changes several parts at once. On the reported half of Real val with all frames (\cref{app:parts}), where we can separate them, the 8B reranker accounts for most of the gain: it lifts the new shortlist from 70.6 to 83.8 mAP, the 2B pass adds 1.4, and matching adds 3.6. Prices add only 0.2 with an interval that includes zero, so their benefit is not established.
    ```
    **Why:** Names row instead of table position, links `\cref{app:parts}`, qualifies Real val variant, fixes verb ellipsis. *(Authors should also add the CI for `+0.2`.)*

25. **OLD (Table 2 caption, `L188`):**
    ```latex
    Published results on the same test set. Our submissions were made after the challenge had closed and are not ranked entries. Methods differ in training data and in whether they match queries jointly, so the table gives context and not a controlled comparison.
    ```
    **NEW:**
    ```latex
    Published results on Test. We submitted after the challenge closed, so our scores are not ranked entries. Methods differ in training data and in whether they match queries jointly, so the table provides context, not a controlled comparison.
    ```
    **Why:** Uses defined term `Test` and shortens passive clauses (`L.1`).

26. **OLD (`L214`):**
    ```latex
    \Cref{tab:prior} places these numbers among published ones. \method has a higher mAP than the entries that rank each query alone, but part of that margin comes from joint matching. The two best entries, which also match queries jointly, remain 1.8 and 2.8 mAP ahead. \citet{phamduy2026protocol} use the same released 8B reranker as we do, so their lead must come from elsewhere; they combine three late-interaction retrievers and a stricter instruction. Neither idea helped when we tried a version of it on our validation data (\cref{app:negative}).
    ```
    **NEW:**
    ```latex
    \Cref{tab:prior} places these numbers among published results. \method has a higher mAP than the entries that rank each query alone, but part of that margin comes from joint matching. The two best entries, which also match queries jointly, remain 1.8 and 2.8 mAP ahead. \citet{phamduy2026protocol} use the same released 8B reranker as we do, so their lead must come from elsewhere: they combine three late-interaction retrievers and a stricter reranker instruction. Neither idea helped when we tried versions of them on our validation data (\cref{app:negative}).
    ```
    **Why:** Fixes vague `"ones"`, clarifies `"reranker instruction"`, fixes `"Neither ... a version of it"` agreement, replaces semicolon with colon.

#### 4.2 Where Does Synthetic Training Help? (`L220–252`)

27. **OLD (Table 3 caption, `L220`):**
    ```latex
    The effect of synthetic training on mAP at two stages. Training helps the encoder on both sets. It helps the reranker on Real val but hurts it on Test in all three settings. For the reranker, Real val is the reported half of 1,500 queries, without matching.
    ```
    **NEW:**
    ```latex
    The effect of synthetic training on mAP at two stages. Training helps the encoder on both Real val and Test. It helps the reranker on Real val but hurts it on Test in all three settings. For the reranker, Real val is the reported half of the 1,500 Real val queries, without matching.
    ```
    **Why:** Self-contained caption; clarifies `"half of the 1,500 Real val queries"`.

28. **OLD (`L246`):**
    ```latex
    \Cref{tab:synthetic} shows that the same data help one stage and hurt the other. The frozen encoder starts at 42.4 mAP on Test and has much to learn about this kind of query. The released reranker already orders its shortlist well, and training mostly makes it more confident: in a sample of 20 Synthetic val queries, the mean score gap between correct and wrong images grows from 2 to 37. On Test, R@5 and R@10 change by less than one point, so the loss is in the order of the first few images.
    ```
    **NEW:**
    ```latex
    \Cref{tab:synthetic} shows that the same data help one stage and hurt the other.

    The frozen encoder starts at 42.4 mAP on Test and has much to learn about this kind of query. The released reranker already orders its shortlist well, and training mostly makes it more confident: in a sample of 20 Synthetic val queries, the mean score gap between the correct image and the wrong ones grows from 2 to 37. On Test, R@5 and R@10 change by less than one point, so the loss is in the order of the first few images.
    ```
    **Why:** Splits a 13.1-line paragraph at a natural point (`S.1`, `S.2`) and clarifies `"the correct image and the wrong ones"`.

29. **OLD (`L248`):**
    ```latex
    \citet{denteh2026smartlab} report the same pattern with an 8B reranker, which loses 0.23 mAP after synthetic adaptation.
    ```
    **NEW:**
    ```latex
    \citet{denteh2026smartlab} report the same pattern with an 8B reranker, which loses 0.23 mAP after training on synthetic data.
    ```
    **Why:** Plainer English matching `"synthetic training"` throughout the section.

30. **OLD (`L250`):**
    ```latex
    We could not reproduce this. Our frozen encoder reaches 76.9 mAP on the 1,978 images of the previous edition, so the pipeline works, and falls to 42.4 when the gallery grows to 36,773 images and the queries are reworded. Other papers report 73 to 78 mAP for single retrievers \citep{pham2026falcon} and 81.7 for a fine-tuned SigLIP2 \citep{nguyen2026actpair}, which is closer to our trained encoder.
    ```
    **NEW:**
    ```latex
    We could not reproduce this result. Our frozen encoder reaches 76.9 mAP on the 1,978 images of the previous edition, so the pipeline works, and falls to 42.4 when the gallery grows to 36,773 images and the queries are reworded. Other papers report 73 to 78 mAP for single retrievers \citep{pham2026falcon} and 81.7 for a fine-tuned SigLIP2 \citep{nguyen2026actpair}, a score closer to our trained encoder.
    ```
    **Why:** Clearer antecedents (`this result`, `a score closer to`).

31. **OLD (`L252`):**
    ```latex
    Within the encoder, the appearance and action heads with counterfactuals add 1.4 mAP on Test over plain DoRA training, 2.5 on Real val and 2.6 on Synthetic val. These rows change the heads and the loss together, so we cannot say how much \cref{eq:gs} contributes alone.
    ```
    **NEW:**
    ```latex
    Within the encoder, the appearance and action heads with counterfactuals add 1.4 mAP on Test over plain DoRA training (\cref{tab:ladder}), 2.5 on Real val and 2.6 on Synthetic val. This comparison changes the heads and the loss together, so we cannot say how much \cref{eq:gs} contributes alone.
    ```
    **Why:** Fixes `"These rows"` pointing to Real val / Synthetic val numbers not shown in `tab:ladder`.

#### 4.3 Why Does Matching Help? (`L257–259`)

32. **OLD (`L257`):**
    ```latex
    Test is built from pairs of frames of the same video, so each query has one especially dangerous wrong image: the frame that answers its partner query. We imitate this with a paired version of Real val that keeps the two least similar frames of each video (2,128 queries). With the 8B reranker alone, the partner frame is ranked first for 6.2\% of the queries. Matching lowers this to 2.9\% and raises mAP from 91.5 to 95.6. When one query of a pair is easy, it claims its own image and thereby corrects the other.
    ```
    **NEW:**
    ```latex
    Test is built from pairs of frames from the same video, so each query has one especially dangerous wrong image: the frame that answers its partner query. We imitate this with a paired version of Real val that keeps the two least similar frames of each video (2,128 queries). With the 8B reranker alone, the partner frame is ranked first for 6.2\% of the queries. Matching lowers this rate to 2.9\% and raises mAP from 91.5 to 95.6. When one query of a pair is easy, it claims its own image and corrects the other.
    ```
    **Why:** Fixes preposition (`from`), clarifies `this rate`, removes stiff `thereby`.

33. **OLD (`L259`):**
    ```latex
    The gain comes from allowing each image once, not from the details of the cost: the entropy weights in \cref{eq:cost} change mAP by 0.06 to 0.22 points.
    ```
    **NEW:**
    ```latex
    The gain comes from allowing each image to be used at most once, not from the details of the cost: the entropy weights in \cref{eq:cost} change mAP by 0.06 to 0.22 points.
    ```
    **Why:** Fixes missing verb in `"allowing each image once"`. *(Also resolve the `"similar results"` tension with `app:matching` — see Part 1, finding 14.)*

#### 4.4 Do Validation Gains Carry Over? (`L268–276`)

34. **OLD (Fig. 2 caption, `L268`):**
    ```latex
    Change in mAP predicted on Real val (circles, 95\% intervals) and measured on Test (diamonds) for six refinements with a predicted effect below three points. Four of the six change sign. The last three rows use one-frame Real val. The first row uses the fusion weight of the Test submission, hence +0.95 instead of the +1.45 of \cref{tab:synthetic}.
    ```
    **NEW:**
    ```latex
    Change in mAP predicted on Real val (circles, 95\% confidence intervals) and measured on Test (diamonds) for six refinements with a predicted effect below three points. Four of the six change sign. The last three rows use one-frame Real val. The first row uses the fusion weight of the Test submission, so it shows +0.95 instead of the +1.45 in \cref{tab:synthetic}.
    ```
    **Why:** Adds `"confidence"` and replaces stiff `"hence"`.

35. **OLD (`L272`):**
    ```latex
    Small effects do not (\cref{fig:transfer}). Of the six refinements below three points for which we computed an interval, only the two enlarged views keep their sign. The clearest failure is a second look at the 40\% least certain queries, which adds the enlarged view and a score for how well a captioning model predicts the query from the image.
    ```
    **NEW:**
    ```latex
    Small effects often do not (\cref{fig:transfer}). Of the six refinements below three points for which we computed an interval, only the two enlarged views keep their sign. The clearest failure is a \emph{second look} at the 40\% least certain queries, which adds the enlarged view and a score for how well a captioning model predicts the query from the image.
    ```
    **Why:** Avoids contradicting `"only the two ... keep their sign"`; introduces `\emph{second look}` consistently with other named terms.

36. **OLD (`L274`):**
    ```latex
    yet gains 0.20 on Test, where it changes the first image of 21 queries. Our own rule would not have allowed this submission.
    ```
    **NEW:**
    ```latex
    yet gains 0.20 on Test, where it changes the rank-1 image of 21 queries. Our own validation rule would not have allowed this submission.
    ```
    **Why:** Uses `"rank-1 image"` and clarifies `"validation rule"`. *(Authors should also state which enlarged view is cited next and which split `"the reported half"` refers to.)*

37. **OLD (`L276`):**
    ```latex
    A Qwen model wrote its captions and 92\% of them begin with ``the image shows'', whereas Test queries vary in style. Scores from models of the same family may look better on such text than they are. A confidence interval covers the choice of queries within Real val, not this difference between Real val and Test. We also tried the paired set of \cref{sec:matching} as a better predictor. We had fixed in advance that it must rank the second look below the simpler system, as Test does. It did not, so we chose nothing with it.
    ```
    **NEW:**
    ```latex
    A Qwen model wrote its captions, and 92\% of them begin with ``the image shows'', whereas Test queries vary in style. Scores from models of the same family may look better on such text than they are. A confidence interval covers the choice of queries within Real val, not this difference between Real val and Test. We also tried paired Real val (\cref{sec:matching}) as a better predictor. We had fixed in advance that it must rank the second look below the simpler system, as Test does. It did not, so we did not use it to choose settings.
    ```
    **Why:** Comma before `and`, consistent `"paired Real val"`, clearer final sentence.

#### 4.5 What Is Still Wrong? (`L284–306`)

38. **OLD (Table 4 caption, `L284`):**
    ```latex
    Four rank-1 errors on the paired Real val set, with shortened captions. The first is a real mistake. In the other three, the caption does not contain the information needed to find the right image.
    ```
    **NEW:**
    ```latex
    Four rank-1 errors on paired Real val, with shortened captions. The first is a real mistake. In the other three, the caption does not contain the information needed to find the correct image.
    ```
    **Why:** Consistent `"paired Real val"` and `"correct image"`.

39. **OLD (`L306`):**
    ```latex
    We cannot inspect Test errors because its labels are hidden, so we look at Real val (\cref{tab:failures}). Among 87 rank-1 errors of the final system on one-frame Real val and the holdout, the correct image is in the top five for 58. In 39 of the 87, the caption of the chosen image names other colors than the query, for example a red jacket instead of a dark one.
    ```
    **NEW:**
    ```latex
    We cannot inspect Test errors because its labels are hidden, so we look at Real val (examples in \cref{tab:failures}). Among 87 rank-1 errors of \method on one-frame Real val and the holdout, the correct image is in the top 5 for 58. In 39 of the 87 errors, the caption of the chosen image names different colors from the query, for example, a red jacket instead of a dark one.
    ```
    **Why:** Fixes `"other colors than"`, adds comma after `"for example"`, uses `\method` and `"top 5"`, clarifies `tab:failures` vs the 87 errors.

#### 4.6 What Does It Cost? (`L311`)

40. **OLD (`L311`):**
    ```latex
    Training the encoder takes 2.7~hours on one A100 with a peak of 20.3~GB of memory. The 2B system with matching (92.60 mAP) scores 39,560 query-image pairs in about 45~minutes on one 24~GB L4 and needs 4.8~GB. \method scores 158,240 pairs, of which 118,680 use the 8B model. We ran it on one 48~GB A40, where the whole run, including validation, takes about 5.5~hours. On an L4 the 8B reranker peaks at 17.9~GB, so it fits a 24~GB card, but we did not run the full system on one. The 2B system is thus the cheaper choice if four points of mAP are acceptable.
    ```
    **NEW:**
    ```latex
    Training the encoder takes 2.7~hours on one A100 GPU, peaking at 20.3~GB of memory. The top-20 2B system with matching (92.60 mAP) scores 39,560 query-image pairs in about 45~minutes on one 24~GB L4 GPU and needs 4.8~GB of memory. \method scores 158,240 pairs, of which 118,680 use the 8B model. We ran it on one 48~GB A40 GPU, where the whole run, including validation, takes about 5.5~hours. On an L4, the 8B reranker peaks at 17.9~GB, so it fits on a 24~GB card, but we did not run the full system on one. The 2B system is thus the cheaper choice if a four-point drop in mAP is acceptable.
    ```
    **Why:** Fixes `"four points ... acceptable"` -> `"four-point drop"`, identifies the 92.60 mAP 2B system, adds `GPU`, `of memory`, `on`, and comma.

### Section 5: Limitations (`L316–320`)

41. **OLD (`L316`):**
    ```latex
    A live search system has neither, and should be compared with the row without matching.
    ```
    **NEW:**
    ```latex
    A live search system has neither and should be compared with the system without matching.
    ```
    **Why:** Drops extraneous comma before `and`; avoids table-layout word `"row"`.

42. **OLD (`L318`):**
    ```latex
    No weight was set from a Test score, but two design decisions followed one: we dropped the fine-tuned reranker, and we carried the enlarged view over to the 8B system after it had helped the 2B system on Test. Before some submissions we also compared how often a new version changed the first image on Test and on Real val. A strict reading of the rules excludes such use of test outputs, so the later Test numbers may be optimistic.
    ```
    **NEW:**
    ```latex
    No weight was set from a Test score, but two design decisions followed a Test score: we dropped the fine-tuned reranker, and we carried the enlarged view over to the 8B system after it helped the 2B system on Test. Before some submissions, we also compared how often a new version changed the rank-1 image on Test and on Real val. A strict reading of the rules excludes that use of Test outputs, so the later Test numbers may be optimistic.
    ```
    **Why:** Clearer antecedent (`a Test score`), simpler tense (`helped`), consistent `rank-1 image` and `Test outputs`.

43. **OLD (`L320`):**
    ```latex
    The enlarged view of the 8B system was added to a rebuilt version of the row above it in \cref{tab:ladder}, whose fusion weights differ slightly, so its 0.37 mAP mixes both effects. We did not ablate the orthogonal projection, the counterfactual loss and the regularizer one by one.
    ```
    **NEW:**
    ```latex
    The enlarged view of the 8B system was added to a rebuilt version of the row above it in \cref{tab:ladder}, which uses slightly different fusion weights, so its +0.37 mAP gain mixes both effects. We did not ablate the orthogonal projection, the counterfactual loss and the KL regularizer one by one.
    ```
    **Why:** Identifies `"KL regularizer"`, clarifies `"+0.37 mAP gain"`, smoother relative clause.

### Section 6: Related Work (`L325–329`)

44. **OLD (`L325`):**
    ```latex
    Earlier work matches descriptions of clothing and body to images \citep{jiang2023irra} and found that synthetic or machine-captioned pairs are useful for pre-training \citep{yang2023aptm,tan2024mllm}. \citet{yang2025beyond} added actions and anomalies and released the benchmark that we use. Later methods improve training on it \citep{he2025efficient,nguyen2025hybrid}, separate action from appearance \citep{zhang2026lightair,fu2026gradco}, or verify candidates in several stages \citep{xie2026ssdc}. Our heads share the goal of the second group but sit on a dual encoder, which can search a large gallery with one matrix product.
    ```
    **NEW:**
    ```latex
    Earlier work matches descriptions of clothing and body to images \citep{jiang2023irra} and finds that synthetic or machine-captioned pairs are useful for pre-training \citep{yang2023aptm,tan2024mllm}. \citet{yang2025beyond} add actions and anomalies and release the benchmark we use. Later methods improve training on it \citep{he2025efficient,nguyen2025hybrid}, separate action from appearance \citep{zhang2026lightair,fu2026gradco}, or verify candidates in several stages \citep{xie2026ssdc}. Our appearance and action heads share the goal of the second group but sit on a dual encoder, which can search a large gallery with a single matrix product.
    ```
    **Why:** Consistent simple present tense (`L.7`) and clearer `"Our appearance and action heads"`.

45. **OLD (`L327`):**
    ```latex
    Most entries of the 2026 challenge \citep{tang2026aicity} combine strong embeddings with reranking by vision-language models \citep{denteh2026smartlab,nguyen2026actpair,pham2026falcon,traore2026scout}. The two best public systems also match queries and images one to one \citep{phamduy2026protocol,xiilab2026prc}, and the winner adapts its retriever with DoRA on a frozen backbone. Neither idea is new with us. What we add is the comparison of synthetic training across stages and the record of which validation gains survive. \citet{traore2026scout} also note that their internal results sometimes point in the wrong direction.
    ```
    **NEW:**
    ```latex
    Most entries in the 2026 challenge \citep{tang2026aicity} combine strong embeddings with reranking by vision-language models \citep{denteh2026smartlab,nguyen2026actpair,pham2026falcon,traore2026scout}. The two best public systems also match queries and images one-to-one \citep{phamduy2026protocol,xiilab2026prc}, and the winner adapts its retriever with DoRA on a frozen backbone. Neither idea is original to us. What we add is the comparison of synthetic training across stages and the record of which validation gains survive. \citet{traore2026scout} also note that their internal validation results sometimes point in the wrong direction.
    ```
    **Why:** Idiomatic English (`original to us`), consistent `one-to-one`, clearer `in the 2026 challenge` and `internal validation results`.

46. **OLD (`L329`):**
    ```latex
    Reading the match from a ``yes'' probability follows \citet{lin2024vqascore}. Images that attract many queries are a known problem in cross-modal retrieval, and \citet{bogolin2022qbnorm} normalize them with a separate bank of queries, which would also suit a live system. That model selection can decide the outcome under domain shift is a central finding of \citet{gulrajani2021domainbed}. Agreement between models can predict accuracy after a shift \citep{baek2022agreement}, but it needs test outputs, which our setting forbids.
    ```
    **NEW:**
    ```latex
    Reading the match score from a ``yes'' probability follows \citet{lin2024vqascore}. Images that attract many queries (hubs) are a known problem in cross-modal retrieval, and \citet{bogolin2022qbnorm} normalize them with a separate bank of queries, which would also suit a live system. \citet{gulrajani2021domainbed} show that model selection can decide the outcome under domain shift. Agreement between models can predict accuracy under domain shift \citep{baek2022agreement}, but it needs test outputs, which our setting forbids.
    ```
    **Why:** Defines `"hubs"` (used in heading), converts stiff `"That ... is"` clause to active voice, aligns `"domain shift"`.

### Section 7: Conclusion and Discussion (`L333–335`)

47. **OLD (`L333`):**
    ```latex
    The practical advice is to measure the released model first.
    ```
    **NEW:**
    ```latex
    Our practical advice is to measure the released model first.
    ```
    **Why:** Slightly more natural phrasing.

48. **OLD (`L335`):**
    ```latex
    Once a system is above 90 mAP, a validation set that differs from the target in caption style and frame similarity cannot rank changes of a few tenths, however narrow its intervals are. A small set of real images with independently written captions would have been worth more than several of the refinements that we built. We also expect the largest remaining gain from pairs of similar images that differ in one attribute or action, because this is where most errors are. Such pairs are easy to generate synthetically. Whether they can be used without the damage seen in \cref{sec:synthetic} is the question we would study next.
    ```
    **NEW:**
    ```latex
    Once a system is above 90 mAP, a validation set that differs from the target in caption style and frame similarity cannot rank changes of a few tenths of a point, however narrow its confidence intervals are. A small set of real images with independently written captions would have been worth more than several of the refinements we built.

    We also expect the largest remaining gain from pairs of similar images that differ in one attribute or action, because this is where most errors are. Such pairs are easy to generate synthetically. Whether they can be used without the drop seen in \cref{sec:synthetic} is the question we would study next.
    ```
    **Why:** Splits into two single-point paragraphs (`S.1`), adds units (`of a point`), `"confidence intervals"`, and calmer `"drop"`.

### Unnumbered Sections (`Team Contributions`, `Use of Language Models`, `L337–342`)
Needs no change.

### Appendix (`L350–480`)

#### Appendix A: Settings and Evaluation Protocol (`L353–359`)

49. **OLD (`L353`):**
    ```latex
    DoRA uses rank 16 and scale 32 on the attention projections of the last six blocks of both towers. We train for two epochs (3,124 steps) with an effective batch of 128, a learning rate of $10^{-4}$, $\lambda_1=\lambda_2=0.5$, a margin of 0.25 and an action temperature of 0.07. Images are cropped, blurred and compressed at random to resemble surveillance footage. A mined counterfactual has a cosine of at least 0.75 with its anchor under frozen SigLIP2 and a different action label.
    ```
    **NEW:**
    ```latex
    DoRA uses rank 16 and scale 32 on the attention projections of the last six blocks of both the image and text encoders. We train for two epochs (3,124 steps) with an effective batch size of 128, a learning rate of $10^{-4}$, $\lambda_1=\lambda_2=0.5$, a margin of 0.25 and an action temperature of 0.07. Images are cropped, blurred and compressed at random to resemble surveillance footage. A mined counterfactual has a cosine similarity of at least 0.75 with its anchor under frozen SigLIP2 and a different action label.
    ```
    **Why:** Replaces `"both towers"`, fixes `"effective batch size"` and `"cosine similarity"`.

50. **OLD (`L355`):**
    ```latex
    The first row of the second block of \cref{tab:ladder} uses $w=0.9$ in \cref{eq:fuse} and $\gamma=0.5$ for the 2B pass. \method uses $w=0.7$ and $\gamma=0.2$, 1.0 and 0.5 for the plain 2B, enlarged 8B and enlarged 2B passes. The two versions of $w$ are nearly tied on the half used for selection (82.4 and 82.5 mAP). Prices use $t=0.15$, and a query can leave the price step at a margin of 1.5. Matching uses the top ten images, a softmax temperature of 0.3 and $\Delta_0=3$. The statement check has weight 0.25.
    ```
    **NEW:**
    ```latex
    The 8B system without enlarged views (\cref{tab:ladder}) uses $w=0.9$ in \cref{eq:fuse} and $\gamma=0.5$ for the 2B pass. \method uses $w=0.7$ and $\gamma=0.2$, 1.0 and 0.5 for the plain 2B, enlarged 8B and enlarged 2B passes. The two values of $w$ are nearly tied on the half used for selection (82.4 and 82.5 mAP). Prices use $t=0.15$, and a query can leave the price step at a margin of 1.5. Matching uses the top 10 images, a softmax temperature of 0.3 and $\Delta_0=3$. The statement check has weight $\gamma=0.25$.
    ```
    **Why:** Names the system instead of row position, fixes `"values of $w$"`, standardizes `"top 10"`, links `$\gamma=0.25$` to Eq. (3). *(Authors should also explain what `"leave the price step at a margin of 1.5"` means.)*

51. **OLD (`L357`):**
    ```latex
    For \cref{tab:synthetic}, LoRA has rank 16 and acts on the language model only. Each step holds 16 queries with one correct and seven wrong images at 384~px.
    ```
    **NEW:**
    ```latex
    For \cref{tab:synthetic}, LoRA has rank 16 and is applied only to the language model. Each step uses 16 queries with one correct image and seven wrong ones at 384~px.
    ```
    **Why:** More idiomatic ML phrasing (`is applied only to`, `uses`).

52. **OLD (`L359`):**
    ```latex
    Intervals resample queries for the first reranker experiments and whole videos for one-frame, holdout and paired results.
    ```
    **NEW:**
    ```latex
    Confidence intervals resample queries for the first reranker experiments and whole videos for one-frame Real val, holdout and paired Real val results.
    ```
    **Why:** Clearer nouns matching defined terms.

#### Appendix B: Parts of the 8B System (`L364–385`)

53. **OLD (`L364`):**
    ```latex
    \Cref{tab:parts} separates the parts of the 8B system on Real val. It uses all five frames per video, so the scores are lower than on one-frame Real val:
    ```
    **NEW:**
    ```latex
    \Cref{tab:parts} separates the parts of the 8B system on the reported half of Real val. This evaluation uses all five frames per video, so the scores are lower than on one-frame Real val:
    ```
    **Why:** Echoes `"reported half"` from caption and clarifies `"It"`.
    *(Table 5 and its caption need no change.)*

#### Appendix C: All Test Submissions (`L390–423`)

54. **OLD (`L390`):**
    ```latex
    \Cref{tab:submissions} lists every system that we scored on Test, in order of submission.
    ```
    **NEW:**
    ```latex
    \Cref{tab:submissions} lists every system we scored on Test, in order of submission.
    ```
    **Why:** Drops extraneous `"that"`. *(Authors must separately fix `"includes four systems"` — see `FAIL` finding 2.)*
    *(Table 6 and its caption need no change.)*

#### Appendix D: Ideas That Did Not Help (`L428–453`)

55. **OLD (`L428`):**
    ```latex
    \Cref{tab:negative} lists ideas that we tested on validation data and did not submit. Two of them imitate parts of a stronger entry \citep{phamduy2026protocol}: a late-interaction retriever and its stricter reranker instruction. They were tested on a broader set of 1,064 Real val queries and 1,000 person queries from COCO \citep{lin2014coco} with 36,000 gallery images. The late-interaction retriever improved the shortlist by 2.1 mAP, but the gain disappeared after the 8B reranker, which had already recovered the same images. Captioning the gallery with a small vision-language model behaved alike. In general, a better shortlist stops mattering once the correct image is within reach of a strong reranker.
    ```
    **NEW:**
    ```latex
    \Cref{tab:negative} lists ideas we tested on validation data and did not submit. Two of them imitate parts of a stronger entry \citep{phamduy2026protocol}: a late-interaction retriever and its stricter reranker instruction. They were tested on a broader set of 1,064 Real val queries and 1,000 person queries from Common Objects in Context (COCO) \citep{lin2014coco} with 36,000 gallery images. The late-interaction retriever improved the shortlist by 2.1 mAP, but the gain disappeared after the 8B reranker, which had already recovered the same images. Captioning the gallery with a small vision-language model showed the same pattern. In general, a better shortlist no longer matters once the correct image is within reach of a strong reranker.
    ```
    **Why:** Expands `COCO`, replaces `"behaved alike"` and `"stops mattering"`, trims `"that"`. *(Authors should clarify why 1,064 queries is called `"broader"` than 1,500.)*

56. **OLD (Table 7, `L446`):**
    ```latex
    Stricter instruction, COCO & $-$0.00 $[-0.62, +0.64]$ \\
    ```
    **NEW:**
    ```latex
    Stricter instruction, COCO & 0.00 $[-0.62, +0.64]$ \\
    ```
    **Why:** Removes negative zero (`$-$0.00`). *(Also note in caption why row 3 lacks a 95% CI.)*

#### Appendix E: Comparison of Matching Rules (`L458–479`)

57. **OLD (`L458`):**
    ```latex
    The difference to \citet{xiilab2026prc} is clear on one-frame Real val, and the difference to \citet{phamduy2026protocol} is within noise.
    ```
    **NEW:**
    ```latex
    The difference from \citet{xiilab2026prc} is clear on one-frame Real val, and the difference from \citet{phamduy2026protocol} is within noise.
    ```
    **Why:** Idiomatic US English (`difference from`).

58. **OLD (Table 8 caption & header, `L461–468`):**
    ```latex
  \caption{Matching rules on the same scores: mAP on Real val with all frames and with one frame. ``Greedy'' is the rule of \citet{xiilab2026prc} and ``Slack'' that of \citet{phamduy2026protocol}. Intervals are for the difference to our rule on one-frame Real val.}
  \label{tab:matching}
  \begin{center}
  \begin{small}
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{@{}lccl@{}}
    \toprule
    Rule & All & One & Difference \\
    ```
    **NEW:**
    ```latex
  \caption{Matching rules on the same scores: mAP on Real val with all frames and on one-frame Real val. ``Greedy'' is the rule of \citet{xiilab2026prc} and ``Slack'' that of \citet{phamduy2026protocol}. Intervals are for the difference from our rule on one-frame Real val.}
  \label{tab:matching}
  \begin{center}
  \begin{small}
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{@{}lccl@{}}
    \toprule
    Rule & All frames & One frame & Difference \\
    ```
    **Why:** Uses `"one-frame Real val"`, fixes `"difference from"`, and makes table headers self-explanatory.
