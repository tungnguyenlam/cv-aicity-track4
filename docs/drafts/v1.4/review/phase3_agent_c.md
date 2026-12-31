# Agent C Review — Scientific Figures, Fonts, Captions & Layout

**Paper:** `docs/drafts/v1.4/ortho_cas.tex` / `docs/drafts/v1.4/ortho_cas.pdf` (10 pages, US Letter `8.5 × 11 in`, ICML 2026 preprint style)  
**Venue override:** ICML 2026 rules (`icml2026.sty` lines 669, 680–687): `font=small` (`9 pt` vs `10 pt` body), `labelfont={it,small}`, **table captions above**, **figure captions below**. No page limit specified (course project final report). Dataset images must not be reproduced (redistribution limits).  
**Originals inspected directly:** `figures/pipeline.pdf` (`5.251 × 1.267 in`), `figures/transfer.pdf` (`4.098 × 2.271 in`), `figures/make_figures.py`, and all 10 rendered PDF pages (`p1.png`–`p10.png`).

## Summary Counts

| Severity | Count | Item IDs |
|---|---:|---|
| **FAIL** | 2 | C-01, C-02 |
| **WARN** | 12 | C-03 – C-14 |
| **INFO** | 4 | C-15 – C-18 |
| **PASS** | 8 | C-19 – C-26 |
| **Total** | **26** | C-01 – C-26 |

---

## Findings

### FAIL

#### C-01 — Figure 2 (`transfer.pdf`) text shrinks to 6.34 pt at 100% zoom
- **Severity:** `FAIL` | **Priority:** `P0` | **Rule:** `FG.F2` | **Page:** 5 (`p5.png`), source `figures/make_figures.py`
- **Search:** `"Change in mAP predicted on Real val (circles, 95\% intervals) and measured on Test (diamonds)"`
- **Evidence:** `make_figures.py` builds `transfer.pdf` with `figsize=(3.25, 2.05)` and `font.size=8`, then saves with `bbox_inches="tight"`. The long single-line y-axis labels (`"fine-tuned 2B reranker, top 20"`, `"second look at unsure queries"`) expand the saved PDF width to `295.09 pt` (`4.098 in`). LaTeX embeds it with `\includegraphics[width=\columnwidth]` (`3.25 in`), scaling the entire figure down by **0.793×**. Every label, tick, axis title, and legend item therefore renders at **6.34 pt** in the compiled PDF — **30% smaller than the 9 pt caption** and **37% smaller than the 10 pt body text**. Visually on `p5.png`, all text in Figure 2 is noticeably smaller than the caption immediately beneath it.
- **Concrete fix (`make_figures.py`):** Wrap the y-axis labels onto two short lines, widen the figure slightly less / set `subplots_adjust(left=...)` so the final PDF bbox width equals `3.25 in` (1:1 embedding scale), and bump base font to `8.5–9 pt`:
  ```python
  rows = [
      ("fine-tuned 2B\nreranker, top 20", 0.95, -0.48, 2.41, -1.41),
      ("fine-tuned 2B\nreranker, top 50", 2.62, 1.19, 4.04, -0.93),
      ("enlarged view,\n2B", 1.76, 0.50, 2.97, 0.79),
      ("second look at\nunsure queries", 1.42, 0.85, 2.06, -0.15),
      ("enlarged view,\n8B and 2B", 0.48, -0.05, 1.09, 0.37),
      ("statement check", -0.07, -0.33, 0.13, 0.20),
  ]
  plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 8.5, "axes.linewidth": 0.6})
  fig, ax = plt.subplots(figsize=(3.25, 2.25))
  fig.subplots_adjust(left=0.34, right=0.98, top=0.86, bottom=0.19)
  # ... plot as before ...
  ax.tick_params(axis="y", labelsize=8.0)
  fig.savefig(OUT / "transfer.pdf", pad_inches=0.01)  # NO bbox_inches="tight" so width == 3.25 in (1:1 scale)
  ```
  Verify `transfer.pdf` width is `~234 pt` (`3.25 in`) after regeneration so effective font sizes stay `8.0–8.5 pt` (matching the `9 pt` caption).

#### C-02 — Trailing Page 10 is ~74% blank and splits Appendix E mid-word
- **Severity:** `FAIL` | **Priority:** `P1` | **Rule:** `AP.2`, `LA.4` | **Page:** 9–10 (`p9.png`, `p10.png`)
- **Search:** `"The difference to \citet{xiilab2026prc} is clear on one-frame Real val"`
- **Evidence:** Pixel occupancy measurement across the text block (`9%–91%` height, `9%–91%` width): `p10.png` left column ends at **52.3%** height (ink 9.5%) and the entire right column is **0.0%** empty (**~74% of the page text area is blank white space**). `Table 7` (`tab:negative`) overflows `p9` right column, pushing `Table 7`, the last 5 lines of Appendix E (splitting `"The dif-\nference"` across pages 9–10), and `Table 8` (`tab:matching`) onto `p10` left column. Because the brief only listed `p1.png to p9.png`, this trailing page is also easy to miss.
- **Concrete fix (`ortho_cas.tex`):** Pull `Table 7` and `Table 8` cleanly onto `p9` (eliminating `p10`) by tightening Appendix table spacing slightly and converting `Table 6` (`tab:submissions`) or pairing Appendix D–E compactly — specifically:
  1. Remove the `\vskip -0.1in` ad-hoc tweaks and use `\renewcommand{\arraystretch}{0.92}` inside `Table 6` (`tab:submissions`), OR place `Table 5` (`tab:parts`) + `Table 6` (`tab:submissions`) side-by-side at the top of `p9` inside a single `\begin{table*}[t]` with two `minipage`s (`0.43\textwidth` and `0.53\textwidth`), freeing ~3.2 in in the right column of `p9` so Appendix C, D (`Table 7`), and E (`Table 8`) all sit comfortably on `p9` with balanced columns and **zero** `p10` overflow:
     ```latex
     \begin{table*}[t]
       \begin{minipage}[t]{0.40\textwidth}
         \vspace{0pt}
         \caption{Parts of the 8B system on the reported half of Real val with all frames. Each row adds one step.}
         \label{tab:parts}
         % ... tabular ...
       \end{minipage}\hfill
       \begin{minipage}[t]{0.56\textwidth}
         \vspace{0pt}
         \caption{Every system scored on Test. ``Trained 2B'' is the reranker fine-tuned on synthetic data.}
         \label{tab:submissions}
         % ... tabular (with bolded column maxima, see C-03) ...
       \end{minipage}
     \end{table*}
     ```
  2. Alternatively, if the recommended Figure 3 (below) is added in the main body, re-verify Appendix page balance after recompilation so no trailing page is under half full.

---

### WARN

#### C-03 — Table 6 (`tab:submissions`) bolds none of its column maxima
- **Severity:** `WARN` | **Priority:** `P1` | **Rule:** `FG.T3` | **Page:** 9 (`p9.png`)
- **Search:** `"+ statement check & 96.74 & 94.59 & 99.19 & 99.49"`
- **Evidence:** Every numeric column in `Table 6` (`mAP`, `R@1`, `R@5`, `R@10`) is plain text with zero bolded winners. Checking all 16 rows yields:
  - `mAP` max: **`96.74`** (`+ statement check`)
  - `R@1` max: **`94.59`** (`+ statement check`)
  - `R@5` max: **`99.39`** (`8B system, second look` — notably higher than both `ORTHO-CAS` and `+ statement check`!)
  - `R@10` max (3-way tie): **`99.49`** (`8B system, second look`, `8B system, enlarged view`, `+ statement check`)
- **Concrete fix (`ortho_cas.tex`):**
  ```latex
  8B system, second look & 96.02 & 93.23 & \textbf{99.39} & \textbf{99.49} \\
  8B system, enlarged view & 96.54 & 94.24 & 99.14 & \textbf{99.49} \\
  \quad + statement check & \textbf{96.74} & \textbf{94.59} & 99.19 & \textbf{99.49} \\
  ```

#### C-04 — Page 8 (References) is severely lopsided (~85% blank right column)
- **Severity:** `WARN` | **Priority:** `P1` | **Rule:** `AP.3`, `LA.4` | **Page:** 8 (`p8.png`)
- **Search:** `"\bibliography{ortho_cas}"` / `"\newpage"` (line 346)
- **Evidence:** `p8.png` left column reaches **99.5%** height (ink 19.5%), while right column holds only **2 references** (`Yuksekmut` / `Yuksekgonul et al., 2023` and `Zhang et al., 2026`), ending at **15.3%** height (ink 3.2%). The hard `\newpage` before `\appendix` leaves ~85% of the right column empty (~43% of the whole page).
- **Concrete fix (`ortho_cas.tex`):** Balance the two columns of References with `\usepackage{balance}` (calling `\balance` just before `\bibliography{ortho_cas}` and `\nobalance` after `\newpage`), or insert `\newpage` before `Tan et al., 2024` / `\columnbreak` halfway through the bib output, so both columns end around ~57% height symmetrically. (If adding the recommended Figure 3 in the main text pushes ~12–15 references down, re-check column balance afterward.)

#### C-05 — Figure 1 (`pipeline.pdf`) omits headline numbers, units, and has minor spacing glitches
- **Severity:** `WARN` | **Priority:** `P1` | **Rule:** `FG.G1`, `FG.D1` | **Page:** 3 (`p3.png`), source `figures/make_figures.py`
- **Search:** `"Overview of \method. Two retrievers propose 50 images per query"`
- **Evidence:** Scanning Figure 1 + caption alone tells the reader the 3 stage names and which model is trained, but **does not convey the paper's core findings**: (a) no output arrow or final score (`→ top 10 / 96.54 mAP`), (b) no mention of *why* only SigLIP2 is trained (`+35.7 mAP` vs `−1.4 mAP` for the reranker), (c) no mention of the synthetic data count (`200k pairs`), (d) the arrow from input box to Stage 1 is unlabeled while arrows 2 and 3 say bare `"50"` without units (`"top 50"` or `"50 pairs"`), (e) the input box mixes `"text query"` and `"36,773 real images"` with no visual distinction and omits `"1,978 queries"`, and (f) stage titles contain double spaces (`"1  shortlist"`, `"2  rerank"`, `"3  assign"`).
- **Concrete fix (`make_figures.py` + `ortho_cas.tex`):** Replace double spaces with `"1. shortlist"` (or `1: shortlist`), label arrow 1 (`"1,978"` or leave clean with `"1,978 queries\n36,773 images"`), label arrows 2–3 `"top 50"`, add a concise right-side output arrow `"top 10\n96.54 mAP"`, and add the core contrast under boxes 1 and 2 (`"SigLIP2 trained (+35.7 mAP)"`, `"frozen (trained: −0.9 to −1.4)"`). Example box tweaks:
  ```python
  boxes = [
      (0, 14, "white", "black", "1,978 queries\n\n36,773\nreal images"),
      (17.5, 22.5, PURPLE, "white", "1. shortlist\n\nSigLIP2 (trained)\n+ Qwen3-VL-\nEmbedding-8B"),
      (43.5, 22.5, BLUE, "white", "2. rerank\n\nQwen3-VL-Reranker\n8B & 2B, plain +\nenlarged views"),
      (69.5, 22.5, ORANGE, "black", "3. assign\n\nimage prices, then\none-to-one matching\nover all queries"),
  ]
  # add output arrow (92 -> 99.5) with label "top 10\n96.54 mAP"
  # change arrow labels to "top 50" (two arrows: 40->43.5 and 66->69.5)
  ```
  Keep caption tight and mention `96.54 mAP` (and that SigLIP2 uses synthetic pairs while Qwen3-VL models stay frozen).

#### C-06 — Table 1 (`tab:ladder`) numeric columns have unequal widths
- **Severity:** `WARN` | **Priority:** `P1` | **Rule:** `FG.T2` | **Page:** 4 (`p4.png`)
- **Search:** `"\begin{tabular}{@{}lccccc@{}}"` (line 158)
- **Evidence:** Because `"One-frame Real val"` is a single-column header spanning only col 2 (`mAP`), LaTeX widens col 2 to roughly **2× the width** of cols 3–6 (`mAP`, `R@1`, `R@5`, `R@10`). On `p4.png`, there is a large empty gap on both sides of `"--"` and `"mAP"` in col 2, breaking visual rhythm across the numeric columns.
- **Concrete fix (`ortho_cas.tex`):** Define fixed-width centered column `x` (per `figure-guide`) and wrap the col 2 group header:
  ```latex
  \newcolumntype{x}[1]{>{\centering\arraybackslash}p{#1pt}}
  % ... inside table*:
  \begin{tabular}{@{}lx{46}x{36}x{36}x{36}x{36}@{}}
    \toprule
    & \shortstack{One-frame\\Real val} & \multicolumn{4}{c}{Test} \\
    \cmidrule(lr){2-2}\cmidrule(l){3-6}
    System & mAP & mAP & R@1 & R@5 & R@10 \\
  ```
  (Alternatively `\begin{tabular}{@{}l*{5}{x{40}}@{}}` with `\shortstack{1-frame\\Real val}`.)

#### C-07 — Side-by-side Tables 2 and 3 on page 4 are vertically misaligned
- **Severity:** `WARN` | **Priority:** `P1` | **Rule:** `FG.L6`, `LA.4` | **Page:** 4 (`p4.png`)
- **Search:** `"\label{tab:prior}"` and `"\label{tab:synthetic}"`
- **Evidence:** Both single-column floats sit side by side beneath `Table 1` on `p4.png`. `Table 2`'s caption is **4 lines**, while `Table 3`'s caption is **6 lines**. Consequently, `Table 3`'s `\toprule`, body rows, and `\bottomrule` sit noticeably lower than `Table 2`'s, leaving uneven vertical white gaps above the body text below left vs right columns (~0.35 in vs ~0.25 in).
- **Concrete fix (`ortho_cas.tex`):** Place `Table 2` and `Table 3` in one top-aligned `table*` using two `[t]` `minipage`s with matching-length captions (or `\vspace{0pt}` and concise `Table 3` caption trimmed from 6 to 4 lines, moving the raw-text encoder footnote into the text of Section 4.2), OR place `Table 2` at top of left col and push `Table 3` lower in right col with body text between `Table 1` and `Table 3` so they aren't aligned as a mismatched pair.

#### C-08 — Title wraps the single hyphenated word `"Collision-Aware"` onto its own line
- **Severity:** `WARN` | **Priority:** `P1` | **Rule:** `LA.1` | **Page:** 1 (`p1.png`)
- **Search:** `"ORTHO-CAS: Orthogonal Adaptation, Zero-Shot Reranking and Collision-Aware\\"`
- **Evidence:** On `p1.png`, line 1 before the forced `\\` overflows `\textwidth`, so LaTeX wraps `"Collision-Aware"` alone onto line 2, producing an awkward 3-line title with a single-word middle line above `"Assignment for Sim2Real Text-Based Person Anomaly Search"`.
- **Concrete fix (`ortho_cas.tex`):** Break before `"Collision-Aware"` for a balanced 2-line title:
  ```latex
  \icmltitle{ORTHO-CAS: Orthogonal Adaptation, Zero-Shot Reranking and\\
    Collision-Aware Assignment for Sim2Real Text-Based Person Anomaly Search}
  ```

#### C-09 — Eleven single-word / half-word last lines (widow lines) across the paper
- **Severity:** `WARN` | **Priority:** `P1` | **Rule:** `LA.1` | **Page:** 1–6, 9–10
- **Search:** Multiple (listed verbatim below)
- **Evidence:** Visually verified on rendered PNGs and confirmed via `pypdf` line extraction:
  1. `p1` (Intro para 3, right col): `"...answers at most one"` → `"query."`
  2. `p2` (Sec 2, Synthetic val bullet, left col): `"...queries as"` → `"Test."`
  3. `p3` (Sec 3.3 para 2, left col): `"...gives it up"` → `"first."`
  4. `p4` (`Table 2` caption, left col): `"...controlled com-"` → `"parison."`
  5. `p4` (`Table 3` caption, right col): `"...4.6 on Syn-"` → `"thetic val."`
  6. `p5` (Sec 4.6 para 1, right col): `"...are accept-"` → `"able."`
  7. `p6` (Sec 5 Limitations para 3, left col): `"...with one"` → `"seed."`
  8. `p6` (Sec 6 Related Work para 1, left col): `"...one matrix"` → `"product."`
  9. `p6` (Sec 6 Related Work para 3, right col): `"...our set-"` → `"ting forbids."`
  10. `p9` (App A, Reranker training, left col): `"...on one"` → `"H100."`
  11. `p10` (`Table 7` caption, left col): `"...of that"` → `"time."`
  *(Borderline 2-word tails also noted on `p1` `"test set."`, `p3` `"(Appendix D)."`, `p5` `"on Test."`, `p6` `"are combined."`.)*
- **Concrete fix (`ortho_cas.tex`):** Tighten 1–3 words per affected paragraph/caption (e.g., on `p5` `"if four mAP points are acceptable."` or `"if four fewer points are acceptable."`; on `p6` `"trained with one seed."`, `"in one matrix product."`, `"which our rules forbid."`; on `p4` Table 2 caption `"context, not a controlled comparison."`; on `p9` `"3.5 hours on an H100."`; on `p10` Table 7 caption `"against that baseline."`). Do NOT squeeze globally — fix after final prose edits.

#### C-10 — Two consecutive text-only pages (`p1` and `p2`); Figure 1 crosses ~0.6 page from its first reference
- **Severity:** `WARN` | **Priority:** `P2` | **Rule:** `FG.R2`, `FG.L2` | **Page:** 1–3 (`p1.png`, `p2.png`, `p3.png`)
- **Search:** `"\Cref{fig:pipeline} shows the three stages."`
- **Evidence:** Pages 1 and 2 contain zero figures or tables (`FG.R2`: avoid two consecutive visual-free pages). `fig:pipeline` is first referenced at the top of `p2` right column and actually appears at the top of `p3` (~0.5–0.6 page away across a page turn).
- **Concrete fix (`ortho_cas.tex`):** Move `\begin{figure*}[t] ... \label{fig:pipeline} \end{figure*}` earlier in the source (immediately after `\section{Introduction}` or inside Section 2) so it floats to the top of **page 2**. This eliminates the two consecutive text-only pages AND frames the pipeline right alongside the data/method introduction. (If Figure 3 is also added in Section 4, every content page from `p2` through `p6` will have a visual!)

#### C-11 — Table 7 (`tab:negative`) awkward wrap, missing CI note, `−0.00`, and mismatched width vs Table 8
- **Severity:** `WARN` | **Priority:** `P2` | **Rule:** `FG.T2`, `F.6` | **Page:** 10 (`p10.png`)
- **Search:** `"Crop around people as second view (2B) & +0.57 $[-0.61, +1.66]$"` / `"Listwise reranking of the top 5 (2B) & $-$0.50"` / `"Stricter instruction, COCO & $-$0.00 $[-0.62, +0.64]$"`
- **Evidence:** In `Table 7`, `p{0.55\columnwidth}` wraps `"(2B)"` alone onto a second line in row 2, while leaving slack width on the right. Row 3 (`−0.50`) omits the 95% CI with no explanation in the caption (`"with 95% intervals"`). Row 7 prints signed negative zero `"−0.00"`. Immediately below, `Table 8` (`tab:matching`) is narrower (~84% `\columnwidth` vs `Table 7`'s ~99%) and leaves row 4's `Difference` cell completely blank instead of `"---"` or `"ref."`.
- **Concrete fix (`ortho_cas.tex`):**
  - `Table 7`: Change column spec to `p{0.60\columnwidth}l@{}` (or shorten row 2 to `"People-crop second view (2B)"`), change `"$-$0.00"` to `"0.00"`, and add `"No CI was computed for listwise reranking."` to the caption (or mark `"---"` after `$-$0.50`).
  - `Table 8`: Widen numeric columns equally (`\begin{tabular}{@{}lx{28}x{28}x{82}@{}}`) and put `"---"` (or `"ref."`) in `Ours`'s `Difference` cell.

#### C-12 — Table 3 (`tab:synthetic`) `Change` column not decimal-aligned
- **Severity:** `WARN` | **Priority:** `P2` | **Rule:** `FG.T2`, `FG.G1` | **Page:** 4 (`p4.png`)
- **Search:** `"\begin{tabular}{@{}lccc@{}}"` (line 225)
- **Evidence:** Because `Change` uses centered `c` alignment, `+31.76` / `+35.71` sit wider than `+1.45` / `$-$1.41` / `$-$0.93`, causing minor horizontal jitter of the decimal points across rows. (Also, column-wise bolding does not apply here since encoder and reranker rows are on different baselines, so the opposite signs are slightly harder to scan than in a plot.)
- **Concrete fix (`ortho_cas.tex`):** Change `lccc` to `lrr r` (or fixed-width `x{44}` with right-aligned numbers inside `makebox` / `siunitx` `S` columns) so all decimal points align vertically. Pair with the recommended Figure 3 below for instant sign-flip scanning.

#### C-13 — Missing visual for the paper's central finding (synthetic training reversal across stages)
- **Severity:** `WARN` | **Priority:** `P2` | **Rule:** `FG.R1`, `FG.G1` | **Page:** 1–10
- **Search:** `"Controlled comparison of synthetic training at two stages of the same system."`
- **Evidence:** The paper contains only **two** figures (`pipeline.pdf` flowchart + `transfer.pdf` forest plot). Its headline empirical claim — that the *same synthetic data* give `+31.8`/`+35.7 mAP` to the weak dual encoder yet `−0.9` to `−1.4 mAP` on Test (despite `+1.5`/`+2.6` on Real val) to the strong 2B reranker — lives solely in `Table 3` text numbers. Adding one bar/slope figure diversifies visual types (`FG.R1`) and makes the paper's main thesis scannable in 2 seconds without reading prose (`FG.G1`).
- **Concrete fix:** See **Recommended Additional Figure** section below (100% existing `Table 3` data, zero dataset images).

#### C-14 — Table 4 (`tab:failures`) total width slightly narrower than caption; row 3 col 3 mixes meta-text with quotes
- **Severity:** `WARN` | **Priority:** `P2` | **Rule:** `FG.T2`, `FG.T` | **Page:** 6 (`p6.png`)
- **Search:** `"\begin{tabular}{@{}p{0.19\textwidth}p{0.37\textwidth}p{0.37\textwidth}@{}}"` (line 289)
- **Evidence:** `0.19 + 0.37 + 0.37 = 0.93\textwidth`, plus 4×`\tabcolsep` (`24 pt ≈ 0.049\textwidth`) totals `~0.979\textwidth` — visually `~10 pt` narrower than the `\textwidth` caption above it on `p6.png`. In row 3 col 3 (`"identical caption; the video occurs twice under different names"`), unitalicized meta-commentary looks superficially like a literal caption cell.
- **Concrete fix (`ortho_cas.tex`):** Adjust column widths to `p{0.18\textwidth}p{0.385\textwidth}p{0.385\textwidth}` (`0.95 + 0.049 = 0.999\textwidth`) and italicize meta-commentary in row 3: `\emph{(identical caption; duplicate video under a different name)}`.

---

### INFO

#### C-15 — Table 1 (`tab:ladder`) bolds `"ORTHO-CAS"` in the text label column
- **Severity:** `INFO` | **Priority:** `P2` | **Rule:** `FG.T3` | **Page:** 4 (`p4.png`)
- **Search:** `"+ enlarged view (8B and 2B) = \textbf{\method}"`
- **Evidence:** Strict `FG.T3` recommends bolding only the best value per numeric column, not labels. Keeping `\textbf{\method}` helps readers locate the proposed system quickly, so changing it is optional.
- **Concrete fix:** Keep as-is or drop `\textbf{}` around `\method` if enforcing strict `FG.T3` consistency with Table 2.

#### C-16 — Figure 1 (`pipeline.pdf`) scales up 1.285×, thickening strokes slightly
- **Severity:** `INFO` | **Priority:** `P2` | **Rule:** `FG.D4`, `FG.D6` | **Page:** 3 (`p3.png`)
- **Search:** `"\includegraphics[width=\textwidth]{figures/pipeline.pdf}"`
- **Evidence:** Native PDF size is `378.09 × 91.25 pt` (`5.251 × 1.267 in`), scaled **up** by `1.285×` to `\textwidth` (`6.75 in`). Font sizes scale favorably (`8.0 → 10.28 pt` in boxes, `7.5 → 9.64 pt` below boxes), matching/exceeding the `9 pt` caption. However, box borders and arrows thicken from `0.7 pt` to **`0.90 pt`**.
- **Concrete fix (`make_figures.py`):** Remove `bbox_inches="tight"` and tune `ax.set_position([0.005, 0.02, 0.99, 0.96])` at `figsize=(6.75, 1.55)` so `pipeline.pdf` embeds at **1.00×** with exact `8.5–9.5 pt` text and crisp `0.6 pt` borders/arrows.

#### C-17 — Optional readability polish on Figure 2 (`transfer.pdf`)
- **Severity:** `INFO` | **Priority:** `P2` | **Rule:** `FG.P2`, `FG.G1` | **Page:** 5 (`p5.png`)
- **Search:** `"fine-tuned 2B reranker, top 20"`
- **Evidence:** In addition to fixing the font scale (C-01), readers scanning for `"4 of the 6 change sign"` must visually pair each blue circle with its orange diamond across white space.
- **Concrete fix (`make_figures.py`):** Add very faint alternating horizontal row bands (`ax.axhspan(y-0.5, y+0.5, color="0.96", zorder=0)` for even rows) and optionally mark sign-flip rows with a small subtle right-margin marker (e.g., `×`) or sort by Real val delta.

#### C-18 — Prompt listed `p1.png` to `p9.png`, but compiled PDF has 10 pages
- **Severity:** `INFO` | **Priority:** `P2` | **Rule:** `AP.2` | **Page:** 10 (`p10.png`)
- **Search:** `p10.png` (scratchpad directory listing)
- **Evidence:** `ortho_cas.pdf` has **10 pages** (`p1.png`–`p10.png` all exist in the scratchpad directory). This review inspected all 10 pages; see **C-02** for fixing the sparse `p10`.
- **Concrete fix:** Re-render and verify page count after applying C-02 and C-04.

---

### PASS

#### C-19 — Vector PDF export, Arial font embedding, and clean academic style
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `FG.F1`, `FG.E1`, `FG.E2`, `FG.E3` | **Page:** 3, 5
- **Search:** `plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42`
- **Evidence:** `pypdf` confirms both `pipeline.pdf` and `transfer.pdf` are vector PDFs embedding `/GOFYPY+ArialMT` (`/Type0`). Zero serif fonts, zero shadows, zero ALL-CAPS labels, zero curved gray arrows, zero unnecessary bolding inside diagram boxes, sharp-cornered rectangles, tight whitespace cropping.
- **Concrete fix:** None.

#### C-20 — Deliberate accessible color palette, round ticks, and faint dashed grids
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `FG.P1`, `FG.P3`, `FG.P4` | **Page:** 3, 5
- **Search:** `PURPLE, BLUE, ORANGE = "#483e8c", "#1b76d2", "#dc8969"`
- **Evidence:** Exact Figure Guide recommended palette. Computed WCAG contrast ratios: purple/white **8.96:1**, blue/white **4.60:1**, orange/black **7.83:1** (avoiding low-contrast orange/white 2.68:1). Color-blind-safe blue vs orange (no red-green). `transfer.pdf` uses clean manual round x-ticks (`−2, 0, 2, 4`) and faint dashed gridlines (`color="0.8"`, `lw=0.4`).
- **Concrete fix:** None.

#### C-21 — Caption placement and sizing follow ICML 2026 venue rules
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `FG.CA2`, `FG.CA3` (venue override) | **Page:** 3–6, 9–10
- **Search:** `\captionsetup[table]{position=above}` / `\captionsetup[figure]{position=below}` (`icml2026.sty`)
- **Evidence:** All **8 table captions** are placed **above** their tables; both **figure captions** are placed **below** their figures; all render in ICML `small` (`9 pt` vs `10 pt` body, italic label). Core captions (`Table 1`, `Table 2`, `Table 3`, `Figure 2`) are detailed (3–6 lines).
- **Concrete fix:** None.

#### C-22 — Zero vertical lines and clean `booktabs` rules in all tables
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `FG.T1` | **Page:** 4, 6, 9–10
- **Search:** `\toprule` / `\midrule` / `\bottomrule`
- **Evidence:** All 8 tables (`Tables 1–8`) contain zero vertical lines and consistent `booktabs` horizontal rules with generous row spacing.
- **Concrete fix:** None.

#### C-23 — Accurate column-max bolding in Tables 1, 2, 5, and 8
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `FG.T3` | **Page:** 4, 9–10
- **Search:** `tab:ladder`, `tab:prior`, `tab:parts`, `tab:matching`
- **Evidence:** Verified programmatically against raw values: `Table 1` (`97.02`, `96.74`, `94.59`, `99.19`, tied `99.49`), `Table 2` (`99.30`, `98.74`), `Table 5` (`88.97`, `83.20`), and `Table 8` (`77.73`, `85.79`) all bold strictly the best numeric entry per column. (Only `Table 6` misses bolding — see **C-03**.)
- **Concrete fix:** None.

#### C-24 — Every figure and table is referenced; distances are mostly within half a page
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `FG.L2`, `FG.L3` | **Page:** 1–10
- **Search:** `fig:pipeline`, `fig:transfer`, `tab:ladder`, `tab:prior`, `tab:synthetic`, `tab:failures`, `tab:parts`, `tab:submissions`, `tab:negative`, `tab:matching`
- **Evidence:** **2/2 figures** and **8/8 tables** are referenced at least once via `\cref`/`\Cref`. `fig:transfer` (~1.5 in same col), `tab:parts` (adjacent col), `tab:submissions` (adjacent col), `tab:negative` (adjacent page top), `tab:matching` (immediately below), `tab:prior`/`tab:synthetic` (`p3` right → `p4`), and `tab:failures` (`p5` right → `p6` top) are all ≤0.5 page from first reference. Only `fig:pipeline` (~0.6 page across `p2→p3`) is slightly over (covered in **C-10**).
- **Concrete fix:** None.

#### C-25 — Soft blue citation and internal link color
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `C.10` | **Page:** 1–10
- **Search:** `\definecolor{citecolor}{HTML}{0071BC}`
- **Evidence:** `citecolor`, `linkcolor`, and `urlcolor` all use `#0071BC` (contrast **5.14:1** on white). Clean, calm, readable; no harsh red, pink, or green links.
- **Concrete fix:** None.

#### C-26 — No dataset images reproduced; Appendix header and prose compliance
- **Severity:** `PASS` | **Priority:** `P2` | **Rule:** `FG.C1`, `AP.5`, `AP.8` | **Page:** 6, 9–10
- **Search:** `\section*{\Large Appendix}`
- **Evidence:** Redistribution restriction respected (no dataset images reproduced). Appendix begins with `\section*{\Large Appendix}` ("Appendix", not "supplementary materials"), and every section (A–E) includes explanatory prose.
- **Concrete fix:** None.

---

## Recommended Additional Figure (Maximum One)

**Add: `figures/synthetic_effect.pdf` — "Change in mAP from Synthetic Training: Weak Encoder vs Strong Reranker" (single-column or full-width 2-panel landscape bar chart using ONLY data from Table 3)**

- **Why this one (and not a waterfall or Gram-Schmidt diagram):** The paper's #1 scientific claim is the *opposite* effect of the same synthetic training data on two stages of the same system (huge gain on the weak dual encoder vs consistent loss on Test for the strong 2B reranker, despite positive gains on Real val). Currently that thesis lives only in `Table 3` numbers. This chart makes the headline finding understandable in 2 seconds with zero body reading (`FG.G1`), diversifies the visual mix from *flowchart + forest plot* to *flowchart + bar chart + forest plot* (`FG.R1`), uses **zero** new experiments and **zero** dataset images.
- **Exact data (100% from `Table 3` / `tab:synthetic`):**
  - **SigLIP2 dual encoder (weak baseline: 26.1 Real val / 42.4 Test):** Real val `+31.76`, Test `+35.71`
  - **Qwen3-VL-Reranker-2B, top 20 (strong baseline: 76.6 / 91.0):** Real val `+1.45`, Test `−1.41`
  - **Qwen3-VL-Reranker-2B, top 20 + matching (Test only: 92.6):** Test `−1.06`
  - **Qwen3-VL-Reranker-2B, top 50 (78.3 Real val / 93.0 Test w/ matching):** Real val `+2.62`, Test `−0.93` *(label clearly: Real val without matching, Test with matching, matching Table 3)*
- **Recommended placement:** Top of `p4` right column (replacing or placed right above/below `Table 3`), or full-width companion above `Table 3` in Section 4.2. If single-column, put a **horizontal bar chart** (or **two-panel broken/shared view**):
  - **Panel (a) Dual encoder (SigLIP2):** huge positive bars (`+31.8` Real val blue, `+35.7` Test orange), y-axis `0, 20, 40`.
  - **Panel (b) Reranker (Qwen3-VL-Reranker-2B):** crisp divergent bars around `0` (`+1.5`, `+2.6` Real val blue **above 0** vs `−1.4`, `−1.1`, `−0.9` Test orange **below 0**), y-axis `−2, 0, 2, 4` — making the Real val → Test sign flip immediately unmistakable!
- **Ready-to-paste `matplotlib` function (1:1 `3.25 in` width, Arial, palette from `make_figures.py`):**
  ```python
  def synthetic_effect() -> None:
      """Fig. 3: Table 3 synthetic training delta (mAP) for weak encoder vs strong 2B reranker."""
      fig, (ax1, ax2) = plt.subplots(
          1, 2, figsize=(3.25, 1.95), gridspec_kw={"width_ratios": [1.0, 1.55], "wspace": 0.42}
      )
      fig.subplots_adjust(left=0.14, right=0.98, top=0.77, bottom=0.28)
      # Panel (a): Dual encoder (SigLIP2)
      ax1.bar([0, 1], [31.76, 35.71], width=0.62, color=[BLUE, ORANGE], edgecolor="black", lw=0.5)
      ax1.axhline(0, color="black", lw=0.7)
      ax1.set_xticks([0, 1], ["Real\nval", "Test"], fontsize=7.5)
      ax1.set_yticks([0, 20, 40])
      ax1.set_ylim(-4, 44)
      ax1.set_ylabel("change in mAP (points)", fontsize=8)
      ax1.set_title("SigLIP2 encoder", fontsize=8, pad=5)
      ax1.text(0, 33.0, "+31.8", ha="center", va="bottom", fontsize=7)
      ax1.text(1, 36.9, "+35.7", ha="center", va="bottom", fontsize=7)
      # Panel (b): Qwen3-VL-Reranker-2B
      xs = [0, 1, 2, 3, 4]
      vals = [1.45, 2.62, -1.41, -1.06, -0.93]
      cols = [BLUE, BLUE, ORANGE, ORANGE, ORANGE]
      labels = ["RV\ntop 20", "RV\ntop 50", "Test\ntop 20", "Test\n20+m", "Test\n50+m"]
      ax2.bar(xs, vals, width=0.64, color=cols, edgecolor="black", lw=0.5)
      ax2.axhline(0, color="black", lw=0.7)
      ax2.set_xticks(xs, labels, fontsize=6.8)
      ax2.set_yticks([-2, 0, 2, 4])
      ax2.set_ylim(-2.1, 3.6)
      ax2.set_title("2B reranker", fontsize=8, pad=5)
      for x, v in zip(xs, vals):
          ax2.text(x, v + (0.14 if v > 0 else -0.14), f"{v:+.1f}".replace("-", "\u2212"),
                   ha="center", va="bottom" if v > 0 else "top", fontsize=6.6)
      for ax in (ax1, ax2):
          ax.grid(axis="y", ls="--", lw=0.4, color="0.8")
          ax.set_axisbelow(True)
          ax.spines[["top", "right"]].set_visible(False)
          ax.tick_params(length=2, width=0.6)
      handles = [
          plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec="black", lw=0.5, label="Real val"),
          plt.Rectangle((0, 0), 1, 1, fc=ORANGE, ec="black", lw=0.5, label="Test"),
      ]
      fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
                 bbox_to_anchor=(0.56, 1.01), fontsize=7.5, handlelength=1.0, columnspacing=1.2)
      fig.savefig(OUT / "synthetic_effect.pdf", pad_inches=0.01)  # NO bbox_inches="tight"
      plt.close(fig)
  ```
  *(Note: Verify labels `20+m` / `50+m` are defined in the caption as `"with matching"`, and keep separate y-axes visually obvious with distinct titles and y-ticks so readers notice the 10× scale difference immediately.)*

---

## Per-Page Visual Audit (`p1.png`–`p10.png`)

| Page | Bottom Fill (L / R) | Floats | Visual Assessment |
|---|---|---|---|
| **p1** | 99.5% / 99.5% | None | Title wraps single word `"Collision-Aware"` (C-08); widow `"query."` (C-09); text-only page 1 of 2 (C-10). |
| **p2** | 99.5% / 99.5% | None | Clean equations (1)–(3); widow `"Test."` (C-09); text-only page 2 of 2 (C-10). |
| **p3** | 99.5% / 99.4% | **Fig 1** (`pipeline.pdf`) | Crisp vector diagram, readable 9.6–10.3 pt text, minor content/stroke nits (C-05, C-16); widow `"first."` (C-09). |
| **p4** | 99.5% / 99.5% | **Tab 1, Tab 2, Tab 3** | Unequal numeric col widths in Tab 1 (C-06); Tab 2 & Tab 3 vertically misaligned (C-07); Tab 3 `Change` alignment (C-12); caption widows (C-09). |
| **p5** | 99.5% / 97.2% | **Fig 2** (`transfer.pdf`) | **Fig 2 text too small at 6.34 pt** (C-01); widow `"able."` (C-09); otherwise crisp layout and short ref distance. |
| **p6** | 98.0% / 98.6% | **Tab 4** | Clean qualitative table; slightly narrow vs caption & row 3 meta-text (C-14); 3 widows (`"seed."`, `"product."`, `"ting forbids."`) (C-09). |
| **p7** | 99.5% / 99.5% | None | Team Contributions, LLM note, References; soft blue `#0071BC` links (C-25). Balanced. |
| **p8** | 99.5% / **15.3%** | None | **Lopsided References page**: only 2 entries in right col (~85% empty) due to `\newpage` (C-04). |
| **p9** | 99.0% / 99.5% | **Tab 5, Tab 6** | Clean Appendix header & prose; **Tab 6 missing column-max bolding** (C-03); widow `"H100."` (C-09); App E splits `"The dif-"` onto p10 (C-02). |
| **p10** | **52.3% / 0.0%** | **Tab 7, Tab 8** | **~74% blank trailing page** (C-02, C-18); Tab 7 `(2B)` wrap, `−0.00`, missing CI note, widow `"time."`, width mismatch vs Tab 8 (C-09, C-11). |
