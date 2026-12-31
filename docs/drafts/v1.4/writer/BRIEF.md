# Writing brief: main text of ORTHO-CAS

You are the **writer**. Another agent will check every fact and judge the prose. Two writers work independently from this brief; do not look at the other writer's file.

## Files
- `facts_main.tex`: the current main text (abstract to conclusion). Treat it as the source of facts, not as a model of style. The user finds its prose flat.
- `base.tex`: the full paper, with preamble and appendix, for context and labels.
- `../figures/*.pdf`: the six figures. Look at them before you write about them.
- `../ortho_cas.bib`: the citation keys.

Write only your own output file. Do not edit, move or delete anything else, and do not commit.

## Reader and register
A computer-vision reader who does not know this benchmark. Normal ICML/CVPR technical register: standard terms (InfoNCE, DoRA, KL, entropy, LoRA) need no explanation. An earlier version explained basics with analogies and a glossary, and the user rejected it as "too non technical and lengthy". Do not go back to that.

## What good looks like
- **Concise.** At most 4,300 words by `wc -w` on your file (now about 5,140, LaTeX included). Get there by cutting repetition, minor asides and details the appendix already holds, not by packing more into each sentence.
- **Flow.** Each paragraph makes one point, stated early. Each sentence picks up something from the one before it. Each section opens by connecting to what the reader has just learned.
- **"We" as the natural subject** for what the authors did, chose, found or believe ("We train only the retriever because ..."). Use it where it makes a sentence more direct, and not in sentence after sentence. Keep the system or the data as subject where the sentence is about them.
- **A story.** What was unclear, what we did, what surprised us, what it means. The two main findings: synthetic training helped the weak retriever and hurt the strong reranker on the test set; small validation gains did not transfer.
- Plain verbs, varied sentence length, specific claims. Avoid: em-dashes, semicolon chains, "not only ... but also", "notably", "crucially", "leverage", "delve", "underscore", rhetorical questions, invented metaphors, and a punchline at the end of each paragraph.

## Hard constraints on facts
- Do not invent, round, or alter any number, interval, citation, or claim. You may drop minor numbers. Do not strengthen a hedge: "a plausible explanation", "unproven", "does not appear to be broken" are deliberate.
- Do not drop any of these: the two main findings with their numbers; 96.54 as the headline and 96.74 as reported but not claimed, with the reason; the prices' unproven gain; the retriever gain on Test including the text-input change; the comparison being uncontrolled and our entries unranked; every item in Limitations (joint matching and the rules, the four decisions influenced by Test, the use of Test inputs, effects not isolated, single training run, resolution mismatch).
- Keep all four equations, all tables and their numbers, all six figures (`task`, `overview`, `matching`, `ladder`, `transfer`, `errors`), and all `\label`s, because the appendix refers to them. Captions may be tightened.
- Every citation key now in the text must still appear at least once.
- Names: only **Test**, **Synthetic val**, **Real val** (selection half, reported half, one-frame, holdout, paired) and method names. No code names, run ids or internal labels. The title and the macro `\method` stay.
- Use one term per concept throughout: retriever, reranker, shortlist, enlarged view, image prices, one-to-one matching, second look, statement check.

## Output
A LaTeX fragment that starts with `\begin{abstract}` and ends with the last paragraph of the conclusion, with the same section structure (headings may be reworded). It must compile when it replaces the same span in `base.tex`: test this in a temporary directory outside the repository with `tectonic` (copy the `.sty`, `.bst`, `.bib` and `figures/` there), and read your own text once from start to end before you finish.

Reply with the word count, the three changes you think matter most, and any fact in the source that you found unclear or inconsistent.
