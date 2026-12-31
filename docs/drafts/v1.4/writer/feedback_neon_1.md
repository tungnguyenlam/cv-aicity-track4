# Judge's feedback on neon.tex, round 1

Your version was chosen over the other writer's: the story is clear and the structure works. Two things need another pass, the prose rhythm and the facts below. Edit `neon.tex` in place. All rules in `BRIEF.md` still hold, except the word limit, which rises to **4,700**. The earlier limit pushed you to compress too much.

## A. Prose: loosen it
The user wants text that flows, with "we" helping. Many sentences now pack a second claim into a tail or a noun stack, so the reader has to unpack them. Go through every paragraph and:
1. **Split tails into sentences with a connection** (so, because, but, this means). Examples: "leaving their benefit unproven", "penalizing confident queries more steeply for leaving their top choice", "sending half the gallery to the reranker as at most about 70 visual tokens", "pushing action cues into $\tilde{c}$", "though introducing them alongside the counterfactual loss couples both effects" (say: we introduced them together with the counterfactual loss, so we cannot separate the two effects).
2. **Use "yet" at most 4 times in the paper.** It is now a tic. Vary with "but", "however", or two sentences.
3. **Give each step a reason in the authors' voice where one exists**: "We therefore ...", "We keep ... because ...", "To check this, we ...". Do not open consecutive sentences with "We".
4. Once defined, one-to-one matching may be shortened to "matching". The full name in every sentence is heavy.
5. Rewrite the ones that read worst: the abstract sentence "Synthetic training lifts ... and improves ..., yet costs ..." (make it two sentences); "We contribute:" (use "Our contributions are:"); the opening of Section 3; the whole "Training loss" paragraph; the first paragraph of 3.1; the heading "Effects not isolated, single runs, and resolution mismatch" (use "Some effects are not isolated").

## B. Facts that drifted (compare with facts_main.tex)
1. Intro: "Released vision-language models handle real images well zero-shot" is false for SigLIP2 (42.37 on Test). Source: they work on real images as released, but are not adapted to the task.
2. Intro: Denteh et al. train an *embedding model*, not "a retriever".
3. "Small effects (<3 points) do not [transfer]" and the contribution "fail to predict" overclaim, and the paragraph itself then lists small gains that held. Say that small effects are less reliable / unreliable. The bare "<" also typesets wrongly outside math mode. In the abstract, "failed on small ones" becomes "but not the small ones".
4. "Real val predicts large gains reliably": we have three cases. Say "correctly".
5. Phamduy et al.: "likely aided by" is too strong. These two parts "could explain" the gap. We tested *a version of each*, not their actual components.
6. "the holdout gain survived after we rewrote 80%": there was no before/after comparison. The holdout gain was *measured on* captions of which 80% had already been rewritten.
7. "our trained retriever matches other trained single retrievers": it is *in the range of* them (81.7 is higher than 78.08).
8. "why Stage 3 helps so consistently": not shown. Drop "so consistently".
9. Section 3 opening: small gallery images were not "described above". Do not claim it.
10. "Default preprocessing": it is *our standard* preprocessing.
11. Eq. (3): say why images outside the top 10 get zero (it is the mean of $z$).
12. Validation data: restore that reranking and matching use the 1,500 queries from 300 videos, that one-frame Real val uses these 1,500 queries against 1,064 images, and that the holdout has *one query from each* of the 764 remaining videos and serves *only* as a final check.
13. Matching: "the harder one takes the remaining match" should say that the easy query takes its own image and so leaves the correct one for the other query.
14. Fig. 6 caption and text: in (b) and (c) "the query does not separate the two images". Some of these errors cannot be avoided; do not call all further cases ambiguous.
15. "We fixed every setting on Real val" applies to the settings *of the matching* only.
16. Restore that DoRA is a variant of low-rank adaptation, so that the LoRA citation makes sense.
17. Second look: spell out "the likelihood of the query text given the image under Qwen3-VL-8B-Instruct".

Compile again in a temporary directory outside the repository, then read the text aloud-style from start to end and fix what still stumbles. Reply with the word count, any point above you disagree with and why, and nothing else.
