# ucc error analysis (1,500 q, M2 top-50, base Qwen3-VL-Reranker-2B, 384 px)

## Pipeline

| method | mAP | R@1 | R@5 | R@10 |
|---|---|---|---|---|
| M2 | 58.93 | 43.47 | 79.4 | 87.0 |
| M3 K20 | 76.17 | 65.87 | 89.93 | 91.07 |
| M4 K20 | 79.5 | 72.0 | 89.87 | 91.07 |
| M3 K50 | 77.98 | 67.13 | 92.27 | 93.93 |
| M4 K50 | 81.66 | 73.8 | 92.2 | 94.13 |

## M2 GT rank (full gallery)

| R@K | 1 | 5 | 10 | 20 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|---|---|
| % | 43.5 | 79.4 | 87.0 | 91.6 | 95.4 | 97.5 | 98.7 | 99.3 |

M2 video-level recall (any frame of the GT video in top-K): K1 70.7, K5 85.3, K10 90.9, K20 94.1, K50 96.8
Frames per ucc video: {5: 1064} (videos: 1064)

## Rank-1 misses by type (% of all 1,500 queries)

**M2**: correct 43.5; top-1 = sibling frame of GT video 27.3; top-1 = other class 19.5; top-1 = other video, same class 5.1; GT outside top-K (Stage-1 miss) 3.2; GT outside top-K (Stage-1 miss), GT video in top-K 1.4
**M3 K50**: correct 67.1; top-1 = sibling frame of GT video 21.1; top-1 = other class 5.3; GT outside top-K (Stage-1 miss) 3.2; top-1 = other video, same class 1.9; GT outside top-K (Stage-1 miss), GT video in top-K 1.4
**M4 K20**: correct 72.0; top-1 = sibling frame of GT video 14.3; GT outside top-K (Stage-1 miss) 5.9; top-1 = other class 4.7; GT outside top-K (Stage-1 miss), GT video in top-K 2.5; top-1 = other video, same class 0.7
**M4 K50**: correct 73.8; top-1 = sibling frame of GT video 14.2; top-1 = other class 6.5; GT outside top-K (Stage-1 miss) 3.2; GT outside top-K (Stage-1 miss), GT video in top-K 1.4; top-1 = other video, same class 0.9

## M4 K50 detail

Sibling errors: 213; GT rank among them: {2: 120, 3: 53, 4: 27, 5: 7, 6: 6} (6 = >5)
Word Jaccard(query caption, top-1's own caption) mean 0.465 (self = 1.0); random sibling-pair baseline below
Word Jaccard between two frames' own captions of the same video (400 videos): mean 0.402
M4 K50 misses with GT in top-50: 324; of these M2 had GT at rank 1: 60
M4 K50 fixed 515 queries that M2 had wrong at rank 1
Reranker logit(top-1) - logit(GT) on those misses: <0: 40%, <0.25: 78%, <0.5: 90%, <1: 99%, <2: 100%; median 0.05

## Sibling-frame structure: ucc vs PAB2026 gallery (16x16 gray thumbnails, nearest-neighbour cosine)

| set | images | NN > 0.80 | NN > 0.90 | NN > 0.95 | NN > 0.98 | median NN |
|---|---|---|---|---|---|---|
| ucc | 5,320 | 94.0% | 84.7% | 72.0% | 52.5% | 0.982 |
| PAB2026 gallery | 36,773 | 30.7% | 7.7% | 1.6% | 0.4% | 0.739 |

ucc: the nearest neighbour is a frame of the same video for 90.8% of images (95.9% when NN > 0.9). PAB2026 components at NN > 0.95: 36,201 singletons, 149 pairs, 50 groups of 3-14.
Reading: the largest ucc error type (sibling frame at rank 1) hardly exists in PAB2026, so ucc over-weights it as a dev set.

Scripts (scratchpad, not in the repo): ucc_err/analyze.py (cache: base L4 384 px, ":full" lines win over the older top-20 lines), ucc_err/neardup.py.
