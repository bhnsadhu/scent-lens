## What was measured

The original study used **185 photos of 55 bottles**, split by bottle.

- Development used 101 photos of 27 bottles to choose settings.
- The first version was tested once on 84 photos of 28 other bottles. Seven of those bottles were missing from the catalog.
- A separate check used 42 openly licensed web photos of 32 fragrances outside the training and development sets. All 32 were in the catalog.

Every search is against the full catalog of 24,642 fragrances. Percentages carry wide uncertainty at these sample sizes, and the brackets are 95% intervals.

### Version 1 (preregistered, test scored once)

| | Top 1 | Top 5 |
|---|---|---|
| Frozen SigLIP 2 | 30.3 | 42.4 |
| Fine tuned SigLIP 2 + bottle crop | **66.7** [54.8, 78.2] | 75.8 |

### Version 2 with macOS Vision

| | Top 1 | Top 5 | Answered | Correct when answered |
|---|---|---|---|---|
| Test (bottles already seen once, so optimistic) | 71.2 | 80.3 | 35.7% | 93.3% (28 of 30) |
| Web (fresh) | 76.2 [56.6, 94.3] | 90.5 | 33.3% | 100% (14 of 14) |

### Exported scanner with RapidOCR

| | Top 1 | Top 3 | Answered | Correct when answered |
|---|---|---|---|---|
| Development | 61.7 | 70.4 | 24.8% | 25 of 25 |
| Test | 71.2 | 74.2 | 28.6% | 22 of 24 |
| Web | 73.8 | 85.7 | 42.9% | 18 of 18 |

Both mistakes involved products missing from the catalog. The scanner mistook Glossier You Fleur for Glossier You, and Good Girl for Good Girl Légère.

### Limits

- The demo only knows catalog fragrances.
- The scanner works best with a readable front label. It rarely gives an answer from the side or back, or when a hand covers the bottle.
- It handles one bottle per photo.
- Median scan time was 2.45 seconds on the test CPU. The first scan also loads the model.
