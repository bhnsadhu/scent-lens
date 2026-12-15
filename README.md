# ScentLens

**Identify a fragrance from its bottle photo, or return unconfirmed candidates when the evidence is weak.**

**[Try it → scentlens.bhanusadhu.com](https://scentlens.bhanusadhu.com)** · Live on a free CPU host; the first scan after an idle period takes about 20 seconds while the models load.

![Recorded ScentLens demo: a Spicebomb bottle is identified, then a bottle outside the catalog receives a Not sure result.](docs/demo.gif)

If the free allowance runs out again, the domain switches back to a status page with this recording. [Current status](docs/progress.md).

## The problem

Fragrance bottles often share a silhouette across several editions, and a phone photo looks very different from a clean catalog image.
A recognizer must also handle bottles it has never seen: a plausible nearest match can still be the wrong product.
ScentLens studies that gap and exposes the resulting recognizer to [Accord](https://accord.bhanusadhu.com).

**The goal: name the exact catalog product when evidence supports it, while making uncertainty usable.**

## How it works

When inference is available:

1. **Submit one bottle.** Upload a photo or choose an approved sample. The image is oriented, stripped of metadata and resized before recognition.
2. **Find the bottle.** OWLv2 proposes a crop so background objects contribute less to the embedding.
3. **Compare appearance and label.** A fine-tuned SigLIP 2 model searches **24,642 catalog products**; OCR adds evidence from the words on the bottle.
4. **Answer or abstain.** The decision combines calibrated visual evidence with label rules. A rejected answer still returns the closest candidates, clearly marked as suggestions.
5. **Inspect the evidence.** The demo shows the detected region, text read, match scores and timings. The API returns the same decision with stable product IDs.

The earlier preregistered experiment shows why the full catalog matters: a small candidate set makes recognition much easier.

![Preregistered retrieval experiment: top-one and top-five accuracy decrease as the gallery grows from 150 products to the full catalog; the tuned cropped system outperforms the frozen baseline.](results/test_gallery_size.png)

## Product decisions

| Decision | Trade-off |
| --- | --- |
| Search the full catalog | A realistic candidate space is harder than a handpicked list. Missing fragrances can still resemble a catalog sibling. |
| Return an explicit Not sure state | Coverage falls, but applications can present alternatives without converting every nearest neighbour into a confirmed identity. |
| Combine visual retrieval with OCR | Labels distinguish similar packaging; unreadable labels, rear views and OCR mistakes remain difficult. |
| Keep research and demo results separate | The preregistered test is locked. Later improvements are reported as post-test development, with a separate fresh web set rather than a new claim of untouched test performance. |
| Export a reusable recognizer | Accord can use a structured result instead of interpreting UI text. Model assets and approved samples remain outside the source repository. |
| Use a free CPU deployment | It avoids a required paid API, but cold starts and exhausted quota affect availability. The runtime now loads on demand and reuses recent results to reduce avoidable work. |

## Architecture

```mermaid
flowchart TD
  subgraph runtime[Request runtime]
    direction LR
    Input["Clean photo pixels"] --> Cache["Recent result lookup"]
  end
  subgraph recognition[Recognition]
    direction LR
    Crop["Bottle crop"] --> Embed["Image embeddings"] --> OCR["Label text"] --> Rank["Combined scores"]
  end
  subgraph decision[Decision]
    direction LR
    Evidence["Calibration and label rules"] --> Result["Answer or unconfirmed matches"]
  end
  subgraph response[Response]
    direction LR
    JSON["Structured result"] --> Apps["Demo and calling apps"]
  end
  runtime -->|"New photo"| recognition
  recognition --> decision
  decision --> response
  runtime -->|"Cached result"| response
```

Inference runs in Python against exported model weights, catalog embeddings and text metadata.
The Gradio UI and API share a lazy runtime; a cache hit returns the previous decision without running inference again.
The [integration guide](docs/integration.md) documents the schema and [recognize.py](src/scent_lens/recognize.py) implements the decision path.

## Hard problems

**Moving from catalog pictures to ordinary photos.** In the preregistered test, frozen SigLIP 2 image retrieval reached **30.3% top-one accuracy** on matched-product photos.
Fine-tuning raised it to **48.5%**, and adding the bottle crop raised it to **66.7%**.
Training excluded products from the bottle list; development choices and the final test were separated by bottle. [Training code](src/scent_lens/finetune.py) and [locked test results](results/test_results.md).

**Knowing when a convincing match is wrong.** The original abstention target was not met: selective accuracy was **83.0%** at **56.0% coverage**, below the preregistered **85% accuracy** target.
The later recognizer added rotations, OCR and a label-disagreement guard. Its RapidOCR export answered **24 of 84** previously seen test photos, with **22 correct**.
That comparison is descriptive, not a fresh held-out improvement claim. Both wrong answers were absent fragrances mapped to similar catalog products. [Decision rules](src/scent_lens/recognize.py).

**Keeping deployment work proportional to use.** Opening the demo previously constructed the full recognizer, and the container could remain idle for **300 seconds**.
The [runtime](src/scent_lens/runtime.py) now initializes on the first scan, serializes concurrent calls and reuses up to **8 results** for identical cleaned pixels for **10 minutes**. The configured idle window is **30 seconds**.
It retains digests and result metadata, not photo pixels. A repeated development-image check reused the same decision with only one inference call; cloud cost savings have not yet been measured.

## Results

The two evaluation stages answer different questions.

| Preregistered retrieval test | Top one | Top five |
| --- | ---: | ---: |
| Frozen SigLIP 2 image retrieval | **30.3%** | **42.4%** |
| Fine-tuned retrieval without crop | **48.5%** | **60.6%** |
| Fine-tuned retrieval with crop | **66.7%** | **75.8%** |

These results use **66 matched-product photos of 21 bottles** within a test pool of **84 photos of 28 bottles**.
For the final cropped system, the bottle-bootstrap 95% interval for top-one accuracy is **54.8% to 78.2%**. The small sample leaves substantial uncertainty.
[All methods, conditions and hypothesis outcomes](results/test_results.md).

| Exported RapidOCR recognizer | Photos | Answered | Correct among answers |
| --- | ---: | ---: | ---: |
| Development pool | **101** | **25** | **25 of 25** |
| Previously seen test pool | **84** | **24** | **22 of 24** |
| Fresh web set | **42** | **18** | **18 of 18** |

The web set gives a separate check on new images, but contains no absent-product examples and is not a study of casual phone uploads.
The demo's **28.6% coverage** on the previously seen test pool matters as much as its **22 of 24** correct answers. [Exported recognizer report](results/recognizer_rapidocr.md).

**70 unit tests pass**, with **2 torch-marked tests deselected** in the lightweight run; lint also passes.
Tests cover normalization, bottle-group splits, test locking, calibration logic, OCR matching, abstention and the runtime's concurrency, expiry, failure recovery and cache isolation.
The latest runtime passed CI and deployment, and a hosted scan on December 15, 2026 returned a result in 22.6 seconds from a cold start (3.2 seconds of recognition). [Verification details](docs/progress.md).

No production-user recognition rate, cloud availability target or measured savings from the new lifecycle settings is established.
No held-out accuracy evaluation was rerun for the runtime changes.

## How it was built

1. **Audit and clean the catalog.** Product records and images were filtered, normalized and grouped into a gallery of 24,642 products; image-rights limits were recorded separately from the dataset's license tag.
2. **Establish baselines.** Frozen image and text encoders were compared, and synthetic distortions exposed the gap between catalog-derived queries and real photos.
3. **Separate development from testing.** Bottle-level splits, a preregistration and a one-time evaluation lock were committed before the final test.
4. **Tune retrieval and measure rejection.** Contrastive fine-tuning, a bottle crop and calibrated abstention improved retrieval, while the test refuted the original selective-accuracy target.
5. **Build the exported recognizer.** Rotation handling and label evidence led to a portable RapidOCR version, a fresh web-image check, the demo and Accord's API integration.
6. **Reduce unnecessary serving work.** On-demand loading, bounded result reuse and a shorter idle window address the free hosting constraint without changing the model or its accuracy claims.

## Tech stack

| Layer | Technology |
| --- | --- |
| Image retrieval | PyTorch, Transformers, SigLIP 2, merged fine-tuned weights and projection head |
| Detection and text | OWLv2; RapidOCR on deployed hosts, macOS Vision in development experiments |
| Matching and confidence | NumPy gallery search, RapidFuzz text matching, scikit-learn calibration |
| Data preparation | pandas, Pillow, HEIF decoding, metadata stripping |
| Demo and integration | Gradio, structured Python results, stable catalog IDs |
| Tests and reproducibility | pytest, Ruff, pinned dependencies, bottle-level manifests and a frozen test lock |
| Hosting | Modal CPU under a free allowance; Vercel custom-domain status page while inference is unavailable |

## Run it locally

```bash
# Python 3.11: create an environment for the lightweight, offline logic checks.
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt
ruff check .
HF_HUB_OFFLINE=1 pytest -q -m "not torch"

# Optional full environment on macOS, including the Vision OCR dependency.
python -m pip install -r requirements.txt

# With the trained checkpoint and gallery artifacts already generated:
python scripts/export_model.py

# With artifacts/export present and OWLv2 weights accessible or cached:
SCENTLENS_READER=rapidocr python app/app.py
```

A fresh clone can run the lightweight tests, but it does not contain trained weights, catalog files or private photos. The [research plan](docs/PLAN.md), [decisions](docs/decisions.md) and [export script](scripts/export_model.py) describe the required artifacts. The [bundle builder](scripts/build_space.py) defines the cross-platform serving dependencies without the macOS-only OCR package.

`SCENTLENS_EXPORT`, `SCENTLENS_SAMPLES` and `SCENTLENS_READER` select local assets and the reader. Qualifying pushes to `main` run the [Modal deployment workflow](.github/workflows/deploy.yml); deployment success cannot reactivate a disabled hosting workspace. [deploy/domain](deploy/domain/README.md) explains how to pause and resume the public domain.

## Project structure

```text
src/scent_lens/         Retrieval, OCR, calibration and recognition runtime
scripts/               Data preparation, training, evaluation and export
app/                   Gradio interface, API and measured-results page
tests/                Logic, split isolation, locking and runtime tests
results/               Committed measurements, manifests and plots
docs/                 Research plan, provenance, decisions and API contract
deploy/               Modal app, branding and custom-domain fallback
data/                 Local catalog and photos, ignored by git
artifacts/            Local checkpoints, embeddings and export, ignored by git
```

## What's next

- **Hosting:** free quota currently prevents live scans. Verify an identification request before restoring the custom domain's live routing when execution becomes available again.
- **Unknown products:** Glossier You Fleur and Good Girl were incorrectly mapped to catalog siblings in the exported recognizer check. Missing editions remain a specific open-set failure.
- **Uncertainty:** a clear-label rule can return confidence 1.0; this is not a guarantee. Match scores rank candidates and are not probabilities.
- **Evaluation scope:** rear views, occlusion and unreadable labels are difficult. The original condition-order hypothesis was not tested because glare and dim-phone groups were missing.
- **Next experiment:** collect an independently held-out set with absent flankers and difficult label views before changing answer thresholds or claiming better accuracy.
- **Data boundaries:** the source dataset carries an MIT tag, but underlying catalog-image rights are unverified. Catalog images are not published here; the existing demo recording uses specifically approved sample photos.

[Data notes](docs/data_notes.md) · [Preregistered test](results/test_results.md) · [Exported recognizer](results/recognizer_rapidocr.md) · [API guide](docs/integration.md)
