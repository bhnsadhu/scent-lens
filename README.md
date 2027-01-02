# ScentLens

**Take a photo of a perfume bottle. ScentLens checks the shape and label against 24,642 fragrances and tells you when it’s unsure.**

**[Watch two scans at scentlens.bhanusadhu.com](https://scentlens.bhanusadhu.com/)** · Live uploads are paused. [See the test results](#results).

<a href="https://scentlens.bhanusadhu.com/"><img src="docs/demo.gif" width="540" alt="The scanner identifies Spicebomb Extrême, then declines to name a second bottle because the words on its label disagree with the nearest match."></a>

## The problem

Someone sends you a photo of a fragrance they like. You recognize the bottle but can’t read the small print. Searching by brand brings back a dozen bottles with the same silhouette. Which one is it?

**The goal is to get the exact variant right and ask for a better photo when a close match could mislead someone.** On [84 test photos](results/recognizer_rapidocr.md), the current scanner gave 24 answers and got 22 right. Both mistakes involved variants missing from the catalog.

## How it works

1. **Frame one bottle.** Upload a photo, paste it or use the camera. A front view gives the label reader its best chance.
2. **Check the crop.** A pink box shows what the detector found. If it misses the bottle, try a closer shot.
3. **Read the verdict.** A match shows the brand, fragrance and scent notes. If the evidence is weak, the scanner explains why and suggests a retake.
4. **Compare alternatives.** The three closest products appear alongside the words the scanner could read. They remain visible even when the scanner says “Not sure.”

## Product decisions

| Decision | Trade-off |
| --- | --- |
| Search the full catalog | Similar bottles compete for first place. A smaller list would inflate accuracy and leave more products out. |
| Require the exact variant | A sibling fragrance counts as a miss, even when the bottle and brand look right. That matters when someone wants to buy the specific scent. |
| Check the label before answering | Reflections can spoil a good visual match, but a readable label can catch a wrong guess. |
| Show alternatives after an uncertain scan | The user gets a starting point for comparison. A separate heading makes clear that these are suggestions. |
| Load the model on the first scan | Visitors can read the results without starting inference. The first scan takes longer on a cold server. |

## Architecture

```mermaid
flowchart TD
    UI["Gradio photo upload"] --> Runtime["Shared recognition runtime"]
    API["Gradio /identify"] --> Runtime
    Runtime --> Crop["Clean photo and crop with OWLv2"]
    Crop --> Views["Three orientations"]
    Views --> Image["Fine-tuned SigLIP 2"]
    Views --> Label["RapidOCR"]
    Gallery["Catalog embeddings"] --> Search["Best image score per product"]
    Image --> Search
    Names["Product names and brands"] --> Text["Label match"]
    Label --> Text
    Text --> Rank["Combine scores and rank products"]
    Search --> Rank
    Rank --> Decide["Check label agreement and confidence"]
    Decide --> Output["Match or Not sure, plus three candidates"]
```

[Gradio](app/app.py) and the [recognizer](src/scent_lens/recognize.py) run in one Python process. The [runtime](src/scent_lens/runtime.py) serializes inference and caches up to eight results for ten minutes using a digest of the cleaned pixels. The cache stores result metadata only. Vercel serves the [recorded demo](deploy/domain) independently.

## Hard problems

**A phone photo includes a lot of desk.** On matched phone photos, frozen SigLIP 2 ranked the right fragrance first only **10.4%** of the time. [Fine-tuning](scripts/finetune.py) raised that to **31.2%**. [Cropping](src/scent_lens/crop.py) before retrieval raised it to **56.2%**. If detection fails, the scanner uses the full frame. [Comparison by condition](results/test_results.md)

**Bottles in one line can look identical.** The scanner [matches words](src/scent_lens/ocr.py) against brands and product names across three orientations. In the [macOS Vision experiments](results/v2_results.md), adding label scores raised first-choice accuracy on fresh web photos from **57.1% to 76.2%**. On its own, that change failed the development rule for deciding when to answer.

**The top candidate can be wrong even with a strong score.** A [decision rule](src/scent_lens/recognize.py) checks how much of the label the leading product explains. In the same experiments, combining label scores with this guard cut false answers on missing products from **5 to 2**. The share of test photos receiving an answer also fell from **51.2% to 35.7%**.

## Results

### The current scanner

The [exported model with RapidOCR](results/recognizer_rapidocr.md) uses the [settings](results/calibrator_v2.json) selected with macOS Vision. First-choice accuracy measures ranking on photos with a catalog match. The last two columns count all photos, including products missing from the catalog.

| Photo set | First choice correct | Answered | Correct answers |
| --- | ---: | ---: | ---: |
| Development | 61.7% | 25 of 101 | 25 of 25 |
| Reused test set | 71.2% | 24 of 84 | 22 of 24 |
| Fresh web photos | 73.8% | 18 of 42 | 18 of 18 |

The test bottles were already familiar when work on version 2 began, so its test results may be optimistic. The [web photos](results/web_sources.csv) covered 32 new fragrances, mostly in product shots. All were in the catalog. They tell us little about how often the scanner would name a missing product.

Median recognition time on CPU was **2.45 seconds**. The 90th percentile was **3.12 seconds**. Model startup adds time to the first request.

### The original held-out study

The [study plan](docs/experiments/preregistration.md) split photos by bottle. Fine-tuning excluded every test product, a conservative check on how the model handles unseen fragrances. The test included 66 photos of 21 catalog products plus 18 photos of seven missing products.

[Ranking results](results/test_results.md) below cover the 66 matched photos. Intervals show 95% uncertainty from 2,000 bootstrap samples drawn by bottle.

| Method | First choice correct | In first five | First choice on phone photos |
| --- | --- | --- | --- |
| Frozen SigLIP 2 | 30.3% [20.0, 43.3] | 42.4% [32.0, 55.7] | 10.4% |
| Fine-tuned SigLIP 2 | 48.5% [37.1, 61.4] | 60.6% [46.6, 74.0] | 31.2% |
| Fine-tuned with bottle crop | **66.7%** [54.8, 78.2] | **75.8%** [67.5, 84.9] | **56.2%** |

<img src="results/test_gallery_size.png" width="440" alt="First-choice accuracy falls from 89.1% with 150 products to 66.7% across the full catalog."> <img src="results/test_risk_coverage.png" width="440" alt="Risk of a wrong answer as the scanner gives answers on a larger share of photos.">

| Original hypothesis | Outcome |
| --- | --- |
| H1 · Frozen image retrieval beats text prompts | Inconclusive. The interval for the lead included zero. |
| H2 · Phone accuracy trails simulated photos by over 15 points | Supported. Frozen SigLIP 2 scored 10.4% on phones and 87.2% on simulated inputs. |
| H3 · Photo conditions follow a predictable difficulty order | Untested. The phone set lacked glare and dim light. |
| H4 · A larger gallery makes matching harder | Supported. Going from 150 products to the full catalog cost 22.4 points. |
| H5 · Fine-tuning gains at least five points | Supported. The gain before cropping was 18.2 points. |
| H6 · At least 85% of answers are right at 25% or higher coverage | Missed. The system answered 56.0% of photos at 83.0% accuracy. |
| H7 · Missing products trigger more rejections | Supported in an exploratory check. The gap was 35.9 points. |

The [catalog](docs/data_notes.md) comes from [doevent/perfume](https://huggingface.co/datasets/doevent/perfume). The rights to the underlying images are unverified. The export contains embeddings and product metadata. The repository excludes catalog photos, original phone files and model weights.

Related work on matching retail photos to catalog images includes Anyi Zhang, Joy Mazumder and Kiril Lomakin’s [Bridging the Catalog-to-Real Gap: Scalable Product Recognition via Multi-Stage Contrastive Learning](https://arxiv.org/abs/2607.09888).

## How it was built

1. **Clean the gallery.** Removing stock images shared across products helped keep one picture from representing several scents. The [cleaning pass](scripts/clean_catalog.py) retained 25,748 images of 24,642 products.
2. **Establish baselines.** Comparing CLIP, DINOv2 and SigLIP 2 on simulated photos suggested a much easier task than the [phone study](docs/photo_protocol.md) revealed.
3. **Freeze the first study.** Development data determined the model and confidence threshold before the [locked evaluation](results/test_lock.json).
4. **Read the label.** Rotated views and text matching improved the development ranking. Unseen web photos provided a separate check.
5. **Ship the scanner.** The [export process](scripts/export_model.py) merged the learned adapters into the base model. The interface and [API](docs/integration.md) share one recognizer.

## Tech stack

| Layer | Technology |
| --- | --- |
| Interface and API | Gradio, Python |
| Detection and retrieval | OWLv2, SigLIP 2, PyTorch, Transformers, NumPy |
| Label reading and matching | RapidOCR, RapidFuzz, optional macOS Vision |
| Evaluation | pandas, scikit-learn, Matplotlib, pytest |
| Hosting | Vercel Hobby for the recording, Modal CPU for optional live inference |

## Run locally

Python 3.11 is enough to run the lightweight checks. The [tests](tests) cover ranking, held-out bottle isolation, contradictory labels, cache expiry and concurrent requests. All **72 tests** passed locally, including two model checks that [CI](.github/workflows/ci.yml) skips.

```bash
# Set up the test environment from the repository root
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt

# Check code and run 70 tests without model downloads
python -m ruff check .
HF_HUB_OFFLINE=1 python -m pytest -q -m "not torch"

# Preview the recorded demo without any model files
python -m http.server 8000 --bind 127.0.0.1 --directory deploy/domain
# Open http://127.0.0.1:8000/paused.html and stop the server with Ctrl+C

# Optional scanner setup with an existing model export
grep -v '^ocrmac==' requirements.txt > .venv/scanner.txt
python -m pip install -r .venv/scanner.txt
SCENTLENS_EXPORT=artifacts/export SCENTLENS_READER=rapidocr python app/app.py
```

The scanner needs [an export](scripts/export_model.py) containing the model, gallery, settings and metadata. Rebuilding it requires training artifacts outside this repository. OWLv2 downloads on first use. `SCENTLENS_SAMPLES` optionally points to a directory of JPEG examples.

Pushes to `main` update the static page. [GitHub Actions](.github/workflows/deploy.yml) deploys scanner changes separately. The free inference host is currently paused.

## Project structure

```text
app/              Gradio interface, API and results tab
src/scent_lens/   Detection, retrieval, calibration and runtime
scripts/          Data preparation, training, evaluation and export
tests/            Fixture tests and model checks
results/          Measurements, split manifests and charts
docs/             Study design, decisions and API examples
deploy/           Static website and optional inference service
```

## What’s next

- **Missing variants.** Collect fresh phone photos of similar bottles where one variant is absent. Count confident mistakes separately from uncertain scans.
- **Difficult lighting.** Repeat the same shots in glare and dim light to test the unmeasured condition hypothesis.
- **Retakes.** Measure whether the on-screen guidance helps someone get a correct answer on a second attempt. The existing study measured individual photos only.
