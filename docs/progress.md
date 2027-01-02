# ScentLens progress

Read docs/PLAN.md and this file before doing anything at every resume.

## January 1, 2027 · Recorded demo

- The domain serves two recorded scans while the Modal workspace is disabled. The public page, scanner, GIF and social card describe ScentLens and link to its evaluation.
- The local app identified Spicebomb Extrême with confidence 0.83 and declined the second sample because the label disagreed. All 72 tests passed locally, including the two model checks. The locked evaluation and model export are unchanged.
- The static page passed playback and keyboard checks. The GitHub deployment job completed, but the inference endpoint still returned HTTP 404.

## December 15, 2026: live demo restored

- Modal serves again: the endpoint root returns HTTP 200 and `modal app list` shows `scent-lens` deployed. No billing change was made.
- One hosted `/identify` scan of phone photo `IMG_0125` (converted to JPEG, 1024 px) succeeded: 22.6 s end to end from a cold start, 3.2 s of recognition (crop 2.2, embed 0.5, read 0.4). It abstained with `low confidence` (0.44) and listed three Valentino Born In Roma products. An earlier attempt with `gradio_client`'s default timeout ended in `httpx.ReadTimeout` during the cold start; Modal logged no failure.
- The custom domain now proxies the demo. Vercel serves a matching static file before it applies a rewrite, so the status page was renamed `paused.html` to stop it shadowing `/`; `vercel.paused.json` restores the paused state. `robots.txt` now also disallows query-string and `/gradio_api/` paths. Checked on the domain: the demo page, `/config`, `/gradio_api/info` and the new `robots.txt`.

## November 14, 2026: conserve the free hosting allowance

- Modal's public endpoint returns HTTP 404 with `workspace ... is disabled`. The custom domain continues to serve the paused-demo page. No paid resource or billing change was introduced.
- The demo now initializes recognition on the first submitted photo rather than on page load. The UI and public API share one initialization and serialize inference.
- A bounded in-memory cache reuses eight recent results for identical cleaned pixels for up to ten minutes. It retains a digest and result metadata, never photo pixels. Failed calls are retried normally. The container idle window is reduced from 300 to 30 seconds.
- The recognizer's model, calibration, thresholds, frozen test split and published accuracy numbers are unchanged. Runtime tests use synthetic fixtures. Hosted validation remains unavailable while the workspace is disabled.
- Validation: lint and 70 non-torch unit tests passed; two torch-marked tests were deselected. The deploy bundle includes the runtime. Importing the demo with a deliberately absent export succeeded without constructing a recognizer. A CPU/RapidOCR regression on development photo `b006__online__1` produced the same decision and matches as the direct recognizer, with only one model call across two identical requests. This check reused the photo's recorded detection box because the local OWLv2 cache was unavailable; it is not a new detector or accuracy evaluation. Environment: Python 3.11.13, torch 2.14.1, transformers 5.20.0, Gradio 6.30.0 and Pillow 12.3.0.
- Checkpoint `7cef135` is pushed to main. [CI](https://github.com/bhnsadhu/scent-lens/actions/runs/43576509980) and [Modal deployment](https://github.com/bhnsadhu/scent-lens/actions/runs/43576509891) succeeded. A subsequent request to the deployed URL still returned HTTP 404 with the disabled-workspace message. Accepting a deployment does not mean Modal is allowing inference again; the recorded-demo page remains in place.

## Status

- [x] Repo check: origin bhnsadhu/scent-lens, public, default branch main, only README.md present
- [x] docs/PLAN.md written verbatim, MIT license, .gitignore (data/ and artifacts/ ignored); pushed
- [x] Phase 0: preflight and setup (STOP A cleared 2026-10-15; venv, pins, layout, 36 unit tests, CI)
- [x] Phase 1: data (download rev 9d2db452, inventory, cleaning to 25,748 images / 24,642 products, data_notes.md, spot check 50)
- [x] Phase 2: embeddings and synthetic baselines (results/synthetic_eval.md, charts in results/)
- [x] Phase 3: bottle coverage (63 bottles: 49 matched, 14 absent; results/bottle_manifest.csv)
- [x] Phase 4: preregistration (frozen by test), photo protocol, shot list, labels template
- [x] Phase 5: ingest and splits (185 images of 55 bottles: 141 phone photos in two rounds plus 44 online product images; split 27 dev / 28 test bottles, results/split_manifest.csv, extended for the second round; deviations noted in the preregistration 2026-10-28)
- [x] Phase 6: fine tune (grid of 4 runs, results/runs.jsonl; rule 4 picks lr 1e-4 strength 1.0 epoch 1: proxy top 1 48.1 vs frozen 34.6); rule 7 adds a bottle crop of queries (53.1 vs 34.6 full gallery)
- [x] Phase 7: confidence and abstention (logistic calibrator, threshold 0.641: answers 33 of 101 development photos, all correct, abstains on every absent bottle photo; results/calibrator.json)
- [x] Phase 8: final evaluation, once (2026-10-29, results/test_results.md: final system 66.7 strict top 1, H2 H4 H5 H7 supported, H1 inconclusive, H3 not tested, H6 refuted at 83.0 selective accuracy)
- [x] Version 2 after the test (results/v2_results.md: rotations, label reading, answer guard and clear label rule; web set of 42 openly licensed photos)
- [x] Phase 9: demo built for Modal's free tier (deploy/modal_app.py); recognizer API in docs/integration.md
- [x] Phase 10: README, pushed 2026-10-29, CI green

## Current status

The recognition study is complete. [The public page](https://scentlens.bhanusadhu.com/) plays the recorded demo. The [local scanner and API](integration.md) run with an existing model export.

## Next action

Leave the static page in place until a hosted scan succeeds. See [the deployment notes](../deploy/domain/README.md) for verification. The model export and original sample files stay out of git. If either changes, `scripts/upload_demo_data.sh` updates the Modal volume `scent-lens-data`.

Tools: ~/.local/bin/uv, ~/.local/bin/gh and ~/.local/bin/modal (not on PATH). Run python as .venv/bin/python. Set PYTORCH_ENABLE_MPS_FALLBACK=1, NO_ALBUMENTATIONS_UPDATE=1, and HF_HUB_OFFLINE=1 (weights cached; without it the hub check can stall a run for minutes).

## Seeds

- 20261015: synthetic query sample (results/synthetic_query_ids.csv), augmentation seeds (20261015 + 100 * query_index + condition index), bootstrap, gallery sweep draws (20261015 + size), split manifest.
- 7: pandas random_state for the 50 image spot check.
