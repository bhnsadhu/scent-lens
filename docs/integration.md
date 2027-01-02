# ScentLens recognition API

Use the recognizer in a Python process or run the Gradio server locally. Both paths need the model export described in the [setup guide](../README.md#run-locally).

## 1. In Python

Run from the project root with `PYTHONPATH=src` and the full dependencies installed.

```python
from PIL import Image
from scent_lens.recognize import Recognizer

rec = Recognizer("artifacts/export", reader="rapidocr")          # loads once, a few seconds
result = rec(Image.open("bottle.jpg"))        # or a file path
result.to_dict()
```

`Recognizer(export_dir, device=None, reader=None)` takes these options:

- `device`: `"cpu"`, `"mps"` or `"cuda"`. When not given, it picks the best one available.
- `reader`: `"vision"` uses macOS Vision (macOS only). Every version 2 setting was chosen with it. `"rapidocr"` is cross platform. When not given, it uses Vision if `ocrmac` is installed and RapidOCR otherwise.

The export folder is written by `scripts/export_model.py`.

## 2. Over HTTP

[The public site](https://scentlens.bhanusadhu.com/) plays a recording while live scans are paused. Run `python app/app.py` with the model export installed and use the address Gradio prints. These examples use its default local port and the endpoint `/identify`.

The Python client takes a local image file.

```python
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860/")
result = client.predict(handle_file("bottle.jpg"), api_name="/identify")
```

From JavaScript or TypeScript, pass the image as a `Blob` using `@gradio/client`.

```ts
import { Client, handle_file } from "@gradio/client";

const client = await Client.connect("http://127.0.0.1:7860/");
const { data } = await client.predict("/identify", { image: handle_file(blob) });
```

## Hosting and latency

The optional hosted service runs on Modal's free allowance with at most one container and a 30-second idle window. The recognizer loads only when a photo is submitted, so opening the interface does not initialize its models. The first scan after shutdown still includes model startup time. The earlier deployment measured about 6 s per warm scan on 4 CPU cores. With the new lifecycle settings, one cold scan on December 15, 2026 took 22.6 s end to end, of which 3.2 s was recognition. Callers should allow a client timeout well above that: `gradio_client`'s default timed out on the first cold attempt.

The UI and public API share a process-local runtime. Identical cleaned pixels reuse a recent result, with at most eight results eligible for reuse for ten minutes. The cache holds only image digests and result metadata, not photo pixels. Expired entries are removed on the next scan, and all entries disappear when the container shuts down. Concurrent requests share model initialization and serialize inference. Failures are not cached. Recognition, calibration and answer thresholds are unchanged.

## The result

```json
{
  "answered": true,
  "reason": "confident",
  "confidence": 0.8123,
  "product_id": "p05819",
  "matches": [
    {"product_id": "p05819", "brand": "Chanel", "name": "Chance Eau De Parfum", "score": 1.0412,
     "family": "FLORAL", "subfamily": "...", "accords": "...", "notes": "...", "gender": "...", "year": "..."}
  ],
  "text_read": ["CHANCE", "CHANEL"],
  "box": [120, 40, 610, 980],
  "seconds": 1.16,
  "timings": {"crop": 0.85, "embed": 0.12, "read": 0.18, "match": 0.01}
}
```

| Field | Meaning |
|---|---|
| `answered` | Whether the system names a fragrance. When false, show the top matches as suggestions, not as an answer. |
| `reason` | Why it answered or abstained (see the next table). |
| `confidence` | A calibrated chance that the top match is right, fitted on 101 development photos. It is a coarse estimate from a small sample, not a guarantee. It is 1.0 for `"clear label"`. |
| `product_id` | The answer, or null. |
| `matches` | The top 3 catalog products. `score` is image similarity plus 0.3 times the label match, which ranks matches but is not a probability. |
| `text_read` | The label text that was read. |
| `box` | The bottle crop, in the frame of the photo resized to at most 1024 pixels on its longer side. |
| `seconds`, `timings` | Recognition time and seconds per step: bottle crop (OWLv2), embedding at 3 rotations, label reading, matching. Reused results report retrieval time and a `reuse` timing instead. Model startup is not included in the recognizer's timings. |

`reason` is one of the following:

| Reason | Answered | Meaning |
|---|---|---|
| `clear label` | yes | Every brand and name word of exactly one catalog product was read, and at least half the words read belong to it. |
| `confident` | yes | Calibrated confidence ≥ 0.670, and the label read nothing or agrees. |
| `low confidence` | no | The best matches are too close to call. |
| `label disagrees` | no | Most of the words read do not belong to the best guess. |

## Stable ids

`product_id` (for example `p05819`) is the id from the catalog `doevent/perfume`, as cleaned by `scripts/clean_catalog.py`, and it stays the same across exports. `artifacts/export/products.csv` maps each id to its brand, name, family, accords, notes, gender and year. To link to another database, match on this id, or on brand and name through `scent_lens.normalize.product_key`.

## Known limits

- The system names only the 24,642 catalog fragrances. A flanker that is missing from the catalog can be answered as its catalog sibling. On test photos this happened twice: Glossier You Fleur was answered as Glossier You, and Good Girl was answered as Good Girl Légère.
- It reads the front label best. Rear views, side views and photos where a hand covers the bottle are rarely answered.
- One bottle per photo.
