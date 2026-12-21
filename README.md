# urolens-ai-engine

Computer vision and rule-based decision support for urine sediment microscopy.
The engine detects and counts ten particle classes in a microscope image with an
Ultralytics **YOLO11m** detector, then applies a deterministic, literature-grounded
fuzzy rule engine to Medical Technologist-confirmed counts to estimate the likelihood of
gout, glomerulonephritis and nephrolithiasis.

> **Research prototype, not a medical device.** UroLens is an academic project. Its
> output is decision support for a trained Medical Technologist and must not be used
> for clinical diagnosis or treatment decisions. It has not been clinically validated.

---

## How it works

```
image bytes
   │
   ▼
validation ──► input gate ──► YOLO11m detector ──► particle counts
(format, size,  (is this a      (10 classes,          + boxes
 exposure)       urine slide?)   1024px, per-class)       │
                                                           ▼
                                             Medical Technologist review
                                                           │  confirmed counts
                                                           ▼
                                             rule-based decision support
                                             (LOW / MODERATE / HIGH per condition,
                                              with the evidence behind each level)
```

- **Particle classes:** bacteria, crystals, epithelial cells, erythrocytes,
  leukocytes, mucus threads, sperm cells, *Trichomonas vaginalis*, urinary casts,
  yeast.
- **Conditions scored:** gout, glomerulonephritis, nephrolithiasis.
- **Human in the loop:** the rule engine runs on counts a Medical Technologist has
  reviewed, never on raw detections. Fuzzy scoring is active by default
  (`engine: fuzzy` in `src/urolens_ai/smart_diagnosis/config.yaml`, with
  `engine: crisp` retained as a fallback); design and literature basis are in
  [`docs/rule_engine_design.md`](docs/rule_engine_design.md).
- **Privacy:** EXIF metadata (which can hold GPS and device serials) is stripped
  from every image before inference.

---

## Results

Detector evaluated on the leak-free test split of `UroLens-4-clean`
(2,247 images, 13,040 instances):

| Model | Test split | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Earlier model | Specimen-disjoint subset of the original split | 0.746 | 0.436 | 0.740 | 0.716 |
| v2-clean | Rebuilt, leak-free | 0.807 | 0.522 | 0.796 | 0.735 |
| v5-neg | Rebuilt, leak-free (640px, YOLO11s) | 0.809 | 0.523 | 0.782 | 0.745 |
| **v6-hires-openurine (deployed)** | Rebuilt, leak-free (native-res, 1024px, YOLO11m) | **0.826** | **0.559** | **0.819** | 0.744 |

Optional test-time augmentation (`INFERENCE_TTA=true`) reaches **0.8315** mAP@50
and **0.564** mAP@50-95 (`231 ms/img` vs `100 ms/img` standard on an RTX 4060).

Per-class mAP@50 for v6-hires-openurine: erythrocytes 0.956, epithelial cells
0.929, urinary casts 0.912, leukocytes 0.907, crystals 0.879, yeast 0.862, sperm
cells 0.834, *Trichomonas vaginalis* 0.781, bacteria 0.603, mucus threads 0.602.
Bacteria and mucus threads remain the hardest classes; bacteria counts are
under-estimated by about 28% per image on the test split (vs 32% in v5-neg).
On the three rule-engine classes, count bias is -4.3% (crystals), +2.0%
(erythrocytes) and +2.9% (urinary casts), with fuzzy diagnosis agreement of
98.8% (gout, κ 0.82), 99.9% (glomerulonephritis, κ 0.75) and 99.4%
(nephrolithiasis, κ 0.68).

**Why the numbers dropped from earlier reports.** The original Roboflow export held
duplicated, pre-augmented and mirrored copies of the same images across
train/valid/test, which inflated test mAP@50 to 0.843. The corpus was rebuilt with
group-based, leak-free splits; see [`docs/dataset_rebuild.md`](docs/dataset_rebuild.md).
Only the figures in the table above should be quoted.

**Input gate:** 99.84% accuracy (3,110 / 3,115) on its test set. It rejects 2 of
2,247 UroLens slides and passes 3 of 750 non-microscopy photos.

---

## Training data and licences

| Source | Used for | Link | Licence |
|---|---|---|---|
| Dataset _ 15 Classes (Roboflow user giki-bfisd) | Detector, gate | https://universe.roboflow.com/giki-bfisd/dataset-_-15-classes | CC BY 4.0 |
| urinalysis (Roboflow user gustavo-x1ri1) | Detector, gate | https://universe.roboflow.com/gustavo-x1ri1/urinalysis | Not specified |
| Unidentified sources (about 4,900 images) | Detector, gate | n/a | Unknown |
| UroLens merged corpus | Detector, gate | https://universe.roboflow.com/urolens/urolens | CC BY 4.0 |
| COCO val2017 | Non-slide negatives for detector and gate | https://cocodataset.org | Annotations CC BY 4.0; images under their Flickr licences |
| OpenUrine | Detector (train + SO4 cross-dataset test), gate | https://github.com/alikarimi120/OpenUrine | Academic, non-commercial; citation required |

**Limitations.**

- The training corpus was assembled from public Roboflow datasets. None of the
  images traced to a source were captured by the project team.
- The "urinalysis" source states no licence, so no explicit reuse permission
  exists for it.
- About 4,900 images (field/date/time and timestamp-named files) could not be
  traced to an original source.
- For about 75% of images, filenames carry no patient identifier, so
  specimen-level leakage there can't be measured. Details are in
  [`docs/dataset_rebuild.md`](docs/dataset_rebuild.md).
- No raw data is included in this repository.

---

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
pip install -e .
```

The model weights, per-class thresholds and rule config ship inside the
`urolens_ai` package, so no path variables are needed.

```python
from urolens_ai import infer, generate_smart_diagnosis

with open("field.jpg", "rb") as f:
    result = infer(f.read())

result.particles          # {"erythrocytes": 5, "urinary_casts": 2}
result.detections[0].bbox # [x1, y1, x2, y2] in pixels

# After a Medical Technologist confirms the counts:
output = generate_smart_diagnosis({"crystals": 12, "erythrocytes": 4})
output.gout.level         # ProbabilityLevel.MODERATE
output.gout.evidence      # the counts and rules behind that level
```

`infer` raises `ImageValidationError` (bad format, low resolution, poor exposure,
or not a microscopy image) or `InferenceError`, each with a `.code`. The full
contract is in [`docs/api.md`](docs/api.md).

---

## Configuration

Settings come from environment variables; [`.env.example`](.env.example) lists them
with the deployed values. The ones most worth knowing:

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_VERSION` | `unknown` | Reported in every result (deployed: `v5-neg`) |
| `INFERENCE_CONF_THRESHOLD` | `0.35` | Global detection threshold; scales every count |
| `CLASS_THRESHOLDS_PATH` | packaged `thresholds.yaml` | Per-class thresholds |
| `GATE_MIN_SLIDE_PROB` | `0.43` | Input gate cut-off |
| `MAX_DETECTIONS` | `1000` | Most boxes per image |

The weights folder is named `models/yolov8/` for backward compatibility with
existing paths; the deployed model is YOLO11s.

---

## Development

```bash
pytest -m "not integration"   # unit tests
pytest                        # all tests
ruff check .                  # lint
mypy src                      # types (strict)
```

---

## Documentation

- [`docs/api.md`](docs/api.md): public API, errors and configuration
- [`docs/rule_engine_design.md`](docs/rule_engine_design.md): rule engine design and thresholds
- [`docs/dataset_rebuild.md`](docs/dataset_rebuild.md): dataset leakage audit and rebuild
- [`docs/literature_grounding_draft.md`](docs/literature_grounding_draft.md): literature behind the rules
