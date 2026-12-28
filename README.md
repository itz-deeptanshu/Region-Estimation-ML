# Image Region Estimation for Digital Forensics

Given a single outdoor photo, this project ranks the countries it was most likely taken in, says how confident it is, and shows supporting evidence.

It is an **investigative aid** that suggests leads. It does not prove where a photo was taken.

**Live demo:** https://region-estimation-ml.streamlit.app/

## Features

- Top 3 countries with calibrated confidence
- An "inconclusive" result when confidence is low or different crops disagree
- Similar training photos and an occlusion heatmap
- Comparison with GPS data in the photo’s EXIF tags
- Trimming of plain black borders, such as those on some screenshots
- Downloadable PDF report with file hash, model version and limitations

## How it works

```
photo -> CLIP ViT-B/16 (frozen) -> 512-number vector -> small MLP -> 103 country scores
                                          |
                                          +-> nearest training photos (evidence)
```

Temperature scaling (T = 1.27) calibrates the scores. Results below 0.51 confidence are marked inconclusive.

## Data

A subset of [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) ([paper](https://arxiv.org/abs/2404.18873)).

- 300,000 training images downloaded
- 103 countries with at least 200 images, capped at 4,000 each
- 138,302 training and 15,366 validation images, split by photographer
- 50,000 test images, used for the final evaluation

![Map of image locations](assets/map.png)

## Results

### Final test

One centre crop per image, without the crop-agreement rule or border trimming.

| Test photos | Count | Top-1 | Top-3 | Per-country | Median error | Answered | Correct when answered |
|---|---|---|---|---|---|---|---|
| All | 50,000 | 50.2% | 66.9% | 23.0% | 999 km | 48.2% | 75.7% |
| Known countries | 42,679 | 58.8% | 78.3% | 48.5% | 785 km | 52.4% | 81.5% |
| Known, photographer also in training | 36,844 | 60.9% | 80.3% | 49.9% | 707 km | 54.2% | 82.6% |
| Known, new photographer | 5,835 | **45.1%** | 66.1% | 33.0% | 1,330 km | 41.1% | 72.9% |

A forensic photo will usually come from an unseen photographer, so **45.1%** is the more realistic figure for a known country. Photos from countries the model never learned will lower accuracy further.

### Model comparison (validation)

| Model | Top-1 | Top-3 | Per-country | Median error | Within 750 km |
|---|---|---|---|---|---|
| Retrieval (k-NN) | 39.2% | 61.1% | 28.3% | 710 km | 51.6% |
| Linear | 49.0% | 72.2% | 36.1% | 540 km | 59.2% |
| **MLP** | **50.2%** | **73.2%** | **37.0%** | **525 km** | **59.9%** |
| MLP, distance-aware targets | 49.5% | 69.7% | 35.4% | 543 km | 59.0% |

### Calibration (validation)

Expected calibration error fell from 0.073 to 0.012. On held-out photographers, the model answered 44.1% of photos with 80.1% accuracy, compared with 52.9% when answering all.

![Reliability diagram](assets/reliability.png)

### Damaged images (2,000 validation photos)

| Input | Top-1 | Correct when answered |
|---|---|---|
| Clean | 49.8% | 79.3% |
| Low resolution | 41.8% | 77.9% |
| Centre crop | 40.6% | 74.7% |
| JPEG (quality 20) | 39.2% | 70.7% |
| Blur | 28.2% | 69.6% |
| Screenshot (simulated) | 42.7% | 68.0% |
| Screenshot, bars trimmed | 48.6% | 78.3% |

![Robustness results](assets/robustness.png)

## What I learned

- **Splitting by capture sequence was not enough.** Retrieval scored 60.3% top-1 with that split and 39.2% when split by photographer.
- **Distance-aware targets did not help** in this setup.
- **Simulated screenshots were risky:** the model was wrong more often without answering less. Trimming bars recovered most of the loss.
- **Framing matters.** On one wide test photo, the centre crop removed a number plate, and different crops gave different top countries.

## Limitations

- Predicts only 103 countries, and can be confidently wrong about photos from elsewhere.
- Accuracy varies widely by country. On validation: India 59.1%, Bangladesh 48% (only 25 photos), Nepal 27.1%.
- Trained mostly on road views; indoor photos, close-ups and crowded pedestrian scenes may be unreliable.
- Small changes in framing can change the top country.
- The crop-agreement rule has not been measured on validation or test data.
- GPS data can be removed or faked, so a match does not prove authenticity. The GPS country lookup is approximate near borders.
- The online demo searches only 20 photos per country, so its similar photos are weaker than in the full version.

## Run it locally

Tested on Windows with Python 3.12 and an RTX 3050 Laptop GPU (4 GB).

```powershell
git clone <your-repo-url>
cd geo-forensics
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install transformers huggingface_hub pandas numpy pillow tqdm matplotlib streamlit fpdf2 pycountry
```

To try the demo index without downloading the dataset:

```powershell
streamlit run streamlit_app.py
```

To rebuild everything (needs roughly 20 GB of free disk space):

```powershell
python download.py
python explore.py
python split.py
python plot_map.py
python embed.py
python retrieval.py
python train.py
python calibrate.py
python robustness.py
python final_test.py
python make_demo.py
streamlit run app.py
```

## Project structure

| File | Purpose |
|---|---|
| `config.py` | Paths and settings |
| `check_gpu.py`, `list_files.py`, `verify.py` | Setup checks |
| `download.py` | Downloads and extracts data |
| `data_utils.py`, `explore.py`, `split.py`, `plot_map.py` | Data preparation |
| `embed.py`, `check_vectors.py` | CLIP vectors and a similarity check |
| `metrics.py`, `retrieval.py` | Scoring and nearest-neighbour baseline |
| `model.py`, `train.py` | Classifier and training |
| `calibrate.py`, `predict.py` | Calibration and prediction |
| `evidence.py`, `crop_test.py`, `check_confusion.py` | Evidence and diagnostics |
| `robustness.py`, `exif_check.py` | Damage tests and GPS check |
| `final_test.py` | Final evaluation |
| `app.py`, `report.py` | Web app and PDF report |
| `make_demo.py`, `streamlit_app.py` | Online demo |

## Credits

Images are by Mapillary contributors, distributed through OpenStreetView-5M under a CC BY-SA licence. Image vectors use OpenAI’s CLIP ViT-B/16.
Created by Deeptanshu
