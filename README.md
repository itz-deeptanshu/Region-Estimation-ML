# Image Region Estimation for Digital Forensics

Given a single outdoor photo, this project estimates which region it was likely taken in, how confident that estimate is, and what evidence supports it.

It is an **investigative aid** that suggests leads. It does not prove where a photo was taken.

**Status:** Day 9 of 10 complete

## Planned features

- [ ] Top 3 countries or regions with calibrated confidence, and an "inconclusive" result when confidence is low
- [ ] Visible evidence: similar training photos and an image heatmap
- [ ] Cross-check against GPS data in the photo's EXIF tags
- [ ] Robustness tests on compressed, cropped, blurred and screenshotted images
- [ ] Downloadable one-page PDF report

## Approach (planned)

1. Turn each image into a vector using a pretrained CLIP model.
2. Build a retrieval baseline that uses the locations of the most similar photos.
3. Train a small region classifier on the same vectors and compare the two.
4. Calibrate the confidence scores on a validation set.

## Dataset

[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) ([paper](https://arxiv.org/abs/2404.18873)): over 5.1 million geotagged street view images. This project uses a subset.

The metadata includes `latitude`, `longitude`, `country`, `region`, `city` and `sequence`.

## Tech stack

- Python 3.12
- PyTorch 2.14.1 (CUDA 13.0 build)
- huggingface_hub, pandas, Pillow, tqdm

## Setup (Windows PowerShell)

```powershell
git clone <your-repo-url>
cd geo-forensics
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install huggingface_hub pandas numpy matplotlib pillow tqdm transformers pycountry streamlit fpdf2
python check_gpu.py
python download.py
python verify.py
python explore.py
python split.py
python embed.py
python plot_map.py
python retrieval.py
python train.py
python calibrate.py
python evidence.py
python crop_test.py
python robustness.py
streamlit run app.py
```

## Project structure

| File | Purpose |
|---|---|
| `config.py` | Paths and batch size for PC or Kaggle |
| `check_gpu.py` | Confirms PyTorch can use the GPU |
| `list_files.py` | Lists dataset files and their sizes |
| `download.py` | Downloads and extracts data |
| `verify.py` | Checks that images match the metadata |
| `data_utils.py` | Matches metadata rows to image files |
| `explore.py` | Counts images per country and compares caps |
| `split.py` | Balances the data and creates the splits |
| `plot_map.py` | Maps where the images were taken |
| `embed.py` | Turns images into CLIP vectors |
| `check_vectors.py` | Shows the most similar photos for a query |
| `metrics.py` | Accuracy and distance scores |
| `retrieval.py` | Nearest-neighbour baseline |
| `model.py` | Classifier definition |
| `train.py` | Trains and compares the classifiers |
| `calibrate.py` | Fits temperature and the inconclusive threshold |
| `predict.py` | Ranked countries for any photo |
| `evidence.py` | Shows similar photos, an occlusion heatmap and crop agreement |
| `crop_test.py` | Compares predictions across left, middle and right crops |
| `robustness.py` | Tests accuracy on damaged images |
| `exif_check.py` | Compares GPS data with the visual prediction |
| `app.py` | Streamlit web app |
| `report.py` | Builds the PDF report |


## Progress log

### Day 1: Setup and data

- Set up the environment and confirmed GPU access.
- Downloaded the metadata, two training zips and one test zip.
- Matched 100,000 training images to their metadata.

**Finding:** the data is heavily imbalanced.

| Country | Images |
|---|---|
| US | 25,032 |
| DE | 5,555 |
| FR | 4,910 |
| RU | 4,551 |
| JP | 4,290 |

Always guessing "US" would score about 25% on this sample, so the data will be balanced on day 2.

### Day 2: Balancing and splits

- Expanded to 300,000 training images, covering 207 countries.
- Kept 103 countries with at least 200 images, capped at 4,000 each.
- Split by capture sequence: 138,302 train and 15,366 validation images.

**Finding:** with 100,000 images, only 69% of test images came from known countries. Using 300,000 raised this to 85.4%.

![Map of image locations](assets/map.png)

### Day 3: Image vectors

- Converted 203,668 images into 512-number vectors with CLIP ViT-B/16.
- Took 36 minutes on an RTX 3050 Laptop GPU.
- Spot check: in two queries, 4 of 5 similar photos came from the correct country.

**Finding:** a high similarity score can still be wrong, so confidence needs separate calibration.

### Day 4: Retrieval baseline

- Built a weighted nearest-neighbour baseline (k=50, temperature 0.03).
- Re-split the data by photographer instead of capture sequence.

**Finding:** splitting by sequence alone inflated top-1 accuracy from 39.2% to 60.3%.

### Day 5: Region classifier

- Trained linear and MLP classifiers on the CLIP vectors.
- The MLP raised top-1 from 39.2% (retrieval) to 50.2%.

**Finding:** distance-aware targets did not improve results (top-1 49.5%, top-3 69.7%).

### Day 6: Calibration

- Temperature scaling (T = 1.27) reduced ECE from 0.073 to 0.012.
- Below 0.51 confidence, results are marked inconclusive.
- On held-out validation photographers, it answers 44.1% of photos with 80.1% accuracy, compared with 52.9% when answering all.

![Reliability diagram](assets/reliability.png)

### Day 7: Visible evidence

- Added similar training photos and an occlusion heatmap.
- Different crops of one test photo gave different top countries, so disagreement now marks a result as inconclusive (not yet measured on validation).

**Finding:** CLIP's centre crop can remove key clues from wide photos, such as a number plate near the edge.

### Day 8: Damaged images and EXIF check

Tested on 2,000 validation photos, single centre crop:

| Input | Top-1 | Correct when answered |
|---|---|---|
| Clean | 49.8% | 79.3% |
| Low resolution | 41.8% | 77.9% |
| Centre crop | 40.6% | 74.7% |
| JPEG (quality 20) | 39.2% | 70.7% |
| Blur | 28.2% | 69.6% |
| Screenshot | 42.7% | 68.0% |
| Screenshot, bars trimmed | 48.6% | 78.3% |

**Finding:** simulated screenshots made the model wrong more often without making it answer less. Trimming black bars recovered most of the loss.

![Robustness results](assets/robustness.png)

### Day 9: App and report

- Built a Streamlit app showing ranked countries, the inconclusive warning, the GPS check, a heatmap and similar photos.
- Added a downloadable PDF report with the file's SHA-256 hash, model version and limitations.

## Roadmap

- [x] Day 1: Setup and data download
- [x] Day 2: Exploration, balanced sample and splits
- [x] Day 3: Image vectors
- [x] Day 4: Retrieval baseline and scoring
- [x] Day 5: Region classifier
- [x] Day 6: Ranked regions and calibration
- [x] Day 7: Similar photos and heatmap
- [x] Day 8: Damaged image tests and EXIF check
- [x] Day 9: Streamlit app and PDF report
- [ ] Day 10: Documentation, deployment and fixes

## Results

Validation set, 103 countries, retrieval baseline:

| Split by | Top-1 | Top-3 | Per-country | Median error | Within 750 km |
|---|---|---|---|---|---|
| Capture sequence | 60.3% | 79.6% | 52.0% | 278 km | 69.6% |
| Photographer | 39.2% | 61.1% | 28.3% | 710 km | 51.6% |

| Model (photographer split) | Top-1 | Top-3 | Per-country | Median error | Within 750 km |
|---|---|---|---|---|---|
| Retrieval | 39.2% | 61.1% | 28.3% | 710 km | 51.6% |
| Linear | 49.0% | 72.2% | 36.1% | 540 km | 59.2% |
| **MLP** | **50.2%** | **73.2%** | **37.0%** | **525 km** | **59.9%** |
| MLP, distance-aware | 49.5% | 69.7% | 35.4% | 543 km | 59.0% |

## Limitations

- Trained on road views, so indoor photos and close-ups are outside what it can reliably judge.
- A confident prediction can still be wrong.
- Matching EXIF GPS data does not prove a photo is authentic.
- Covers 103 countries. About 15% of test images come from countries the model never learned.
- Accuracy falls on blurred and heavily compressed images.
- GPS data can be removed or faked, so a match does not prove authenticity.
- On one test photo, trimming 20 of 956 pixels changed which country ranked first, so close rankings should not be relied on.
- Accuracy varies by country. On validation: India 59.1%, Bangladesh 48% (only 25 photos), Nepal 27.1%.
- The model is trained mostly on road views and may be unreliable on crowded pedestrian scenes.

## Credits

Images come from Mapillary contributors through OpenStreetView-5M, shared under a CC BY-SA licence.


Created by Deeptanshu
