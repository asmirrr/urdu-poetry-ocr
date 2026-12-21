# Handwritten Urdu Poetry Recognition with CRNN-CTC

A reproducible deep-learning research baseline for recognising **handwritten Urdu poetry lines** from scanned old books, using the public [Urdu Poetry OCR dataset](https://data.mendeley.com/datasets/5mxjh6h5db/1) (Ghalib and Iqbal, CC BY 4.0).

The work is modelled on [affaan-m/quranic-arabic-recognition-dl](https://github.com/affaan-m/quranic-arabic-recognition-dl), but moves from single-character Arabic classification to **line-level recognition of right-to-left cursive Urdu**.

**Author:** Muhammad Asmir Khan ([@asmirrr](https://github.com/asmirrr)) · **Research notebook:** [`notebook/urdu_poetry_ocr_research.ipynb`](notebook/urdu_poetry_ocr_research.ipynb)

---

## Abstract

We train a compact convolutional-recurrent network (0.55M parameters) with a CTC loss from scratch on 2,323 handwritten Urdu poetry lines. Lines are split by **whole pages**, stratified by poet, so the same page never appears in both training and test data. A key practical finding is that the scanned lines must be **mirrored horizontally**: Urdu is read right-to-left, while the network scans image columns left-to-right, and CTC can only align output symbols monotonically with time. Without mirroring, validation CER stalls near 78–82%. With mirroring, the best model reaches a **test character error rate (CER) of 17.01%** (95% bootstrap CI 14.83–19.19%), a **word error rate (WER) of 46.82%**, and 8.50% exact line matches. Performance is strong on short Ghalib lines (CER 7.9%) and much weaker on the longer, more varied Iqbal lines (CER 30.3%).

## Results

Models are selected on validation CER and evaluated once on the 294-line test split. CER and WER are corpus-level (total edits divided by total reference units) after collapsing whitespace.

| Run | Test lines | Test CER | 95% CI | Test WER | Exact match |
|---|---|---|---|---|---|
| `crnn_baseline` (no augmentation) | 294 | **17.01%** | 14.83–19.19% | 46.82% | 8.50% |
| `crnn_augmented` (light augmentation) | 294 | 17.28% | 15.07–19.56% | **46.60%** | **9.86%** |

**Per poet**

| Poet | Test lines | Baseline CER | Baseline WER | Augmented CER | Augmented WER |
|---|---|---|---|---|---|
| Ghalib | 220 | 7.93% | 31.06% | 6.89% | 28.46% |
| Iqbal | 74 | 30.28% | 69.98% | 32.46% | 73.25% |

**By line length (baseline)**

| Reference length | Lines | CER | WER |
|---|---|---|---|
| < 30 characters | 30 | 9.29% | 34.67% |
| 30–44 characters | 189 | 7.68% | 30.46% |
| 45–59 characters | 13 | 18.97% | 61.27% |
| 60+ characters | 62 | 31.95% | 71.21% |

**Seeds / compute:** one seed (42); 2 CPU cores; ~39 min (baseline) and ~42 min (augmented) for 18 epochs. Augmentation did not improve overall CER under this small training budget, but gave slightly better WER and exact-match rate on Ghalib lines. The two runs are within each other's confidence intervals.

### Ablation: horizontal mirroring matters

The same two configurations were first trained **without** mirroring. Both stalled near 78–82% validation CER through epoch 9 (`results/ablation_no_mirror.csv`):

| Epoch | Baseline val CER (no mirror) | Baseline val CER (mirrored) |
|---|---|---|
| 4 | 99.97% | 78.85% |
| 5 | 79.94% | 50.14% |
| 6 | 85.90% | 34.40% |
| 8 | 77.94% (best) | 22.64% |
| 17 | — (stopped at 9) | 16.96% |

The mirrored runs use exactly the same architecture, split, seed and augmentation. This is consistent with the CTC alignment constraint: a right-to-left target cannot align monotonically to a left-to-right scan.

## Dataset

**Urdu Poetry OCR** (Ijaz et al., 2024, Mendeley Data, DOI [10.17632/5mxjh6h5db.1](https://doi.org/10.17632/5mxjh6h5db.1), CC BY 4.0). Each sample is one segmented handwritten line from scanned poetry books by Mirza Ghalib and Allama Iqbal, with a Unicode transcription.

| Statistic | Value |
|---|---|
| Raw annotations / images | 2,888 rows / 2,888 images |
| Conflicting-label image removed | `Iqbal_Ghazals_5_page_377_line_22.png` (two different transcriptions) |
| Usable lines / pages / books | 2,886 / 309 / 50 |
| Lines per poet | Ghalib 2,281 (185 pages, 1 book); Iqbal 605 (124 pages, 49 books) |
| Line length (characters) | min 19, median 36, mean 41.8, max 109 |
| Image size (pixels) | width 313–1,111 (median 1,000); height 48–231 (median 94) |
| Character vocabulary | 61 symbols (Urdu letters, diacritics, punctuation, space) |
| Repeated transcriptions | 163 lines share their text with another line (83 duplicate groups) |

**Cleaning and splits** (`scripts/prepare_data.py`, `src/urdu_ocr/data.py`):

1. Collapse repeated whitespace in transcriptions (labels use multiple spaces between hemistichs).
2. Remove one image that has two conflicting transcriptions; the correct label cannot be chosen reliably.
3. Split by **whole pages** (book + page), stratified by poet, 80/10/10 by page groups, seed 42.

| Split | Lines | Pages | Ghalib lines | Iqbal lines |
|---|---|---|---|---|
| train | 2,323 | 249 | 1,850 | 473 |
| val | 269 | 30 | 211 | 58 |
| test | 294 | 30 | 220 | 74 |

## Method

**Preprocessing:** grayscale → autocontrast → **horizontal mirror** (RTL reading order → left-to-right scan order) → resize to height 64 keeping aspect ratio, fit into 64×640 with white padding → scale so ink = +1 and paper = −1.

**Augmentation** (`crnn_augmented` only): affine transform (rotation ±2.5°, shear ±4°, scale 0.92–1.06, translation ±2–3%), random ink thickening/thinning (morphological min/max filter), brightness/contrast jitter, weak Gaussian noise.

```mermaid
flowchart LR
    A["Mirrored line image 1x64x640"] --> B["CNN: 16, 32, 64, 96, 96 channels; BN + ReLU + pool"]
    B --> C["2-layer BiLSTM, hidden 96"]
    C --> D["Dropout 0.2 + Linear, 62 classes"]
    D --> E["CTC loss / greedy decode"]
```

* **CNN:** five 3×3 convolutional blocks with batch norm, ReLU and pooling; height collapses to 1 and width is downsampled 4× (160 time steps).
* **Sequence model:** 2-layer bidirectional LSTM, hidden size 96, dropout 0.2.
* **Output:** 62 classes (CTC blank + 61 characters). Greedy decoding removes blanks and repeated symbols.
* **Training:** CTC loss, AdamW (lr 1e-3, weight decay 1e-4), cosine decay to 1e-5, gradient clipping 5.0, batch size 16, 18 epochs, seed 42, PyTorch CPU.
* **Evaluation:** corpus CER, corpus WER, exact line match, 2,000-sample bootstrap 95% CI for CER; per-poet and per-length breakdowns.

## Error analysis

Top alignment changes on the test split for `crnn_baseline` (`results/confusions_crnn_baseline.csv`):

| Type | Reference → prediction | Count |
|---|---|---|
| substitution | گ → ک | 28 |
| substitution | ي → ی | 22 |
| substitution | و → د | 17 |
| substitution | پ → ی | 12 |
| deletion | ا | 12 |
| substitution | س → م | 10 |
| substitution | د → و | 10 |
| deletion | ب | 9 |
| deletion | ر | 9 |
| substitution | ہ → و | 9 |
| substitution | ۂ → ہ | 9 |
| substitution | ہ → م | 8 |
| insertion | ر | 8 |

The `ي → ی` pair is an Arabic-vs-Urdu yeh spelling variant in the annotations rather than a reading error; other frequent pairs (`گ → ک`, `و → د`, `پ → ی`) are genuine shape confusions. Diacritics and dots are often dropped, and long lines are the main failure mode. Median per-line CER is 9.09%; 75 of 294 test lines have CER below 5%, while 9 lines exceed 50%.

Qualitative examples (baseline, test split):

| Image | CER | Reference | Prediction |
|---|---|---|---|
| `Ghalib_page_166_line_4.png` | 0.0% | نشہ بہ اندازۂ خمار نہیں ہے | نشہ بہ اندازۂ خمار نہیں ہے |
| `Ghalib_page_40_line_5.png` | 0.0% | بے مے کسے ہے طاقت آشوب آگہی | بے مے کسے ہے طاقت آشوب آگہی |
| `Ghalib_page_40_line_1.png` | 5.3% | ہوئی مدت کہ غالبؔ مر گیا پر یاد آتا ہے | ہوئی دت کہ غالبؔ مر گیا پیر یاد آتا ہے |
| `Ghalib_page_71_line_10.png` | 5.4% | کرتا جو نہ مرتا کوئی دن آہ و فغاں اور | کرتا جو نہ مرتا کوئی دن آہ وففاں اور |
| `Iqbal_Ghazals_41_page_360_line_24.png` | 62.0% | یہ دستور زباں بندی ہے کیسا تیری محفل میں یہاں تو بات کرنے کو ترستی ہے زباں میری | یہ کون غزل خواں ہے پیر سوز و شادو ایز انہ یش دانا کو کرتا ہے نو تر بیز |

The full per-line predictions are produced by `scripts/evaluate.py` (`results/predictions_<run>.csv`).

## Discussion and limitations

* **Per-poet gap is mostly length and domain shift.** Ghalib test lines average 34 characters and come from one book; Iqbal test lines average 69 characters, come from 49 separate books, and 24 of the 74 Iqbal test lines repeat a training transcription exactly. Even with those repeated lines, Iqbal CER (~30%) is far above Ghalib CER (~8%), and the 60+ character bucket is the weakest (32% CER). The Iqbal subset is small, so per-poet numbers have wide uncertainty.
* **Page-level, not writer-level, generalisation.** Whole pages are held out, but the same book and scribe still appear across splits (Ghalib has one 185-page book). This measures line-level generalisation, not generalisation to unseen handwriting.
* **Annotation noise.** Labels were obtained with automated OCR alignment and manual correction. One image has two conflicting labels (removed); 163 lines share an exact transcription with another line (83 duplicate groups); Arabic `ي` and Urdu `ی` vary in the labels. Some reported errors are annotation differences.
* **Small model and budget.** A 0.55M-parameter CRNN was trained for 18 epochs on two CPU cores. Larger CNNs or Conv-Transformers, beam search with a language model, and additional data (e.g. NUST-UHWR, PUCIT-OHUL) should reduce CER.
* **Segmented lines only.** Decorative page marks remain in some line images, and full-page digitisation also needs page detection, line segmentation and reading-order reconstruction.

## Repository structure

```
urdu-poetry-ocr/
├── README.md
├── LICENSE                      # MIT (code); dataset is CC BY 4.0
├── CITATION.cff
├── pyproject.toml
├── requirements.txt
├── notebook/
│   └── urdu_poetry_ocr_research.ipynb
├── scripts/
│   ├── download_data.py         # fetch Mendeley Data files + SHA-256 check
│   ├── prepare_data.py          # extract, clean, build page-grouped splits
│   ├── run_eda.py               # statistics + figures
│   ├── train.py                 # CRNN-CTC training (supports --resume-from)
│   └── evaluate.py              # test metrics, confusions, prediction figures
├── src/urdu_ocr/
│   ├── data.py                  # metadata, splits, preprocessing, augmentation
│   ├── model.py                 # CRNN
│   ├── metrics.py               # CTC decode, CER/WER, alignment, bootstrap
│   ├── train.py                 # training/evaluation loops
│   ├── evaluate.py              # test evaluation + error analysis
│   └── eda.py                   # dataset figures
└── results/
    ├── metrics_crnn_baseline.json
    ├── metrics_crnn_augmented.json
    ├── confusions_crnn_baseline.csv
    ├── confusions_crnn_augmented.csv
    ├── ablation_no_mirror.csv
    ├── eda_stats.json
    ├── split_stats.json
    └── runs/<run>/{history.csv, train_summary.json, config.json}
```

Training data, checkpoints and generated figures (`data/`, `*.pt`, `results/figures/`, `results/predictions_*.csv`) are not committed; the scripts recreate them.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py          # Mendeley may ask for a browser check
python scripts/prepare_data.py           # checksums, extraction, page-grouped splits
python scripts/run_eda.py                # dataset statistics and figures

# Baseline (includes horizontal mirroring, as implemented in src/urdu_ocr/data.py)
python scripts/train.py --run-name crnn_baseline --run-dir results/runs/crnn_baseline \
  --epochs 18 --batch-size 16 --lr 1e-3 --channels 16 32 64 96 --hidden 96 \
  --height 64 --width 640 --seed 42

# Augmentation ablation
python scripts/train.py --run-name crnn_augmented --run-dir results/runs/crnn_augmented \
  --epochs 18 --batch-size 16 --lr 1e-3 --channels 16 32 64 96 --hidden 96 \
  --height 64 --width 640 --augment --seed 42

# Test evaluation (metrics, confusions, figures)
python scripts/evaluate.py --checkpoint results/runs/crnn_baseline/best.pt --split test
python scripts/evaluate.py --checkpoint results/runs/crnn_augmented/best.pt --split test
```

The notebook (`notebook/urdu_poetry_ocr_research.ipynb`) walks through the dataset, preprocessing, model, training curves, results and error analysis. It can be run from the repository root after the data is prepared.

## Data licence and citation

Code in this repository is under the MIT licence (see `LICENSE`). The dataset is distributed separately by its authors under CC BY 4.0 and is not covered by the MIT licence. This is independent research and is not affiliated with the dataset authors.

If you use this code or its results, cite the dataset papers (see `CITATION.cff`):

1. Ijaz, I., Namoun, A., Aljohani, N., Alanazi, M. H., Shuja, J., & Humayun, M. A. (2024). *Urdu Poetry OCR* [Data set]. Mendeley Data, V1. https://doi.org/10.17632/5mxjh6h5db.1
2. Ijaz, I., Namoun, A., Aljohani, N., Alanazi, M. H., Alanazi, M. N., Shuja, J., & Humayun, M. A. (2024). Automated compilation of Urdu poetry handwritten image datasets for optical character recognition. *MethodsX*, 103130. https://doi.org/10.1016/j.mex.2024.103130

## References

3. Shi, B., Bai, X., & Yao, C. (2016). An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. *IEEE TPAMI*, 39(11), 2298–2304.
4. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. *ICML*.
5. Zia, N. S., Naeem, M. F., Raza, S. M. K., Khan, M. M., Ul-Hasan, A., & Shafait, F. (2021). A convolutional recursive deep architecture for unconstrained Urdu handwriting recognition. *Neural Computing and Applications*, 34, 1635–1648. https://doi.org/10.1007/s00521-021-06498-2
