# Notebook Execution & Cell Guide — `DEL_AAT_Kannada_OCR_GoogleDrive.ipynb`

This guide documents every cell in the complete-dataset Google Drive notebook (`../DEL_AAT_Kannada_OCR_GoogleDrive.ipynb`), including what each cell does, what a sanity check means, where a GPU is required, and which cells can be safely skipped.

---

## 1. Cell Numbering Convention

The notebook has **23 cells total**:
* **`Cell 0`** — Top Markdown cell (title & overview).
* **`Cell 1` – `Cell 22`** — **Code cell #1 through Code cell #22** (0-based overall index `1`–`22`, which is also the 1-based code cell number).
  * If counting **all cells overall** starting from 1 (including the Markdown cell), add `1` (e.g., `Cell 10` = 11th cell overall, `Cell 14` = 15th cell overall, `Cell 17` = 18th cell overall, `Cell 22` = 23rd cell overall).

> [!NOTE]
> The markdown text in `Cell 0` mentions `15,000` train / `2,500` val / `3,000` test, whereas `Cell 14` actually selects `exp_n = len(df)` — the **full dataset** (`73,517` train / `13,752` val / `15,730` test) whenever CUDA/GPU is available.

---

## 2. What Does "Sanity Check" Mean?

A **sanity check** is a quick **test drive on a tiny sample** before you commit hours of compute to full-dataset training.

In **`Cell 17`**, instead of immediately training on all 73,517+ images, the notebook runs a short mini-practice round (`512` train / `128` val images on GPU, or `64` / `32` on CPU) for 2 epochs (TrOCR) and 3 epochs (CRNN) to verify:
1. Images and Kannada text labels load cleanly without crashing.
2. Both models (**TrOCR** and **CRNN**) fit in GPU/RAM memory.
3. The loss decreases and the pipeline produces valid Kannada predictions and CER scores.

Once the sanity check passes, you know the full training cells (**`Cell 18`** and **`Cell 19`**) will not fail halfway through due to a shape, memory, or data-loading bug.

---

## 3. Where GPU Is Required & Switching CPU $\rightarrow$ GPU

* **Cells 0–13:** **CPU only.** Safe to run on a free CPU runtime (downloads, extraction, auditing, and preprocessing) to conserve Colab GPU quota.
* **Cell 14 (Important Switch Point):** Checks `USE_CUDA = torch.cuda.is_available()`.
  * **On GPU:** writes `active_train.csv`, `active_val.csv`, and `active_test.csv` using the **full dataset** (`len(df)`).
  * **On CPU:** writes a small **`256` train / `64` val / `128` test** fallback instead.
* **Cells 15–16:** **CPU only** (writes Python module files `ocr_data.py` and `ocr_models.py`).
* **Cell 17:** First cell that runs neural network training/inference (sanity check). Has a CPU fallback, but GPU is recommended.
* **Cells 18–20:** **GPU practically required** for full-dataset TrOCR training, CRNN training, and test evaluation (CPU fallbacks exist in code, but training/evaluating the full dataset on CPU would be prohibitively slow).
* **Cells 21–22:** **CPU only** (`matplotlib` plots, `reportlab` PDF report, and ZIP packaging).

### How to run Cells 1–13 on CPU and switch to GPU for training
Changing the Colab runtime from **CPU $\rightarrow$ T4 GPU** restarts the virtual machine (unmounting Google Drive and clearing VM-installed packages, while keeping everything already saved inside Google Drive). After switching to **T4 GPU**:
1. Re-run **Cell 1** (remounts Google Drive).
2. Re-run **Cell 10** (reinstalls `jiwer`, `reportlab`, and `fonts-lohit-knda` on the new VM).
3. Continue directly from **Cell 14 $\rightarrow$ Cell 22** (skipping Cells 2–9 and 11–13, since their dataset files, metadata CSVs, and preprocessing caches are already saved in Drive).

---

## 4. Required vs. Skippable Cells

### Why Cell 11 is still required (even with a valid dataset)
Even though the dataset comes from a valid source, **Cell 11 is required at least once** because it parses `train_gt.txt`, `val_gt.txt`, and `test_gt.txt` to generate files that later cells directly read:
* `dataset_metadata/train_metadata.csv`, `val_metadata.csv`, `test_metadata.csv` $\rightarrow$ read by **Cells 12 & 14**
* `dataset_metadata/all_metadata.csv` $\rightarrow$ read by **Cell 13**
* `dataset_metadata/dataset_stats.json` $\rightarrow$ read by **Cell 22** (PDF report)

*(Once Cell 11 has run once and saved these files to Drive, re-running it takes ~1 second because it detects and loads the cached files instead of re-auditing all images.)*

### Quick Decision Table

| Category | Cells | Notes |
| :--- | :--- | :--- |
| **Always safe to skip** | **2, 3, 7, 8, 9, 17** | Diagnostic prints/checks only (`2, 3, 7, 8, 9`) or temporary sanity check (`17`). Nothing in Cells 18–22 reads outputs from these cells. *(Running Cell 17 once before long GPU training is still good practice.)* |
| **Run once (saved in Drive)** | **4, 5, 6, 11, 12, 13, 15, 16** | Download/extract (`4–6`), dataset CSVs/stats (`11`), `kannada_chars.json` (`12`), tokenizer/vocab/preprocessor (`13`), and `.py` modules (`15–16`). Skip on future runs if already present in Google Drive. |
| **Required on fresh / GPU runtime** | **1, 10, 14, 18, 19, 20, 21** | Drive mount (`1`), VM packages & `env_info.json` (`10`), full-dataset `active_*.csv` split generation (`14`), training (`18, 19`), test eval (`20`), and graphs + `sample_prediction_cases.csv` (`21`, needed by `22`). |
| **Optional final packaging** | **22** | Required only if you want `DEL_AAT_Kannada_OCR_Report.pdf`, `FINAL_SUMMARY.txt`, and `DEL_AAT_deliverables.zip`. |

---

## 5. Complete Cell-by-Cell Reference (`Cell 0` – `Cell 22`)

### Part 1: Setup & Dataset Acquisition (Cells 0–8)

* **Cell 0 (Markdown — Overview):** Pipeline overview, Colab T4 GPU instructions, and ~15 GB Drive storage note.
* **Cell 1 (Code #1 — Mount Drive & Folders):** Mounts Google Drive at `/content/drive`, creates `DEL_AAT_Kannada_OCR` subdirectories (`dataset`, `DEL_AAT`, `hf_cache`, `torch_cache`), configures `HF_HOME` / `TORCH_HOME` / `TOKENIZERS_PARALLELISM`, and prints Drive disk usage. *(Required)*
* **Cell 2 (Code #2 — Website Ping):** Sends `requests.get` to `https://ilocr.iiit.ac.in/dataset/19/` and prints HTTP status + first 2,000 chars of HTML to check the site is online. *(Skippable)*
* **Cell 3 (Code #3 — List Webpage Links):** Parses the dataset webpage with `BeautifulSoup` and prints every `<a>` link text and URL. *(Skippable)*
* **Cell 4 (Code #4 — Download `train.zip`):** Searches Drive (and `zip_paths.json`) for `train.zip`; if missing, downloads it with `wget -c` and verifies `train_gt.txt` inside the ZIP. *(Run once / auto-skips if present)*
* **Cell 5 (Code #5 — Download `val.zip` & `test.zip`):** Reports whether `train.zip` exists in Drive and locates or downloads + validates `val.zip` and `test.zip`. *(Run once / auto-skips if present)*
* **Cell 6 (Code #6 — Extract ZIPs):** Verifies ZIP integrity (`testzip()`), extracts `train`, `val`, and `test` into `dataset/<split>` (skipping files already extracted with matching sizes), and writes `.split_extracted_ok` markers. *(Run once / auto-skips if extracted)*
* **Cell 7 (Code #7 — Count Extracted Files):** Walks `train`, `val`, and `test` folders to count image files and list annotation files (`.txt`, `.csv`, `.tsv`, `.json`). *(Skippable)*
* **Cell 8 (Code #8 — Preview Annotation Lines):** Prints the first 5 lines of up to 3 annotation files per split using `utf-8-sig` encoding. *(Skippable)*

### Part 2: Environment, Auditing & Preprocessing (Cells 9–14)

* **Cell 9 (Code #9 — System Diagnostics):** Prints Python/OS/CPU info, `/content` and Drive disk space, `nvidia-smi`, PyTorch/CUDA/GPU/VRAM info, installed library versions, Drive folder contents, and first/last lines of `train_gt.txt`, `val_gt.txt`, `test_gt.txt`. *(Skippable)*
* **Cell 10 (Code #10 — Reproducibility & Dependencies):** Sets `SEED = 42` (`random`, `numpy`, `torch`), installs `jiwer`, `reportlab`, and `fonts-lohit-knda` (Kannada font), creates all `DEL_AAT/` output subdirectories, and saves `results/env_info.json`. *(Required on every fresh VM)*
* **Cell 11 (Code #11 — Dataset Audit & Sample Grid):** Audits every image/label in parallel (`ThreadPoolExecutor`, 12 workers) for missing/corrupt files, dimensions, color modes, MD5 duplicates, and malformed/empty labels. Saves `*_metadata.csv`, `all_metadata.csv`, `dataset_stats.json`, `dataset_loader.py`, and plots `graphs/sample_kannada_words.png`. Uses cached files on repeat runs unless `FORCE_REAUDIT = True`. *(Required at least once)*
* **Cell 12 (Code #12 — Character Set & Tokenizer Analysis):** Analyzes unique characters across splits, checks for unseen characters in `val`/`test` and `NFC` vs `NFKC` differences, saves `dataset_metadata/kannada_chars.json`, and benchmarks 5 Hugging Face tokenizers on 1,200 labels to show why a custom Kannada character tokenizer is needed. *(Required at least once)*
* **Cell 13 (Code #13 — Tokenizers, Vocab & Image Preprocessors):** Builds the lossless Kannada character `PreTrainedTokenizerFast` (`preprocessing/kannada_trocr_tokenizer`), verifies 100% lossless roundtrip across all labels, builds `preprocessing/crnn_vocab.json` (`<BLANK>=0`), saves `ViTImageProcessor` (`preprocessing/trocr_image_processor`), defines aspect-ratio-preserving preprocessors (`384×384` RGB white letterbox for TrOCR; `64×512` grayscale right-padded for CRNN), checks CTC length constraints, saves `preprocessing/preprocess_config.json`, and plots `graphs/preprocessing_preview.png`. *(Required at least once)*
* **Cell 14 (Code #14 — Split CSVs & Evaluation Utilities):** Generates fixed-seed (`42`) `sanity_{split}.csv` (`512/128/128`), `exp_{split}.csv` (full dataset), and `active_{split}.csv` (full dataset when `USE_CUDA` is True, or `256/64/128` on CPU). Writes `results/active_run_config.json` and `results/metrics_utils.py` (`norm_text`, `compute_ocr_metrics` for `jiwer` CER, WER, and exact NFC match accuracy). *(Required — run on GPU for full dataset)*

### Part 3: Models, Sanity Check & Training (Cells 15–19)

* **Cell 15 (Code #15 — Dataset & Collate Code):** Writes `models/ocr_data.py` with retry-safe image loading (`_open_image_retry`), `KannadaTrOCRDataset`, `KannadaCRNNDataset`, and `crnn_collate` (computing CTC input sequence lengths `min(128, max(tl, nw // 4))`). *(Required at least once)*
* **Cell 16 (Code #16 — Model Architectures):** Writes `models/ocr_models.py` defining:
  * **Model A (`build_trocr_model` + `decode_trocr_ids`):** Pretrained `microsoft/trocr-base-handwritten` ViT encoder + newly initialized 6-layer, 8-head, `d_model=512` Kannada character decoder (`max_new_tokens=38`).
  * **Model B (`CRNN` + `ctc_greedy_decode`):** 5-block CNN (`64×512` $\rightarrow$ `1×128` sequence) + 2-layer BiLSTM (`hidden=256`) + Dropout + Linear CTC head (`num_classes=83`). *(Required at least once)*
* **Cell 17 (Code #17 — Pipeline Sanity Check):** Runs 2 epochs of TrOCR and 3 epochs of CRNN on the small `sanity_*.csv` split (`64/32` if CPU), printing loss, validation CER, memory usage, and timing, then frees GPU memory. *(Optional — safe to skip, useful as a quick pre-flight check)*
* **Cell 18 (Code #18 — Train TrOCR):** Trains TrOCR on `active_train.csv` / `active_val.csv` for up to `5` epochs on GPU (`3` on CPU), `BATCH_SIZE = 16` (`8` on CPU), `PATIENCE = 3`, using AdamW (`3e-5` encoder, `2e-4` decoder), `CosineAnnealingLR`, and CUDA AMP. Supports checkpoint resume from `checkpoints/trocr/last_checkpoint.pt`, saves the best model by lowest val CER to `models/trocr/best_model`, and writes `results/trocr_history.csv`/`.json` and `results/trocr_train_summary.json`. *(Required — GPU recommended)*
* **Cell 19 (Code #19 — Train CRNN):** Trains CRNN on `active_train.csv` / `active_val.csv` for up to `15` epochs on GPU (`12` on CPU), `BATCH_SIZE = 32` (`16` on CPU), `PATIENCE = 5`, using `CTCLoss(blank=0, zero_infinity=True)`, AdamW (`lr=1e-3`), and `CosineAnnealingLR`. Supports checkpoint resume from `checkpoints/crnn/last_checkpoint.pt`, saves best weights to `models/crnn/best_crnn.pt`, and writes `results/crnn_history.csv`/`.json` and `results/crnn_train_summary.json`. *(Required — GPU recommended)*

### Part 4: Testing, Charts & Report (Cells 20–22)

* **Cell 20 (Code #20 — Held-Out Test Evaluation):** Evaluates `models/trocr/best_model` and `models/crnn/best_crnn.pt` on `active_test.csv`. Measures CER, WER, exact word accuracy, inference time, latency (ms/image), and peak memory; saves per-sample results to `predictions/test_predictions.csv` and side-by-side metrics to `results/model_comparison.csv` and `results/model_comparison.json`. *(Required — GPU recommended)*
* **Cell 21 (Code #21 — Graphs & Sample Prediction Grid):** Saves 4 train/val loss curves (`01`–`04`), 4 comparison bar charts (`05_cer_comparison.png`–`08_training_time_comparison.png`), `combined_overview.png`, and `sample_predictions_table.png` (12 examples across win/loss buckets) plus `predictions/sample_prediction_cases.csv`. *(Required for graphs & Cell 22)*
* **Cell 22 (Code #22 — Final PDF Report & Deliverables ZIP):** Generates the 19-section academic PDF report (`reports/DEL_AAT_Kannada_OCR_Report.pdf`) with `reportlab`, writes `results/FINAL_SUMMARY.txt`, and archives all deliverable folders into `DEL_AAT_deliverables.zip` in Google Drive. *(Optional if only models/metrics are needed)*
