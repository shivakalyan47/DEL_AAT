# Kannada OCR: Fine-Tuning Guide & Portable Laptop Setup

This guide covers two workflows:
1. **Fine-tuning / training on more data** in [`DEL_AAT_Kannada_OCR_GoogleDrive_Subset15k.ipynb`](DEL_AAT_Kannada_OCR_GoogleDrive_Subset15k.ipynb) (exact cell numbers & line numbers).
2. **Running the trained models + HTML comparison frontend on another laptop** without rerunning any training.

> **Note on line numbers below:**  
> - **Cell line** = the line number inside that cell in Google Colab (turn on via *Tools → Settings → Editor → Show line numbers*).  
> - **`.ipynb` line** = the raw JSON line number in `DEL_AAT_Kannada_OCR_GoogleDrive_Subset15k.ipynb`.

---

## Part 1: Fine-Tuning or Training on More Data

### Map of Key Cells in `DEL_AAT_Kannada_OCR_GoogleDrive_Subset15k.ipynb`

| Cell # | Purpose | `.ipynb` Start Line |
|---|---|---|
| Cell 02 | Mount Google Drive & set `DRIVE_ROOT`, `PROJ_DIR`, `TRAIN_SUBSET_N` | Line 34 |
| Cells 05–14 | Dataset download, extraction, auditing, Kannada tokenizer & CRNN vocab | Lines 107–1098 |
| Cell 15 | Create `active_train.csv`, `active_val.csv`, `active_test.csv` | Line 1099 |
| Cell 16 | Write `models/ocr_data.py` (preprocessing & PyTorch Datasets) | Line 1180 |
| Cell 17 | Write `models/ocr_models.py` (`build_trocr_model`, `CRNN`, decoders) | Line 1285 |
| Cell 18 | Sanity check (2 epochs TrOCR, 3 epochs CRNN) | Line 1380 |
| **Cell 19** | **TrOCR training loop** | **Line 1518** |
| **Cell 20** | **CRNN training loop** | **Line 1696** |
| **Cell 21** | **Evaluate both models on `active_test.csv`** | **Line 1855** |
| Cell 22 | Generate training/comparison PNG graphs | Line 1995 |
| **Cell 23** | **Generate PDF report + `DEL_AAT_deliverables.zip`** | **Line 2109** |

---

### Scenario A: Train Fresh on a Larger IIIT Subset (e.g., 30,000 or 50,000 images)

Because every code cell in the notebook re-declares the header variables so each cell can run standalone, you must update **all** code cells that define them (**Cells 2 and 5–23**):

1. **In Cells 2 and 5–23 (top ~10 lines of every code cell):**
   - Change `DATASET_ROOT`, `PROJ_DIR`, and the subset sizes so you do **not** collide with your existing `DEL_AAT_15k` checkpoints:
     ```python
     DATASET_ROOT   = f"{DRIVE_ROOT}/dataset_subset_30k"
     PROJ_DIR       = f"{DRIVE_ROOT}/DEL_AAT_30k"
     TRAIN_SUBSET_N = 30000
     VAL_SUBSET_N   = 3000
     TEST_SUBSET_N  = 3000
     ```
   *(Tip: In Colab, press `Ctrl+H` to Find & Replace across the whole notebook: replace `DEL_AAT_15k` → `DEL_AAT_30k`, `dataset_subset_15k` → `dataset_subset_30k`, `TRAIN_SUBSET_N = 15000` → `TRAIN_SUBSET_N = 30000`, etc.)*
   - Or, to train on the **entire 73,517-image dataset**, open [`DEL_AAT_Kannada_OCR_GoogleDrive.ipynb`](DEL_AAT_Kannada_OCR_GoogleDrive.ipynb) instead.
2. **Optional CPU override in Cell 15:**
   - Cell line `28` (`.ipynb` line `1131`): `FORCE_ALL_ON_CPU = False` — keep `False` and use a Colab **T4/L4 GPU** (`Runtime → Change runtime type → GPU`).
3. Click **`Runtime → Run all`**.

---

### Scenario B: Fine-Tune Starting From Your Already-Trained 15k Weights

Use this if you want to continue training your existing `models/trocr/best_model` and `models/crnn/best_crnn.pt` on **new custom handwritten word images** or **additional IIIT samples** without starting from scratch.

#### Step 1: Prepare your fine-tuning CSVs
Create or update `active_train.csv` and `active_val.csv` inside `{PROJ_DIR}/dataset_metadata/` with two required columns:
```csv
image_path,ground_truth_text
/content/drive/MyDrive/my_new_words/img_001.png,ನಮಸ್ಕಾರ
/content/drive/MyDrive/my_new_words/img_002.png,ಕನ್ನಡ
```
- Images must be **cropped single-word images**.
- `ground_truth_text` should only contain characters present in `preprocessing/crnn_vocab.json` (81 Kannada characters + `-`).
- **Recommended:** Mix your new rows with part of the original 15k `active_train.csv` so the models do not forget previously learned handwriting styles.
- **Important:** Do **not** re-run Cells 2–17 if you already have `DEL_AAT_15k` on Google Drive—just mount Drive (Cell 2) and run your modified **Cells 19, 20, 21, 22, 23**.

#### Step 2: Edit **Cell 19** (TrOCR Fine-Tuning, `.ipynb` lines 1518–1694)

| What to Change | Cell 19 Line | `.ipynb` Line | Original Code | New Code for Fine-Tuning |
|---|---:|---:|---|---|
| **Epochs** | 42 | 1564 | `EPOCHS     = 5 if USE_CUDA else 3` | `EPOCHS     = 4 if USE_CUDA else 2` |
| **Train/Val CSV** *(if custom filenames)* | 51–52 | 1573–1574 | `f"{META}/active_train.csv"` / `active_val.csv` | Point to your custom CSVs (or replace `active_train.csv` / `active_val.csv` directly) |
| **Load trained weights instead of blank decoder** | 57 | 1579 | `trocr = build_trocr_model(kn_tok).to(device)` | `trocr = VisionEncoderDecoderModel.from_pretrained(f"{PROJ}/models/trocr/best_model").to(device)` |
| **Lower learning rates** | 59–60 | 1581–1582 | `"lr": 3e-5` (encoder), `"lr": 2e-4` (decoder) | `"lr": 1e-5` (encoder), `"lr": 5e-5` (decoder) |
| **New checkpoint & output paths (prevents early skip & preserves 15k backup)** | 65–66 | 1587–1588 | `ckpt_last = f"{PROJ}/checkpoints/trocr/last_checkpoint.pt"`<br>`best_dir = f"{PROJ}/models/trocr/best_model"` | `ckpt_last = f"{PROJ}/checkpoints/trocr_ft/last_checkpoint.pt"`<br>`best_dir = f"{PROJ}/models/trocr_ft/best_model"` |
| *(Optional)* Summary log LR | 159 | 1681 | `"encoder_lr": 3e-5, "decoder_lr": 2e-4` | `"encoder_lr": 1e-5, "decoder_lr": 5e-5` |

> **Why change `ckpt_last` (Cell 19 line 65)?**  
> At Cell 19 lines `72–88` (`.ipynb` lines `1594–1610`), if `last_checkpoint.pt` already exists from your finished 15k run (`epoch == 5`), the notebook prints `"TrOCR training already completed for this checkpoint"` and skips training completely. Saving to `trocr_ft` (or deleting the old `last_checkpoint.pt`) ensures training actually runs.

#### Step 3: Edit **Cell 20** (CRNN Fine-Tuning, `.ipynb` lines 1696–1853)

| What to Change | Cell 20 Line | `.ipynb` Line | Original Code | New Code for Fine-Tuning |
|---|---:|---:|---|---|
| **Epochs** | 41 | 1741 | `EPOCHS     = 15 if USE_CUDA else 12` | `EPOCHS     = 8 if USE_CUDA else 5` |
| **Train/Val CSV** *(if custom filenames)* | 49–50 | 1749–1750 | `f"{META}/active_train.csv"` / `active_val.csv` | Point to your custom CSVs (or update `active_train.csv` / `active_val.csv`) |
| **Load trained CRNN weights** | 55 | 1755 | `crnn = CRNN(len(char2idx)).to(device)` | Add right below line 55:<br>`crnn.load_state_dict(torch.load(f"{PROJ}/models/crnn/best_crnn.pt", map_location=device, weights_only=True))` |
| **Lower learning rate** | 56 | 1756 | `opt = torch.optim.AdamW(crnn.parameters(), lr=1e-3, weight_decay=1e-4)` | `opt = torch.optim.AdamW(crnn.parameters(), lr=3e-4, weight_decay=1e-4)` |
| **New checkpoint & output paths** | 60–61 | 1760–1761 | `ckpt_last = f"{PROJ}/checkpoints/crnn/last_checkpoint.pt"`<br>`best_path = f"{PROJ}/models/crnn/best_crnn.pt"` | `ckpt_last = f"{PROJ}/checkpoints/crnn_ft/last_checkpoint.pt"`<br>`best_path = f"{PROJ}/models/crnn_ft/best_crnn.pt"` |
| *(Optional)* Summary log LR | 140 | 1840 | `"lr": 1e-3` | `"lr": 3e-4` |

#### Step 4: Update **Cell 21** (Evaluation, `.ipynb` lines 1855–1993) if you used `_ft` paths

If you saved fine-tuned models to `trocr_ft` and `crnn_ft`, update these lines in **Cell 21** before running Cells 21–23:
- **Cell 21 lines 44 & 46** (`.ipynb` lines `1903` & `1905`): change `models/trocr/best_model` → `models/trocr_ft/best_model`
- **Cell 21 line 75** (`.ipynb` line `1934`): change `models/crnn/best_crnn.pt` → `models/crnn_ft/best_crnn.pt`

Then run **Cells 21, 22, and 23**. Cell 23 (`.ipynb` line `2248`) creates a fresh `DEL_AAT_deliverables.zip` containing your newly fine-tuned models.

---

### Scenario C: Fine-Tune 15k Models on 10k–20k Extra Unseen IIIT Images (No Overlap)

Use this when you already trained on `DEL_AAT_15k` and want to train further on **10k–20k additional unseen images** from the remaining ~58.5k IIIT training images—without retraining on the first 15k from scratch.

> **Why special filtering is required:**
> 1. `random.Random(42).sample(pop, 35000)[:15000]` does **not** match `random.Random(42).sample(pop, 15000)`, so you must explicitly exclude `rel_path` entries already in `DEL_AAT_15k/dataset_metadata/active_train.csv`.
> 2. Your 15k models use `trocr_vocab_size = 85` and `crnn_vocab_size = 82` (81 Kannada characters + blank). You **must** copy `DEL_AAT_15k/preprocessing/` instead of regenerating the vocab in Cell 14, and filter out any extra words containing characters outside `crnn_vocab.json`.

1. **In Cells 2 and 5–23:** Set a new working folder and keep `VAL_SUBSET_N` / `TEST_SUBSET_N` identical so your test comparison stays apples-to-apples:
   ```python
   DATASET_ROOT   = f"{DRIVE_ROOT}/dataset_subset_extra20k"
   PROJ_DIR       = f"{DRIVE_ROOT}/DEL_AAT_ft20k"
   TRAIN_SUBSET_N = 20000   # or 10000 / 15000
   VAL_SUBSET_N   = 1500
   TEST_SUBSET_N  = 1500
   ```
2. **In Cell 7 (`extract_subset_from_zip`):** Right before `rng = random.Random(SEED)` (Cell 7 **line `110`** for ZIP extraction and **line `149`** for folder fallback), exclude your already-trained 15k `train` images and keep only characters in your 15k vocab:
   ```python
   if split == "train":
       import pandas as pd
       old_csv = f"{DRIVE_ROOT}/DEL_AAT_15k/dataset_metadata/active_train.csv"
       seen_rp = set(pd.read_csv(old_csv)["rel_path"].astype(str))
       with open(f"{DRIVE_ROOT}/DEL_AAT_15k/preprocessing/crnn_vocab.json", "r", encoding="utf-8") as vf:
           allowed_chars = set(json.load(vf)["char2idx"].keys())
       valid_entries = [
           e for e in valid_entries
           if e[0] not in seen_rp and all(ch in allowed_chars for ch in e[1])
       ]
   ```
3. **Run Cells 2 → 13** and **skip Cell 14 & Cell 18**. Instead of Cell 14, run a temporary cell to copy your exact 15k tokenizer & CRNN vocab:
   ```python
   import shutil
   shutil.copytree(
       f"{DRIVE_ROOT}/DEL_AAT_15k/preprocessing",
       f"{DRIVE_ROOT}/DEL_AAT_ft20k/preprocessing",
       dirs_exist_ok=True,
   )
   ```
4. **Run Cells 15 → 17** (creates `active_train.csv` with your 10k–20k unseen images + `ocr_data.py` + `ocr_models.py`).
5. **In Cell 19 (TrOCR) & Cell 20 (CRNN):** Load your 15k weights with lower learning rates (same edits as Scenario B, pointing to `DEL_AAT_15k` source weights):
   - **Cell 19 line `42`**: `EPOCHS = 4 if USE_CUDA else 2`
   - **Cell 19 line `57`**: `trocr = VisionEncoderDecoderModel.from_pretrained(f"{DRIVE_ROOT}/DEL_AAT_15k/models/trocr/best_model").to(device)`
   - **Cell 19 lines `59–60`**: `"lr": 1e-5` (encoder), `"lr": 5e-5` (decoder)
   - **Cell 20 line `41`**: `EPOCHS = 8 if USE_CUDA else 5`
   - **Cell 20 line `55`**: add `crnn.load_state_dict(torch.load(f"{DRIVE_ROOT}/DEL_AAT_15k/models/crnn/best_crnn.pt", map_location=device, weights_only=True))`
   - **Cell 20 line `56`**: `lr=3e-4`
6. **Run Cells 19 → 23** to train, evaluate on the same 1,500 test images, and package `DEL_AAT_ft20k/DEL_AAT_deliverables.zip` for your HTML frontend.

---

### Quick Line-Number Reference for the 73k Full Notebook (`DEL_AAT_Kannada_OCR_GoogleDrive.ipynb`)

If you are editing [`DEL_AAT_Kannada_OCR_GoogleDrive.ipynb`](DEL_AAT_Kannada_OCR_GoogleDrive.ipynb) instead of `Subset15k.ipynb`, the exact **cell-local line numbers** are:

- **Train a fresh 20k / 35k subset from scratch:**
  - Change `PROJ_DIR` (`f"{DRIVE_ROOT}/DEL_AAT"` → e.g. `f"{DRIVE_ROOT}/DEL_AAT_35k"`) in **Cells 2 and 5–23** (line `4` of each code cell).
  - In **Cell 15 line `21`**, change `exp_n` (`15000` → `20000` or `35000`, plus `val` / `test` sizes) and lines `32–34` (`train_n`, `val_n`, `test_n` in `run_cfg`).
- **Fine-tune from your already-trained 73k weights (do NOT re-run Cells 5–17):**
  - **Cell 19 (TrOCR):**
    - Line `36`: `EPOCHS = 3` or `4`
    - Line `48`: replace `build_trocr_model(kn_tok)` with `VisionEncoderDecoderModel.from_pretrained(f"{PROJ}/models/trocr/best_model").to(device)`
    - Lines `50–51`: lower LRs (`3e-5` → `1e-5`, `2e-4` → `5e-5`)
    - Lines `56–57`: change `ckpt_last` / `best_dir` to `checkpoints/trocr_ft/last_checkpoint.pt` and `models/trocr_ft/best_model`
  - **Cell 20 (CRNN):**
    - Line `35`: `EPOCHS = 5` to `8`
    - Line `48`: right after `crnn = CRNN(len(char2idx)).to(device)`, load `crnn.load_state_dict(torch.load(f"{PROJ}/models/crnn/best_crnn.pt", map_location=device, weights_only=True))`
    - Line `49`: lower `lr=1e-3` → `lr=3e-4`
    - Lines `53–54`: change `ckpt_last` / `best_path` to `checkpoints/crnn_ft/last_checkpoint.pt` and `models/crnn_ft/best_crnn.pt`
  - **Cell 21 (Evaluate):**
    - Lines `35, 37`: point to `models/trocr_ft/best_model`
    - Line `66`: point to `models/crnn_ft/best_crnn.pt`
  - Run **Cells 19 → 23** to generate updated metrics and `DEL_AAT_deliverables.zip`.

---

## Part 2: Running Everything on Another Laptop Using `Kannada_OCR_Portable.zip`

You do **not** need a GPU, Colab, or internet access after setup. Everything needed to run the HTML frontend and both trained models is packaged into **`Kannada_OCR_Portable.zip`**.

### 1. What Is Inside `Kannada_OCR_Portable.zip`

Only the minimal runtime files are included (no Colab notebooks, datasets, or cache files):

- `webapp/` — HTML/CSS/JS frontend (`static/`), FastAPI backend (`server.py`), `requirements.txt`, `README_FRONTEND.md`
- `start_frontend.bat` — Windows 1-click launcher
- `FINE_TUNE_AND_PORTABLE_GUIDE.md` — this guide
- `models/trocr/best_model/` — trained TrOCR weights (`model.safetensors`), configs, and tokenizer
- `models/crnn/best_crnn.pt` — trained CRNN weights
- `models/ocr_models.py` — CRNN model architecture
- `preprocessing/trocr_image_processor/` — TrOCR image preprocessor config
- `preprocessing/crnn_vocab.json` & `preprocessing/preprocess_config.json` — CRNN character vocabulary and max sequence length config
- `results/model_comparison.csv`, `results/model_comparison.json`, `results/active_run_config.json` — saved held-out test benchmark shown in the UI

### 2. Copy & Extract on the Other Laptop

1. Copy **`Kannada_OCR_Portable.zip`** to the other laptop (via USB, Google Drive, OneDrive, etc.).
2. Right-click `Kannada_OCR_Portable.zip` → **Extract All...** into a folder (for example, `C:\Kannada_OCR_Portable\`), or unzip via PowerShell:
   ```powershell
   Expand-Archive -Path .\Kannada_OCR_Portable.zip -DestinationPath .\Kannada_OCR_Portable
   cd .\Kannada_OCR_Portable
   ```
   *(Make sure `webapp\`, `models\`, `preprocessing\`, and `results\` sit directly inside that extracted folder.)*

### 3. Install Python & Dependencies on the New Laptop

1. Install **Python 3.10+** (on Windows, check **"Add python.exe to PATH"** during installation).
2. Open a terminal inside the extracted folder (where `webapp\` and `start_frontend.bat` are located) and run:
   ```powershell
   pip install -r webapp/requirements.txt
   ```
   *(Optional on laptops without an NVIDIA GPU if you want a smaller CPU-only PyTorch download: first run `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -r webapp/requirements.txt`.)*

### 4. Start the Backend & Open the HTML Frontend

- **Windows 1-click:** Double-click `start_frontend.bat`. It starts `webapp\server.py`, waits for the models (~15–20s on CPU) to finish loading, and automatically opens `http://127.0.0.1:8000` in your browser.
- **Manual / Mac / Linux:**
  ```bash
  python webapp/server.py
  ```
  Wait until you see `[OK] Both models loaded!` in the terminal, then open `http://127.0.0.1:8000`.
- **Optional CLI flags:**
  - Custom port (if 8000 is busy): `python webapp/server.py --port 8080`
  - Custom model folder path: `python webapp/server.py --model-dir "D:\path\to\extracted_folder"`

### 5. Using the App

1. Confirm the top-right status badge says **`Models Ready`**.
2. Drag & drop (or click to browse) a **cropped handwritten Kannada word image**.
3. *(Optional)* Type or paste the **Original Text (Ground Truth)** Kannada word in the text box.
4. Click **`Run Both Models & Compare`** to view:
   - Predicted Kannada text from **TrOCR** and **CRNN**
   - Inference latency (`ms`) for each model
   - Character Accuracy (`100 - CER%`), **CER (%)**, **WER (%)**, **Exact Match**, and a color-coded **Character Diff** when Original Text is provided.

### 6. Common Troubleshooting on a New Laptop

- **`ERR_CONNECTION_REFUSED` on `127.0.0.1:8000`:** Wait 15–25 seconds after starting `server.py` for PyTorch & Transformers to finish loading the 433 MB TrOCR model, then refresh the page.
- **`Models Not Loaded` banner in the UI:** Make sure you extracted `Kannada_OCR_Portable.zip` (don't run `start_frontend.bat` from inside the unextracted `.zip` preview window) and that `models/`, `preprocessing/`, and `webapp/` are in the same extracted folder, then click **`Reload Models`**.
- **Port already in use:** Run `python webapp/server.py --port 8001` and open `http://127.0.0.1:8001`.
- **Kannada characters look like boxes (`□□□`):** Install a Kannada font on the OS (Windows 10/11 includes `Nirmala UI` by default; on Linux install `fonts-noto-core` / `fonts-lohit-knda`).
