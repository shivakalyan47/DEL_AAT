# Kannada Handwritten OCR Project — Easy-to-Understand Guide

This guide explains **what your project does**, **how all the pieces fit together**, and **what every single term and number in the benchmark table means** in simple, everyday language.

---

## 1. What Is This Project? (The Big Picture)

**OCR** stands for **Optical Character Recognition** — teaching a computer to look at an image of text and turn it into real, copy-pasteable digital text.

Your project specifically focuses on **Handwritten Kannada Word Recognition**:
- **Input:** A cropped image of a single handwritten Kannada word (for example, someone writing `ನಮಸ್ಕಾರ` on paper).
- **Output:** Editable Kannada Unicode text (`ನಮಸ್ಕಾರ`).

Instead of building just one AI model, your project trains and compares **two completely different AI architectures** on the **exact same Kannada handwriting dataset**:

1. **Model A — TrOCR** *(Transformer-based OCR)*: A large, modern AI model built on Transformer architecture (similar in spirit to how modern vision-language models work).
2. **Model B — CRNN** *(Convolutional Recurrent Neural Network + CTC)*: A classic, compact, fast neural network designed specifically for reading sequences of characters in images.

Then, the project packages those trained models into a **portable web app** (`Kannada_OCR_Portable`) so you can run both models side-by-side on your own laptop without retraining anything.

---

## 2. How the Project Folders Work

Inside `del 2/`:

| Folder / File | What It Does |
|---|---|
| `Kannada_OCR_Portable/` | Self-contained portable package with trained models, preprocessing configs, results, and the web app. |
| `Kannada_OCR_Portable/models/` | Contains the saved weights for **TrOCR** (`models/trocr/best_model`) and **CRNN** (`models/crnn/best_crnn.pt`), plus `ocr_models.py` defining the architectures. |
| `Kannada_OCR_Portable/preprocessing/` | Stores image-resizing settings (`preprocess_config.json`), the ViT image processor for TrOCR, and the 82-character Kannada dictionary (`crnn_vocab.json`) for CRNN. |
| `Kannada_OCR_Portable/results/` | Stores the final test benchmark scores (`model_comparison.csv`, `model_comparison.json`, `active_run_config.json`). |
| `Kannada_OCR_Portable/webapp/` | Contains the Python **FastAPI** backend (`server.py`) and the **HTML/CSS/JS** frontend (`static/`) you open in your browser at `http://127.0.0.1:8000`. |
| `Kannada_OCR_Portable/start_frontend.bat` | One-click Windows launcher that starts the local server. |
| `graphs/` | Charts showing training loss curves, accuracy comparisons, and sample word predictions. |
| `reports/DEL_AAT_Kannada_OCR_Report.pdf` | The compiled project report PDF. |

---

## 3. Every Term in Your Benchmark Screenshot Explained

Here is a breakdown of **Section 3: Saved Held-Out Test Benchmark** from the web app:

### Dataset Split & Setup

- **Saved Held-Out Test Benchmark**
  - "Held-out" means **kept hidden during training**. After both models finished studying, they were given a final closed-book exam on 1,500 images they had **never seen before**. The scores from that exam are saved in `results/model_comparison.csv` and displayed in this table.
- **`Train 15000 / Val 1500 / Test 1500`**
  - Out of an 18,000-image subset (from the IIIT Kannada handwriting dataset):
    - **Train (15,000 images):** Study material. Both models look at these images and their correct Kannada labels thousands of times to learn handwriting patterns.
    - **Val / Validation (1,500 images):** Practice quizzes taken after each training round (*epoch*) to track progress and save the best checkpoint (`best_model` / `best_crnn.pt`).
    - **Test (1,500 images):** Final exam. Never used for training or tuning—only for fair final grading.
- **`seed=42`**
  - Computers pick "random" splits using a starting number called a **seed**. Fixing `seed=42` guarantees that every time you run the split, the exact same 15,000 / 1,500 / 1,500 images go into Train, Val, and Test so comparisons stay 100% fair and repeatable.

---

### The Two Models Compared

#### **TrOCR** (*Transformer OCR*)
- **What it is:** A two-part neural network (`VisionEncoderDecoderModel`):
  1. **Encoder (ViT — Vision Transformer):** Starts from Microsoft's pretrained English handwriting encoder (`microsoft/trocr-base-handwritten`). It splits the image into grid patches and extracts rich visual features.
  2. **Decoder (6-Layer Kannada Character Decoder):** A custom 6-layer Transformer that reads the visual features and generates the Kannada word **one character token at a time** (up to 38 tokens, using an 85-token Kannada vocabulary).

#### **CRNN** (*Convolutional Recurrent Neural Network + CTC*)
- **What it is:** A 3-stage pipeline built from scratch (`CRNN` in `models/ocr_models.py`):
  1. **CNN (Convolutional Neural Network):** Scans the image to detect curves, strokes, and Kannada character shapes, compressing height while keeping the left-to-right order of strokes.
  2. **BiLSTM (Bidirectional Long Short-Term Memory):** Reads those visual slices both **left-to-right and right-to-left** so the model understands context from neighboring strokes.
  3. **CTC (Connectionist Temporal Classification):** A smart alignment method that maps wide image slices to short words without needing boxes drawn around every letter. It outputs probabilities over **82 symbols** (`<BLANK>` + `-` + 80 Kannada characters/vowel signs/digits) and collapses repeats + blanks into the final Kannada word.

---

### Accuracy Metrics (How Well They Read)

| Metric | TrOCR | CRNN | What It Means in Simple Words |
|---|---:|---:|---|
| **CER (%)** — *Character Error Rate* | **3.52%** | **1.91%** | Out of every 100 Kannada characters (letters, vowel signs/matras, ottakshara/virama marks), how many were wrong (wrong letter, missing letter, or extra letter). **Lower is better.** CRNN makes under 2 mistakes per 100 characters! |
| **WER (%)** — *Word Error Rate* | **18.67%** | **13.2%** | Percentage of entire words that had **at least one** character mistake. Since each test image is 1 word, even 1 tiny vowel-sign error counts the whole word as wrong here. **Lower is better.** |
| **Exact Word Accuracy (%)** | **81.33%** | **86.8%** | Percentage of test words predicted **100% character-for-character perfectly**. Notice that `WER + Exact Word Accuracy = 100%`. Out of 1,500 unseen words, CRNN got ~1,302 completely right vs. ~1,220 for TrOCR. **Higher is better.** |

---

### Speed, Size & Hardware Metrics

| Metric | TrOCR | CRNN | What It Means in Simple Words |
|---|---:|---:|---|
| **Training Time (s)** | **2,501.68 s** (~41.7 min) | **2,144.02 s** (~35.7 min) | Total time spent training on a GPU (`cuda`). TrOCR trained for **5 epochs** (batch size 16), while CRNN trained for **15 epochs** (batch size 32). |
| **Test Inference Time (s, N=1500)** | **41.33 s** | **10.34 s** | Total time needed to read all **1,500 test images** (`N=1500`) on GPU. CRNN finished **~4× faster**. |
| **Inference Latency (ms/image)** | **27.55 ms** | **6.89 ms** | Average time to read **one single word image** in milliseconds (`1000 ms = 1 second`). `41.33 s ÷ 1500 = 27.55 ms` for TrOCR; `10.34 s ÷ 1500 = 6.89 ms` for CRNN. **Lower is faster.** |
| **Total Parameters** | **113,528,832** (~113.5M) | **8,749,266** (~8.75M) | Total number of tunable numbers ("weights") inside each model's brain. TrOCR is **~13× bigger** than CRNN. |
| **Train Peak GPU Memory (GB)** | **5.8 GB** | **3.12 GB** | Maximum graphics card memory (VRAM) used while training. Larger models and bigger image resolutions need more VRAM. |
| **Test Peak GPU Memory (GB)** | **0.98 GB** | **0.81 GB** | Maximum graphics card memory used just for making predictions (no training). |

---

## 4. Other Terms You Will See in the Web App & Terminal

- **Ground Truth (Original Text):** The real, human-verified Kannada word written in the image. If you type this into the web app's optional box, it scores both models live.
- **Character Accuracy (%):** Shown on the live prediction cards (`max(0, (1 - CER) × 100)`). If CER is `2%`, Character Accuracy is `98%`.
- **Character Diff:** Visual comparison showing exactly which characters matched, were replaced, were missed (deleted), or were extra (inserted).
- **Unicode NFC Normalization:** Kannada characters are built from combinations of base letters and vowel signs (`ಾ`, `ಿ`, `್`, etc.). `NFC` normalization converts text to one consistent standard format before comparing predictions so two visually identical words never fail due to hidden encoding differences.
- **Preprocessed Model Inputs:** Each model expects images in a specific format before reading them:
  - **TrOCR (`384×384 RGB Letterbox`):** Keeps the word's proportions, resizes it to fit inside a `384×384` white square, and feeds it in color (RGB).
  - **CRNN (`64×512 Grayscale Right-Padded`):** Converts to black-and-white (grayscale), scales height to `64` pixels, and pads any extra width on the right up to `512` pixels with white.
- **FastAPI & Uvicorn (`http://127.0.0.1:8000`):** **FastAPI** is the Python backend (`webapp/server.py`) that runs the models, and **Uvicorn** is the local web server hosting it on your computer (`127.0.0.1` means "this laptop only", port `8000`).
- **Device (`cpu` vs `cuda`):** Training was done on `cuda` (an NVIDIA GPU in Google Colab). On your laptop, the web app runs on `cpu` (or `cuda` automatically if your laptop has a compatible NVIDIA GPU).
- **`GET /favicon.ico 404 Not Found` (in terminal logs):** Completely harmless—browsers automatically ask for a small tab icon (`favicon.ico`), and since this app doesn't include one, the server logs `404` for that icon while everything else works normally (`200 OK`).

---

## 5. Key Takeaway: Which Model Won and Why?

On this 15,000-word handwritten Kannada benchmark, **CRNN outperformed TrOCR across every metric**:
- **More accurate:** `86.8%` exact word accuracy vs. `81.33%` (and nearly half the character error rate: `1.91%` vs. `3.52%`).
- **4× faster:** `6.89 ms` per word vs. `27.55 ms`.
- **13× smaller & lighter:** `8.75M` parameters vs. `113.53M`, using less memory.

**Why did the smaller model beat the bigger Transformer?**
1. **Different starting point:** TrOCR's vision encoder was originally pretrained on *English* handwriting, and its Kannada decoder had to learn Kannada from scratch on only 15,000 examples. Large Transformers typically need huge datasets (hundreds of thousands or millions of samples) to reach their full potential.
2. **Built for the job:** CRNN's CNN + BiLSTM + CTC design is naturally suited for reading cropped single words left-to-right, so it learns Kannada strokes and character combinations much more data-efficiently on 15,000 images.
