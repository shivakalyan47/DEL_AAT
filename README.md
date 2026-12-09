# Kannada Handwritten OCR — TrOCR vs. CRNN (`DEL_AAT`)

End-to-end Kannada handwritten word-level Optical Character Recognition (OCR) comparing a **Vision Encoder-Decoder Transformer (TrOCR)** and a **Convolutional Recurrent Neural Network with CTC loss (CRNN)**, complete with training notebooks, evaluation reports, visualizations, and a local FastAPI comparison web app.

![Combined Overview](graphs/combined_overview.png)

---

## Benchmark Results (15k Train / 1.5k Val / 1.5k Test)

| Model | Architecture | Parameters | Test CER | Test WER | Exact Accuracy | Inference (1,500 imgs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CRNN** | 5-Block CNN + 2-Layer BiLSTM + CTC | 8,749,266 | **1.91%** | **13.20%** | **86.80%** | **10.34 s** |
| **TrOCR** | Pretrained Handwritten ViT + 6L Kannada Char Decoder | 113,528,832 | 3.52% | 18.67% | 81.33% | 41.33 s |

---

## Deploy & Run Locally

### Prerequisites
- **Python 3.10+** (`python --version`)
- **pip** (`pip --version`)
- Optional: NVIDIA GPU with CUDA for faster inference (CPU works out of the box too)

> **Why aren't the model weights directly in the Git branch?**
> GitHub blocks files larger than 100 MB in Git branches (`model.safetensors` is 433 MB). All trained weights and the ready-to-run portable bundle are hosted on the **[v1.0.0 GitHub Release](https://github.com/shivakalyan47/DEL_AAT/releases/tag/v1.0.0)** instead.

---

### Option 1: Fastest Setup (Portable ZIP from Releases)

1. Download **`Kannada_OCR_Portable.zip`** from the **[v1.0.0 Release page](https://github.com/shivakalyan47/DEL_AAT/releases/tag/v1.0.0)**.
2. Extract the ZIP anywhere on your computer (this already includes the webapp, configs, and both trained models).
3. Open a terminal inside the extracted `Kannada_OCR_Portable` folder and install dependencies:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   # source .venv/bin/activate

   pip install -r webapp/requirements.txt
   ```
4. Start the app:
   - **Windows:** Double-click `start_frontend.bat` (or run `python webapp/server.py` in your activated venv).
   - **macOS / Linux:**
     ```bash
     python webapp/server.py
     ```
5. Open **`http://127.0.0.1:8000`** in your browser.

---

### Option 2: Clone This Repository + Add Model Weights

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shivakalyan47/DEL_AAT.git
   cd DEL_AAT
   ```

2. **Download the two model weight files** from the **[v1.0.0 Release page](https://github.com/shivakalyan47/DEL_AAT/releases/tag/v1.0.0)** and place them into these exact folders:
   - `model.safetensors` → `Kannada_OCR_Portable/models/trocr/best_model/model.safetensors`
   - `best_crnn.pt` → `Kannada_OCR_Portable/models/crnn/best_crnn.pt`

3. **Create a virtual environment and install dependencies:**
   ```bash
   cd Kannada_OCR_Portable
   python -m venv .venv

   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   # source .venv/bin/activate

   pip install -r webapp/requirements.txt
   ```

4. **Start the server:**
   ```bash
   python webapp/server.py
   ```
   Wait ~15–20 seconds for TrOCR and CRNN to load into memory, then open **`http://127.0.0.1:8000`** in your browser.

---

### Server CLI Options & API Endpoints

You can customize the host, port, or model directory when launching `webapp/server.py`:

```bash
python webapp/server.py --host 0.0.0.0 --port 8080 --model-dir /path/to/models_root
```

- `GET /api/status` — Check whether TrOCR and CRNN are loaded and view benchmark metrics
- `POST /api/predict` — Upload an image (`image`, optional `ground_truth`, `max_new_tokens`) and compare TrOCR vs. CRNN predictions
- `POST /api/reload` — Reload models from disk (optionally passing `model_dir`)

---

### Troubleshooting

- **`Models not loaded` / HTTP 503 on `/api/predict`:** Verify `model.safetensors` is at `Kannada_OCR_Portable/models/trocr/best_model/model.safetensors` and `best_crnn.pt` is at `Kannada_OCR_Portable/models/crnn/best_crnn.pt`.
- **Port 8000 already in use:** Run `python webapp/server.py --port 8001` and open `http://127.0.0.1:8001`.
- **Slow `pip install torch` or CUDA mismatch:** Install the PyTorch wheel matching your system from [pytorch.org](https://pytorch.org/get-started/locally/) first, then run `pip install -r webapp/requirements.txt`.

---

## Repository Structure

- [`DEL_AAT_Kannada_OCR_GoogleDrive.ipynb`](DEL_AAT_Kannada_OCR_GoogleDrive.ipynb) — Full-dataset Google Colab + Google Drive training & evaluation notebook
- [`DEL_AAT_Kannada_OCR_GoogleDrive_Subset15k.ipynb`](DEL_AAT_Kannada_OCR_GoogleDrive_Subset15k.ipynb) — 15k-subset training & evaluation notebook
- [`guide.md`](guide.md) — Cell-by-cell execution guide for the Google Drive notebook
- [`PROJECT_AND_TERMS_EXPLAINED.md`](PROJECT_AND_TERMS_EXPLAINED.md) — Walkthrough of project concepts, metrics, and terminology
- [`Kannada_OCR_Portable/FINE_TUNE_AND_PORTABLE_GUIDE.md`](Kannada_OCR_Portable/FINE_TUNE_AND_PORTABLE_GUIDE.md) — Fine-tuning and portable deployment guide
- [`graphs/`](graphs) — Training curves, CER/WER/accuracy comparisons, and sample prediction visualizations
- [`reports/DEL_AAT_Kannada_OCR_Report.pdf`](reports/DEL_AAT_Kannada_OCR_Report.pdf) — Generated PDF evaluation report
- [`Kannada_OCR_Portable/`](Kannada_OCR_Portable) — Portable inference package & FastAPI web UI (`webapp/server.py`, `start_frontend.bat`)
