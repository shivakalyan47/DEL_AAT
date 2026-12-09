# Kannada Handwritten OCR — TrOCR vs. CRNN (`DEL_AAT`)

End-to-end Kannada handwritten word-level Optical Character Recognition (OCR) comparing a **Vision Encoder-Decoder Transformer (TrOCR)** and a **Convolutional Recurrent Neural Network with CTC loss (CRNN)**, complete with training notebooks, evaluation reports, visualizations, and a local FastAPI comparison web app.

![Combined Overview](graphs/combined_overview.png)

## Benchmark Results (15k Train / 1.5k Val / 1.5k Test)

| Model | Architecture | Parameters | Test CER | Test WER | Exact Accuracy | Inference (1,500 imgs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CRNN** | 5-Block CNN + 2-Layer BiLSTM + CTC | 8,749,266 | **1.91%** | **13.20%** | **86.80%** | **10.34 s** |
| **TrOCR** | Pretrained Handwritten ViT + 6L Kannada Char Decoder | 113,528,832 | 3.52% | 18.67% | 81.33% | 41.33 s |

## Repository Structure

- `DEL_AAT_Kannada_OCR_GoogleDrive.ipynb` — Full-dataset Google Colab + Google Drive training & evaluation notebook
- `DEL_AAT_Kannada_OCR_GoogleDrive_Subset15k.ipynb` — 15k-subset training & evaluation notebook
- `guide.md` — Cell-by-cell execution guide for the Google Drive notebook
- `PROJECT_AND_TERMS_EXPLAINED.md` — Walkthrough of project concepts, metrics, and terminology
- `graphs/` — Training curves, CER/WER/accuracy comparisons, and sample prediction visualizations
- `reports/DEL_AAT_Kannada_OCR_Report.pdf` — Generated PDF evaluation report
- `Kannada_OCR_Portable/` — Portable inference package & FastAPI web UI (`webapp/server.py`, `start_frontend.bat`)

## Running the Web App Locally

> **Note on Large Files:** Pretrained model weights (`model.safetensors`, `best_crnn.pt`), the `Kannada_OCR_Portable.zip` bundle, and the `test/images/` dataset are excluded from Git due to GitHub file size limits. Download them from the **GitHub Releases** page (or your Google Drive backup) and place them as shown below:
> - `Kannada_OCR_Portable/models/trocr/best_model/model.safetensors`
> - `Kannada_OCR_Portable/models/crnn/best_crnn.pt`

1. Install Python dependencies:
   ```bash
   pip install -r Kannada_OCR_Portable/webapp/requirements.txt
   ```
2. Start the FastAPI server:
   - **Windows:** Double-click `Kannada_OCR_Portable/start_frontend.bat`
   - **CLI:**
     ```bash
     cd Kannada_OCR_Portable
     python webapp/server.py
     ```
3. Open `http://127.0.0.1:8000` in your browser.
