# Kannada Handwritten OCR — HTML Comparison Frontend

This web app connects a pure **HTML / CSS / JavaScript** frontend to your trained **TrOCR** and **CRNN** models from `DEL_AAT_deliverables.zip` without rerunning any training.

## Folder Setup (On This Laptop or Another Laptop)

1. Download **`DEL_AAT_deliverables.zip`** from your Google Drive:
   `/MyDrive/DEL_AAT_Kannada_OCR/DEL_AAT_15k/DEL_AAT_deliverables.zip`
2. Copy the `del 2` folder (or just `webapp/` + `DEL_AAT_deliverables.zip`) to any laptop.
3. Either:
   - **Option A (Automatic):** Place `DEL_AAT_deliverables.zip` directly inside the `del 2` folder. On first startup, `webapp/server.py` automatically extracts it into `deliverables/`.
   - **Option B (Manual):** Extract `DEL_AAT_deliverables.zip` into `deliverables/` inside the `del 2` folder so `deliverables/models/trocr/best_model/` and `deliverables/models/crnn/best_crnn.pt` exist.
   - **Option C (Custom path):** Pass `--model-dir "C:\path\to\extracted\folder"` when starting `server.py`.

## Install & Run

If running on a brand-new laptop, install Python 3.10+ and run:

```powershell
pip install -r webapp/requirements.txt
```

Start the backend + HTML frontend:

```powershell
python webapp/server.py
```

Or double-click `start_frontend.bat` on Windows.

Then open your browser to:
`http://127.0.0.1:8000`
