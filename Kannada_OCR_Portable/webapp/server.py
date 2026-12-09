"""
FastAPI backend for Kannada Handwritten OCR Model Comparison (TrOCR vs CRNN).

Connects an HTML/CSS/JS frontend to the trained models exported inside
`DEL_AAT_deliverables.zip` (TrOCR + CRNN) without requiring retraining.
"""

from __future__ import annotations

import argparse
import base64
import csv
import difflib
import io
import json
import os
import sys
import time
import unicodedata
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from transformers import PreTrainedTokenizerFast, ViTImageProcessor, VisionEncoderDecoderModel

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
STATIC_DIR = BASE_DIR / "static"


def norm_text(s: str) -> str:
    return unicodedata.normalize("NFC", str(s).strip())


def preprocess_trocr_pil(im: Image.Image, size: int = 384) -> Image.Image:
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    sc = min(size / w, size / h)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    im_r = im.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im_r, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def preprocess_crnn_arr(
    im: Image.Image, target_h: int = 64, max_w: int = 512
) -> tuple[np.ndarray, int, Image.Image]:
    im = ImageOps.exif_transpose(im).convert("L")
    w, h = im.size
    nw = min(max_w, max(1, int(round(w * (target_h / h)))))
    im_r = im.resize((nw, target_h), Image.Resampling.BICUBIC)
    canvas = Image.new("L", (max_w, target_h), 255)
    canvas.paste(im_r, (0, 0))
    arr = (np.array(canvas, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return arr, nw, canvas


def pil_to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def decode_trocr_ids(gen_ids: torch.Tensor, kn_tok: PreTrainedTokenizerFast) -> list[str]:
    spec = set(kn_tok.all_special_tokens)
    out = []
    for g in gen_ids:
        toks = [t for t in kn_tok.convert_ids_to_tokens(g.tolist()) if t not in spec]
        out.append(unicodedata.normalize("NFC", "".join(toks)))
    return out


class FallbackCRNN(nn.Module):
    """Exact replica of CRNN from models/ocr_models.py."""

    def __init__(self, num_classes: int = 83):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (4, 1), padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
        )
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, dropout=0.2)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)
        seq, _ = self.rnn(f)
        return self.fc(self.drop(seq))


def ctc_greedy_decode(
    logits: torch.Tensor, in_lens: torch.Tensor, idx2char: dict[int, str]
) -> list[str]:
    preds_idx = logits.argmax(dim=-1).cpu().numpy()
    out = []
    for b in range(preds_idx.shape[1]):
        prev, chars = -1, []
        for t in range(int(in_lens[b])):
            c = int(preds_idx[t, b])
            if c != 0 and c != prev:
                chars.append(idx2char[c])
            prev = c
        out.append(unicodedata.normalize("NFC", "".join(chars)))
    return out


def _is_valid_deliverables_dir(path: Path) -> bool:
    return (
        (path / "models" / "trocr" / "best_model").is_dir()
        and (path / "models" / "crnn" / "best_crnn.pt").is_file()
        and (path / "preprocessing" / "trocr_image_processor").is_dir()
        and (path / "preprocessing" / "crnn_vocab.json").is_file()
    )


def resolve_deliverables_dir(explicit_dir: str | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser().resolve())
    env_dir = os.environ.get("DEL_AAT_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser().resolve())

    candidates.extend(
        [
            PROJECT_ROOT / "deliverables",
            PROJECT_ROOT / "DEL_AAT_deliverables",
            PROJECT_ROOT / "DEL_AAT_15k",
            PROJECT_ROOT,
            BASE_DIR / "deliverables",
        ]
    )

    for c in candidates:
        if c.is_dir() and _is_valid_deliverables_dir(c):
            return c
        # Check one level deeper in case zip extracted into a nested folder
        if c.is_dir():
            for sub in c.iterdir():
                if sub.is_dir() and _is_valid_deliverables_dir(sub):
                    return sub

    # Auto-extract DEL_AAT_deliverables.zip if placed in project root or webapp/
    for zip_candidate in [
        PROJECT_ROOT / "DEL_AAT_deliverables.zip",
        BASE_DIR / "DEL_AAT_deliverables.zip",
    ]:
        if zip_candidate.is_file():
            target_dir = PROJECT_ROOT / "deliverables"
            target_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Extracting {zip_candidate} -> {target_dir} ...")
            with zipfile.ZipFile(zip_candidate, "r") as zf:
                zf.extractall(target_dir)
            if _is_valid_deliverables_dir(target_dir):
                return target_dir
            for sub in target_dir.iterdir():
                if sub.is_dir() and _is_valid_deliverables_dir(sub):
                    return sub

    return None


def compute_char_diff(reference: str, prediction: str) -> list[dict[str, str]]:
    matcher = difflib.SequenceMatcher(None, list(reference), list(prediction))
    ops: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            ops.append({"op": "equal", "text": prediction[j1:j2]})
        elif tag == "replace":
            ops.append(
                {
                    "op": "replace",
                    "expected": reference[i1:i2],
                    "text": prediction[j1:j2],
                }
            )
        elif tag == "insert":
            ops.append({"op": "insert", "text": prediction[j1:j2]})
        elif tag == "delete":
            ops.append({"op": "delete", "expected": reference[i1:i2], "text": ""})
    return ops


def evaluate_prediction(gt_norm: str, pred_norm: str) -> dict[str, Any]:
    ref_eval = gt_norm if gt_norm else " "
    cer = float(jiwer.cer(ref_eval, pred_norm))
    wer = float(jiwer.wer(ref_eval, pred_norm))
    char_acc = max(0.0, (1.0 - cer) * 100.0)
    exact_match = gt_norm == pred_norm
    return {
        "cer_pct": round(cer * 100.0, 2),
        "wer_pct": round(wer * 100.0, 2),
        "char_accuracy_pct": round(char_acc, 2),
        "exact_match": bool(exact_match),
        "diff": compute_char_diff(gt_norm, pred_norm),
    }


class OCRModelRegistry:
    def __init__(self) -> None:
        self.loaded: bool = False
        self.error: str | None = None
        self.model_dir: Path | None = None
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.kn_tok: PreTrainedTokenizerFast | None = None
        self.vit_proc: ViTImageProcessor | None = None
        self.trocr: VisionEncoderDecoderModel | None = None
        self.crnn: nn.Module | None = None
        self.char2idx: dict[str, int] = {}
        self.idx2char: dict[int, str] = {}
        self.max_new_tokens: int = 38
        self.benchmark: dict[str, Any] | None = None
        self.comparison_rows: list[dict[str, Any]] = []
        self.run_config: dict[str, Any] | None = None
        self.trocr_params: int = 0
        self.crnn_params: int = 0

    def load(self, explicit_dir: str | None = None) -> None:
        self.loaded = False
        self.error = None
        model_dir = resolve_deliverables_dir(explicit_dir)
        self.model_dir = model_dir

        if model_dir is None:
            self.error = (
                "Trained deliverables folder not found. Download DEL_AAT_deliverables.zip "
                f"from Google Drive and extract it into '{PROJECT_ROOT / 'deliverables'}' "
                f"(or place DEL_AAT_deliverables.zip in '{PROJECT_ROOT}')."
            )
            print(f"[WARN] {self.error}")
            return

        try:
            print(f"[INFO] Loading models from: {model_dir} on device={self.device}")
            trocr_dir = model_dir / "models" / "trocr" / "best_model"
            proc_dir = model_dir / "preprocessing" / "trocr_image_processor"
            crnn_ckpt = model_dir / "models" / "crnn" / "best_crnn.pt"
            vocab_path = model_dir / "preprocessing" / "crnn_vocab.json"
            models_py_dir = model_dir / "models"

            if (models_py_dir / "ocr_models.py").is_file() and str(models_py_dir) not in sys.path:
                sys.path.insert(0, str(models_py_dir))
            try:
                from ocr_models import CRNN as ImportedCRNN  # type: ignore
                crnn_cls = ImportedCRNN
            except Exception:
                crnn_cls = FallbackCRNN

            # Load preprocess_config for max_target_len if available
            pcfg_path = model_dir / "preprocessing" / "preprocess_config.json"
            if pcfg_path.is_file():
                with open(pcfg_path, "r", encoding="utf-8") as f:
                    pcfg = json.load(f)
                self.max_new_tokens = max(20, int(pcfg.get("max_target_len", 40)) - 2)

            # 1. Load TrOCR
            self.kn_tok = PreTrainedTokenizerFast.from_pretrained(str(trocr_dir))
            self.vit_proc = ViTImageProcessor.from_pretrained(str(proc_dir))
            self.trocr = VisionEncoderDecoderModel.from_pretrained(str(trocr_dir)).to(
                self.device
            )
            self.trocr.eval()
            self.trocr_params = int(sum(p.numel() for p in self.trocr.parameters()))

            # 2. Load CRNN
            with open(vocab_path, "r", encoding="utf-8") as f:
                cv = json.load(f)
            self.char2idx = cv["char2idx"]
            self.idx2char = {int(k): v for k, v in cv["idx2char"].items()}

            self.crnn = crnn_cls(len(self.char2idx)).to(self.device)
            try:
                state = torch.load(crnn_ckpt, map_location=self.device, weights_only=True)
            except TypeError:
                state = torch.load(crnn_ckpt, map_location=self.device)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            self.crnn.load_state_dict(state)
            self.crnn.eval()
            self.crnn_params = int(sum(p.numel() for p in self.crnn.parameters()))

            # 3. Load optional test benchmark results
            mc_json = model_dir / "results" / "model_comparison.json"
            if mc_json.is_file():
                with open(mc_json, "r", encoding="utf-8") as f:
                    self.benchmark = json.load(f)

            mc_csv = model_dir / "results" / "model_comparison.csv"
            if mc_csv.is_file():
                with open(mc_csv, "r", encoding="utf-8") as f:
                    self.comparison_rows = list(csv.DictReader(f))

            rc_json = model_dir / "results" / "active_run_config.json"
            if rc_json.is_file():
                with open(rc_json, "r", encoding="utf-8") as f:
                    self.run_config = json.load(f)

            self.loaded = True
            print(
                f"[OK] Both models loaded! TrOCR params={self.trocr_params:,}, "
                f"CRNN params={self.crnn_params:,}"
            )
        except Exception as exc:
            self.loaded = False
            self.error = f"Failed to load models from '{model_dir}': {exc}"
            print(f"[ERROR] {self.error}")

    def predict(
        self,
        pil_image: Image.Image,
        ground_truth: str = "",
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        if not self.loaded:
            raise RuntimeError(self.error or "Models are not loaded.")

        assert self.kn_tok is not None
        assert self.vit_proc is not None
        assert self.trocr is not None
        assert self.crnn is not None

        tok_limit = max_new_tokens or self.max_new_tokens
        orig_w, orig_h = ImageOps.exif_transpose(pil_image).size

        # --- Model A: TrOCR ---
        trocr_pil = preprocess_trocr_pil(pil_image, size=384)
        pv = self.vit_proc(
            images=trocr_pil, do_resize=False, return_tensors="pt"
        ).pixel_values.to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = self.trocr.generate(pv, max_new_tokens=tok_limit)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        trocr_ms = (time.perf_counter() - t0) * 1000.0
        trocr_pred = decode_trocr_ids(gen_ids, self.kn_tok)[0]

        # --- Model B: CRNN ---
        crnn_arr, nw, crnn_pil = preprocess_crnn_arr(pil_image, target_h=64, max_w=512)
        crnn_tensor = torch.from_numpy(crnn_arr).unsqueeze(0).unsqueeze(0).to(self.device)
        in_len = torch.tensor([min(128, max(1, nw // 4))], dtype=torch.long)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.crnn(crnn_tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        crnn_ms = (time.perf_counter() - t0) * 1000.0
        crnn_pred = ctc_greedy_decode(logits, in_len, self.idx2char)[0]

        gt_clean = norm_text(ground_truth) if ground_truth and ground_truth.strip() else ""
        has_gt = len(gt_clean) > 0

        trocr_res: dict[str, Any] = {
            "prediction": trocr_pred,
            "latency_ms": round(trocr_ms, 2),
            "char_count": len(trocr_pred),
        }
        crnn_res: dict[str, Any] = {
            "prediction": crnn_pred,
            "latency_ms": round(crnn_ms, 2),
            "char_count": len(crnn_pred),
        }

        comparison: dict[str, Any] = {
            "has_ground_truth": has_gt,
            "ground_truth": gt_clean,
            "models_agree": trocr_pred == crnn_pred,
            "faster_model": "CRNN" if crnn_ms <= trocr_ms else "TrOCR",
            "accuracy_winner": None,
        }

        if has_gt:
            trocr_metrics = evaluate_prediction(gt_clean, trocr_pred)
            crnn_metrics = evaluate_prediction(gt_clean, crnn_pred)
            trocr_res["metrics"] = trocr_metrics
            crnn_res["metrics"] = crnn_metrics

            if trocr_metrics["cer_pct"] < crnn_metrics["cer_pct"]:
                comparison["accuracy_winner"] = "TrOCR"
            elif crnn_metrics["cer_pct"] < trocr_metrics["cer_pct"]:
                comparison["accuracy_winner"] = "CRNN"
            else:
                comparison["accuracy_winner"] = "Tie"

        return {
            "image_info": {
                "width": orig_w,
                "height": orig_h,
                "trocr_preview": pil_to_data_url(trocr_pil),
                "crnn_preview": pil_to_data_url(crnn_pil),
            },
            "trocr": trocr_res,
            "crnn": crnn_res,
            "comparison": comparison,
        }


registry = OCRModelRegistry()
CLI_MODEL_DIR: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    registry.load(CLI_MODEL_DIR)
    yield


app = FastAPI(
    title="Kannada Handwritten OCR Comparison API",
    description="TrOCR vs CRNN local inference and accuracy comparison backend",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/status")
def get_status():
    return {
        "loaded": registry.loaded,
        "error": registry.error,
        "model_dir": str(registry.model_dir) if registry.model_dir else None,
        "expected_dir": str(PROJECT_ROOT / "deliverables"),
        "device": str(registry.device),
        "trocr": {
            "vocab_size": len(registry.kn_tok) if registry.kn_tok else None,
            "total_params": registry.trocr_params,
        },
        "crnn": {
            "vocab_size": len(registry.char2idx) if registry.char2idx else None,
            "total_params": registry.crnn_params,
        },
        "run_config": registry.run_config,
        "comparison_rows": registry.comparison_rows,
        "benchmark": registry.benchmark,
    }


@app.post("/api/reload")
def reload_models(model_dir: str | None = None):
    registry.load(model_dir or CLI_MODEL_DIR)
    return get_status()


@app.post("/api/predict")
async def predict_image(
    image: UploadFile = File(...),
    ground_truth: str = Form(""),
    max_new_tokens: int = Form(38),
):
    if not registry.loaded:
        raise HTTPException(status_code=503, detail=registry.error or "Models not loaded.")

    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    try:
        pil_img = Image.open(io.BytesIO(raw))
        pil_img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    return registry.predict(
        pil_img,
        ground_truth=ground_truth,
        max_new_tokens=max(8, min(64, int(max_new_tokens))),
    )


def main() -> None:
    global CLI_MODEL_DIR
    import uvicorn

    parser = argparse.ArgumentParser(description="Run Kannada OCR HTML Comparison Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Path to extracted DEL_AAT_deliverables directory",
    )
    args = parser.parse_args()
    CLI_MODEL_DIR = args.model_dir
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
