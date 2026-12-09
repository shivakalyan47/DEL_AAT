@echo off
cd /d "%~dp0"
echo Starting Kannada OCR Comparison Server...
echo Please wait ~15-20 seconds for TrOCR and CRNN models to load.
start "" /min powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/status' -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Seconds 1 }"
python webapp\server.py
pause
