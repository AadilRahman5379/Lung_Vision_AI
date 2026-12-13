# LungVision AI — USB Transfer & Local Setup Guide

This guide explains how to copy the **LungVision AI** project onto another computer via USB and set up a clean Python virtual environment so everything runs reliably.

> **Educational Prototype Notice:** LungVision AI is an educational college project and preliminary decision-support prototype only. It does **not** provide medical diagnosis or replace professional clinical evaluation.

---

## 1. What to Copy vs. What to Exclude

When copying the project folder onto your USB drive:

* **Copy these files and folders:**
  * `app.py`
  * `requirements.txt`
  * `modules/`
  * `templates/`
  * `static/` (including `css/`, `images/heatmaps/`, and `uploads/`)
  * `training/`
  * `tests/`
  * `model/densenet_model.pth` (your contract-formatted checkpoint)
  * `database/database.db` (if you want to keep existing users and analysis history)
  * `README.md` and `PROJECT_REVIEW_HANDOFF.md`
* **Skip or delete on the new computer:**
  * `venv/` — Virtual environments hardcode paths to the original computer's Python installation and often break when copied across machines. Always recreate `venv` on the target computer.
  * `__pycache__/` and `.pytest_cache/` — Temporary Python cache folders.
  * `model/densenet_model.pth.bak` — Optional backup file (keep outside the active project folder if not needed).

---

## 2. Setup Steps on the Target Computer (Windows PowerShell)

1. **Copy the project folder** from the USB drive onto your local disk (for example, `C:\Users\<YourName>\Projects\Lung_Vision_AI`).
2. **Open PowerShell** inside the `Lung_Vision_AI` folder.
3. **Remove any copied `venv` folder** if one came over from the USB drive:
   ```powershell
   if (Test-Path .\venv) { Remove-Item -Recurse -Force .\venv }
   ```
4. **Create a fresh virtual environment and activate it:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or invoke `.\venv\Scripts\python.exe` directly without activating.)*
5. **Install required dependencies:**
   ```powershell
   .\venv\Scripts\python.exe -m pip install --upgrade pip
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

---

## 3. Verify Model, Tests & Web Application

1. **Verify the DenseNet checkpoint loads cleanly:**
   ```powershell
   @'
   from modules.model_contract import load_checkpoint_for_inference
   _, meta = load_checkpoint_for_inference("model/densenet_model.pth", device="cpu")
   print("Architecture:", meta.architecture, "| Classes:", meta.class_names)
   '@ | .\venv\Scripts\python.exe -
   ```
2. **Run the automated test suite:**
   ```powershell
   .\venv\Scripts\python.exe -m pytest -v
   ```
3. **Start the Flask web application:**
   ```powershell
   .\venv\Scripts\python.exe app.py
   ```
4. Open `http://127.0.0.1:5000` in your browser, log in or register an account, upload a chest X-ray (`JPG`, `JPEG`, or `PNG`), and verify Grad-CAM heatmap generation and PDF report downloads.