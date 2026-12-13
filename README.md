# LungVision AI

An educational prototype and preliminary chest X-ray decision-support web application built with **Flask**, **PyTorch DenseNet**, **Grad-CAM**, **SQLite**, and **FPDF2**.

> **Academic & Medical Disclaimer:** LungVision AI is strictly an educational college project and preliminary decision-support prototype. It does **not** provide medical diagnoses or replace professional clinical evaluation. Model confidence scores (`0–100%`) represent softmax scores over trained classes—not diagnostic probability or clinical accuracy—and Grad-CAM heatmaps highlight regions that influenced the model's output rather than proving disease presence.

## Project Structure
# LungVision AI

An educational prototype and preliminary chest X-ray decision-support web application built with **Flask**, **PyTorch DenseNet**, **Grad-CAM**, **SQLite**, and **FPDF2**.

> **Academic & Medical Disclaimer:** LungVision AI is strictly an educational college project and preliminary decision-support prototype. It does **not** provide medical diagnoses or replace professional clinical evaluation. Model confidence scores (`0–100%`) represent softmax scores over trained classes—not diagnostic probability or clinical accuracy—and Grad-CAM heatmaps highlight regions that influenced the model's output rather than proving disease presence.

## Project Structure

```text
Lung_Vision_AI/
├── app.py                  # Flask application & routes
├── requirements.txt
├── model/                  # Contract-formatted densenet_model.pth
├── modules/
│   ├── __init__.py
│   ├── authentication.py   # Registration, login, session & CSRF helpers
│   ├── database.py         # SQLite schema & per-user access control
│   ├── gradcam.py          # DenseNet Grad-CAM heatmap generation & overlay
│   ├── image_upload.py     # JPG/JPEG/PNG validation & safe upload storage
│   ├── model_contract.py   # Shared DenseNet + checkpoint schema contract
│   ├── prediction.py       # DenseNet inference & condition descriptions
│   ├── preprocessing.py    # Chest X-ray loading & tensor normalization
│   └── report.py           # Downloadable PDF report builder
├── database/
│   └── database.db         # SQLite database (users & analyses)
├── static/
│   ├── css/style.css
│   ├── images/heatmaps/
│   └── uploads/
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── dashboard.html
│   └── results.html
├── training/
│   ├── train_densenet.py   # Clean DenseNet training & fine-tuning CLI
│   └── install_multidisease_densenet.py
└── tests/
    ├── test_model_contract.py
    └── test_app_e2e.py

## Running the Web Application

```powershell
.\venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in your browser. Place a trained checkpoint at `model/densenet_model.pth` (or train one using `training/train_densenet.py`) to enable inference and Grad-CAM analysis.

## Training Usage

```powershell
.\venv\Scripts\python.exe training\train_densenet.py `
  --data-dir path\to\chest_xray_dataset `
  --arch densenet121 `
  --epochs 15 `
  --batch-size 16 `
  --use-class-weights `
  --output model\densenet_model.pth
```

## Running Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v
```
