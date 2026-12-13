# LungVision AI — Setting Up on Another Laptop via GitHub

This guide explains how to clone the **LungVision AI** repository from GitHub onto another laptop, configure the environment, place the model checkpoint, and launch the application.

> **Educational Prototype Notice:** LungVision AI is an educational college project and preliminary decision-support prototype only. It does **not** provide medical diagnosis or replace professional clinical evaluation.

---

## 1. Prerequisites on the New Laptop

* **Python 3.10+** installed and added to `PATH`
* **Git** installed (`git --version`)
* **Model Checkpoint (`model/densenet_model.pth`):** Because large `.pth` model weights and local SQLite databases (`database/*.db`) are typically excluded from Git via `.gitignore`, keep a copy of `model/densenet_model.pth` ready (via USB, Google Drive, or training CLI) to place into `model/` after cloning.

---

## 2. Clone the Repository

Open PowerShell (or Terminal on macOS/Linux) in the folder where you want to store the project and clone your branch (`new` or `main`):

```powershell
git clone -b new https://github.com/AadilRahman5379/Lung_Vision_AI.git
cd Lung_Vision_AI
```

*(If your default branch on GitHub is `main`, run `git clone https://github.com/AadilRahman5379/Lung_Vision_AI.git` instead.)*

---

## 3. Create Virtual Environment & Install Dependencies

### Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux (bash/zsh)
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 4. Place the Model Checkpoint & Initialize Database

1. Copy your contract-formatted `densenet_model.pth` into the `model/` directory (`model/densenet_model.pth`).
   * *Alternative:* If you want to train a new checkpoint locally, run:
     ```powershell
     .\venv\Scripts\python.exe training\train_densenet.py `
       --data-dir path\to\chest_xray_dataset `
       --arch densenet121 `
       --epochs 15 `
       --batch-size 16 `
       --use-class-weights `
       --output model\densenet_model.pth
     ```
2. Ensure the `database/` folder exists—`app.py` automatically creates and initializes `database/database.db` on first startup if it is not already present.

---

## 5. Run Verification Tests & Start the App

1. **Run `pytest` to confirm everything works on the new laptop:**
   ```powershell
   .\venv\Scripts\python.exe -m pytest -v
   ```
2. **Start the Flask server:**
   ```powershell
   .\venv\Scripts\python.exe app.py
   ```
3. Visit `http://127.0.0.1:5000` in your browser, register a local account, and test chest X-ray upload, Grad-CAM visualization, and PDF report export.

---

## 6. Syncing Future Changes with GitHub

* **Pull latest updates onto this laptop:**
  ```powershell
  git pull origin new
  ```
* **Push new work made on this laptop back to GitHub:**
  ```powershell
  git status
  git add .
  git commit -m "Describe your update"
  git push origin new
  ```