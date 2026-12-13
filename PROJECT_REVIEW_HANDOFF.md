# LungVision AI - Review and Change Handoff

Review date: 2026-12-13


## Current Status & Notes

- **Checkpoint Format:** Ensure `model/densenet_model.pth` matches the schema expected by `modules/model_contract.py` (`load_checkpoint_for_inference()`), and keep any raw/backup `.pth`/`.bak` files organized cleanly.
- **Storage & Access Control:** Verify upload and heatmap file paths, record ownership checks, and test coverage whenever modifying routes, storage locations, or templates.
- **Verification:** Run `.\venv\Scripts\python.exe -m pytest -v` after code or template changes and confirm UI rendering in the browser.

## Scope & Guardrails

- **Academic Context:** Individual student project under the BCA (Honours) Software Development Lab (`MG6SECBCA300`) framework.
- **Educational Prototype Notice:** LungVision AI is a preliminary decision-support prototype and educational tool, not a clinical diagnostic system. Softmax confidence scores are not medical probabilities or diagnostic accuracy, and Grad-CAM visualizations highlight influential regions rather than proving disease presence.
- **Label Discipline:** Only present condition labels/categories that the trained and evaluated checkpoint actually supports.

## Executive summary

The tracked source tree is clean relative to Git HEAD. Two training/import scripts are untracked: `training/import_hf_densenet.py` and `training/install_multidisease_densenet.py`. The working test suite passes (6 tests), but the model checkpoint currently present at `model/densenet_model.pth` does **not** load through the application's checkpoint loader. Therefore, a green test run does not currently prove that the local app can run inference with its real checkpoint.

Do not treat this as a clinical application. It is an educational prototype; scores are model softmax outputs, not calibrated disease probabilities, and Grad-CAM is not clinical evidence.

## Current architecture and request flow

1. `app.py` creates the Flask app, applies configuration, initializes SQLite, and registers routes.
2. Registration/login use the SQLite helpers in `modules/database.py`, Werkzeug password hashing, session-backed authentication and CSRF helpers in `modules/authentication.py`.
3. Authenticated users submit a JPG/JPEG/PNG. `modules/image_upload.py` checks the extension, decoded image format, and byte limit, then saves a UUID-named file.
4. `modules/prediction.py` loads a checkpoint using the shared contract in `modules/model_contract.py`, preprocesses through `modules/preprocessing.py`, and returns class scores.
5. `modules/gradcam.py` uses the checkpoint's configured target-layer path to create a heatmap. The analysis and relative file paths are stored in SQLite.
6. Results and PDFs are scoped to the logged-in owner by `get_user_analysis`; PDF generation is in `modules/report.py`.
7. `training/train_densenet.py` builds ImageFolder datasets, trains a supported DenseNet, and writes a contract-wrapped checkpoint.

`modules/model_contract.py` is the integration boundary for training, checkpoint import, inference, and Grad-CAM. Keep checkpoint metadata and preprocessing assumptions aligned there rather than adding independent conventions to callers.

## Architecture & Core Components

- **Web & Auth:** `app.py` and `modules/authentication.py` handle routes, session-backed login/registration, and CSRF checks.
- **Upload & Preprocessing:** `modules/image_upload.py` validates `JPG`/`JPEG`/`PNG` uploads and file size; `modules/preprocessing.py` resizes, normalizes, and converts images into tensors.
- **Checkpoint Contract, Inference & Grad-CAM:** `modules/model_contract.py`, `modules/prediction.py`, and `modules/gradcam.py` manage checkpoint loading, DenseNet inference, and Grad-CAM overlay generation.
- **Persistence & PDF Reporting:** `modules/database.py` stores user and analysis records in SQLite (`database/database.db`) with per-user access scoping; `modules/report.py` builds downloadable PDF reports.
- **Frontend & Styles:** `templates/base.html`, `templates/login.html`, `templates/dashboard.html`, `templates/results.html`, and `static/css/style.css` render authentication, upload/preview, analysis history, multi-condition badges, and result views.

## Findings (prioritized)

### P1 - The checked-in/local model artifact is incompatible with inference

- The local `model/densenet_model.pth` contains `arch`, `state_dict`, `image_size`, `class_names`, `mean`, and `std`.
- `load_checkpoint_for_inference()` in `modules/model_contract.py` expects contract checkpoints with `model_state_dict`. For a bare state dict, it requires a sidecar `model_meta.json` or explicitly supplied class names. It does not interpret the legacy wrapper above.
- Verified by loading the actual file: `load_checkpoint_for_inference()` raises `ValueError: Checkpoint metadata is missing required 'class_names'.`
- `get_loaded_model_info()` catches that error and returns `None`, so the dashboard displays “No trained model checkpoint” and disables analysis even though the file exists.
- The current E2E tests create a new contract-compliant synthetic checkpoint, so they do not detect this real-artifact failure.

**Safe next step:** choose one checkpoint format and make the producer and consumer agree. Prefer converting the installer to call `save_checkpoint()` with a validated `ModelMetadata`, or add a deliberate legacy adapter that maps `arch`/`state_dict`/`image_size` into the contract. Test loading the converted artifact and running one inference. Keep strict classifier-shape and label-order checks; do not silently guess labels.

### P1 - X-rays and heatmaps are placed under Flask's public static directory

- Uploads are written to `static/uploads/<user_id>/...`; Grad-CAM files are written to `static/images/heatmaps/<user_id>/...`.
- `templates/results.html` links directly to both through `url_for('static', ...)`. Flask static assets are served without checking the signed-in user or record owner.
- The result and PDF routes enforce ownership, but direct static-file requests bypass those checks. UUID filenames reduce guessability but do not make a public static URL private.

**Safe next step:** if these images must be private, store them outside the public static tree and serve them through authenticated routes that check record ownership. Update templates and PDF path resolution together. Add tests for unauthenticated access and cross-user access before changing storage paths. Avoid a one-sided move that breaks existing database references.

### P1 - `training/install_multidisease_densenet.py` emits the incompatible legacy checkpoint

- The script writes the format described in the first finding (`state_dict`, `arch`, `image_size`) rather than using the shared checkpoint contract. This appears consistent with the local `.pth` artifact.
- It imports `torchxrayvision`, which is not declared in `requirements.txt`.
- It maps outputs from a multi-label source model into a single softmax classifier and synthesizes a “Normal” head by negating the mean disease weights. That is a heuristic, not evidence that these eight outputs are calibrated or clinically valid.

**Safe next step:** separate “can the weights be loaded?” from “are the output semantics defensible?”. Document provenance, exact label order, and limitations; add a conversion/compatibility test. Do not imply the heuristic Normal class is medically validated.

### P2 - `training/import_hf_densenet.py` cannot currently build its metadata

- The importer passes `force_grayscale=...` to `ModelMetadata`, but that dataclass in `modules/model_contract.py` has no such field. Once downloads complete, this call raises `TypeError`.
- It imports `safetensors.torch`, but `safetensors` is absent from `requirements.txt`.
- The app's preprocessing currently converts images to RGB and applies the metadata's resize/normalization; it does not read a grayscale flag. Adding only a metadata field would not implement grayscale preprocessing.

**Safe next step:** either remove the unsupported metadata option if it is unnecessary, or add it end-to-end to the contract and preprocessing with focused tests. Declare optional importer dependencies or document/install them through a supported extras mechanism. Avoid running the importer just to test it: it downloads model files from an external host.

### P2 - Test coverage does not exercise the untracked import paths or local checkpoint

The existing tests cover auth/CSRF, upload validation, inference + Grad-CAM + PDF with a generated compliant checkpoint, owner isolation, contract round-trip, and a tiny synthetic training run. They do not cover either importer, legacy checkpoint conversion, or private access to uploaded/heatmap files. Keep new tests isolated with temporary databases, static roots, and checkpoints.

## Known-good checks and observed state

- Command: `.\venv\Scripts\python.exe -m pytest -v`
- Result: **6 passed** in 9.78 seconds.
- `git diff --check`: clean.
- `git status --short`: only `?? training/import_hf_densenet.py` and `?? training/install_multidisease_densenet.py`; no tracked source diff.
- The real local checkpoint is ignored by `.gitignore` (`model/*.pth`), so another checkout will not necessarily have it.

## Change-safety notes for the next AI

- Start with `git status --short` and preserve user edits. The two import scripts are untracked; inspect and retain them unless explicitly asked to remove them.
- Read `modules/model_contract.py` before modifying training, inference, preprocessing, or Grad-CAM. Keep class order, classifier output count, architecture, input size, normalization, and target-layer path consistent.
- When changing checkpoint format, test both the producer and consumer. Do not rely only on `test_checkpoint_contract_roundtrip`; also exercise the exact format being converted.
- Keep inference tests deterministic and use a temporary checkpoint. Do not overwrite `model/densenet_model.pth` or fetch remote weights during routine tests.
- Keep report language educational and explicitly non-diagnostic. Do not describe softmax confidence as medical probability or claim a heatmap verifies a finding.
- For storage/privacy changes, update the upload writer, image-serving routes, templates, PDF builder, and tests as one coherent change.
- Run the narrow relevant test first, then the full suite: `.\venv\Scripts\python.exe -m pytest -v`.

## Course Review Checklist Reference (`MG6SECBCA300`)

- **Review 0 (Phase 0):** Domain study / literature review, problem statement, feasibility study, objectives/scope, tech stack, timeline/Gantt chart, and proposal.
- **Review 1 (Phase 1):** Requirement engineering & SRS, functional/non-functional requirements, use-case diagrams, DFDs, system architecture, database design (ER diagram, relational schema, normalization), UML diagrams (class, sequence, activity), UI/UX design, and API/module design.
- **Review 2 & Review 3 (Phases 2–3):** Core/iterative implementation, integration, testing/validation, evaluation metrics, and project demonstration.
- **Final Submission:** Complete project report, source code, datasets/artifacts, presentation, demonstration, and viva voce.