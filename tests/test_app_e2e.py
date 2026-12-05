"""End-to-end tests for LungVision AI Flask app, Grad-CAM, PDF reports, and access control."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

from PIL import Image
import pytest

from app import create_app
from modules.database import create_analysis, get_user_analysis
from modules.model_contract import ModelMetadata, build_densenet_model, save_checkpoint
from modules.prediction import MODEL_CACHE
from modules.report import generate_analysis_pdf


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert match is not None, "Expected csrf_token hidden input in HTML."
    return match.group(1)


def _make_png_bytes(size: tuple[int, int] = (128, 128), color: tuple[int, int, int] = (140, 140, 140)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def app_bundle(tmp_path: Path):
    MODEL_CACHE.clear()
    static_root = tmp_path / "static"
    static_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "database.db"
    ckpt_path = tmp_path / "densenet_model.pth"

    app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-secret-key",
            "DATABASE_PATH": str(db_path),
            "MODEL_CHECKPOINT_PATH": str(ckpt_path),
            "STATIC_ROOT": str(static_root),
        }
    )
    return app, db_path, ckpt_path, static_root


def _register_and_login(client, username: str, email: str, password: str = "StrongPass123"):
    resp = client.get("/register")
    csrf = _extract_csrf(resp.get_data(as_text=True))
    return client.post(
        "/register",
        data={
            "csrf_token": csrf,
            "full_name": f"Test {username}",
            "username": username,
            "email": email,
            "password": password,
            "confirm_password": password,
        },
        follow_redirects=True,
    )


def test_auth_required_and_upload_validation(app_bundle) -> None:
    app, _db_path, _ckpt_path, _static_root = app_bundle
    client = app.test_client()

    # Unauthenticated redirect
    resp = client.get("/dashboard", follow_redirects=False)
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]

    # Register user
    reg_resp = _register_and_login(client, "alice", "alice@example.com")
    assert reg_resp.status_code == 200
    assert "No trained model checkpoint" in reg_resp.get_data(as_text=True)

    # Reject non-image extension
    dash_html = reg_resp.get_data(as_text=True)
    csrf = _extract_csrf(dash_html)
    bad_resp = client.post(
        "/analyze",
        data={
            "csrf_token": csrf,
            "xray_image": (BytesIO(b"not-an-image"), "notes.txt"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert "Only JPG, JPEG, and PNG" in bad_resp.get_data(as_text=True)


def test_full_analyze_gradcam_pdf_and_access_control(app_bundle) -> None:
    app, db_path, ckpt_path, static_root = app_bundle

    # Create a real contract-compliant DenseNet checkpoint
    meta = ModelMetadata(
        class_names=("Normal", "Pneumonia"),
        architecture="densenet121",
    )
    model = build_densenet_model("densenet121", num_classes=2, pretrained=False)
    save_checkpoint(ckpt_path, model, meta)

    client1 = app.test_client()
    dash_resp = _register_and_login(client1, "doc_user1", "u1@example.com")
    dash_html = dash_resp.get_data(as_text=True)
    assert "densenet121" in dash_html
    assert "Normal, Pneumonia" in dash_html

    csrf = _extract_csrf(dash_html)
    analyze_resp = client1.post(
        "/analyze",
        data={
            "csrf_token": csrf,
            "xray_image": (BytesIO(_make_png_bytes((160, 140))), "chest_scan.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert analyze_resp.status_code == 302
    assert "/results/" in analyze_resp.headers["Location"]

    analysis_id = int(analyze_resp.headers["Location"].rstrip("/").split("/")[-1])
    results_resp = client1.get(f"/results/{analysis_id}")
    assert results_resp.status_code == 200
    results_html = results_resp.get_data(as_text=True)
    assert "Grad-CAM Visualization" in results_html
    assert "does NOT provide a medical diagnosis" in results_html

    record = get_user_analysis(db_path, analysis_id, user_id=1)
    assert record is not None
    assert record["predicted_class"] in ("Normal", "Pneumonia")
    assert 0.0 <= float(record["confidence_score"]) <= 100.0
    assert record["heatmap_rel_path"] is not None
    heatmap_file = static_root / record["heatmap_rel_path"]
    assert heatmap_file.is_file()
    with Image.open(heatmap_file) as hm:
        assert hm.size == (160, 140)

    # Download PDF report
    pdf_resp = client1.get(f"/report/{analysis_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data.startswith(b"%PDF-")

    # Second user must be blocked from accessing user 1's analysis or PDF
    client2 = app.test_client()
    _register_and_login(client2, "other_user2", "u2@example.com")
    assert client2.get(f"/results/{analysis_id}").status_code == 404
    assert client2.get(f"/report/{analysis_id}/pdf").status_code == 404


def test_pdf_generation_without_heatmap(app_bundle) -> None:
    _app, db_path, _ckpt_path, static_root = app_bundle
    client = _app.test_client()
    _register_and_login(client, "pdf_user", "pdf@example.com")

    img_rel = "uploads/1/sample.png"
    img_abs = static_root / img_rel
    img_abs.parent.mkdir(parents=True, exist_ok=True)
    img_abs.write_bytes(_make_png_bytes((100, 100)))

    analysis_id = create_analysis(
        db_path=db_path,
        user_id=1,
        original_filename="sample.png",
        image_rel_path=img_rel,
        heatmap_rel_path=None,
        predicted_class="Normal",
        confidence_score=88.5,
        class_probabilities={"Normal": 88.5, "Pneumonia": 11.5},
        model_architecture="densenet121",
    )
    record = get_user_analysis(db_path, analysis_id, user_id=1)
    assert record is not None

    pdf_bytes = generate_analysis_pdf(
        analysis=record,
        user={"full_name": "Test pdf_user", "username": "pdf_user"},
        static_root=static_root,
    )
    assert pdf_bytes.startswith(b"%PDF-")
