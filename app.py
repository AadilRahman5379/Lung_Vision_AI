"""LungVision AI Flask web application entry point."""

from __future__ import annotations

import os
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    url_for,
)

from modules.authentication import (
    authenticate_user,
    get_csrf_token,
    load_logged_in_user,
    login_required,
    login_user_session,
    logout_user_session,
    register_user,
    validate_csrf_token,
)
from modules.database import (
    create_analysis,
    get_user_analysis,
    init_db,
    list_user_analyses,
)
from modules.gradcam import generate_and_save_gradcam
from modules.image_upload import UploadValidationError, validate_and_save_upload
from modules.prediction import (
    ACADEMIC_MEDICAL_DISCLAIMER,
    ModelNotAvailableError,
    get_condition_info,
    get_loaded_model_info,
    predict_chest_xray,
)
from modules.report import generate_analysis_pdf

BASE_DIR = Path(__file__).resolve().parent


def create_app(test_config: Mapping[str, Any] | None = None) -> Flask:
    """Application factory for LungVision AI."""
    app = Flask(
        __name__,
        static_folder=str(BASE_DIR / "static"),
        template_folder=str(BASE_DIR / "templates"),
    )

    app.config.from_mapping(
        SECRET_KEY=os.environ.get("LUNGVISION_SECRET_KEY") or secrets.token_hex(32),
        DATABASE_PATH=str(BASE_DIR / "database" / "database.db"),
        MODEL_CHECKPOINT_PATH=str(BASE_DIR / "model" / "densenet_model.pth"),
        STATIC_ROOT=str(BASE_DIR / "static"),
        MAX_CONTENT_LENGTH=12 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config is not None:
        app.config.update(test_config)

    init_db(app.config["DATABASE_PATH"])

    @app.before_request
    def _load_user() -> None:
        load_logged_in_user()

    @app.context_processor
    def _inject_globals() -> dict[str, Any]:
        return {
            "csrf_token": get_csrf_token,
            "current_user": getattr(g, "user", None),
            "disclaimer_text": ACADEMIC_MEDICAL_DISCLAIMER,
        }

    @app.errorhandler(413)
    def _file_too_large(_err: Any) -> Any:
        flash("Uploaded file exceeds the maximum allowed size (10 MB).", "danger")
        return redirect(url_for("dashboard"))

    def _require_csrf() -> None:
        if not validate_csrf_token(request.form.get("csrf_token")):
            abort(400, description="Invalid or missing CSRF token.")

    @app.route("/")
    def index() -> Any:
        if getattr(g, "user", None) is not None:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        if getattr(g, "user", None) is not None:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            _require_csrf()
            identifier = request.form.get("identifier", "")
            password = request.form.get("password", "")
            user, error = authenticate_user(
                app.config["DATABASE_PATH"], identifier, password
            )
            if error or user is None:
                flash(error or "Authentication failed.", "danger")
                return render_template("login.html", mode="login", identifier=identifier)

            login_user_session(user)
            flash(f"Welcome back, {user['full_name']}.", "success")
            next_url = request.args.get("next")
            if next_url and next_url.startswith("/") and not next_url.startswith("//"):
                return redirect(next_url)
            return redirect(url_for("dashboard"))

        return render_template("login.html", mode="login")

    @app.route("/register", methods=["GET", "POST"])
    def register() -> Any:
        if getattr(g, "user", None) is not None:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            _require_csrf()
            full_name = request.form.get("full_name", "")
            username = request.form.get("username", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            user, error = register_user(
                db_path=app.config["DATABASE_PATH"],
                full_name=full_name,
                username=username,
                email=email,
                password=password,
                confirm_password=confirm_password,
            )
            if error or user is None:
                flash(error or "Registration failed.", "danger")
                return render_template(
                    "login.html",
                    mode="register",
                    full_name=full_name,
                    username=username,
                    email=email,
                )

            login_user_session(user)
            flash("Account created successfully.", "success")
            return redirect(url_for("dashboard"))

        return render_template("login.html", mode="register")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout() -> Any:
        _require_csrf()
        logout_user_session()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard", methods=["GET"])
    @login_required
    def dashboard() -> Any:
        model_info = get_loaded_model_info(app.config["MODEL_CHECKPOINT_PATH"])
        history = list_user_analyses(app.config["DATABASE_PATH"], g.user["id"])
        return render_template(
            "dashboard.html",
            model_info=model_info,
            history=history,
        )

    @app.route("/analyze", methods=["POST"])
    @login_required
    def analyze() -> Any:
        _require_csrf()
        uploaded = request.files.get("xray_image")
        try:
            saved = validate_and_save_upload(
                file_storage=uploaded,
                static_root=app.config["STATIC_ROOT"],
                user_id=g.user["id"],
            )
        except UploadValidationError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("dashboard"))

        try:
            result, tensor, rgb_image, model, metadata = predict_chest_xray(
                image=saved.absolute_path,
                checkpoint_path=app.config["MODEL_CHECKPOINT_PATH"],
            )
        except ModelNotAvailableError as exc:
            saved.absolute_path.unlink(missing_ok=True)
            flash(str(exc), "warning")
            return redirect(url_for("dashboard"))
        except Exception as exc:
            saved.absolute_path.unlink(missing_ok=True)
            flash(f"Model inference failed: {exc}", "danger")
            return redirect(url_for("dashboard"))

        heatmap_rel_path: str | None = None
        try:
            heatmap_rel_path = generate_and_save_gradcam(
                model=model,
                input_tensor=tensor,
                rgb_image=rgb_image,
                target_class_idx=result.predicted_index,
                static_root=app.config["STATIC_ROOT"],
                user_id=g.user["id"],
                target_layer_path=metadata.gradcam_target_layer,
            )
        except Exception:
            heatmap_rel_path = None
            flash(
                "Prediction completed, but Grad-CAM heatmap generation was unavailable.",
                "warning",
            )

        analysis_id = create_analysis(
            db_path=app.config["DATABASE_PATH"],
            user_id=g.user["id"],
            original_filename=saved.original_filename,
            image_rel_path=saved.relative_path,
            heatmap_rel_path=heatmap_rel_path,
            predicted_class=result.predicted_class,
            confidence_score=result.confidence_score,
            class_probabilities=result.class_probabilities,
            model_architecture=result.model_architecture,
        )
        return redirect(url_for("results", analysis_id=analysis_id))

    @app.route("/results/<int:analysis_id>", methods=["GET"])
    @login_required
    def results(analysis_id: int) -> Any:
        analysis = get_user_analysis(
            app.config["DATABASE_PATH"], analysis_id, g.user["id"]
        )
        if analysis is None:
            abort(404)

        condition_title, condition_description = get_condition_info(
            analysis["predicted_class"]
        )
        return render_template(
            "results.html",
            analysis=analysis,
            condition_title=condition_title,
            condition_description=condition_description,
        )

    @app.route("/report/<int:analysis_id>/pdf", methods=["GET"])
    @login_required
    def download_report(analysis_id: int) -> Response:
        analysis = get_user_analysis(
            app.config["DATABASE_PATH"], analysis_id, g.user["id"]
        )
        if analysis is None:
            abort(404)

        pdf_bytes = generate_analysis_pdf(
            analysis=analysis,
            user=g.user,
            static_root=app.config["STATIC_ROOT"],
        )
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="lungvision_report_{analysis_id}.pdf"'
                )
            },
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
