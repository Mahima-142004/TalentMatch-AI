
import sys
import traceback
from pathlib import Path

import pymupdf
from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

# --------------------------------------------------
# PROJECT PATH AND MODEL IMPORT
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import predict

# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

app.secret_key = "talentmatch-ai-local-development-key"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"pdf"}


# --------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------

def extract_text_from_pdf(uploaded_file):
    pdf_bytes = uploaded_file.read()

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    try:
        document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        extracted_pages = []

        for page in document:
            page_text = page.get_text("text")

            if page_text.strip():
                extracted_pages.append(page_text)

        document.close()

        extracted_text = "\n".join(extracted_pages).strip()

        if not extracted_text:
            raise ValueError(
                "No selectable text was found in this PDF. "
                "Please use a text-based PDF or paste the resume text."
            )

        return extracted_text

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            f"Unable to read the uploaded PDF: {error}"
        ) from error


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# --------------------------------------------------
# CANDIDATE EVALUATION
# --------------------------------------------------

@app.route("/evaluate", methods=["POST"])
def evaluate_candidate():

    resume_text = request.form.get("resume_text", "").strip()
    job_description = request.form.get("job_description", "").strip()

    uploaded_file = request.files.get("resume_pdf")

    # PDF upload takes priority over pasted resume text
    if uploaded_file and uploaded_file.filename:

        filename = secure_filename(uploaded_file.filename)

        if not filename.lower().endswith(".pdf"):
            flash("Please upload a PDF file only.")
            return redirect(url_for("home"))

        try:
            resume_text = extract_text_from_pdf(uploaded_file)

        except ValueError as error:
            app.logger.exception("PDF extraction failed")
            flash(str(error))
            return redirect(url_for("home"))

    # Input validation
    if not resume_text:
        flash("Please upload a resume PDF or enter resume text.")
        return redirect(url_for("home"))

    if not job_description:
        flash("Please enter the job description.")
        return redirect(url_for("home"))

    if len(resume_text) < 30:
        flash("The resume text is too short. Please provide more details.")
        return redirect(url_for("home"))

    if len(job_description) < 30:
        flash("The job description is too short. Please provide more details.")
        return redirect(url_for("home"))

    # Run prediction
    try:
        print("\n========== TALENTMATCH EVALUATION STARTED ==========")
        print("Resume characters:", len(resume_text))
        print("Job description characters:", len(job_description))

        result = predict(resume_text, job_description)

        print("Prediction function completed.")
        print("Returned result type:", type(result).__name__)

        if not isinstance(result, dict):
            raise TypeError(
                "Prediction engine returned "
                f"{type(result).__name__} instead of a dictionary."
            )

        if not result.get("success", False):
            error_message = result.get(
                "error",
                "Prediction engine returned success=False without an error message."
            )

            print("PREDICTION ENGINE ERROR:", error_message)

            flash(f"Evaluation failed: {error_message}")
            return redirect(url_for("home"))

        print("Evaluation successful.")
        print("====================================================\n")

        return render_template(
            "result.html",
            result=result
        )

    except Exception as error:

        print("\n========== TALENTMATCH EVALUATION ERROR ==========")
        print("Error:", repr(error))
        traceback.print_exc()
        print("==================================================\n")

        app.logger.exception("Candidate evaluation failed")

        flash(
            f"Evaluation error: {type(error).__name__}: {error}"
        )

        return redirect(url_for("home"))


# --------------------------------------------------
# FILE SIZE ERROR HANDLER
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    flash("The uploaded file exceeds the 10 MB limit.")
    return redirect(url_for("home"))


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
