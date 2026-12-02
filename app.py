import json
import secrets
import sqlite3
import tarfile
import threading
import zipfile
from pathlib import Path

from dotenv import load_dotenv
from flask import (
    Flask,
    jsonify,
    render_template_string,
    request,
    send_file,
)
from werkzeug.utils import secure_filename

import coverage_analyzer
import coverage_llm_agentic
import generate_html_report


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
DB_PATH = BASE_DIR / "gaplens.db"


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def init_db() -> None:
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                archive_name TEXT NOT NULL,
                archive_path TEXT NOT NULL,
                extracted_dir TEXT NOT NULL,
                output_dir TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                result_path TEXT,
                error TEXT
            )
            """
        )

        conn.commit()


def get_db() -> sqlite3.Connection:
    if not DB_PATH.exists():
        init_db()

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    return conn


def get_job(job_id: str):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()

    return dict(row) if row is not None else None


def update_job_status(
    job_id: str,
    status: str,
    **kwargs
) -> None:
    with get_db() as conn:
        fields = [
            "status = ?",
            "updated_at = CURRENT_TIMESTAMP"
        ]

        values = [status]

        for key, value in kwargs.items():
            if value is not None:
                fields.append(
                    f"{key} = ?"
                )

                values.append(
                    str(value)
                )

        values.append(job_id)

        conn.execute(
            f"""
            UPDATE jobs
            SET {', '.join(fields)}
            WHERE job_id = ?
            """,
            values,
        )

        conn.commit()


# ---------------------------------------------------------------------------
# Archive handling
# ---------------------------------------------------------------------------

def is_valid_archive(filename: str) -> bool:
    lower = filename.lower()

    return (
        lower.endswith(".zip")
        or lower.endswith(".tar")
        or lower.endswith(".tar.gz")
        or lower.endswith(".tgz")
    )


def extract_archive(
    archive_path: Path,
    target_dir: Path
) -> None:
    target_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    lower = archive_path.name.lower()

    if lower.endswith(".zip"):
        with zipfile.ZipFile(
            archive_path,
            "r"
        ) as zf:
            zf.extractall(target_dir)

        return

    if (
        lower.endswith(".tar")
        or lower.endswith(".tar.gz")
        or lower.endswith(".tgz")
    ):
        with tarfile.open(
            archive_path,
            "r:*"
        ) as tar:
            tar.extractall(target_dir)

        return

    raise ValueError(
        f"Unsupported archive format: "
        f"{archive_path.name}"
    )


# ---------------------------------------------------------------------------
# Coverage helpers
# ---------------------------------------------------------------------------

def count_uncovered_lines(
    output_dir: Path
) -> int:
    files_dir = (
        output_dir /
        "files"
    )

    if not files_dir.exists():
        return 0

    total = 0

    for json_file in files_dir.glob(
        "*.json"
    ):
        try:
            with json_file.open(
                "r",
                encoding="utf-8"
            ) as handle:
                data = json.load(handle)

            total += int(
                data.get(
                    "statistics",
                    {}
                ).get(
                    "uncovered_lines",
                    0
                )
            )

        except Exception as exc:
            print(
                f"WARNING: Could not inspect "
                f"{json_file}: {exc}"
            )

    return total


def create_zero_gap_outputs(
    report_dir: Path
) -> None:
    """
    Generate the same report artifacts normally produced by the
    LLM stage, but without invoking the LLM when coverage has
    zero uncovered executable lines.
    """

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    ranked_file = (
        report_dir /
        "ranked_test_cases.json"
    )

    ranked_file.write_text(
        "[]\n",
        encoding="utf-8"
    )

    token_file = (
        report_dir /
        "token_usage_summary.json"
    )

    token_file.write_text(
        json.dumps(
            {
                "total_files": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "files": [],
                "llm_invoked": False,
                "skip_reason": (
                    "No uncovered executable lines"
                )
            },
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    summary_file = (
        report_dir /
        "executive-summary.md"
    )

    summary_file.write_text(
        "# Executive Summary\n\n"
        "No uncovered executable lines were detected.\n\n"
        "No AI test-gap analysis was required.\n",
        encoding="utf-8"
    )

    implementation_file = (
        report_dir /
        "copilot-implementation-prompt.md"
    )

    implementation_file.write_text(
        "# Implementation Guidance\n\n"
        "No coverage remediation is required.\n",
        encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Background job
# ---------------------------------------------------------------------------

def process_job(job_id: str) -> None:
    job = get_job(job_id)

    if not job:
        return

    update_job_status(
        job_id,
        "processing"
    )

    try:
        archive_path = Path(
            job["archive_path"]
        )

        extracted_dir = Path(
            job["extracted_dir"]
        )

        output_dir = Path(
            job["output_dir"]
        )

        # ---------------------------------------------------------------
        # 1. Extract uploaded coverage archive
        # ---------------------------------------------------------------

        extract_archive(
            archive_path,
            extracted_dir
        )

        # ---------------------------------------------------------------
        # 2. Parse LCOV/genhtml coverage
        # ---------------------------------------------------------------

        coverage_analyzer.main(
            input=str(extracted_dir),
            output=str(output_dir)
        )

        result_path = (
            output_dir /
            "summary.json"
        )

        update_job_status(
            job_id,
            "analysis_completed",
            result_path=str(result_path)
        )

        # ---------------------------------------------------------------
        # 3. Determine whether AI analysis is necessary
        # ---------------------------------------------------------------

        report_dir = (
            output_dir /
            "report"
        )

        report_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        uncovered_count = (
            count_uncovered_lines(
                output_dir
            )
        )

        print(
            f"Detected {uncovered_count} "
            f"uncovered executable lines."
        )

        # ---------------------------------------------------------------
        # 4. Run LLM only when real coverage gaps exist
        # ---------------------------------------------------------------

        if uncovered_count > 0:
            print(
                f"Found {uncovered_count} uncovered "
                f"executable lines. "
                f"Running LLM analysis."
            )

            coverage_llm_agentic.main(
                input=str(output_dir),
                output=str(report_dir)
            )

        else:
            print(
                "No uncovered executable lines found. "
                "Skipping LLM analysis."
            )

            create_zero_gap_outputs(
                report_dir
            )

        # ---------------------------------------------------------------
        # 5. Generate browser-friendly HTML report
        # ---------------------------------------------------------------

        generate_html_report.generate_report(
            output_dir.parent
        )

        html_report = (
            report_dir /
            "gaplens-report.html"
        )

        if not html_report.exists():
            raise FileNotFoundError(
                "HTML report was not generated: "
                f"{html_report}"
            )

        # ---------------------------------------------------------------
        # 6. Mark job completed
        # ---------------------------------------------------------------

        update_job_status(
            job_id,
            "completed",
            result_path=str(html_report)
        )

        print(
            f"Job {job_id} completed."
        )

        print(
            f"Report: {html_report}"
        )

    except Exception as exc:
        update_job_status(
            job_id,
            "failed",
            error=str(exc)
        )

        print(
            f"Job {job_id} failed: {exc}"
        )


# ---------------------------------------------------------------------------
# Main web page
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return render_template_string(
        """
<!doctype html>

<html lang="en">

<head>

<meta charset="utf-8">

<title>GapLens Coverage Analysis</title>

<style>

body {
    font-family: Arial, sans-serif;
    margin: 40px;
    background: #f5f7fb;
    color: #1f2937;
}

.card {
    max-width: 620px;
    margin: 0 auto;
    background: white;
    padding: 28px;
    border-radius: 10px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
}

h1 {
    margin-top: 0;
    color: #172554;
}

.subtitle {
    color: #64748b;
    margin-bottom: 24px;
}

label {
    display: block;
    margin-bottom: 8px;
    font-weight: bold;
}

input[type="file"] {
    width: 100%;
    margin-bottom: 18px;
}

button {
    background: #2563eb;
    color: white;
    border: 0;
    padding: 11px 18px;
    border-radius: 6px;
    cursor: pointer;
    font-weight: bold;
}

button:hover {
    background: #1d4ed8;
}

#result {
    margin-top: 22px;
    padding: 14px;
    border-radius: 6px;
    background: #eef6ff;
    display: none;
}

.report-link {
    display: inline-block;
    background: #16a34a;
    color: white;
    text-decoration: none;
    padding: 11px 18px;
    border-radius: 6px;
    font-weight: bold;
    margin-top: 10px;
}

.report-link:hover {
    background: #15803d;
}

</style>

</head>

<body>

<div class="card">

<h1>GapLens</h1>

<p class="subtitle">
Coverage-driven AI test-gap analysis
</p>

<form
    id="upload-form"
    enctype="multipart/form-data"
>

<label for="archive">
Coverage archive
(.zip, .tar, .tar.gz, .tgz)
</label>

<input
    id="archive"
    name="archive"
    type="file"
    accept=".zip,.tar,.tar.gz,.tgz"
    required
>

<button type="submit">
Analyze Coverage
</button>

</form>

<div id="result"></div>

</div>


<script>

const form =
    document.getElementById(
        'upload-form'
    );

const resultBox =
    document.getElementById(
        'result'
    );


async function pollJob(jobId) {

    while (true) {

        const response =
            await fetch(
                '/status/' + jobId
            );

        const status =
            await response.json();

        if (!response.ok) {

            throw new Error(
                status.error ||
                'Unable to check job status'
            );
        }

        if (
            status.status ===
            'completed'
        ) {

            resultBox.innerHTML =
                '<strong style="color:#15803d;">' +
                'Analysis complete.' +
                '</strong>' +
                '<br><br>' +
                '<a class="report-link" ' +
                'href="' +
                status.report_url +
                '" target="_blank">' +
                'View GapLens Report' +
                '</a>';

            return;
        }

        if (
            status.status ===
            'failed'
        ) {

            throw new Error(
                status.error ||
                'GapLens analysis failed'
            );
        }

        let message =
            'Processing coverage...';

        if (
            status.status ===
            'analysis_completed'
        ) {

            message =
                'Coverage parsed. ' +
                'Preparing test-gap analysis...';
        }

        resultBox.innerHTML =
            '<strong>Status:</strong> ' +
            message;

        await new Promise(
            resolve =>
                setTimeout(
                    resolve,
                    3000
                )
        );
    }
}


form.addEventListener(
    'submit',
    async (event) => {

        event.preventDefault();

        const formData =
            new FormData(form);

        resultBox.style.display =
            'block';

        resultBox.textContent =
            'Uploading coverage report...';

        try {

            const response =
                await fetch(
                    '/upload',
                    {
                        method: 'POST',
                        body: formData
                    }
                );

            const data =
                await response.json();

            if (!response.ok) {

                throw new Error(
                    data.error ||
                    'Upload failed'
                );
            }

            resultBox.innerHTML =
                '<strong>' +
                'Job created.' +
                '</strong><br>' +
                'Starting coverage analysis...';

            await pollJob(
                data.job_id
            );

        } catch (error) {

            resultBox.innerHTML =
                '<span style="color:#b91c1c;">' +
                error.message +
                '</span>';
        }
    }
);

</script>

</body>

</html>
        """
    )


# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------

@app.post("/upload")
def upload_archive():
    uploaded_file = request.files.get(
        "archive"
    )

    if (
        uploaded_file is None
        or uploaded_file.filename == ""
    ):
        return jsonify({
            "error": "No archive uploaded."
        }), 400

    filename = secure_filename(
        uploaded_file.filename
    )

    if not is_valid_archive(
        filename
    ):
        return jsonify({
            "error": (
                "Unsupported archive format. "
                "Please upload a .zip, .tar, "
                ".tar.gz, or .tgz file."
            )
        }), 400

    job_id = secrets.token_urlsafe(
        12
    )

    upload_path = (
        UPLOAD_DIR /
        job_id
    )

    upload_path.mkdir(
        parents=True,
        exist_ok=True
    )

    archive_path = (
        upload_path /
        filename
    )

    uploaded_file.save(
        archive_path
    )

    extracted_dir = (
        upload_path /
        "extracted"
    )

    output_dir = (
        upload_path /
        "analysis"
    )

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id,
                archive_name,
                archive_path,
                extracted_dir,
                output_dir,
                status
            )
            VALUES (?, ?, ?, ?, ?, 'queued')
            """,
            (
                job_id,
                filename,
                str(archive_path),
                str(extracted_dir),
                str(output_dir),
            ),
        )

        conn.commit()

    threading.Thread(
        target=process_job,
        args=(job_id,),
        daemon=True
    ).start()

    return jsonify({
        "job_id": job_id,
        "status": "queued",
        "archive_name": filename,
    })


# ---------------------------------------------------------------------------
# Job status endpoint
# ---------------------------------------------------------------------------

@app.get("/status/<job_id>")
def status(job_id: str):
    job = get_job(job_id)

    if job is None:
        return jsonify({
            "error": "Job not found."
        }), 404

    payload = {
        "job_id": job["job_id"],
        "status": job["status"],
        "archive_name": (
            job["archive_name"]
        ),
        "created_at": (
            job["created_at"]
        ),
        "updated_at": (
            job["updated_at"]
        ),
    }

    if job.get("result_path"):
        payload["result_path"] = (
            job["result_path"]
        )

    if (
        job["status"] ==
        "completed"
    ):
        payload["report_url"] = (
            f"/report/{job_id}"
        )

    if job.get("error"):
        payload["error"] = (
            job["error"]
        )

    return jsonify(payload)


# ---------------------------------------------------------------------------
# HTML report endpoint
# ---------------------------------------------------------------------------

@app.get("/report/<job_id>")
def report(job_id: str):
    job = get_job(job_id)

    if job is None:
        return jsonify({
            "error": "Job not found."
        }), 404

    if (
        job["status"] !=
        "completed"
    ):
        return jsonify({
            "error": "Report is not ready.",
            "status": job["status"]
        }), 409

    report_path = (
        Path(job["output_dir"]) /
        "report" /
        "gaplens-report.html"
    )

    if not report_path.exists():
        return jsonify({
            "error": (
                "HTML report not found."
            )
        }), 404

    return send_file(
        report_path,
        mimetype="text/html"
    )


# ---------------------------------------------------------------------------
# Application startup
# ---------------------------------------------------------------------------

init_db()

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
