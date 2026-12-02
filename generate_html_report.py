#!/usr/bin/env python3

import argparse
import html
import json
from pathlib import Path


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def esc(value):
    return html.escape(str(value))


def pct(covered, total):
    if not total:
        return 0.0

    return round(
        (covered / total) * 100,
        1
    )


def clean_code(code):
    """
    Clean LCOV formatting artifacts on non-executable lines.

    Examples:
        ": }" -> "}"
        ":"   -> ""
    """

    value = str(code).strip()

    if value.startswith(":"):
        value = value[1:].lstrip()

    return value


def build_context_regions(
    all_lines,
    uncovered_lines,
    context=3
):
    line_map = {
        item["line"]: item
        for item in all_lines
    }

    uncovered_numbers = {
        item["line"]
        for item in uncovered_lines
    }

    windows = []

    for item in uncovered_lines:
        line_number = item["line"]

        windows.append([
            max(
                1,
                line_number - context
            ),
            line_number + context
        ])

    windows.sort()

    merged = []

    for start, end in windows:
        if (
            not merged
            or start > merged[-1][1] + 1
        ):
            merged.append([
                start,
                end
            ])

        else:
            merged[-1][1] = max(
                merged[-1][1],
                end
            )

    result = []

    for start, end in merged:
        lines = []

        for line_number in range(
            start,
            end + 1
        ):
            item = line_map.get(
                line_number
            )

            if not item:
                continue

            lines.append({
                "line": line_number,
                "code": clean_code(
                    item.get(
                        "code",
                        ""
                    )
                ),
                "coverage": item.get(
                    "coverage"
                ),
                "uncovered": (
                    line_number
                    in uncovered_numbers
                )
            })

        if lines:
            result.append(lines)

    return result


def generate_report(job_dir):
    job_dir = Path(job_dir)

    analysis_dir = (
        job_dir /
        "analysis"
    )

    report_dir = (
        analysis_dir /
        "report"
    )

    files_dir = (
        analysis_dir /
        "files"
    )

    ranked_path = (
        report_dir /
        "ranked_test_cases.json"
    )

    token_path = (
        report_dir /
        "token_usage_summary.json"
    )

    ranked = load_json(
        ranked_path
    )

    tokens = load_json(
        token_path
    )

    coverage_files = sorted(
        files_dir.glob("*.json")
    )

    file_reports = []

    total_exec = 0
    total_covered = 0
    total_uncovered = 0

    for path in coverage_files:
        data = load_json(path)

        stats = data[
            "statistics"
        ]

        executable = stats.get(
            "executable_lines",
            (
                stats.get(
                    "covered_lines",
                    0
                )
                + stats.get(
                    "uncovered_lines",
                    0
                )
                + stats.get(
                    "partial_lines",
                    0
                )
            )
        )

        covered = stats.get(
            "covered_lines",
            0
        )

        uncovered = stats.get(
            "uncovered_lines",
            0
        )

        total_exec += executable
        total_covered += covered
        total_uncovered += uncovered

        regions = build_context_regions(
            data.get(
                "all_lines",
                []
            ),
            data.get(
                "uncovered_lines",
                []
            ),
            context=3
        )

        file_reports.append({
            "file": data["file"],
            "executable": executable,
            "covered": covered,
            "uncovered": uncovered,
            "coverage_pct": pct(
                covered,
                executable
            ),
            "regions": regions
        })

    line_coverage = pct(
        total_covered,
        total_exec
    )

    total_input = tokens.get(
        "total_input_tokens",
        0
    )

    total_output = tokens.get(
        "total_output_tokens",
        0
    )

    total_tokens = (
        total_input
        + total_output
    )

    llm_invoked = tokens.get(
        "llm_invoked",
        (
            total_input > 0
            or total_output > 0
        )
    )

    skip_reason = tokens.get(
        "skip_reason",
        ""
    )

    # ------------------------------------------------------------------
    # Build per-source coverage cards
    # ------------------------------------------------------------------

    cards = ""

    for file_report in file_reports:
        regions_html = ""

        for region in file_report[
            "regions"
        ]:
            code_lines = []

            for line in region:
                css_class = (
                    "uncovered-line"
                    if line["uncovered"]
                    else ""
                )

                marker = (
                    "UNCOVERED"
                    if line["uncovered"]
                    else ""
                )

                code_lines.append(
                    f"""
                    <div class="code-line {css_class}">
                        <span class="line-number">
                            {line["line"]}
                        </span>

                        <span class="marker">
                            {marker}
                        </span>

                        <span class="code">
                            {esc(line["code"])}
                        </span>
                    </div>
                    """
                )

            regions_html += (
                '<div class="region">'
                + "".join(code_lines)
                + "</div>"
            )

        if not file_report["regions"]:
            regions_html = """
            <div
                class="note success-note"
            >
                <strong>
                    No uncovered executable lines
                    detected.
                </strong>
            </div>
            """

        cards += f"""
        <section class="panel">

            <h2>
                {esc(file_report["file"])}
            </h2>

            <div class="metrics">

                <div class="metric">
                    <strong>
                        {file_report["coverage_pct"]}%
                    </strong>

                    <span>
                        Line coverage
                    </span>
                </div>

                <div class="metric">
                    <strong>
                        {file_report["covered"]}
                    </strong>

                    <span>
                        Covered
                    </span>
                </div>

                <div class="metric danger">
                    <strong>
                        {file_report["uncovered"]}
                    </strong>

                    <span>
                        Uncovered
                    </span>
                </div>

                <div class="metric">
                    <strong>
                        {file_report["executable"]}
                    </strong>

                    <span>
                        Executable
                    </span>
                </div>

            </div>

            <h3>
                Confirmed uncovered regions
            </h3>

            {regions_html}

        </section>
        """

    # ------------------------------------------------------------------
    # Build AI recommendations
    # ------------------------------------------------------------------

    recommendations = ""

    for index, case in enumerate(
        ranked,
        start=1
    ):
        severity = str(
            case.get(
                "severity",
                ""
            )
        )

        recommendations += f"""
        <article class="recommendation">

            <div class="recommendation-header">

                <span class="rank">
                    #{index}
                </span>

                <h3>
                    {esc(case.get("title", ""))}
                </h3>

                <span
                    class="
                        severity
                        severity-{esc(severity).lower()}
                    "
                >
                    {esc(severity)}
                </span>

            </div>

            <div class="priority">
                Priority score:
                <strong>
                    {esc(case.get("priority_score", ""))}
                </strong>
            </div>

            <p>
                <strong>Scenario:</strong>
                {esc(case.get("scenario", ""))}
            </p>

            <p>
                <strong>Expected:</strong>
                {esc(case.get("expected_behavior", ""))}
            </p>

            <p>
                <strong>Coverage gap:</strong>
                {esc(case.get("coverage_gap", ""))}
            </p>

            <p>
                <strong>Likelihood:</strong>
                {esc(case.get("likelihood", ""))}
            </p>

            <p>
                <strong>Risk reduction:</strong>
                {esc(case.get("risk_reduction", ""))}
            </p>

            <p>
                <strong>Rationale:</strong>
                {esc(case.get("rationale", ""))}
            </p>

            <div class="review">
                Engineering review:
                <strong>PENDING</strong>
            </div>

        </article>
        """

    if not ranked:
        recommendations = """
        <div class="note success-note">

            <strong>
                No AI remediation required.
            </strong>

            <br><br>

            The LLM was not invoked because
            coverage contains no uncovered
            executable lines.

        </div>
        """

    # ------------------------------------------------------------------
    # LLM execution status
    # ------------------------------------------------------------------

    if llm_invoked:
        llm_status_html = """
        <div class="note info-note">

            <strong>
                LLM invocation: EXECUTED
            </strong>

            <br><br>

            Coverage gaps were detected,
            so AI test-gap analysis was run.

        </div>
        """

    else:
        reason = (
            skip_reason
            or "No uncovered executable lines"
        )

        llm_status_html = f"""
        <div class="note success-note">

            <strong>
                LLM invocation: SKIPPED
            </strong>

            <br><br>

            Reason:
            {esc(reason)}

        </div>
        """

    # ------------------------------------------------------------------
    # Complete HTML
    # ------------------------------------------------------------------

    document = f"""<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="UTF-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1.0"
>

<title>
    GapLens Coverage Analysis
</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    font-family:
        Arial,
        Helvetica,
        sans-serif;
    background: #f4f6f8;
    color: #1f2937;
}}

header {{
    background: #172554;
    color: white;
    padding: 30px 50px;
}}

header h1 {{
    margin: 0;
}}

header p {{
    margin-bottom: 0;
    color: #bfdbfe;
}}

main {{
    max-width: 1200px;
    margin: auto;
    padding: 30px;
}}

.panel {{
    background: white;
    border-radius: 10px;
    margin-bottom: 25px;
    padding: 25px;
    box-shadow:
        0 2px 8px
        rgba(0,0,0,.08);
}}

.metrics {{
    display: flex;
    gap: 15px;
    flex-wrap: wrap;
    margin: 20px 0;
}}

.metric {{
    background: #eff6ff;
    border-left:
        5px solid #2563eb;
    padding: 15px 22px;
    min-width: 160px;
}}

.metric strong {{
    font-size: 26px;
    display: block;
}}

.metric span {{
    color: #64748b;
}}

.metric.danger {{
    background: #fff1f2;
    border-left-color: #dc2626;
}}

.region {{
    background: #111827;
    color: #e5e7eb;
    font-family:
        Consolas,
        "Courier New",
        monospace;
    margin: 15px 0;
    padding: 12px;
    overflow-x: auto;
    border-radius: 6px;
}}

.code-line {{
    display: grid;
    grid-template-columns:
        60px
        115px
        minmax(400px, auto);
    padding: 3px 8px;
    white-space: pre;
}}

.uncovered-line {{
    background: #7f1d1d;
    color: white;
}}

.line-number {{
    color: #93c5fd;
}}

.marker {{
    color: #fca5a5;
    font-weight: bold;
}}

.code {{
    color: inherit;
}}

.recommendation {{
    border: 1px solid #dbe3ea;
    border-radius: 8px;
    padding: 20px;
    margin: 15px 0;
}}

.recommendation-header {{
    display: flex;
    align-items: center;
    gap: 12px;
}}

.recommendation-header h3 {{
    flex: 1;
    margin: 0;
}}

.rank {{
    background: #172554;
    color: white;
    border-radius: 20px;
    padding: 5px 10px;
}}

.severity {{
    padding: 5px 10px;
    border-radius: 5px;
    font-weight: bold;
}}

.severity-critical {{
    background: #fee2e2;
    color: #991b1b;
}}

.severity-high {{
    background: #ffedd5;
    color: #9a3412;
}}

.severity-medium {{
    background: #fef3c7;
    color: #92400e;
}}

.severity-low {{
    background: #ecfdf5;
    color: #166534;
}}

.priority {{
    margin-top: 12px;
    color: #475569;
}}

.review {{
    margin-top: 16px;
    padding: 10px;
    background: #f8fafc;
    border-radius: 5px;
    color: #475569;
}}

.token-grid {{
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
    margin-top: 20px;
}}

.token {{
    background: #f8fafc;
    padding: 15px 25px;
    border-radius: 8px;
    border: 1px solid #dbe3ea;
    min-width: 150px;
}}

.token strong {{
    font-size: 22px;
}}

.note {{
    border-left: 5px solid #f97316;
    padding: 15px;
    margin: 15px 0;
}}

.success-note {{
    background: #ecfdf5;
    border-left-color: #16a34a;
    color: #166534;
}}

.info-note {{
    background: #eff6ff;
    border-left-color: #2563eb;
    color: #1e3a8a;
}}

.warning-note {{
    background: #fff7ed;
    border-left-color: #f97316;
}}

.footer {{
    text-align: center;
    color: #64748b;
    padding: 10px 0 30px;
    font-size: 13px;
}}

</style>

</head>


<body>

<header>

    <h1>
        GapLens Coverage Analysis
    </h1>

    <p>
        Coverage-driven AI test-gap analysis
    </p>

</header>


<main>

<section class="panel">

    <h2>
        Executive Coverage Summary
    </h2>

    <div class="metrics">

        <div class="metric">

            <strong>
                {line_coverage}%
            </strong>

            <span>
                Overall line coverage
            </span>

        </div>


        <div class="metric">

            <strong>
                {total_covered}
            </strong>

            <span>
                Covered executable lines
            </span>

        </div>


        <div class="metric danger">

            <strong>
                {total_uncovered}
            </strong>

            <span>
                Uncovered executable lines
            </span>

        </div>


        <div class="metric">

            <strong>
                {total_exec}
            </strong>

            <span>
                Total executable lines
            </span>

        </div>

    </div>


    <div class="note warning-note">

        Coverage evidence is deterministic.

        <br><br>

        AI recommendations are suggestions
        and require engineering review.

    </div>

</section>


{cards}


<section class="panel">

    <h2>
        AI Recommended Tests
    </h2>

    {recommendations}

</section>


<section class="panel">

    <h2>
        LLM Token Usage
    </h2>

    {llm_status_html}

    <div class="token-grid">

        <div class="token">

            <strong>
                {total_input}
            </strong>

            <br>

            Input tokens

        </div>


        <div class="token">

            <strong>
                {total_output}
            </strong>

            <br>

            Output tokens

        </div>


        <div class="token">

            <strong>
                {total_tokens}
            </strong>

            <br>

            Total tokens

        </div>

    </div>


    <p>
        Model:
        <strong>
            granite4:latest
        </strong>

        <br>

        Provider:
        <strong>
            Ollama
        </strong>
    </p>

</section>


<div class="footer">
    Generated by GapLens
</div>

</main>

</body>

</html>
"""

    output = (
        report_dir /
        "gaplens-report.html"
    )

    output.write_text(
        document,
        encoding="utf-8"
    )

    print(
        f"HTML report written to: "
        f"{output}"
    )

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--job",
        required=True,
        help="GapLens job directory"
    )

    args = parser.parse_args()

    generate_report(
        args.job
    )


if __name__ == "__main__":
    main()
