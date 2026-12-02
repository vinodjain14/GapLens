# GapLens

GapLens is a coverage-driven test-gap analysis tool for C/C++ projects.

It consumes LCOV/genhtml coverage output, identifies uncovered executable
source regions, and optionally uses an LLM to recommend meaningful missing
tests.

## Architecture

C/C++ Project
    |
    v
L1 / Unit Tests
    |
    v
GCOV / LCOV
    |
    v
genhtml (*.gcov.html)
    |
    v
GapLens Coverage Analyzer
    |
    +-- No uncovered lines
    |       |
    |       v
    |   Skip LLM
    |
    +-- Uncovered lines
            |
            v
       Ollama / Granite
            |
            v
     Ranked test suggestions
            |
            v
     GapLens HTML Report


## Key Features

- Parses LCOV/genhtml source coverage.
- Supports LCOV 1.14 anchor-based HTML.
- Separates executable, covered, and uncovered source lines.
- Provides source context around uncovered regions.
- Uses local Ollama inference for private code analysis.
- Supports Groq as an optional provider.
- Generates ranked missing-test recommendations.
- Generates a browser-friendly HTML report.
- Tracks input and output token usage.
- Automatically skips LLM inference when no uncovered executable lines exist.


## Prerequisites

Validated environment:

- Ubuntu 22.04
- Python 3.12
- GCC/gcov 11.4
- LCOV/genhtml 1.14
- Ollama
- granite4:latest


## Setup

Create a Python environment:

    python3.12 -m venv venv

Activate it:

    source venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

Create the local configuration:

    cp .env.example .env


## Ollama Setup

Verify Ollama:

    systemctl is-active ollama

Pull the validated model:

    ollama pull granite4:latest

Verify:

    ollama list


## Run GapLens

Activate the environment:

    source venv/bin/activate

Start the application:

    python3 app.py

Open:

    http://127.0.0.1:5000


## Input

Upload a ZIP, TAR, TAR.GZ, or TGZ archive containing LCOV/genhtml
*.gcov.html source coverage files.

Example:

    media_player.cpp.gcov.html


## Processing Flow

GapLens performs:

1. Extract coverage archive.
2. Parse *.gcov.html files.
3. Determine executable and uncovered lines.
4. Build source-context windows around uncovered regions.
5. If uncovered lines exist, run LLM analysis.
6. If coverage is complete, skip the LLM.
7. Generate JSON, Markdown, token-usage, and HTML reports.


## Generated Reports

Each job is stored under:

    uploads/<JOB_ID>/analysis/

Important outputs:

    files/
        <source>.json

    llm/
        <source>.md

    report/
        ranked_test_cases.json
        executive-summary.md
        copilot-implementation-prompt.md
        token_usage_summary.json
        gaplens-report.html


## Zero-Gap Behavior

If the coverage analyzer reports zero uncovered executable lines:

- The LLM is not invoked.
- Input tokens are 0.
- Output tokens are 0.
- The HTML report states that no AI remediation is required.


## Validated MediaPlayer Example

Before adding missing L1 cases:

    Line coverage:       83.0%
    Covered lines:       44 / 53
    Uncovered lines:     9
    LLM input tokens:    1453
    LLM output tokens:   931

After implementing the missing L1 scenarios:

    Line coverage:       100.0%
    Covered lines:       53 / 53
    Uncovered lines:     0
    LLM invocation:      skipped
    LLM input tokens:    0
    LLM output tokens:   0


## Security

For private repositories, local Ollama inference is recommended.

The validated configuration uses:

    OLLAMA_BASE_URL=http://127.0.0.1:11434

Do not expose Ollama directly to untrusted networks.

Never commit:

- .env
- API keys
- uploaded source/coverage archives
- runtime databases
- virtual environments


## Main Source Files

    app.py
        Flask upload, background-job, status, and report serving.

    coverage_analyzer.py
        LCOV/genhtml parser and source-context extraction.

    coverage_llm_agentic.py
        LLM analysis and recommendation ranking.

    coverage_llm.py
        Alternative LLM integration path.

    generate_html_report.py
        Browser-friendly consolidated report generation.
