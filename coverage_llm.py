#!/usr/bin/env python3

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv

try:
    import ollama
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    ollama = None

load_dotenv(Path(__file__).resolve().parent / ".env")


# ============================================================
# Configuration
# ============================================================

# DEFAULT_MODEL = os.getenv(
#     "COVERAGE_OLLAMA_MODEL",
#     "qwen3-coder"
# )

# # This is NOT automatically detected from Ollama.
# # Set it according to the model/context you configure.
# DEFAULT_CONTEXT_TOKENS = int(
#     os.getenv(
#         "COVERAGE_CONTEXT_TOKENS",
#         "32768"
#     )
# )

# DEFAULT_OUTPUT_TOKENS = int(
#     os.getenv(
#         "COVERAGE_OUTPUT_TOKENS",
#         "5000"
#     )
# )
# DEFAULT_MODEL = "granite4:latest"
DEFAULT_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "gpt-oss:120b"
)

DEFAULT_CONTEXT_TOKENS = int(
    os.getenv(
        "OLLAMA_CONTEXT_TOKENS",
        "16384"
    )
)
DEFAULT_OUTPUT_TOKENS = int(
    os.getenv(
        "OLLAMA_OUTPUT_TOKENS",
        "2048"
    )
)
DEFAULT_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    os.getenv("OLLAMA_HOST", "http://localhost:11434")
)
DEFAULT_API_KEY = os.getenv(
    "OLLAMA_API_KEY",
    os.getenv("OLLAMA_KEY")
)
# Safety margin to avoid hitting context limits.
CONTEXT_SAFETY_MARGIN = 0.95


# ============================================================
# Token estimation
# ============================================================

def estimate_tokens(text: str) -> int:
    """
    Conservative approximation.

    C/C++ source can tokenize differently from natural language,
    so we intentionally use a conservative estimate.

    For production you can replace this with the tokenizer for
    the exact Ollama model.
    """

    if not text:
        return 0

    # More conservative than the common 4 chars/token assumption.
    return max(
        1,
        len(text) // 3
    )


def calculate_input_budget(
    context_tokens: int,
    output_tokens: int
) -> int:

    usable = int(
        context_tokens * CONTEXT_SAFETY_MARGIN
    )

    return max(
        2000,
        usable - output_tokens
    )


# ============================================================
# File helpers
# ============================================================

def read_json(path: Path):

    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def write_json(
    path: Path,
    data
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2
        )


def write_text(
    path: Path,
    text: str
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        text,
        encoding="utf-8"
    )


# ============================================================
# Priority calculation
# ============================================================

def calculate_priority(
    file_data: Dict[str, Any]
) -> float:

    line = file_data.get(
        "line_coverage",
        100
    )

    branch = file_data.get(
        "branch_coverage",
        100
    )

    function = file_data.get(
        "function_coverage",
        100
    )

    uncovered = file_data.get(
        "uncovered_lines",
        0
    )

    if line is None:
        line = 100

    if branch is None:
        branch = 100

    if function is None:
        function = 100

    if isinstance(uncovered, list):
        uncovered_count = len(
            uncovered
        )
    else:
        uncovered_count = int(
            uncovered or 0
        )

    line_gap = 100 - float(line)
    branch_gap = 100 - float(branch)
    function_gap = 100 - float(function)

    return round(
        line_gap
        + branch_gap * 1.5
        + function_gap
        + min(uncovered_count, 100) * 0.5,
        2
    )


def rank_files(
    summary: Dict[str, Any]
):

    files = summary.get(
        "files",
        []
    )

    ranked = []

    for file_data in files:

        item = dict(file_data)

        item["priority"] = calculate_priority(
            item
        )

        ranked.append(item)

    ranked.sort(
        key=lambda x: x["priority"],
        reverse=True
    )

    return ranked


# ============================================================
# Context-aware chunking
# ============================================================

def split_into_chunks(
    text: str,
    max_tokens: int
) -> List[str]:

    estimated = estimate_tokens(text)

    if estimated <= max_tokens:
        return [text]

    lines = text.splitlines()

    chunks = []

    current = []
    current_tokens = 0

    for line in lines:

        line_tokens = estimate_tokens(
            line + "\n"
        )

        if (
            current
            and current_tokens + line_tokens
            > max_tokens
        ):

            chunks.append(
                "\n".join(current)
            )

            current = []
            current_tokens = 0

        current.append(line)
        current_tokens += line_tokens

    if current:
        chunks.append(
            "\n".join(current)
        )

    return chunks


# ============================================================
# Ollama client
# ============================================================

class OllamaLLM:

    def __init__(
        self,
        model: str,
        context_tokens: int,
        output_tokens: int,
        base_url: str | None = None,
        api_key: str | None = None,
    ):

        self.model = model

        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_HOST")
            or DEFAULT_BASE_URL
        )

        self.api_key = (
            api_key
            or os.getenv("OLLAMA_API_KEY")
            or os.getenv("OLLAMA_KEY")
            or DEFAULT_API_KEY
        )

        self.context_tokens = (
            context_tokens
        )

        self.output_tokens = (
            output_tokens
        )

        self.max_input_tokens = (
            calculate_input_budget(
                context_tokens,
                output_tokens
            )
        )

        self.client = self._build_client()

    def _build_client(self):
        if ollama is None:
            raise RuntimeError(
                "The 'ollama' package is not installed. "
                "Install it with: pip install ollama"
            )

        client_kwargs = {}
        if self.base_url:
            client_kwargs["host"] = self.base_url
        if self.api_key:
            client_kwargs["headers"] = {
                "Authorization": f"Bearer {self.api_key}"
            }

        if hasattr(ollama, "Client"):
            return ollama.Client(**client_kwargs)

        return ollama

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        estimated = (
            estimate_tokens(system_prompt)
            + estimate_tokens(user_prompt)
        )

        if estimated > self.max_input_tokens:

            raise ValueError(
                f"Prompt exceeds configured budget: "
                f"{estimated} > "
                f"{self.max_input_tokens} tokens"
            )

        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            options={
                "num_ctx": self.context_tokens,
                "num_predict": self.output_tokens
            }
        )

        return response["message"]["content"]


# ============================================================
# Prompts
# ============================================================

CHUNK_SYSTEM_PROMPT = """
You are a senior C/C++ test architect.

You are analyzing a PARTIAL section of a coverage report.

Your objective is to identify potential missing BEHAVIORAL tests.

Do not blindly equate uncovered lines with missing tests.

Look for:

- missing positive scenarios
- negative scenarios
- boundary conditions
- invalid inputs
- null pointers
- error handling
- exception paths
- state transitions
- timeout/retry behavior
- resource cleanup
- conditional branches
- switch branches
- failure paths

For every recommendation provide:

- Test name
- Scenario
- Expected behavior
- Coverage gap
- Priority
- Confidence

Confidence must be:

CONFIRMED
LIKELY
POSSIBLE

Do not invent APIs or behavior that are not supported by the
provided source/context.
"""


FILE_SYSTEM_PROMPT = """
You are a senior C/C++ test architect.

You are reviewing coverage information for one C/C++ source file.

Identify meaningful missing behavioral tests.

Important:

Uncovered code does NOT automatically mean that a test is required.

Consider:

- functional behavior
- edge cases
- error paths
- boundary values
- branch combinations
- invalid input
- resource failures
- exception paths
- state transitions
- concurrency where applicable

For every test recommendation provide:

1. Test name
2. Scenario
3. Expected behavior
4. Coverage gap
5. Priority
6. Confidence
7. Rationale

Also provide:

- Overall file assessment
- Most important missing behaviors
- Testing strategy

Do not recommend meaningless tests whose only purpose is to
increase line coverage.
"""


SYNTHESIS_SYSTEM_PROMPT = """
You are a senior C/C++ test architect.

You are given analyses of multiple portions of the same source file.

Create one consolidated test-gap analysis.

Requirements:

- Remove duplicate recommendations.
- Merge overlapping scenarios.
- Prefer behaviorally meaningful tests.
- Resolve conflicts where possible.
- Identify uncertain recommendations.
- Prioritize important error and boundary paths.
- Do not recommend tests merely to execute uncovered lines.
- Only top 5 recommendations should be included based on the impact & security risk.

For every final test recommendation provide:

- Test name
- Scenario
- Expected behavior
- Coverage lines/branches
- Priority
- Confidence
- Rationale

Also provide:

- Overall assessment
- Main coverage weaknesses
- Recommended testing strategy

"""


REPOSITORY_SYSTEM_PROMPT = """
You are a senior C/C++ test architect.

You are analyzing coverage findings across an entire C/C++ repository.

Identify:

1. Highest-risk modules
2. Important untested behaviors
3. Repeated testing weaknesses
4. Branch coverage problems
5. Error-path weaknesses
6. Boundary-condition gaps
7. Areas where line coverage may be misleading
8. Highest-priority tests
9. Recommended testing strategy

Do not simply rank files by coverage percentage.

Focus on behavioral risk and engineering value.
"""

FINAL_REPORT_PROMPT = """
Act as a Senior QA Engineer and Autonomous Coding Agent. Analyze the supplied test-coverage audit to identify and fix the highest-risk quality issues.

Inspect and verify: the test-coverage audit and re-rank the identified risks.
Summarize risks: Identify the top five security risks, behavioural risks, missing error-path and boundary tests, resource leaks, memory-safety issues, concurrency risks, and ineffective assertions.
Prioritize: Create a concise backlog ranked by severity, likelihood, and risk reduction—not coverage percentages.
Write a prompt to Implement: Add regression tests and fix verified defects using minimal, maintainable changes. Follow existing conventions and avoid unnecessary refactoring or undocumented API changes.
Validate: Run relevant tests and applicable sanitizers. Measure coverage improvements when possible.
Report: Summarize findings, modified files, tests added, actual execution results, unresolved risks, and next steps.

Rules: Never fabricate results, weaken existing tests, or introduce undefined behaviour. Distinguish missing tests from missing production safeguards. Prioritize correctness, security, boundary conditions, exception safety, resource cleanup, and concurrency.

Start by validating the audit, implement the highest-priority verified improvements, and report evidence of the results along with the prompt to improve the test coverage.
"""

# ============================================================
# LLM analysis
# ============================================================

def analyze_file(
    llm: OllamaLLM,
    markdown_path: Path,
    output_dir: Path
):

    print(
        f"\nAnalyzing {markdown_path.name}"
    )

    text = markdown_path.read_text(
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Direct analysis
    # --------------------------------------------------------

    chunks = split_into_chunks(
        text,
        int(
            llm.max_input_tokens * 0.70
        )
    )

    print(
        f"  Context split into "
        f"{len(chunks)} chunk(s)"
    )

    # --------------------------------------------------------
    # One chunk
    # --------------------------------------------------------

    if len(chunks) == 1:

        analysis = llm.generate(
            FILE_SYSTEM_PROMPT,
            chunks[0]
        )

        return analysis

    # --------------------------------------------------------
    # Multiple chunks
    # --------------------------------------------------------

    chunk_results = []

    for index, chunk in enumerate(chunks):

        print(
            f"    Processing chunk "
            f"{index + 1}/{len(chunks)}"
        )

        prompt = f"""
SOURCE FILE:

{markdown_path.name}

This is chunk {index + 1} of {len(chunks)}.

Analyze this chunk for potential missing tests.

--- BEGIN CHUNK ---

{chunk}

--- END CHUNK ---
"""

        result = llm.generate(
            CHUNK_SYSTEM_PROMPT,
            prompt
        )

        chunk_results.append(
            result
        )

        # Give the local model a small break if desired.
        time.sleep(0.2)

    # Save intermediate results.
    chunk_path = (
        output_dir
        / "chunks"
        / f"{markdown_path.stem}.json"
    )

    write_json(
        chunk_path,
        {
            "source": markdown_path.name,
            "chunks": chunk_results
        }
    )

    # --------------------------------------------------------
    # Synthesis
    # --------------------------------------------------------

    combined = "\n\n".join(
        f"""
### Analysis chunk {i + 1}

{result}
"""
        for i, result
        in enumerate(chunk_results)
    )

    synthesis_chunks = split_into_chunks(
        combined,
        int(
            llm.max_input_tokens * 0.65
        )
    )

    synthesis_results = []

    for index, chunk in enumerate(
        synthesis_chunks
    ):

        print(
            f"    Synthesis "
            f"{index + 1}/{len(synthesis_chunks)}"
        )

        result = llm.generate(
            SYNTHESIS_SYSTEM_PROMPT,
            f"""
Source file:

{markdown_path.name}

--- BEGIN FINDINGS ---

{chunk}

--- END FINDINGS ---
"""
        )

        synthesis_results.append(
            result
        )

    # Final synthesis if required.
    if len(synthesis_results) == 1:

        return synthesis_results[0]

    final_input = "\n\n".join(
        synthesis_results
    )

    final_chunks = split_into_chunks(
        final_input,
        int(
            llm.max_input_tokens * 0.65
        )
    )

    final_results = []

    for chunk in final_chunks:

        final_results.append(
            llm.generate(
                SYNTHESIS_SYSTEM_PROMPT,
                chunk
            )
        )

    return "\n\n".join(
        final_results
    )


# ============================================================
# Repository analysis
# ============================================================

def analyze_repository(
    llm: OllamaLLM,
    analyses,
    output_dir
):

    print(
        "\nRunning repository-level analysis..."
    )

    content = []

    for item in analyses:

        content.append(
            f"""
## FILE: {item['file']}

Priority:
{item['priority']}

Coverage:

- Line: {item['coverage'].get('lines')}
- Branch: {item['coverage'].get('branches')}
- Function: {item['coverage'].get('functions')}

Analysis:

{item['analysis']}
"""
        )

    combined = "\n".join(
        content
    )

    chunks = split_into_chunks(
        combined,
        int(
            llm.max_input_tokens * 0.65
        )
    )

    print(
        f"Repository analysis split into "
        f"{len(chunks)} chunk(s)"
    )

    partial_results = []

    for index, chunk in enumerate(chunks):

        print(
            f"  Repository chunk "
            f"{index + 1}/{len(chunks)}"
        )

        result = llm.generate(
            REPOSITORY_SYSTEM_PROMPT,
            chunk
        )

        partial_results.append(
            result
        )

    if len(partial_results) == 1:

        final = partial_results[0]

    else:

        final_input = "\n\n".join(
            partial_results
        )

        final_chunks = split_into_chunks(
            final_input,
            int(
                llm.max_input_tokens * 0.65
            )
        )

        final_results = []

        for chunk in final_chunks:

            final_results.append(
                llm.generate(
                    REPOSITORY_SYSTEM_PROMPT,
                    chunk
                )
            )

        final = "\n\n".join(
            final_results
        )

    final_report = llm.generate(
        FINAL_REPORT_PROMPT,
        final
    )

    output_path = (
        output_dir
        / "repository-analysis.md"
    )

    write_text(
        output_path,
        final_report
    )

    return final_report


# ============================================================
# Main
# ============================================================

def main(input=None, output=None, model=None, context_tokens=None, output_tokens=None, max_files=None, base_url=None, api_key=None):
    if input is None and output is None and model is None and context_tokens is None and output_tokens is None and max_files is None and base_url is None and api_key is None:
        parser = argparse.ArgumentParser(
            description=(
                "Ollama-powered C/C++ coverage analysis"
            )
        )

        parser.add_argument(
            "--input",
            default="coverage-ai",
            help="Output from coverage_analyzer.py"
        )

        parser.add_argument(
            "--output",
            default="coverage-ai/llm-results",
            help="LLM output directory"
        )

        parser.add_argument(
            "--model",
            default=DEFAULT_MODEL,
            help="Ollama model"
        )

        parser.add_argument(
            "--base-url",
            default=DEFAULT_BASE_URL,
            help="Ollama base URL, e.g. http://localhost:11434 or https://gateway.example.com"
        )

        parser.add_argument(
            "--api-key",
            default=DEFAULT_API_KEY,
            help="Ollama API key; or set OLLAMA_API_KEY"
        )

        parser.add_argument(
            "--context-tokens",
            type=int,
            default=DEFAULT_CONTEXT_TOKENS
        )

        parser.add_argument(
            "--output-tokens",
            type=int,
            default=DEFAULT_OUTPUT_TOKENS
        )

        parser.add_argument(
            "--max-files",
            type=int,
            default=20,
            help="Analyze top N files"
        )

        args = parser.parse_args()

        input = args.input
        output = args.output
        model = args.model
        base_url = args.base_url
        api_key = args.api_key
        context_tokens = args.context_tokens
        output_tokens = args.output_tokens
        max_files = args.max_files

    input_dir = Path(input)
    output_dir = Path(output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        input_dir
        / "summary.json"
    )

    if not summary_path.exists():

        raise FileNotFoundError(
            f"Missing: {summary_path}"
        )

    summary = read_json(
        summary_path
    )

    ranked = rank_files(
        summary
    )

    selected = ranked[
        :max_files
    ]

    print(
        f"Total files: {len(ranked)}"
    )

    print(
        f"Selected files: {len(selected)}"
    )
    if model is None:
        model = DEFAULT_MODEL
    print(
        f"Ollama model: {model}"
    )
    if context_tokens is None:
        context_tokens = DEFAULT_CONTEXT_TOKENS
    print(
        f"Context budget: "
        f"{context_tokens}"
    )
    if output_tokens is None:
        output_tokens = DEFAULT_OUTPUT_TOKENS
    print(
        f"Output budget: "
        f"{output_tokens}"
    )
    if base_url is None:
        base_url = DEFAULT_BASE_URL
    if api_key is None:
        api_key = DEFAULT_API_KEY
    print(
        f"Ollama base URL: {base_url}"
    )
    if api_key:
        print("Ollama API key: configured")

    llm = OllamaLLM(
        model=model,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        base_url=base_url,
        api_key=api_key,
    )

    analyses = []

    for item in selected:

        file_name = item["file"]

        markdown_name = (
            Path(file_name).name
            + ".md"
        )

        markdown_path = (
            input_dir
            / "llm"
            / markdown_name
        )

        if not markdown_path.exists():

            print(
                f"WARNING: Missing "
                f"{markdown_path}"
            )

            continue

        analysis = analyze_file(
            llm,
            markdown_path,
            output_dir
        )

        analysis_path = (
            output_dir
            / "files"
            / f"{Path(file_name).name}.analysis.md"
        )

        write_text(
            analysis_path,
            analysis
        )

        analyses.append({
            "file": file_name,
            "priority": item["priority"],
            "coverage": {
                "lines": item.get(
                    "line_coverage"
                ),
                "branches": item.get(
                    "branch_coverage"
                ),
                "functions": item.get(
                    "function_coverage"
                )
            },
            "analysis": analysis
        })

    write_json(
        output_dir
        / "file-analyses.json",
        analyses
    )

    if analyses:

        analyze_repository(
            llm,
            analyses,
            output_dir
        )

    print(
        "\nAnalysis completed."
    )


if __name__ == "__main__":
    main()
