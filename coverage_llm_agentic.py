#!/usr/bin/env python3

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

try:
    import ollama
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    ollama = None

try:
    from groq import Groq
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    Groq = None

load_dotenv(Path(__file__).resolve().parent / ".env")


DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
def normalize_base_url(base_url: str | None, default: str) -> str:
    if not base_url:
        return default
    cleaned = str(base_url).strip().rstrip("/")
    if cleaned.endswith("/openai/v1"):
        cleaned = cleaned[: -len("/openai/v1")]
    return cleaned or default


DEFAULT_MODEL = (
    os.getenv("GROQ_MODEL")
    if DEFAULT_PROVIDER == "groq"
    else os.getenv("OLLAMA_MODEL", "gpt-oss:120b")
)
DEFAULT_CONTEXT_TOKENS = int(
    os.getenv("GROQ_CONTEXT_TOKENS")
    if DEFAULT_PROVIDER == "groq"
    else os.getenv("OLLAMA_CONTEXT_TOKENS", "16384")
)
DEFAULT_OUTPUT_TOKENS = int(
    os.getenv("GROQ_OUTPUT_TOKENS")
    if DEFAULT_PROVIDER == "groq"
    else os.getenv("OLLAMA_OUTPUT_TOKENS", "2048")
)
DEFAULT_BASE_URL = (
    normalize_base_url(os.getenv("GROQ_BASE_URL"), "https://api.groq.com")
    if DEFAULT_PROVIDER == "groq"
    else os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_HOST", "http://localhost:11434"))
)
DEFAULT_API_KEY = (
    os.getenv("GROQ_API_KEY")
    if DEFAULT_PROVIDER == "groq"
    else os.getenv("OLLAMA_API_KEY", os.getenv("OLLAMA_KEY"))
)
CONTEXT_SAFETY_MARGIN = 0.95
print("LLM_PROVIDER:", DEFAULT_PROVIDER)
print("DEFAULT_MODEL:", DEFAULT_MODEL)
SEVERITY_ORDER = {"CRITICAL": 5, "HIGH": 4, "MEDIUM": 3, "LOW": 2, "INFO": 1}
LIKELIHOOD_ORDER = {"HIGH": 5, "MEDIUM": 3, "LOW": 1}
RISK_REDUCTION_ORDER = {"HIGH": 5, "MEDIUM": 3, "LOW": 1}


# ============================================================
# Core helpers
# ============================================================

def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 3)


def calculate_input_budget(context_tokens: int, output_tokens: int) -> int:
    usable = int(context_tokens * CONTEXT_SAFETY_MARGIN)
    return max(2000, usable - output_tokens)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def parse_json_response(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


# ============================================================
# Ranking logic
# ============================================================

def calculate_priority(file_data: Dict[str, Any]) -> float:
    line = file_data.get("line_coverage", 100)
    branch = file_data.get("branch_coverage", 100)
    function = file_data.get("function_coverage", 100)
    uncovered = file_data.get("uncovered_lines", 0)

    if line is None:
        line = 100
    if branch is None:
        branch = 100
    if function is None:
        function = 100

    if isinstance(uncovered, list):
        uncovered_count = len(uncovered)
    else:
        uncovered_count = int(uncovered or 0)

    line_gap = 100 - float(line)
    branch_gap = 100 - float(branch)
    function_gap = 100 - float(function)
    return round(line_gap + branch_gap * 1.5 + function_gap + min(uncovered_count, 100) * 0.5, 2)


def rank_files(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    files = summary.get("files", [])
    ranked = []
    for file_data in files:
        item = dict(file_data)
        item["priority"] = calculate_priority(item)
        ranked.append(item)
    ranked.sort(key=lambda x: x["priority"], reverse=True)
    return ranked


def case_score(case: Dict[str, Any]) -> float:
    severity = case.get("severity", "MEDIUM").upper()
    likelihood = case.get("likelihood", "MEDIUM").upper()
    risk = case.get("risk_reduction", 3)

    severity_score = SEVERITY_ORDER.get(severity, 3)
    likelihood_score = LIKELIHOOD_ORDER.get(likelihood, 3)
    risk_score = RISK_REDUCTION_ORDER.get(str(risk).upper(), 3) if isinstance(risk, str) else int(risk or 3)
    return (severity_score * 10.0) + (likelihood_score * 5.0) + (risk_score * 4.0)


def normalize_test_case(case: Dict[str, Any], file_name: str) -> Dict[str, Any]:
    def _flat(v: Any) -> Any:
        if isinstance(v, (list, tuple)):
            return "; ".join(str(x) for x in v)
        if isinstance(v, dict):
            return json.dumps(v, sort_keys=True)
        return v

    case = {k: _flat(v) for k, v in case.items()}
    title = (
        case.get("title")
        or case.get("test_name")
        or case.get("Test name")
        or case.get("name")
        or f"{Path(file_name).name}: missing behavioral regression"
    )
    scenario = (
        case.get("scenario")
        or case.get("Scenario")
        or "Validate the risky behavior under realistic input and failure conditions."
    )
    expected = (
        case.get("expected_behavior")
        or case.get("expected")
        or case.get("Expected behavior")
        or "The system should reject invalid input or handle the failure path safely and predictably."
    )
    gap = case.get("coverage_gap") or case.get("gap") or case.get("Coverage gap") or "Uncovered risky behavior"
    severity = (case.get("severity") or "MEDIUM").upper()
    likelihood = (case.get("likelihood") or "MEDIUM").upper()
    risk_reduction = case.get("risk_reduction")
    if isinstance(risk_reduction, str):
        risk_reduction = risk_reduction.upper()
        if risk_reduction in RISK_REDUCTION_ORDER:
            risk_reduction = RISK_REDUCTION_ORDER[risk_reduction]
        else:
            risk_reduction = 3
    else:
        risk_reduction = int(risk_reduction or 3)

    file_ref = case.get("file") or file_name
    return {
        "file": file_ref,
        "title": title,
        "scenario": scenario,
        "expected_behavior": expected,
        "coverage_gap": gap,
        "severity": severity if severity in SEVERITY_ORDER else "MEDIUM",
        "likelihood": likelihood if likelihood in LIKELIHOOD_ORDER else "MEDIUM",
        "risk_reduction": int(risk_reduction),
        "priority_score": case_score({"severity": severity, "likelihood": likelihood, "risk_reduction": risk_reduction}),
        "rationale": case.get("rationale") or case.get("Rationale") or "The case addresses a likely regression path with meaningful behavior impact.",
    }


def dedupe_cases(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique = []
    for case in cases:
        key = tuple(
            json.dumps(case.get(k), sort_keys=True, default=str)
            for k in ("file", "title", "scenario")
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(case)
    return unique


def split_into_chunks(text: str, max_tokens: int) -> List[str]:
    estimated = estimate_tokens(text)
    if estimated <= max_tokens:
        return [text]
    lines = text.splitlines()
    chunks = []
    current = []
    current_tokens = 0
    for line in lines:
        line_tokens = estimate_tokens(line + "\n")
        if current and current_tokens + line_tokens > max_tokens:
            chunks.append("\n".join(current))
            current = []
            current_tokens = 0
        current.append(line)
        current_tokens += line_tokens
    if current:
        chunks.append("\n".join(current))
    return chunks


# ============================================================
# Ollama client
# ============================================================

class OllamaLLM:
    def __init__(self, model: str, context_tokens: int, output_tokens: int, base_url: str | None = None, api_key: str | None = None, provider: str = "ollama"):
        self.provider = provider.lower()
        self.model = model
        print(f"Initializing {self.provider.upper()}LLM with model={model}, context_tokens={context_tokens}, output_tokens={output_tokens}")
        fallback_base_url = (
            os.getenv("GROQ_BASE_URL") if self.provider == "groq" else os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST")
        )
        self.base_url = normalize_base_url(base_url or fallback_base_url, DEFAULT_BASE_URL)
        self.api_key = api_key or (os.getenv("GROQ_API_KEY") if self.provider == "groq" else os.getenv("OLLAMA_API_KEY") or os.getenv("OLLAMA_KEY")) or DEFAULT_API_KEY
        self.context_tokens = context_tokens
        self.output_tokens = output_tokens
        self.max_input_tokens = calculate_input_budget(context_tokens, output_tokens)
        self.client = self._build_client()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.file_usage: Dict[str, Dict[str, int]] = {}
        self._usage_keys = set()

    @staticmethod
    def _coerce_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def record_usage(self, file_name: str | None, system_prompt: str, user_prompt: str, response: Any):
        key = (file_name, system_prompt, user_prompt)
        if file_name is not None and key in self._usage_keys:
            return

        usage = None
        response_data = None
        if isinstance(response, dict):
            response_data = response
            usage = response.get("usage") or response.get("token_usage") or {}
        elif hasattr(response, "usage"):
            usage = getattr(response, "usage")

        if usage is not None:
            if hasattr(usage, "prompt_tokens"):
                input_tokens = self._coerce_int(getattr(usage, "prompt_tokens", None))
                output_tokens = self._coerce_int(getattr(usage, "completion_tokens", None))
            elif isinstance(usage, dict):
                input_tokens = self._coerce_int(usage.get("prompt_tokens"))
                output_tokens = self._coerce_int(usage.get("completion_tokens"))
                if input_tokens is None:
                    input_tokens = self._coerce_int(usage.get("prompt_eval_count"))
                if output_tokens is None:
                    output_tokens = self._coerce_int(usage.get("eval_count"))
            else:
                input_tokens = None
                output_tokens = None
        else:
            input_tokens = None
            output_tokens = None

        if input_tokens is None and response_data is not None:
            input_tokens = self._coerce_int(response_data.get("prompt_eval_count"))
            if input_tokens is None:
                input_tokens = self._coerce_int(response_data.get("input_tokens"))
        if output_tokens is None and response_data is not None:
            output_tokens = self._coerce_int(response_data.get("eval_count"))
            if output_tokens is None:
                output_tokens = self._coerce_int(response_data.get("output_tokens"))

        if input_tokens is None:
            input_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        if output_tokens is None:
            output_tokens = estimate_tokens(str(response or ""))

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        if file_name is not None:
            self.file_usage.setdefault(file_name, {"input_tokens": 0, "output_tokens": 0})
            self.file_usage[file_name]["input_tokens"] += input_tokens
            self.file_usage[file_name]["output_tokens"] += output_tokens
            self._usage_keys.add(key)

    def build_usage_summary(self) -> Dict[str, Any]:
        files = []
        for file_name in sorted(self.file_usage):
            usage = self.file_usage[file_name]
            files.append({
                "file": file_name,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
            })

        return {
            "total_files": len(files),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "files": files,
        }

    def write_usage_summary(self, output_dir: Path) -> Dict[str, Any]:
        summary = self.build_usage_summary()
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "token_usage_summary.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary

    def _build_client(self):
        if self.provider == "groq":
            if Groq is None:
                raise RuntimeError("The 'groq' package is not installed. Install it with: pip install groq")
            return Groq(api_key=self.api_key, base_url=self.base_url)

        if ollama is None:
            raise RuntimeError("The 'ollama' package is not installed. Install it with: pip install ollama")
        kwargs = {}
        if self.base_url:
            kwargs["host"] = self.base_url
        if self.api_key:
            kwargs["headers"] = {"Authorization": f"Bearer {self.api_key}"}
        if hasattr(ollama, "Client"):
            return ollama.Client(**kwargs)
        return ollama

    def generate(self, system_prompt: str, user_prompt: str, file_name: str | None = None) -> str:
        estimated = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        if estimated > self.max_input_tokens:
            raise ValueError(f"Prompt exceeds configured budget: {estimated} > {self.max_input_tokens} tokens")
        # print(f"{system_prompt = }")
        # print(f"{user_prompt = }")

        if self.provider == "groq":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self.output_tokens,
                temperature=0.2,
            )
            content = response.choices[0].message.content if getattr(response, "choices", None) else ""
            # print(f"Generated response for file {file_name} with \n {response}")
            self.record_usage(file_name, system_prompt, user_prompt, response)
            return content

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"num_ctx": self.context_tokens, "num_predict": self.output_tokens},
        )
        print(f"Generated response for file {file_name} with \n {response}")
        self.record_usage(file_name, system_prompt, user_prompt, response)
        return response["message"]["content"]


# ============================================================
# Agent framework
# ============================================================

class BaseAgent:
    name: str = "base_agent"

    def run(self, llm: OllamaLLM, payload: Any):
        raise NotImplementedError


class FileRiskAgent(BaseAgent):
    name = "file_risk_agent"

    SYSTEM_PROMPT = """
You are a senior quality engineering agent focused on C/C++ coverage audits.
Your job is to identify the most valuable test cases for a single file.
Rank them by severity, likelihood, and risk reduction—not by coverage percentage.
Return ONLY valid JSON with a top-level key named "test_cases".
Each test case must include:
- "title"
- "scenario"
- "expected_behavior"
- "coverage_gap"
- "severity" as one of CRITICAL/HIGH/MEDIUM/LOW
- "likelihood" as one of HIGH/MEDIUM/LOW
- "risk_reduction" as an integer 1-5
- "rationale"
Do not invent API behavior. Stay grounded in the source and coverage findings.
Return at most 5 test cases.
"""

    def run(self, llm: OllamaLLM, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        file_name = payload.get("file", "unknown.cpp")
        analysis_text = payload.get("analysis", "")
        coverage = payload.get("coverage", {})
        context = json.dumps({
            "file": file_name,
            "coverage": coverage,
            "analysis": analysis_text[:12000],
        }, indent=2)

        prompt = f"""
File under review:
{context}

Identify the top 5 highest-value tests for this file.
Return JSON only.
"""
        response = llm.generate(self.SYSTEM_PROMPT, prompt, file_name=file_name)
        print("LLM response:", response)
        llm.record_usage(file_name, self.SYSTEM_PROMPT, prompt, response)
        data = parse_json_response(response)
        raw_cases = data.get("test_cases", []) if isinstance(data, dict) else []
        normalized = [normalize_test_case(case, file_name) for case in raw_cases]
        return dedupe_cases(sorted(normalized, key=case_score, reverse=True)[:5])


class PortfolioSelectionAgent(BaseAgent):
    name = "portfolio_selection_agent"

    def run(self, llm: OllamaLLM, payload: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ranked = sorted(payload, key=case_score, reverse=True)
        if len(ranked) <= 10:
            return ranked
        top_five = ranked[:5]
        remaining = ranked[5:]
        random.Random(42).shuffle(remaining)
        return top_five + remaining[:5]


class ExecutiveSummaryAgent(BaseAgent):
    name = "executive_summary_agent"

    def run(self, llm: OllamaLLM, payload: List[Dict[str, Any]]) -> Dict[str, Any]:
        top_cases = sorted(payload, key=case_score, reverse=True)
        if not top_cases:
            raise ValueError("No ranked test cases available to summarize.")

        summary_rows = []
        for i, case in enumerate(top_cases, start=1):
            summary_rows.append(
                f"| {i} | {case['title']} | {case['file']} | {case['severity']} | {case['likelihood']} | {case['risk_reduction']} | {case['scenario']} | {case['expected_behavior']} | {case['coverage_gap']}"
            )

        developer_summary = "\n".join([
            "# Executive Summary",
            "",
            "## Highest-priority gaps to close first",
            "| # | Title | File | Severity | Likelihood | Risk reduction | Scenario | Expected | Gap |",
            "|---|---|---|---|---|---|---|---|---|",
            "\n".join([f"{row}" for row in summary_rows]),
            "",
            "## Implementation guidance",
            "Add regression tests for the risky paths first: invalid input handling, exception safety, boundary conditions, and failure-path behavior. Prefer deterministic assertions and real behavioral checks over synthetic coverage-only tests.",
        ])

        copilot_prompt = "\n".join([
            "You are a senior C/C++ engineer working on a coverage remediation backlog.",
            "Implement the highest-priority regression tests below in the existing project test suite.",
            "Requirements:",
            "- Keep changes minimal, maintainable, and aligned with the current test framework.",
            "- Prefer deterministic tests over mocked behavior unless the dependency boundary genuinely requires it.",
            "- Cover the risky paths and expected behavior exactly as described below.",
            "- Do not add tests that only increase coverage without validating behavior.",
            "- Validate with the smallest relevant test command and report actual results.",
            "",
            "Backlog:",
            "\n".join([f"{i}. {case['title']} \n    - File: {case['file']} \n    - Severity: {case['severity']} \n    - Likelihood: {case['likelihood']} \n    - Risk reduction: {case['risk_reduction']} \n    - Scenario: {case['scenario']} \n    - Expected: {case['expected_behavior']} \n    - Gap: {case['coverage_gap']}" for i, case in enumerate(top_cases, start=1)]),
            "",
            "Implementation plan:",
            "1. Add the tests in existing L1/Unit tests scripts.",
            "2. Review and refine the test cases to ensure they accurately cover the identified gaps.",
            "3. Run the relevant tests and fix any regressions caused by missing safeguards or incorrect assertions.",
            "4. Report final outcomes, unresolved risk, and follow-up work.",
        ])

        return {"developer_summary": developer_summary, "copilot_prompt": copilot_prompt}


# ============================================================
# Analysis pipeline
# ============================================================

def load_analysis_for_file(input_dir: Path, file_name: str) -> str:
    markdown_name = Path(file_name).name + ".md"
    markdown_path = input_dir / "llm" / markdown_name
    if markdown_path.exists():
        return markdown_path.read_text(encoding="utf-8")
    return ""


def main(input=None, output=None, model=None, context_tokens=None, output_tokens=None, max_files=None, base_url=None, api_key=None, provider=None):
    if input is None and output is None and model is None and context_tokens is None and output_tokens is None and max_files is None and base_url is None and api_key is None and provider is None:
        parser = argparse.ArgumentParser(description="Agentic, risk-ranked coverage test planner")
        parser.add_argument("--input", default="coverage-ai", help="Output from coverage_analyzer.py")
        parser.add_argument("--output", default="coverage-ai/agentic-results", help="Output directory")
        parser.add_argument("--provider", default=DEFAULT_PROVIDER, choices=["ollama", "groq"], help="LLM provider")
        parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name for the selected provider")
        parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Base URL for the selected provider")
        parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key for the selected provider")
        parser.add_argument("--context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS)
        parser.add_argument("--output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS)
        parser.add_argument("--max-files", type=int, default=20, help="Analyze top N files")
        args = parser.parse_args()
        input = args.input
        output = args.output
        provider = args.provider
        model = args.model
        base_url = args.base_url
        api_key = args.api_key
        context_tokens = args.context_tokens
        output_tokens = args.output_tokens
        max_files = args.max_files

    input_dir = Path(input)
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = input_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing: {summary_path}")

    summary = read_json(summary_path)
    ranked = rank_files(summary)
    selected = ranked[:max_files]

    provider = (provider or DEFAULT_PROVIDER).lower()
    if provider == "groq":
        model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        context_tokens = context_tokens or int(os.getenv("GROQ_CONTEXT_TOKENS", "16384"))
        output_tokens = output_tokens or int(os.getenv("GROQ_OUTPUT_TOKENS", "2048"))
        base_url = base_url or os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        api_key = api_key or os.getenv("GROQ_API_KEY")
    else:
        model = model or DEFAULT_MODEL
        context_tokens = context_tokens or DEFAULT_CONTEXT_TOKENS
        output_tokens = output_tokens or DEFAULT_OUTPUT_TOKENS
        base_url = base_url or DEFAULT_BASE_URL
        api_key = api_key or DEFAULT_API_KEY

    llm = OllamaLLM(model=model, context_tokens=context_tokens, output_tokens=output_tokens, base_url=base_url, api_key=api_key, provider=provider)

    file_agent = FileRiskAgent()
    portfolio_agent = PortfolioSelectionAgent()
    executive_agent = ExecutiveSummaryAgent()

    all_cases: List[Dict[str, Any]] = []

    for item in selected:
        file_name = item["file"]
        analysis = load_analysis_for_file(input_dir, file_name)
        if not analysis:
            print(f"WARNING: Missing analysis for {file_name}")
            continue
        generated = file_agent.run(llm, {"file": file_name, "analysis": analysis, "coverage": {"lines": item.get("line_coverage"), "branches": item.get("branch_coverage"), "functions": item.get("function_coverage")}})
        print(f"Generated cases for {file_name}: {generated}")
        all_cases.extend(generated)

    deduped_cases = dedupe_cases(all_cases)
    ranked_cases = sorted(deduped_cases, key=case_score, reverse=True)
    portfolio_cases = portfolio_agent.run(llm, ranked_cases)

    write_json(output_dir / "ranked_test_cases.json", portfolio_cases)
    summary_result = executive_agent.run(llm, portfolio_cases)
    write_text(output_dir / "executive-summary.md", summary_result["developer_summary"])
    write_text(output_dir / "copilot-implementation-prompt.md", summary_result["copilot_prompt"])
    usage_summary = llm.write_usage_summary(output_dir)

    print(f"Total files processed: {len(selected)}")
    print(f"Generated ranked test cases: {len(portfolio_cases)}")
    print(f"Summary written to: {output_dir / 'executive-summary.md'}")
    print(f"Copilot prompt written to: {output_dir / 'copilot-implementation-prompt.md'}")
    print(f"Token summary written to: {output_dir / 'token_usage_summary.json'}")
    print(f"Total input tokens: {usage_summary['total_input_tokens']}")
    print(f"Total output tokens: {usage_summary['total_output_tokens']}")


if __name__ == "__main__":
    main()
