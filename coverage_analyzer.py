#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path
from html import unescape
from html.parser import HTMLParser


class CoverageHTMLParser(HTMLParser):
    """
    Parser for genhtml *.gcov.html files.

    The generated HTML line structure is nested like:

        <span id="L42"><span class="lineNum"> 42 </span>
        <span class="tlaUNC tlaBgUNC"> 0 : ... </span></span>

    This parser tracks the nested span stack so it can read the
    line number and the coverage class from the actual LCOV HTML.
    """

    def __init__(self):
        super().__init__()

        self.lines = []
        self.coverage_text = []

        self.current_line_number = None
        self.current_coverage = None
        self.current_code_parts = []
        self.current_number_parts = []
        self.in_line_number = False
        self.in_line = False
        self.in_anchor_line = False
        self.line_span_stack = []

    @staticmethod
    def classify_coverage(css_class: str):
        value = (css_class or "").lower()

        if any(token in value for token in ("tlaunc", "linenocov", "nocov")):
            return "uncovered"

        if any(token in value for token in ("tlagnc", "linecov", "tlahit", "hit")):
            return "covered"

        if any(token in value for token in ("linepartcov", "partial")):
            return "partial"

        return None

    def finalize_line(self):
        if self.current_line_number is None:
            return

        code = "".join(self.current_code_parts)
        code = unescape(code)
        code = re.sub(r"^\s*\d+\s*:\s*", "", code)
        code = code.strip()

        if not code:
            self.current_line_number = None
            self.current_coverage = None
            self.current_code_parts = []
            self.current_number_parts = []
            return

        self.lines.append({
            "line": self.current_line_number,
            "coverage": self.current_coverage,
            "code": code
        })

        self.current_line_number = None
        self.current_coverage = None
        self.current_code_parts = []
        self.current_number_parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        css_class = attrs.get("class", "")
        line_id = attrs.get("id", "")

        # LCOV 1.14 uses <a name="24"> as the source-line wrapper.
        if tag == "a":
            anchor_name = attrs.get("name", "")
            if anchor_name.isdigit():
                self.in_line = True
                self.in_anchor_line = True
                self.current_line_number = int(anchor_name)
                self.current_coverage = None
                self.current_code_parts = []
                self.current_number_parts = []
                self.line_span_stack = []
                return

        if tag == "span":
            if self.in_line:
                self.line_span_stack.append((css_class, line_id))
            elif line_id.startswith("L"):
                self.in_line = True
                self.current_line_number = None
                self.current_coverage = None
                self.current_code_parts = []
                self.current_number_parts = []
                self.line_span_stack = [(css_class, line_id)]
                return

        if "lineNum" in css_class:
            self.in_line_number = True
            self.current_number_parts = []
            return

        inferred = self.classify_coverage(css_class)
        if inferred is not None:
            self.current_coverage = inferred

    def handle_endtag(self, tag):
        if tag == "span":
            if self.in_line_number:
                text = "".join(self.current_number_parts).strip()
                match = re.search(r"\d+", text)
                if match:
                    self.current_line_number = int(match.group())
                self.in_line_number = False

            if self.in_line:
                if self.line_span_stack:
                    self.line_span_stack.pop()

                # For LCOV 1.14, wait until the enclosing <a> closes.
                if not self.line_span_stack and not self.in_anchor_line:
                    self.finalize_line()
                    self.in_line = False

        if tag == "a" and self.in_anchor_line:
            self.finalize_line()
            self.in_line = False
            self.in_anchor_line = False
            self.line_span_stack = []

    def handle_data(self, data):
        self.coverage_text.append(data)

        if self.in_line_number:
            self.current_number_parts.append(data)
            return

        if self.in_line and not self.in_line_number:
            self.current_code_parts.append(data)


def extract_coverage_numbers(text):
    """
    Extract common genhtml summary values.

    Example:

        Lines:
        82.3% (123 of 149 lines)

    """

    result = {}

    patterns = {
        "lines": r"Lines.*?(\d+(?:\.\d+)?)%",
        "functions": r"Functions.*?(\d+(?:\.\d+)?)%",
        "branches": r"Branches.*?(\d+(?:\.\d+)?)%",
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)

        if match:
            try:
                result[key] = float(match.group(1))
            except ValueError:
                pass

    return result


def parse_gcov_html(path):
    parser = CoverageHTMLParser()

    try:
        html = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )
    except Exception as exc:
        print(f"WARNING: Could not read {path}: {exc}")
        return None

    parser.feed(html)

    text = " ".join(parser.coverage_text)
    coverage = extract_coverage_numbers(text)

    uncovered = [
        line
        for line in parser.lines
        if line["coverage"] == "uncovered"
    ]

    partial = [
        line
        for line in parser.lines
        if line["coverage"] == "partial"
    ]

    covered = [
        line
        for line in parser.lines
        if line["coverage"] == "covered"
    ]

    return {
        "file": path.name.replace(".gcov.html", ""),
        "html_file": str(path),

        "coverage": coverage,

        "statistics": {
            "total_lines": len(parser.lines),
            "executable_lines": len(covered) + len(uncovered) + len(partial),
            "covered_lines": len(covered),
            "uncovered_lines": len(uncovered),
            "partial_lines": len(partial)
        },

        # Keep every parsed source line so the LLM prompt can include
        # context around uncovered lines.
        "all_lines": parser.lines,

        "uncovered_lines": uncovered,
        "partial_lines": partial
    }

def group_into_regions(lines, max_gap=1):
    """
    Convert individual uncovered lines into contiguous regions.

    Example:

        40
        41
        42
        50
        51

    becomes:

        40-42
        50-51
    """

    if not lines:
        return []

    sorted_lines = sorted(
        lines,
        key=lambda x: x["line"]
    )

    regions = []

    current = [sorted_lines[0]]

    for item in sorted_lines[1:]:

        previous = current[-1]

        if item["line"] <= previous["line"] + max_gap:
            current.append(item)

        else:
            regions.append(current)
            current = [item]

    regions.append(current)

    return [
        {
            "start_line": region[0]["line"],
            "end_line": region[-1]["line"],
            "lines": region
        }
        for region in regions
    ]

def build_context_regions(all_lines, uncovered_lines, context=3):
    """
    Build compact source-code windows around uncovered lines.

    Example:

        uncovered line: 57
        context=3

    gives approximately:

        lines 54-60

    Nearby windows are merged so the same source code is not
    repeated in the LLM prompt.
    """

    if not uncovered_lines:
        return []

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

        start = max(1, line_number - context)
        end = line_number + context

        windows.append([start, end])

    # Merge overlapping or adjacent context windows.
    windows.sort(key=lambda item: item[0])

    merged = []

    for start, end in windows:

        if not merged:
            merged.append([start, end])
            continue

        previous = merged[-1]

        if start <= previous[1] + 1:
            previous[1] = max(previous[1], end)
        else:
            merged.append([start, end])

    regions = []

    for start, end in merged:

        region_lines = []

        for line_number in range(start, end + 1):

            source = line_map.get(line_number)

            if source is None:
                continue

            region_lines.append({
                "line": line_number,
                "code": source.get("code", ""),
                "coverage": source.get("coverage"),
                "uncovered": line_number in uncovered_numbers
            })

        if region_lines:

            regions.append({
                "start_line": region_lines[0]["line"],
                "end_line": region_lines[-1]["line"],
                "lines": region_lines
            })

    return regions

def create_llm_markdown(data):
    file_name = data["file"]

    coverage = data.get("coverage", {})

    uncovered_lines = data.get("uncovered_lines", [])
    all_lines = data.get("all_lines", [])

    regions = build_context_regions(
        all_lines,
        uncovered_lines,
        context=3
    )

    output = []

    output.append(f"# Coverage Analysis: `{file_name}`\n")

    output.append("## Coverage\n")

    if "lines" in coverage:
        output.append(
            f"- Line coverage: **{coverage['lines']}%**"
        )

    if "functions" in coverage:
        output.append(
            f"- Function coverage: **{coverage['functions']}%**"
        )

    if "branches" in coverage:
        output.append(
            f"- Branch coverage: **{coverage['branches']}%**"
        )

    output.append("")

    stats = data["statistics"]

    output.append("## Statistics\n")

    output.append(
        f"- Parsed source lines: {stats['total_lines']}"
    )

    output.append(
        f"- Executable lines: {stats.get('executable_lines', 0)}"
    ) 

    output.append(
        f"- Covered executable lines: {stats['covered_lines']}"
    )

    output.append(
        f"- Uncovered executable lines: {stats['uncovered_lines']}"
    )

    output.append(
        f"- Partial executable lines: {stats['partial_lines']}"
    )

    output.append(
        f"- Covered lines: {stats['covered_lines']}"
    )

    output.append(
        f"- Uncovered lines: {stats['uncovered_lines']}"
    )

    output.append(
        f"- Partial lines: {stats['partial_lines']}"
    )

    output.append("")

    output.append("## Uncovered Regions\n")

    if not regions:
        output.append("No uncovered regions detected.\n")

    else:

        for region in regions:

            start = region["start_line"]
            end = region["end_line"]

            if start == end:
                output.append(
                    f"### Line {start}"
                )
            else:
                output.append(
                    f"### Lines {start}-{end}"
                )

            output.append("")

            output.append("```cpp")

            for line in region["lines"]:
                marker = ">>> UNCOVERED >>>" if line.get("uncovered") else "               "
                output.append(
                f"{line['line']:>5} | {marker} {line['code']}"
            )

            output.append("```")
            output.append("")

    output.append("## LLM Task\n")

    output.append(
        """
You are a senior C/C++ test architect.

Analyze this source file and identify meaningful missing tests.

Do NOT simply recommend tests to increase line coverage.

Focus on:

1. Missing behavioral scenarios
2. Missing positive tests
3. Missing negative/error-path tests
4. Boundary-value tests
5. Missing branches
6. Exception/error handling
7. Null/invalid input cases
8. State-transition cases
9. Concurrency-related cases where applicable
10. Tests that are likely redundant

For every recommended test provide:

- Test name
- Scenario
- Expected behavior
- Coverage gap addressed
- Priority: HIGH / MEDIUM / LOW
- Reason the test is valuable

Prefer behaviorally meaningful tests over tests whose only purpose is
to execute uncovered lines.
"""
    )

    return "\n".join(output)


def is_test_file(path, files_dir):
    # print(f"{path = }")
    path = Path(path)
    if not path.name.lower().endswith(".gcov.html"):
        return False

    lower_parts = [part.lower() for part in path.parts]
    # print(f"{lower_parts = }")
    if any(part in {"tests", "testing", "unittest", "unittests", "unit_tests"} for part in lower_parts):
        return True

    stem = path.name[:-len(".gcov.html")].lower()
    stem_root = stem.split(".")[0]
    # print(f"{stem_root = }")
    if stem_root.startswith("test_"):
        return True
    if stem_root.endswith("_test") or stem_root.endswith("_tests"):
        return True
    if stem_root.startswith("test") and stem_root.endswith("test"):
        return True

    return False


def analyze_directory(input_dir, output_dir):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    files_dir = output_dir / "files"
    llm_dir = output_dir / "llm"

    files_dir.mkdir(parents=True, exist_ok=True)
    llm_dir.mkdir(parents=True, exist_ok=True)

    html_files = [
        html_file for html_file in input_dir.rglob("*.gcov.html")
        if not is_test_file(html_file, files_dir)
    ]

    print(f"Found {len(html_files)} coverage files")

    all_results = []

    for html_file in html_files:

        print(f"Processing: {html_file}")

        result = parse_gcov_html(html_file)

        if result is None:
            continue

        all_results.append(result)

        source_name = result["file"]

        safe_name = re.sub(
            r"[^a-zA-Z0-9_.-]",
            "_",
            source_name
        )

        json_path = files_dir / f"{safe_name}.json"

        json_path.write_text(
            json.dumps(
                result,
                indent=2
            ),
            encoding="utf-8"
        )

        markdown = create_llm_markdown(result)

        markdown_path = llm_dir / f"{safe_name}.md"

        markdown_path.write_text(
            markdown,
            encoding="utf-8"
        )

    create_summary(
        all_results,
        output_dir
    )

    print()
    print("Analysis completed.")
    print(f"Output: {output_dir}")


def create_summary(results, output_dir):

    summary = {
        "total_files": len(results),
        "files": []
    }

    for result in results:

        coverage = result.get(
            "coverage",
            {}
        )

        summary["files"].append({
            "file": result["file"],
            "line_coverage": coverage.get("lines"),
            "function_coverage": coverage.get("functions"),
            "branch_coverage": coverage.get("branches"),
            "uncovered_lines": result[
                "statistics"
            ]["uncovered_lines"]
        })

    summary_path = output_dir / "summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2
        ),
        encoding="utf-8"
    )


def main(input=None, output=None):
    if input is None and output is None:
        parser = argparse.ArgumentParser(
            description="Analyze genhtml C/C++ coverage reports"
        )

        parser.add_argument(
            "--input",
            required=True,
            help="genhtml output directory"
        )

        parser.add_argument(
            "--output",
            default="coverage-ai",
            help="Output directory"
        )

        args = parser.parse_args()

        input = args.input
        output = args.output

    analyze_directory(
        input,
        output
    )


if __name__ == "__main__":
    main()
