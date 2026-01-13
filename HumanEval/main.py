from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from docx import Document

from human_eval.data import read_problems, write_jsonl
from human_eval.evaluation import evaluate_functional_correctness
from human_eval.execution import check_correctness


@dataclass
class DeepSeekConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: int = 120
    max_retries: int = 3
    retry_backoff_s: float = 2.0


def deepseek_chat(cfg: DeepSeekConfig, system: str, user: str) -> str:
    base = cfg.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"
    url = base + "/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
    }
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": False,
    }

    last_err: Optional[str] = None
    for attempt in range(1, cfg.max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_s)
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            last_err = f"HTTP {resp.status_code}: {resp.text[:800]}"
        except Exception as e:
            last_err = repr(e)

        if attempt < cfg.max_retries:
            time.sleep(cfg.retry_backoff_s * attempt)

    raise RuntimeError(f"DeepSeek API failed after retries. Last error: {last_err}")


def load_docx_text(docx_path: Path) -> str:
    doc = Document(str(docx_path))
    return "\n".join(p.text for p in doc.paragraphs)


def resolve_problem_file(project_root: Path, problem_file: str) -> Path:
    p = Path(problem_file)
    if not p.is_file():
        p = (project_root / p)
    p = p.resolve()

    candidates = [p]
    suf = p.suffix.lower()
    if suf == ".json":
        candidates.append(p.with_suffix(".jsonl"))
    elif suf == ".jsonl":
        candidates.append(p.with_suffix(".json"))
    else:
        candidates.append(p.with_suffix(".jsonl"))
        candidates.append(p.with_suffix(".json"))

    for c in candidates:
        if c.is_file():
            return c

    # Helpful error
    parent = p.parent if p.parent.exists() else (project_root / "data")
    nearby = ""
    if parent.exists():
        files = sorted([x.name for x in parent.iterdir() if x.is_file()])
        if files:
            nearby = "\nNearby files in " + str(parent) + ":\n  - " + "\n  - ".join(files[:50])

    raise FileNotFoundError(
        "Problem file not found. Tried:\n  - " + "\n  - ".join(str(x) for x in candidates) + nearby
    )


def write_problem_subset_jsonl(all_problems: Dict[str, Dict], task_ids: List[str], out_path: Path) -> None:
    rows = []
    for tid in task_ids:
        if tid in all_problems:
            rows.append(all_problems[tid])
    write_jsonl(str(out_path), rows)


def extract_signature_from_humaneval_prompt(prompt: str, entry_point: str) -> Optional[str]:
    pat = re.compile(rf"^def\s+{re.escape(entry_point)}\s*(\(.*\)\s*(?:->\s*[^:]+)?):\s*$")
    for line in prompt.splitlines():
        m = pat.match(line.strip())
        if m:
            return m.group(1).strip()
    pat2 = re.compile(rf"def\s+{re.escape(entry_point)}\s*(\(.*\)\s*(?:->\s*[^:]+)?):")
    m2 = pat2.search(prompt)
    return m2.group(1).strip() if m2 else None


def fill_prompt_template(
    template: str,
    requirement: str,
    func_name: str,
    func_signature: str,
    complexity_hints: str = "",
    numeric_rules: str = "",
    stability_rules: str = "",
    invalid_policy: str = "Assume valid input.",
    data_scale: str = "",
) -> str:
    filled = template
    filled = filled.replace("{REQUIREMENT}", requirement)
    filled = filled.replace("{FUNC_NAME}", func_name)
    filled = filled.replace("{FUNC_SIGNATURE}", func_signature)
    filled = filled.replace("{COMPLEXITY_HINTS}", complexity_hints)
    filled = filled.replace("{NUMERIC_RULES}", numeric_rules)
    filled = filled.replace("{STABILITY_RULES}", stability_rules)
    filled = filled.replace("{INVALID_POLICY}", invalid_policy)
    filled = filled.replace("{DATA_SCALE}", data_scale)
    return filled


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_candidate_code_blocks(text: str) -> List[str]:
    return [m.group(1).strip("\n") for m in _CODE_BLOCK_RE.finditer(text)]


def choose_best_code_block(blocks: List[str], entry_point: str) -> Optional[str]:
    best = None
    needle = f"def {entry_point}"
    for b in blocks:
        if needle in b:
            best = b
    return best


def _strip_markdown_fences(text: str) -> str:
    text = re.sub(r"```(?:python)?\s*", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "")
    return text


def _find_def_line(lines: List[str], entry_point: str) -> Optional[int]:
    pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b")
    for i, line in enumerate(lines):
        if pat.match(line):
            return i
    return None


def extract_code_from_response(resp: str, entry_point: str) -> str:
    blocks = extract_candidate_code_blocks(resp)
    best = choose_best_code_block(blocks, entry_point)
    if best:
        return best.strip()

    text = _strip_markdown_fences(resp)
    lines = text.splitlines()

    def_i = _find_def_line(lines, entry_point)
    if def_i is None:
        return ""

    # Include potential helper imports/defs that appear before the target def.
    code_like_pat = re.compile(r"^\s*(from\s+\w|import\s+\w|def\s+\w|class\s+\w|@)")
    start_i = def_i
    for i in range(def_i, -1, -1):
        if code_like_pat.match(lines[i]):
            start_i = i
        else:
            if i < start_i:
                break

    # Ensure start_i <= def_i and we keep a code-ish region
    start_i = min(start_i, def_i)
    candidate = "\n".join(lines[start_i:]).strip()
    return candidate


def _filter_remaining_code(lines: List[str]) -> str:
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        ind = len(line) - len(line.lstrip(" "))

        # Drop markdown fences if they slipped through
        if stripped.startswith("```"):
            i += 1
            continue

        if ind == 0 and (
            stripped.startswith("assert ")
            or stripped.startswith("print(")
            or stripped.startswith("input(")
        ):
            i += 1
            continue

        # Drop common test runners
        if ind == 0 and ("unittest.main" in stripped or "pytest.main" in stripped):
            i += 1
            continue

        out.append(line)
        i += 1

    text = "\n".join(out)
    text = _strip_markdown_fences(text)
    return text


def make_humaneval_completion_from_codeblock(code: str, entry_point: str) -> str:
    lines = code.splitlines()

    def_idx = None
    def_indent = 0
    def_pat = re.compile(rf"^(\s*)def\s+{re.escape(entry_point)}\b")
    for i, line in enumerate(lines):
        m = def_pat.match(line)
        if m:
            def_idx = i
            def_indent = len(m.group(1))
    if def_idx is None:
        remaining_text = _filter_remaining_code(lines).rstrip()
        if remaining_text:
            return "    pass\n\n" + remaining_text + "\n"
        return "    pass\n"

    # Find end of that def block
    end_idx = len(lines)
    for j in range(def_idx + 1, len(lines)):
        ln = lines[j]
        stripped = ln.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        if indent <= def_indent:
            end_idx = j
            break

    body_lines = lines[def_idx + 1 : end_idx]
    if not any(bl.strip() for bl in body_lines):
        body_lines = ["pass"]

    # Normalize indentation relative to def_indent, then re-indent to 4 spaces.
    normalized_body: List[str] = []
    for bl in body_lines:
        if bl.strip() == "":
            normalized_body.append("")
            continue
        if bl.startswith(" " * (def_indent + 4)):
            normalized_body.append(bl[def_indent:])
        elif bl.startswith(" " * def_indent):
            normalized_body.append(bl[def_indent:])
        else:
            normalized_body.append(bl)

    final_body: List[str] = []
    for bl in normalized_body:
        if bl.strip() == "":
            final_body.append("")
        elif bl.startswith(" "):
            final_body.append(bl)
        else:
            final_body.append("    " + bl)

    remaining = lines[:def_idx] + lines[end_idx:]
    remaining_text = _filter_remaining_code(remaining).strip()

    completion = "\n".join(final_body).rstrip() + "\n"
    if remaining_text:
        completion += "\n" + remaining_text.rstrip() + "\n"
    return completion


@dataclass
class TaskRunResult:
    task_id: str
    entry_point: str
    passed: bool
    result: str
    used_patch: bool
    completion: str
    raw_response_first: str
    raw_response_patch: Optional[str]
    extracted_code_first: str
    extracted_code_patch: Optional[str]


def run_one_task(
    problem: Dict,
    template: str,
    cfg: DeepSeekConfig,
    system_prompt: str,
    timeout: float,
) -> TaskRunResult:
    task_id = problem["task_id"]
    entry_point = problem["entry_point"]
    requirement = problem["prompt"].rstrip()  # treat HumanEval prompt as requirement

    sig = extract_signature_from_humaneval_prompt(problem["prompt"], entry_point) or "(...)"

    user_prompt = fill_prompt_template(
        template=template,
        requirement=requirement,
        func_name=entry_point,
        func_signature=sig,
    )

    # 1) First generation
    resp1 = deepseek_chat(cfg, system=system_prompt, user=user_prompt)
    code1 = extract_code_from_response(resp1, entry_point)
    completion1 = make_humaneval_completion_from_codeblock(code1, entry_point) if code1 else "    pass\n"

    res1 = check_correctness(problem, completion1, timeout=timeout, completion_id=0)
    if res1["passed"]:
        return TaskRunResult(
            task_id=task_id,
            entry_point=entry_point,
            passed=True,
            result=res1["result"],
            used_patch=False,
            completion=completion1,
            raw_response_first=resp1,
            raw_response_patch=None,
            extracted_code_first=code1,
            extracted_code_patch=None,
        )

    # 2) Patch (single attempt)
    failure_evidence = (
        "\n\n[OFFICIAL_HUMANEVAL_TEST_RESULT]\n"
        f"result = {res1['result']}\n"
        "(Note: This is the official hidden test verdict; please patch the implementation accordingly.)\n"
        "\n[PREVIOUS_IMPLEMENTATION_CODE]\n"
        + (code1 if code1 else "<no code found>")
        + "\n"
    )

    patched_requirement = requirement + failure_evidence

    user_prompt2 = fill_prompt_template(
        template=template,
        requirement=patched_requirement,
        func_name=entry_point,
        func_signature=sig,
    )

    resp2 = deepseek_chat(cfg, system=system_prompt, user=user_prompt2)
    code2 = extract_code_from_response(resp2, entry_point)
    completion2 = make_humaneval_completion_from_codeblock(code2, entry_point) if code2 else completion1

    res2 = check_correctness(problem, completion2, timeout=timeout, completion_id=1)

    return TaskRunResult(
        task_id=task_id,
        entry_point=entry_point,
        passed=res2["passed"],
        result=res2["result"],
        used_patch=True,
        completion=completion2,
        raw_response_first=resp1,
        raw_response_patch=resp2,
        extracted_code_first=code1,
        extracted_code_patch=code2,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt_docx", type=str, default="Prompt.docx", help="Path to Prompt.docx template")
    p.add_argument(
        "--problem_file",
        type=str,
        default="data/human-eval-v2-20210705.jsonl",
        help="HumanEval problem json/jsonl",
    )
    p.add_argument("--out_dir", type=str, default="runs/run1", help="Output directory")
    p.add_argument("--model", type=str, default="deepseek-chat", help="DeepSeek model name")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--timeout", type=float, default=3.0, help="Per-task execution timeout (HumanEval harness)")
    p.add_argument("--api_timeout", type=int, default=120, help="HTTP request timeout for DeepSeek")
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="Debug: only run first N tasks (0 means all)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY env var. Example: export DEEPSEEK_API_KEY=...")

    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    project_root = Path(__file__).resolve().parent

    prompt_docx = Path(args.prompt_docx)
    if not prompt_docx.is_file():
        prompt_docx = project_root / args.prompt_docx
    if not prompt_docx.is_file():
        raise FileNotFoundError(f"Prompt.docx not found: {args.prompt_docx}")

    template = load_docx_text(prompt_docx)

    cfg = DeepSeekConfig(
        api_key=api_key,
        base_url=base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.api_timeout,
        max_retries=args.max_retries,
    )

    # System prompt: keep it minimal & stable
    system_prompt = "You are a meticulous Python algorithm engineer."

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    problem_file_path = resolve_problem_file(project_root, args.problem_file)
    problems = read_problems(str(problem_file_path))

    task_ids = sorted(problems.keys(), key=lambda x: int(x.split("/")[-1]))

    if args.limit and args.limit > 0:
        task_ids = task_ids[: args.limit]

    results: List[TaskRunResult] = []
    generations_path = out_dir / "generations.jsonl"
    samples_path = out_dir / "samples.jsonl"

    # Run tasks sequentially (safer for rate limits)
    for idx, task_id in enumerate(task_ids, 1):
        problem = problems[task_id]
        print(f"[{idx}/{len(task_ids)}] {task_id} ...", flush=True)

        r = run_one_task(
            problem=problem,
            template=template,
            cfg=cfg,
            system_prompt=system_prompt,
            timeout=args.timeout,
        )
        results.append(r)

        # Save raw generations + extracted code for audit/debug
        write_jsonl(
            str(generations_path),
            [
                {
                    "task_id": r.task_id,
                    "entry_point": r.entry_point,
                    "used_patch": r.used_patch,
                    "passed": r.passed,
                    "result": r.result,
                    "raw_response_first": r.raw_response_first,
                    "raw_response_patch": r.raw_response_patch,
                    "extracted_code_first": r.extracted_code_first,
                    "extracted_code_patch": r.extracted_code_patch,
                }
            ],
            append=True,
        )

    # Write samples.jsonl (1 completion per task) for official evaluator
    samples = [{"task_id": r.task_id, "completion": r.completion} for r in results]
    write_jsonl(str(samples_path), samples)

    # AssertionError: Some problems are not attempted.
    eval_problem_file = problem_file_path
    if args.limit and args.limit > 0:
        subset_path = out_dir / "problems_subset.jsonl"
        write_problem_subset_jsonl(problems, task_ids, subset_path)
        eval_problem_file = subset_path

    # Evaluate pass@1 using official script
    passk = evaluate_functional_correctness(
        sample_file=str(samples_path),
        k=[1],
        n_workers=4,
        timeout=args.timeout,
        problem_file=str(eval_problem_file),
    )

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    pass_at_1_simple = passed / total if total else 0.0

    summary = {
        "total": total,
        "passed": passed,
        "pass@1_simple": pass_at_1_simple,
        "pass@1_official": passk.get("pass@1"),
        "model": cfg.model,
        "base_url": cfg.base_url,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "timeout": args.timeout,
        "used_patch_count": sum(1 for r in results if r.used_patch),
        "problem_file_used_for_eval": str(eval_problem_file),
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n==== SUMMARY ====\n" + json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
