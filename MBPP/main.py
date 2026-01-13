from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from docx import Document
import multiprocessing as mp
import traceback


@dataclass
class DeepSeekConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout: float = 60.0  # HTTP timeout (seconds)
    max_retries: int = 6


def deepseek_chat(cfg: DeepSeekConfig, system: str, user: str) -> str:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }

    last_err: Optional[str] = None
    backoff = 1.0
    for _ in range(cfg.max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout)
            if r.status_code >= 400:
                last_err = f"HTTP {r.status_code}: {r.text}"
                # 402 is common for insufficient balance; no point retrying too much
                if r.status_code in (401, 402, 403):
                    break
                time.sleep(backoff)
                backoff = min(backoff * 1.8, 20.0)
                continue
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = repr(e)
            time.sleep(backoff)
            backoff = min(backoff * 1.8, 20.0)

    raise RuntimeError(f"DeepSeek API failed after retries. Last error: {last_err}")


def load_prompt_from_docx(docx_path: Path) -> str:
    doc = Document(str(docx_path))
    # Keep paragraph boundaries as newlines.
    parts = []
    for p in doc.paragraphs:
        parts.append(p.text)
    return "\n".join(parts).strip() + "\n"


def fill_prompt_template(template: str, requirement: str) -> str:
    prompt = template.replace("{REQUIREMENT}", requirement)
    for k in [
        "{COMPLEXITY_HINTS}",
        "{NUMERIC_RULES}",
        "{STABILITY_RULES}",
        "{INVALID_POLICY}",
        "{DATA_SCALE}",
        "{FUNC_NAME}",
        "{FUNC_SIGNATURE}",
    ]:
        prompt = prompt.replace(k, "")
    return prompt


_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_candidate_code_blocks(text: str) -> List[str]:
    blocks = []
    for m in _CODE_FENCE_RE.finditer(text):
        blk = m.group(1).strip("\n")
        if blk.strip():
            blocks.append(blk)
    return blocks


def _strip_markdown_fences(text: str) -> str:
    # Remove the triple backticks but keep content.
    return _CODE_FENCE_RE.sub(lambda m: m.group(1), text)


def choose_best_code_block(blocks: List[str], func_name: str) -> Optional[str]:
    # Prefer blocks containing the target def.
    def_pat = re.compile(rf"^\s*def\s+{re.escape(func_name)}\b", re.MULTILINE)
    for b in blocks:
        if def_pat.search(b):
            return b
    # Else prefer any block with at least one def.
    for b in blocks:
        if re.search(r"^\s*def\s+\w+\b", b, re.MULTILINE):
            return b
    return blocks[-1] if blocks else None


def extract_code_from_response(resp: str, func_name: str) -> str:
    blocks = extract_candidate_code_blocks(resp)
    if blocks:
        best = choose_best_code_block(blocks, func_name)
        return (best or "").strip()

    # No fenced block: use raw text.
    text = _strip_markdown_fences(resp).strip()
    if not text:
        return ""

    # Try to locate def line.
    lines = text.splitlines()
    def_pat = re.compile(rf"^(\s*)def\s+{re.escape(func_name)}\b")
    def_i = None
    for i, ln in enumerate(lines):
        if def_pat.match(ln):
            def_i = i
            break
    if def_i is not None:
        # include imports above def if present
        start = def_i
        import_like = re.compile(r"^\s*(from\s+\w|import\s+\w|@)")
        for j in range(def_i - 1, -1, -1):
            if import_like.match(lines[j]):
                start = j
            else:
                break
        return "\n".join(lines[start:]).strip()

    # Last resort: sometimes model outputs only body. Return it (caller may wrap).
    return text


def load_mbpp_tasks(problem_file: Path) -> List[Dict[str, Any]]:
    if problem_file.suffix.lower() == ".jsonl":
        tasks = []
        with problem_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                tasks.append({
                    "task_id": int(o["task_id"]),
                    "text": o["text"],
                    "ref_code": o.get("code", ""),
                    "test_setup_code": o.get("test_setup_code", "") or "",
                    "test_imports": [],  # jsonl doesn't separate imports usually
                    "test_list": list(o.get("test_list", [])),
                    "challenge_test_list": list(o.get("challenge_test_list", [])),
                })
        return tasks

    # .json (sanitized)
    data = json.loads(problem_file.read_text(encoding="utf-8"))
    tasks = []
    for o in data:
        tasks.append({
            "task_id": int(o["task_id"]),
            "text": o.get("prompt", o.get("text", "")),
            "ref_code": o.get("code", ""),
            "test_setup_code": "",
            "test_imports": list(o.get("test_imports", [])),
            "test_list": list(o.get("test_list", [])),
            "challenge_test_list": [],
        })
    return tasks


def infer_func_name(task: Dict[str, Any]) -> str:
    # Prefer from reference code: first def.
    ref = task.get("ref_code") or ""
    m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", ref, flags=re.MULTILINE)
    if m:
        return m.group(1)

    # Else infer from first assert
    tests = task.get("test_list") or []
    for t in tests:
        m2 = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", t)
        if m2:
            return m2.group(1)

    # Fallback
    return "solve"


def infer_signature_from_ref(task: Dict[str, Any], func_name: str) -> Optional[str]:
    ref = task.get("ref_code") or ""
    m = re.search(rf"^\s*def\s+{re.escape(func_name)}\s*\(([^)]*)\)\s*:", ref, flags=re.MULTILINE)
    if m:
        return "(" + m.group(1).strip() + ")"
    return None


def build_requirement(task: Dict[str, Any], func_name: str) -> str:
    sig = infer_signature_from_ref(task, func_name)
    hint = f"\n\nImplement EXACTLY this function:\n- Function name: {func_name}\n"
    if sig is not None:
        hint += f"- Signature: def {func_name}{sig}:\n"
    else:
        hint += f"- Signature: def {func_name}(...):  (infer parameter names from tests)\n"

    # Also include the first 3 tests as additional clarity (not as code to execute).
    tests = task.get("test_list") or []
    if tests:
        hint += "\nThe function will be tested with asserts like:\n" + "\n".join(tests[:3])

    return (task.get("text", "").strip() + hint).strip()


def _worker_run(code: str, setup: str, imports: List[str], tests: List[str], q: mp.Queue) -> None:
    try:
        glb: Dict[str, Any] = {}
        if setup:
            exec(setup, glb, glb)
        if imports:
            exec("\n".join(imports), glb, glb)
        exec(code, glb, glb)
        for t in tests:
            exec(t, glb, glb)
        q.put(("passed", None))
    except Exception:
        q.put(("failed", traceback.format_exc(limit=8)))


def run_mbpp_tests(code: str, setup: str, imports: List[str], tests: List[str], timeout_s: float) -> Tuple[bool, str]:
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_worker_run, args=(code, setup, imports, tests, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(1.0)
        return False, "timed out"
    try:
        status, detail = q.get_nowait()
    except Exception:
        return False, "no result (process crashed)"
    if status == "passed":
        return True, "passed"
    return False, (detail or "failed")


def build_patch_prompt(requirement: str, func_name: str, prev_resp: str, prev_code: str, fail_msg: str) -> str:
    # Keep workflow: one patch max, no test runner.
    return f"""
You wrote an implementation for MBPP. It failed hidden tests.

Requirement:
{requirement}

Target function name: {func_name}

Previous model output (raw):
{prev_resp}

Extracted code:
{prev_code}

Failure / traceback:
{fail_msg}

Fix the code with the MINIMAL change necessary. Output ONLY ONE Python code block with the full corrected function definition (same name). No explanations. No test runner.
""".strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_docx", type=str, required=True, help="Prompt.docx template")
    parser.add_argument("--problem_file", type=str, default="sanitized-mbpp.json", help="mbpp.jsonl or sanitized-mbpp.json")
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--out_dir", type=str, default="runs/mbpp_run1")
    parser.add_argument("--limit", type=int, default=0, help="0=all tasks")
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-task execution timeout (seconds)")
    parser.add_argument("--http_timeout", type=float, default=60.0, help="HTTP request timeout (seconds)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--enable_patch", action="store_true", help="Enable one patch attempt (NOT counted in pass@1)")
    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY environment variable.")

    cfg = DeepSeekConfig(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.http_timeout,
    )

    project_root = Path(__file__).resolve().parent
    prompt_docx_path = (project_root / args.prompt_docx).resolve()
    problem_file_path = (project_root / args.problem_file).resolve()

    out_dir = (project_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    template = load_prompt_from_docx(prompt_docx_path)

    tasks = load_mbpp_tasks(problem_file_path)
    tasks = sorted(tasks, key=lambda x: x["task_id"])

    if args.limit and args.limit > 0:
        tasks = tasks[: args.limit]

    samples_path = out_dir / "samples.jsonl"
    gens_path = out_dir / "generations.jsonl"
    results_path = out_dir / "samples.jsonl_results.jsonl"
    summary_path = out_dir / "summary.json"

    system_prompt = "You are a careful assistant that writes correct Python code."

    total = 0
    passed_first = 0
    passed_after_patch = 0
    used_patch = 0

    # truncate files
    for p in [samples_path, gens_path, results_path]:
        if p.exists():
            p.unlink()

    for idx, task in enumerate(tasks, start=1):
        total += 1
        func_name = infer_func_name(task)
        requirement = build_requirement(task, func_name)
        user_prompt = fill_prompt_template(template, requirement)

        print(f"[{idx}/{len(tasks)}] MBPP/{task['task_id']} ...")

        # 1) First try
        resp1 = deepseek_chat(cfg, system=system_prompt, user=user_prompt)
        code1 = extract_code_from_response(resp1, func_name).strip()

        # If model returned only body, wrap with signature from ref if available.
        if not re.search(rf"^\s*def\s+{re.escape(func_name)}\b", code1, flags=re.MULTILINE):
            sig = infer_signature_from_ref(task, func_name) or "()"
            body = code1.strip("\n")
            if not body:
                body = "pass"
            # indent body
            body_lines = body.splitlines()
            body_lines = [("    " + ln) if ln.strip() else "" for ln in body_lines]
            code1 = f"def {func_name}{sig}:\n" + "\n".join(body_lines) + "\n"

        setup = task.get("test_setup_code", "") or ""
        imports = task.get("test_imports", []) or []
        tests = task.get("test_list", []) or []

        ok1, msg1 = run_mbpp_tests(code1, setup, imports, tests, args.timeout)

        # write sample + generation
        with samples_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "task_id": task["task_id"],
                "completion": code1,
            }, ensure_ascii=False) + "\n")

        with gens_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "task_id": task["task_id"],
                "func_name": func_name,
                "requirement": requirement,
                "prompt_used": user_prompt,
                "response_raw_first": resp1,
                "extracted_code_first": code1,
                "first_passed": ok1,
                "first_result": msg1,
            }, ensure_ascii=False) + "\n")

        ok_final = ok1
        final_msg = msg1

        if ok1:
            passed_first += 1
            passed_after_patch += 1
        else:
            # 2) Optional one-patch attempt (NOT counted in pass@1)
            if args.enable_patch:
                patch_prompt = build_patch_prompt(requirement, func_name, resp1, code1, msg1)
                resp2 = deepseek_chat(cfg, system=system_prompt, user=patch_prompt)
                code2 = extract_code_from_response(resp2, func_name).strip()

                if not re.search(rf"^\s*def\s+{re.escape(func_name)}\b", code2, flags=re.MULTILINE):
                    sig = infer_signature_from_ref(task, func_name) or "()"
                    body = code2.strip("\n") or "pass"
                    body_lines = [("    " + ln) if ln.strip() else "" for ln in body.splitlines()]
                    code2 = f"def {func_name}{sig}:\n" + "\n".join(body_lines) + "\n"

                ok2, msg2 = run_mbpp_tests(code2, setup, imports, tests, args.timeout)
                used_patch += 1

                with gens_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "task_id": task["task_id"],
                        "func_name": func_name,
                        "response_raw_patch": resp2,
                        "extracted_code_patch": code2,
                        "patch_passed": ok2,
                        "patch_result": msg2,
                    }, ensure_ascii=False) + "\n")

                if ok2:
                    passed_after_patch += 1
                    ok_final = True
                    final_msg = "passed after patch"
                else:
                    ok_final = False
                    final_msg = msg2

        with results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "task_id": task["task_id"],
                "passed": ok_final,
                "result": final_msg,
                "passed_first": ok1,
            }, ensure_ascii=False) + "\n")

    pass_at_1 = passed_first / total if total else 0.0
    pass_with_patch = passed_after_patch / total if total else 0.0

    summary = {
        "total": total,
        "passed_first": passed_first,
        "pass@1": round(pass_at_1, 6),
        "passed_after_patch": passed_after_patch,
        "pass_with_patch": round(pass_with_patch, 6),
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "enable_patch": bool(args.enable_patch),
        "used_patch_count": used_patch,
        "problem_file": str(problem_file_path),
        "prompt_docx": str(prompt_docx_path),
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n==== SUMMARY ====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
