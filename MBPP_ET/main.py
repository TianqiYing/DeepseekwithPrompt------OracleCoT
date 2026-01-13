from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import multiprocessing as mp

import requests


def _read_docx_text_fallback(docx_path: Path) -> str:
    import zipfile
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(docx_path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)

    # WordprocessingML namespace
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    parts: List[str] = []
    for p in root.findall(".//w:p", ns):
        texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
        if texts:
            parts.append("".join(texts))
        else:
            # Keep paragraph breaks even if empty
            parts.append("")
    return "\n".join(parts).strip()


def load_prompt_template(prompt_docx: Path) -> str:
    try:
        from docx import Document  # type: ignore
        doc = Document(str(prompt_docx))
        lines: List[str] = []
        for p in doc.paragraphs:
            lines.append(p.text)
        return "\n".join(lines).strip()
    except Exception:
        return _read_docx_text_fallback(prompt_docx)


def fill_prompt_template(
    template: str,
    requirement: str,
    func_name: str,
    func_signature: str,
) -> str:
    # Default empty knobs
    repl = {
        "{REQUIREMENT}": requirement,
        "{FUNC_NAME}": func_name,
        "{FUNC_SIGNATURE}": func_signature,
        "{COMPLEXITY_HINTS}": "",
        "{NUMERIC_RULES}": "",
        "{STABILITY_RULES}": "",
        "{INVALID_POLICY}": "",
        "{DATA_SCALE}": "",
    }
    out = template
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


@dataclass
class DeepSeekConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_tokens: int = 4096
    request_timeout_s: float = 60.0
    max_retries: int = 5


def deepseek_chat(cfg: DeepSeekConfig, system: str, user: str) -> str:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
    }

    last_err: Optional[str] = None
    for attempt in range(cfg.max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=cfg.request_timeout_s)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text}"
                # Retry on transient errors
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(last_err)

            data = r.json()
            choices = data.get("choices", [])
            if not choices:
                raise RuntimeError(f"Empty choices: {data}")
            msg = choices[0].get("message", {})
            content = msg.get("content", "")
            if not isinstance(content, str):
                raise RuntimeError(f"Bad content type: {type(content)}")
            return content
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(1.2 * (attempt + 1))

    raise RuntimeError(f"DeepSeek API failed after retries. Last error: {last_err}")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
    return tasks


def infer_signature(entry_point: str, task: Dict[str, Any]) -> str:
    code = task.get("code") or ""
    if isinstance(code, str):
        m = re.search(rf"def\s+{re.escape(entry_point)}\s*\((.*?)\)\s*:", code)
        if m:
            args = m.group(1).strip()
            return f"({args})"

    tests = task.get("test_list") or []
    if isinstance(tests, list) and tests:
        first = tests[0]
        if isinstance(first, str):
            # Extract "... entry_point(...)" substring
            mm = re.search(rf"{re.escape(entry_point)}\s*\((.*)\)", first)
            if mm:
                call_src = f"{entry_point}({mm.group(1)})"
                try:
                    expr = ast.parse(call_src, mode="eval").body
                    if isinstance(expr, ast.Call):
                        n = len(expr.args) + len(expr.keywords)
                        # Prefer positional-style names
                        names = []
                        base = ["a", "b", "c", "d", "e", "f", "g", "h"]
                        for i in range(n):
                            if i < len(base):
                                names.append(base[i])
                            else:
                                names.append(f"arg{i}")
                        return "(" + ", ".join(names) + ")"
                except Exception:
                    pass

    return "(*args, **kwargs)"


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

def extract_candidate_code(model_output: str, entry_point: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(model_output or "")
    if blocks:
        # Prefer block with correct function
        for b in blocks:
            if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", b):
                return b.strip()
        return blocks[0].strip()

    # Fallback: locate def entry_point
    m = re.search(rf"def\s+{re.escape(entry_point)}\s*\(", model_output)
    if m:
        return model_output[m.start():].strip()

    # Last resort: return all (may fail)
    return (model_output or "").strip()


def ensure_has_def(code: str, entry_point: str) -> str:
    if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", code):
        return code
    # If it looks like an indented body, wrap with generic signature
    if "\n" in code and all((ln.startswith(" ") or ln.startswith("\t") or not ln.strip()) for ln in code.splitlines()):
        return f"def {entry_point}(*args, **kwargs):\n" + code
    # Otherwise still wrap as a single-line pass-through
    return f"def {entry_point}(*args, **kwargs):\n    " + " ".join(code.splitlines()) + "\n"


def _exec_mbpp_et(
    candidate_code: str,
    test_setup_code: str,
    tests: List[str],
) -> Tuple[bool, str]:
    glb: Dict[str, Any] = {}
    loc: Dict[str, Any] = {}

    program = ""
    if test_setup_code:
        program += test_setup_code.rstrip() + "\n\n"
    program += candidate_code.rstrip() + "\n\n"
    program += "\n".join(tests).rstrip() + "\n"

    try:
        exec(program, glb, loc)
        return True, "passed"
    except AssertionError as e:
        tb = traceback.format_exc(limit=2)
        return False, f"assertion_failed: {e}\n{tb}"
    except Exception as e:
        tb = traceback.format_exc(limit=2)
        return False, f"exception: {type(e).__name__}: {e}\n{tb}"


def _mp_worker(candidate_code: str, test_setup_code: str, tests: List[str], q) -> None:
    try:
        ok, res = _exec_mbpp_et(candidate_code, test_setup_code, tests)
        q.put((ok, res))
    except Exception as e:
        q.put((False, f"exception: worker crashed: {type(e).__name__}: {e}"))


def check_correctness(candidate_code: str, test_setup_code: str, tests: List[str], timeout_s: float) -> Tuple[bool, str]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_mp_worker, args=(candidate_code, test_setup_code, tests, q))
    p.start()
    p.join(timeout_s)

    if p.is_alive():
        p.terminate()
        p.join(1.0)
        return False, "timed_out"

    try:
        ok, res = q.get_nowait()
        return bool(ok), str(res)
    except Exception:
        return False, "exception: no result (worker crashed)"


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt_docx", type=str, required=True)
    ap.add_argument("--problem_file", type=str, required=True, help="MBPP_ET jsonl path")
    ap.add_argument("--model", type=str, default="deepseek-chat")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--enable_patch", action="store_true")
    ap.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=4096)

    args = ap.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY env var")

    cfg = DeepSeekConfig(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=float(args.temperature),
        max_tokens=int(args.max_tokens),
    )

    prompt_docx = Path(args.prompt_docx).resolve()
    problem_path = Path(args.problem_file).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    template = load_prompt_template(prompt_docx)

    tasks = read_jsonl(problem_path)
    if args.limit is not None:
        tasks = tasks[: int(args.limit)]

    # Logs
    generations: List[Dict[str, Any]] = []
    samples: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []

    passed_first = 0
    passed_final = 0
    used_patch_count = 0

    system_prompt = "You are a helpful assistant that follows the user's instructions precisely."

    total = len(tasks)
    for idx, task in enumerate(tasks, start=1):
        task_id = task.get("task_id", idx)
        entry_point = str(task.get("entry_point", "")).strip()
        if not entry_point:
            entry_point = "solution"

        sig = infer_signature(entry_point, task)

        requirement_text = str(task.get("text", "")).strip()
        requirement = (
            requirement_text
            + "\n\n"
            + f"Function name (entry_point): {entry_point}\n"
            + f"Required signature: def {entry_point}{sig}:"
        )

        user_prompt = fill_prompt_template(
            template=template,
            requirement=requirement,
            func_name=entry_point,
            func_signature=sig,
        )

        print(f"[{idx}/{total}] MBPP_ET/{task_id} ...")

        t0 = time.time()
        resp1 = deepseek_chat(cfg, system=system_prompt, user=user_prompt)
        code1 = extract_candidate_code(resp1, entry_point)
        code1 = ensure_has_def(code1, entry_point)

        test_setup_code = str(task.get("test_setup_code", "") or "")
        test_list = task.get("test_list") or []
        chall = task.get("challenge_test_list") or []
        tests: List[str] = []
        for x in (test_list if isinstance(test_list, list) else []):
            if isinstance(x, str) and x.strip():
                tests.append(x.strip())
        for x in (chall if isinstance(chall, list) else []):
            if isinstance(x, str) and x.strip():
                tests.append(x.strip())

        ok1, res1 = check_correctness(code1, test_setup_code, tests, timeout_s=float(args.timeout))
        elapsed1 = time.time() - t0

        ok_final = ok1
        res_final = res1
        code_final = code1
        resp2 = None

        if ok1:
            passed_first += 1
            passed_final += 1
        else:
            # Optional single patch attempt (does NOT affect pass@1)
            if args.enable_patch:
                used_patch_count += 1
                patch_prompt = (
                    user_prompt
                    + "\n\n"
                    + "=== External Test Failure (from oracle) ===\n"
                    + f"{res1}\n"
                    + "Please apply ONE PATCH (Section 4) and output the patched full function in a Python code block.\n"
                )
                try:
                    resp2 = deepseek_chat(cfg, system=system_prompt, user=patch_prompt)
                    code2 = extract_candidate_code(resp2, entry_point)
                    code2 = ensure_has_def(code2, entry_point)
                    ok2, res2 = check_correctness(code2, test_setup_code, tests, timeout_s=float(args.timeout))
                    ok_final = ok2
                    res_final = res2
                    code_final = code2
                    if ok2:
                        passed_final += 1
                except Exception as e:
                    ok_final = False
                    res_final = f"patch_failed: {type(e).__name__}: {e}"

        generations.append({
            "task_id": task_id,
            "entry_point": entry_point,
            "signature": sig,
            "prompt": user_prompt,
            "response": resp1,
            "code_extracted": code1,
            "passed_first": ok1,
            "result_first": res1,
            "response_patch": resp2,
            "code_final": code_final,
            "passed_final": ok_final,
            "result_final": res_final,
            "elapsed_s": elapsed1,
        })

        samples.append({
            "task_id": task_id,
            "entry_point": entry_point,
            "completion": code_final,
        })

        results.append({
            "task_id": task_id,
            "passed_first": ok1,
            "result_first": res1,
            "passed_final": ok_final,
            "result_final": res_final,
        })

    # Write artifacts
    write_jsonl(out_dir / "generations.jsonl", generations)
    write_jsonl(out_dir / "samples.jsonl", samples)
    write_jsonl(out_dir / "samples.jsonl_results.jsonl", results)

    pass_at_1 = passed_first / total if total else 0.0
    summary = {
        "total": total,
        "passed": passed_first,
        "pass@1": pass_at_1,
        "passed_final": passed_final,
        "enable_patch": bool(args.enable_patch),
        "used_patch_count": used_patch_count,
        "model": cfg.model,
        "base_url": cfg.base_url,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "timeout": float(args.timeout),
        "problem_file": str(problem_path),
        "prompt_docx": str(prompt_docx),
        "out_dir": str(out_dir),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n==== SUMMARY ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
