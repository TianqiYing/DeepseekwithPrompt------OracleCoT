from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import multiprocessing as mp


def _read_docx_text(docx_path: Path) -> str:
    try:
        from docx import Document  # type: ignore
        doc = Document(str(docx_path))
        parts = []
        for p in doc.paragraphs:
            parts.append(p.text)
        return "\n".join(parts).strip()
    except Exception:
        # Fallback: unzip and parse document.xml
        import zipfile
        try:
            with zipfile.ZipFile(str(docx_path), "r") as zf:
                xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
            # Very simple XML text extraction
            xml = xml.replace("</w:t>", "\n")
            xml = re.sub(r"<[^>]+>", "", xml)
            # normalize newlines
            xml = re.sub(r"\n{3,}", "\n\n", xml)
            return xml.strip()
        except Exception as e:
            raise RuntimeError(f"Failed to read prompt docx: {docx_path} ({e})")


@dataclass
class DeepSeekConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 60.0
    max_retries: int = 6
    backoff_s: float = 1.2


def deepseek_chat(cfg: DeepSeekConfig, *, system: str, user: str) -> str:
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

    last_err: Optional[Exception] = None
    for i in range(cfg.max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_s)
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
            sleep = cfg.backoff_s * (2 ** i)
            time.sleep(min(sleep, 20.0))
    raise RuntimeError(f"DeepSeek API failed after retries. Last error: {last_err!r}")


def load_humaneval_et_jsonl(path: Path) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
    return tasks


def extract_signature_from_prompt(prompt: str, entry_point: str) -> Optional[str]:
    m = re.search(rf"^def\s+{re.escape(entry_point)}\s*(\([^)]*\)\s*(?:->\s*[^:]+)?):",
                  prompt, flags=re.MULTILINE)
    if not m:
        return None
    sig = m.group(1)
    return sig


def build_user_prompt(template: str, requirement: str, entry_point: str, signature: Optional[str]) -> str:
    text = template.replace("{REQUIREMENT}", requirement)

    # Fill optional knobs with empty defaults
    for k in ["{COMPLEXITY_HINTS}", "{NUMERIC_RULES}", "{STABILITY_RULES}", "{INVALID_POLICY}", "{DATA_SCALE}"]:
        text = text.replace(k, "")

    text = text.replace("{FUNC_NAME}", entry_point)
    if signature is None:
        # minimal signature placeholder
        text = text.replace("{FUNC_SIGNATURE}", "(...)")
    else:
        text = text.replace("{FUNC_SIGNATURE}", signature)

    return text


_FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)

def extract_python_code(response: str) -> str:
    m = _FENCE_RE.search(response)
    if m:
        code = m.group(1)
        return code.strip()

    # Fallback: find first def
    idx = response.find("def ")
    if idx >= 0:
        return response[idx:].strip()

    # As last resort, return entire response
    return response.strip()


def normalize_to_entry_point(code: str, entry_point: str) -> str:
    if re.search(rf"^def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
        return code

    defs = re.findall(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\b", code, flags=re.MULTILINE)
    unique_defs = list(dict.fromkeys(defs))
    if len(unique_defs) == 1:
        old = unique_defs[0]
        code = re.sub(rf"^def\s+{re.escape(old)}\b", f"def {entry_point}", code, flags=re.MULTILINE)
    return code


def _exec_with_timeout(import_prefix: str, candidate_code: str, test_code: str, entry_point: str) -> Tuple[bool, str]:
    try:
        glb: Dict[str, Any] = {"__name__": "__main__"}

        if import_prefix.strip():
            exec(import_prefix, glb, glb)

        exec(candidate_code, glb, glb)

        if entry_point not in glb or not callable(glb.get(entry_point)):
            return False, f"exception: entry_point '{entry_point}' not defined"

        exec(test_code, glb, glb)

        if "check" in glb and callable(glb["check"]):
            glb["check"](glb[entry_point])
        else:
            # Fallback: sometimes test code names it differently
            # Try any function named 'test_check' etc.
            for name in ["test_check", "run_test", "tests"]:
                if name in glb and callable(glb[name]):
                    glb[name](glb[entry_point])
                    break
            else:
                return False, "exception: no check() found in test code"

        return True, "passed"
    except AssertionError as e:
        return False, f"failed: {e}"
    except Exception as e:
        tb = traceback.format_exc(limit=4)
        return False, f"exception: {type(e).__name__}: {e} | {tb}"


def _mp_worker(import_prefix: str, candidate_code: str, test_code: str, entry_point: str, q) -> None:
    try:
        ok, res = _exec_with_timeout(import_prefix, candidate_code, test_code, entry_point)
        q.put((ok, res))
    except Exception as e:
        q.put((False, f"exception: worker crashed: {type(e).__name__}: {e}"))


def check_correctness(import_prefix: str, candidate_code: str, test_code: str, entry_point: str, timeout_s: float) -> Tuple[bool, str]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()

    p = ctx.Process(target=_mp_worker, args=(import_prefix, candidate_code, test_code, entry_point, q))
    p.start()
    p.join(timeout_s)

    if p.is_alive():
        p.terminate()
        p.join(1.0)
        return False, "timed out"

    try:
        ok, res = q.get_nowait()
        return bool(ok), str(res)
    except Exception:
        return False, "exception: no result (worker crashed)"


def extract_import_prefix(dataset_prompt: str, entry_point: str) -> str:
    lines = dataset_prompt.splitlines()
    out: List[str] = []
    for line in lines:
        if re.match(rf"^\s*def\s+{re.escape(entry_point)}\b", line):
            break
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt_docx", type=str, required=True)
    ap.add_argument("--problem_file", type=str, required=True)
    ap.add_argument("--model", type=str, default="deepseek-chat")
    ap.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--enable_patch", action="store_true", help="Optional: one patch attempt after fail (does NOT change pass@1).")
    args = ap.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY env var. In Git Bash: export DEEPSEEK_API_KEY='sk-...'\n")

    project_root = Path(__file__).resolve().parent
    prompt_path = (project_root / args.prompt_docx).resolve()
    problem_path = (project_root / args.problem_file).resolve()
    out_dir = (project_root / args.out_dir).resolve()
    ensure_dir(out_dir)

    template = _read_docx_text(prompt_path)

    tasks = load_humaneval_et_jsonl(problem_path)
    if args.limit and args.limit > 0:
        tasks = tasks[: args.limit]

    cfg = DeepSeekConfig(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    system_prompt = "You are a helpful assistant."

    generations: List[Dict[str, Any]] = []
    samples: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []

    passed_first = 0
    passed_after_patch = 0
    used_patch = 0

    total = len(tasks)

    for i, t in enumerate(tasks, start=1):
        task_id = t.get("task_id", f"task{i}")
        entry_point = t.get("entry_point") or t.get("entry") or t.get("function_name") or ""
        if not entry_point:
            # best-effort: parse from prompt
            m = re.search(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", t.get("prompt", ""), flags=re.MULTILINE)
            entry_point = m.group(1) if m else "candidate"

        dataset_prompt = t.get("prompt", "")
        requirement = dataset_prompt.strip()

        signature = extract_signature_from_prompt(dataset_prompt, entry_point)
        user_prompt = build_user_prompt(template, requirement, entry_point, signature)

        print(f"[{i}/{total}] {task_id} ...", flush=True)

        # 1) Generate
        raw1 = deepseek_chat(cfg, system=system_prompt, user=user_prompt)
        code1 = extract_python_code(raw1)
        code1 = normalize_to_entry_point(code1, entry_point)

        import_prefix = extract_import_prefix(dataset_prompt, entry_point)
        test_code = t.get("test", "")

        ok1, res1 = check_correctness(import_prefix, code1, test_code, entry_point, timeout_s=args.timeout)

        generations.append({
            "task_id": task_id,
            "entry_point": entry_point,
            "raw_response_1": raw1,
            "code_1": code1,
            "result_1": res1,
            "passed_1": ok1,
        })

        samples.append({
            "task_id": task_id,
            "completion": code1,
        })

        final_ok = ok1
        final_res = res1
        final_code = code1

        if ok1:
            passed_first += 1
            passed_after_patch += 1
        else:
            # 2) Optional patch (one attempt max) – does NOT affect pass@1
            if args.enable_patch:
                used_patch += 1
                patch_prompt = (
                    user_prompt
                    + "\n\n[FAILED TEST OUTPUT]\n"
                    + str(res1)
                    + "\n\nPlease provide a patched full implementation (same function name/signature). "
                      "Output ONLY the final code in a single python code block."
                )
                raw2 = deepseek_chat(cfg, system=system_prompt, user=patch_prompt)
                code2 = extract_python_code(raw2)
                code2 = normalize_to_entry_point(code2, entry_point)

                ok2, res2 = check_correctness(import_prefix, code2, test_code, entry_point, timeout_s=args.timeout)

                generations[-1].update({
                    "raw_response_2": raw2,
                    "code_2": code2,
                    "result_2": res2,
                    "passed_2": ok2,
                })

                if ok2:
                    final_ok = True
                    final_res = res2
                    final_code = code2
                    passed_after_patch += 1
                else:
                    final_ok = False
                    final_res = res2
                    final_code = code2

                # overwrite sample with patched code (for analysis), but pass@1 remains first attempt
                samples[-1]["completion"] = final_code

        results.append({
            "task_id": task_id,
            "passed": bool(final_ok),
            "result": str(final_res),
            "passed_first": bool(ok1),
        })

    # Write artifacts
    write_jsonl(out_dir / "generations.jsonl", generations)
    write_jsonl(out_dir / "samples.jsonl", samples)
    write_jsonl(out_dir / "samples.jsonl_results.jsonl", results)

    summary = {
        "total": total,
        "passed_first": passed_first,
        "pass@1": (passed_first / total) if total else 0.0,
        "passed_final": passed_after_patch,
        "pass_final": (passed_after_patch / total) if total else 0.0,
        "used_patch_count": used_patch,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "problem_file": str(problem_path),
        "prompt_docx": str(prompt_path),
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n==== SUMMARY ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
