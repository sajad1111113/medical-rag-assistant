"""Evaluate the live Medical RAG multi-agent API against real MedQA-USMLE diagnostic vignettes."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx

RENDER_URL = "https://medical-rag-assistant-yhli.onrender.com"
HF_DATASET_URL = "https://datasets-server.huggingface.co/rows"

_AGE_RE = re.compile(r"\b(\d{1,3})-year-old\b", re.IGNORECASE)
_SEX_FEMALE_RE = re.compile(r"\b(woman|girl|female|she|her)\b", re.IGNORECASE)
_SEX_MALE_RE = re.compile(r"\b(man|boy|male|he|his)\b", re.IGNORECASE)
_QUESTION_TAIL_RE = re.compile(r"(which of the following|what is the most likely).*$", re.IGNORECASE | re.DOTALL)


def fetch_usmle_cases(limit: int = 12) -> list[dict]:
    """Fetch real diagnostic clinical vignettes from MedQA-USMLE (test split)."""
    resp = httpx.get(
        HF_DATASET_URL,
        params={
            "dataset": "GBaker/MedQA-USMLE-4-options",
            "config": "default",
            "split": "test",
            "offset": 0,
            "length": 100,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    cases: list[dict] = []
    for item in resp.json()["rows"]:
        row = item["row"]
        q = row["question"].strip()
        ans = row["answer"].strip().strip('"').strip()
        ql = q.lower()
        if "most likely diagnosis" not in ql and "most likely cause" not in ql:
            continue
        age_m = _AGE_RE.search(q)
        if not age_m:
            continue
        age = max(1, min(110, int(age_m.group(1))))
        if _SEX_FEMALE_RE.search(q):
            sex = "female"
        elif _SEX_MALE_RE.search(q):
            sex = "male"
        else:
            sex = "other"

        vignette = _QUESTION_TAIL_RE.sub("", q).strip()
        first_sentence = vignette.split(".")[0].strip() or vignette[:140]
        cases.append(
            {
                "case_id": f"USMLE-{item['row_idx']}",
                "age": age,
                "sex": sex,
                "chief_complaint": first_sentence[:220],
                "history_of_present_illness": vignette,
                "ground_truth": ans,
            }
        )
        if len(cases) >= limit:
            break
    return cases


async def judge_match(
    client: httpx.AsyncClient,
    ground_truth: str,
    consensus: list[str],
    specialists: dict[str, list[str]],
    judge_key: str,
) -> dict:
    """Use an independent LLM judge (Groq) to check semantic match against ground truth."""
    if not judge_key:
        gt_low = ground_truth.lower()
        top1 = bool(consensus and gt_low in consensus[0].lower())
        top5 = any(gt_low in d.lower() for d in consensus)
        return {"top1_hit": top1, "top5_hit": top5, "specialist_hits": {}}

    prompt = (
        f"Ground-truth USMLE diagnosis/cause: {ground_truth}\n"
        f"Consensus differentials (ordered, Persian+English): {json.dumps(consensus, ensure_ascii=False)}\n"
        f"Per-specialist differentials: {json.dumps(specialists, ensure_ascii=False)}\n\n"
        "Return STRICT JSON:\n"
        '{"top1_hit": bool (does consensus[0] semantically match ground_truth?), '
        '"top5_hit": bool (does any item in consensus match ground_truth, including exact medical synonyms like cholecystitis for obstruction of cystic duct?), '
        '"specialist_hits": {<role>: bool for each role in specialists}, '
        '"note": "1 short sentence"}'
    )
    resp = await client.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {judge_key}", "Content-Type": "application/json"},
        json={
            "model": "openai/gpt-oss-120b",
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "max_tokens": 1200,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return json.loads(content)


async def evaluate_case(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    render_url: str,
    case: dict,
    judge_key: str,
) -> dict:
    async with sem:
        t0 = time.time()
        payload = {
            "age": case["age"],
            "sex": case["sex"],
            "chief_complaint": case["chief_complaint"],
            "history_of_present_illness": case["history_of_present_illness"],
            "avatar_locations": [],
            "past_medical_history": [],
            "current_medications": [],
            "allergies": [],
        }
        try:
            r = await client.post(f"{render_url}/api/v1/clinical/pre-visit-report", json=payload, timeout=240.0)
        except Exception as exc:
            return {
                "case_id": case["case_id"],
                "ground_truth": case["ground_truth"],
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.time() - t0, 1),
            }
        elapsed = time.time() - t0
        if r.status_code != 200:
            return {
                "case_id": case["case_id"],
                "ground_truth": case["ground_truth"],
                "error": f"HTTP {r.status_code}: {r.text[:200]}",
                "elapsed_s": round(elapsed, 1),
            }
        data = r.json()
        specialists = {
            f"{op['role']} ({op['model_name']})": op.get("differential_diagnoses", [])
            for op in data.get("model_opinions", [])
            if op.get("differential_diagnoses")
        }
        judged = await judge_match(
            client,
            case["ground_truth"],
            data.get("consensus_differentials", []),
            specialists,
            judge_key,
        )
        return {
            "case_id": case["case_id"],
            "ground_truth": case["ground_truth"],
            "elapsed_s": round(elapsed, 1),
            "evidence_count": len(data.get("retrieved_evidence", [])),
            "consensus_top3": data.get("consensus_differentials", [])[:3],
            "conflicts": data.get("diagnostic_conflicts", []),
            "models_used": [f"{op['role']}={op['model_name']}" for op in data.get("model_opinions", [])],
            "top1_hit": bool(judged.get("top1_hit")),
            "top5_hit": bool(judged.get("top5_hit")),
            "specialist_hits": judged.get("specialist_hits", {}),
            "judge_note": judged.get("note", ""),
        }


async def run_benchmark(limit: int, render_url: str, judge_key: str) -> None:
    cases = fetch_usmle_cases(limit=limit)
    print(f"Fetched {len(cases)} real MedQA-USMLE diagnostic cases.")
    sem = asyncio.Semaphore(1)
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(
            *[evaluate_case(sem, client, render_url, c, judge_key) for c in cases]
        )

    valid = [r for r in results if "error" not in r]
    n = len(valid)
    top1 = sum(1 for r in valid if r["top1_hit"])
    top5 = sum(1 for r in valid if r["top5_hit"])
    with_ev = sum(1 for r in valid if r["evidence_count"] > 0)
    avg_s = sum(r["elapsed_s"] for r in valid) / n if n else 0.0

    print("\n=== CLINICAL BENCHMARK SUMMARY ===")
    print(f"Total cases: {len(results)} | Succeeded: {n} | Errors: {len(results) - n}")
    if n:
        print(f"Top-1 Consensus Accuracy: {top1}/{n} ({100*top1/n:.1f}%)")
        print(f"Top-5 Consensus Accuracy: {top5}/{n} ({100*top5/n:.1f}%)")
        print(f"Cases with RAG Evidence (>0 chunks): {with_ev}/{n} ({100*with_ev/n:.1f}%)")
        print(f"Average Latency: {avg_s:.1f}s")

    print("\n=== PER-CASE DETAILS ===")
    for r in results:
        if "error" in r:
            print(f"[ERR] {r['case_id']} | GT={r['ground_truth']} | {r['error']}")
        else:
            mark = "TOP1" if r["top1_hit"] else ("TOP5" if r["top5_hit"] else "MISS")
            print(
                f"[{mark}] {r['case_id']} ({r['elapsed_s']}s, ev={r['evidence_count']}) | "
                f"GT={r['ground_truth']} | Top3={r['consensus_top3']}"
            )
            if r["judge_note"]:
                print(f"       Note: {r['judge_note']}")

    out_path = Path("data/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--render-url", default=RENDER_URL)
    args = parser.parse_args()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    asyncio.run(run_benchmark(args.limit, args.render_url.rstrip("/"), groq_key))
