"""Tri-model clinical orchestrator (Extractor -> Evidence Assistant -> Quality Reviewer)."""

import asyncio
from collections import Counter
import json
import logging
import re

import httpx

from app.core.config import get_settings
from app.models.anatomy import ANATOMY_BY_ID
from app.models.clinical import (
    EvidenceCitation,
    ModelClinicalOpinion,
    PatientIntake,
    PreVisitReport,
    RetrievalQuery,
)
from app.services.retrieval import HybridRetrievalService

logger = logging.getLogger(__name__)
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_PAREN_RE = re.compile(r"\([^)]*\)")


def _normalize_diff_key(text: str) -> str:
    """Normalize Persian/English diagnosis phrasing so Stage 2 & Stage 3 agreements match."""
    cleaned = text.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    no_paren = _PAREN_RE.sub("", cleaned)
    normalized = " ".join(no_paren.lower().split()).strip(" -–—:،,.")
    return normalized or " ".join(cleaned.lower().split())


def _build_consensus_differentials(opinions: list[ModelClinicalOpinion]) -> list[str]:
    """Aggregate differentials across models while preserving priority order and descriptive wording."""
    counts: Counter[str] = Counter()
    best_label: dict[str, str] = {}
    first_order: dict[str, int] = {}
    seq = 0

    for op in opinions:
        seen_in_op: set[str] = set()
        for raw_diff in op.differential_diagnoses:
            label = raw_diff.strip()
            if not label:
                continue
            key = _normalize_diff_key(label)
            if key in seen_in_op:
                continue
            seen_in_op.add(key)
            counts[key] += 1
            if key not in first_order:
                first_order[key] = seq
                seq += 1
            prev = best_label.get(key, "")
            if not prev or len(label) >= len(prev):
                best_label[key] = label

    agreed = [k for k, cnt in counts.items() if cnt >= 2]
    if agreed:
        agreed.sort(key=lambda k: (-counts[k], first_order[k]))
        ordered_keys = agreed + [k for k in counts if k not in agreed][: max(0, 5 - len(agreed))]
    else:
        ordered_keys = sorted(counts.keys(), key=lambda k: (-counts[k], first_order[k]))[:5]
    return [best_label[k] for k in ordered_keys]


def _extract_json_object(raw: str | None) -> dict | None:
    if not raw:
        return None
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = _JSON_BLOCK_RE.search(raw)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _coerce_str_list(items: object) -> list[str]:
    """Normalize LLM list items (strings or structured dicts) into clean strings."""
    if not isinstance(items, list):
        return []
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            val = item.strip()
            if val:
                out.append(val)
        elif isinstance(item, dict):
            primary = (
                item.get("name")
                or item.get("title")
                or item.get("diagnosis")
                or item.get("question")
                or item.get("test")
                or item.get("medication")
                or item.get("flag")
            )
            detail = item.get("description") or item.get("reason") or item.get("rationale") or item.get("notes")
            if primary and detail:
                out.append(f"{str(primary).strip()} — {str(detail).strip()}")
            elif primary:
                out.append(str(primary).strip())
            else:
                joined = " — ".join(str(v).strip() for v in item.values() if v is not None and str(v).strip())
                if joined:
                    out.append(joined)
        elif item is not None:
            val = str(item).strip()
            if val:
                out.append(val)
    return out


class ClinicalAIService:
    """Orchestrates the 3-stage clinical AI pipeline grounded in governed RAG evidence."""

    def __init__(self, retrieval: HybridRetrievalService) -> None:
        self._retrieval = retrieval
        self._settings = get_settings()
        self._dynamic_medgemma_url: str = ""
        self._dynamic_medgemma_model: str = ""

    def set_medgemma_endpoint(self, base_url: str, model_name: str = "medgemma2:e4b") -> None:
        """Dynamically register or clear a live MedGemma 2 OpenAI-compatible tunnel URL."""
        self._dynamic_medgemma_url = base_url.strip().rstrip("/")
        self._dynamic_medgemma_model = model_name.strip() or "medgemma2:e4b"

    def get_medgemma_config(self) -> tuple[str, str, str]:
        """Return (base_url, api_key, model_name) for MedGemma 2 if configured."""
        settings = get_settings()
        base = self._dynamic_medgemma_url or settings.medgemma_base_url.strip().rstrip("/")
        model = self._dynamic_medgemma_model or settings.medgemma_model_name.strip() or "medgemma2:e4b"
        key = settings.medgemma_api_key.strip() or "ollama"
        return base, key, model

    def _use_cloud(self) -> bool:
        settings = get_settings()
        return settings.ai_provider_mode == "cloud" and bool(settings.openai_api_key.strip())

    def _format_patient_context(self, intake: PatientIntake) -> str:
        avatar_lines: list[str] = []
        for loc in intake.avatar_locations:
            region = ANATOMY_BY_ID.get(loc.body_region)
            if region:
                avatar_lines.append(
                    f"- {region.persian_name} ({region.english_name}) | severity={loc.severity_1_to_10}/10 | "
                    f"character={loc.character or 'unspecified'} | terms={', '.join(region.clinical_search_terms[:4])}"
                )
            else:
                avatar_lines.append(
                    f"- {loc.body_region} | severity={loc.severity_1_to_10}/10 | character={loc.character or 'unspecified'}"
                )
        avatar_block = "\n".join(avatar_lines) or "- None specified"
        return (
            f"Age: {intake.age} | Sex: {intake.sex}\n"
            f"Chief Complaint: {intake.chief_complaint}\n"
            f"History of Present Illness (HPI): {intake.history_of_present_illness}\n"
            f"Past Medical History: {', '.join(intake.past_medical_history) or 'None reported'}\n"
            f"Current Medications: {', '.join(intake.current_medications) or 'None reported'}\n"
            f"Allergies: {', '.join(intake.allergies) or 'None reported'}\n"
            f"3D Avatar Anatomical Locations:\n{avatar_block}"
        )

    def _format_evidence_context(self, evidence: list[EvidenceCitation]) -> str:
        if not evidence:
            return "No operational evidence retrieved."
        blocks = []
        for idx, ev in enumerate(evidence, start=1):
            blocks.append(
                f"[{ev.chunk_id}] (#{idx} | Book: {ev.full_title} ({ev.edition}) | "
                f"Chapter {ev.chapter_number}: {ev.chapter_title} | Page {ev.page_number} | Lang: {ev.language.value})\n"
                f"{ev.excerpt}"
            )
        return "\n\n".join(blocks)

    async def _call_single_model_json(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        headers: dict[str, str],
        model_name: str,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> dict:
        """Invoke a single OpenAI-compatible model and parse strict JSON."""
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "max_tokens": max(max_tokens, 4096),
        }
        resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code == 400:
            # Newer reasoning/GPT or Gemma models may require default temperature / no response_format
            retry_payload = {
                "model": model_name,
                "messages": messages,
                "max_completion_tokens": max(max_tokens, 4096),
            }
            resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=retry_payload)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"].get("content")
        parsed = _extract_json_object(content)
        if not parsed and choice.get("finish_reason") == "length":
            expanded_payload = {
                **payload,
                "max_tokens": max(max_tokens * 4, 8192),
            }
            resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=expanded_payload)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"].get("content")
            parsed = _extract_json_object(content)
        if not parsed:
            raise ValueError(f"Model {model_name} did not return valid JSON")
        return parsed

    async def _call_openai_json(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1600,
        base_url_override: str | None = None,
        api_key_override: str | None = None,
        allow_default_fallbacks: bool = True,
    ) -> dict:
        """Call OpenAI-compatible Chat Completions API with optional per-agent provider and fallback."""
        settings = get_settings()
        default_base_url = settings.openai_base_url.rstrip("/")
        default_headers = {
            "Authorization": f"Bearer {settings.openai_api_key.strip()}",
            "Content-Type": "application/json",
        }
        primary_base_url = (base_url_override or "").strip().rstrip("/") or default_base_url
        primary_key = (api_key_override or "").strip() or settings.openai_api_key.strip()
        primary_headers = {
            "Authorization": f"Bearer {primary_key}",
            "Content-Type": "application/json",
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        attempts: list[tuple[str, dict[str, str], str]] = [
            (primary_base_url, primary_headers, model_name)
        ]
        if allow_default_fallbacks:
            fallbacks = [m.strip() for m in settings.fallback_models.split(",") if m.strip()]
            for fb in dict.fromkeys(fallbacks):
                if primary_base_url == default_base_url and fb == model_name:
                    continue
                attempts.append((default_base_url, default_headers, fb))

        last_exc: Exception | None = None
        async with httpx.AsyncClient(timeout=120.0) as client:
            for url, hdrs, candidate in attempts:
                try:
                    return await self._call_single_model_json(
                        client, url, hdrs, candidate, messages, max_tokens
                    )
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Model %s (%s) failed (%s); trying next fallback if available.", candidate, url, exc)
        assert last_exc is not None
        raise last_exc

    def _build_clinical_query(self, intake: PatientIntake) -> str:
        """Combine chief complaint, HPI, and 3D avatar anatomical terms."""
        avatar_parts: list[str] = []
        for loc in intake.avatar_locations:
            region = ANATOMY_BY_ID.get(loc.body_region)
            if region:
                avatar_parts.extend(region.clinical_search_terms)
            else:
                avatar_parts.append(loc.body_region)
            if loc.character:
                avatar_parts.append(loc.character)
        avatar_terms = " ".join(avatar_parts)
        return f"{intake.chief_complaint} {intake.history_of_present_illness} {avatar_terms}".strip()

    async def _cloud_extract_and_search(
        self,
        intake: PatientIntake,
    ) -> tuple[list[str], list[EvidenceCitation], dict]:
        """Stage 1 (Cloud): Extract clinical features & generate bilingual queries -> Multi-query RAG."""
        settings = get_settings()
        patient_ctx = self._format_patient_context(intake)
        system_prompt = (
            "You are Stage 1: Medical Information Extractor & Bilingual Query Translator in a Clinical Decision Support System.\n"
            "Return STRICT JSON with keys:\n"
            '- "english_queries": list of 3 concise high-signal English medical search queries (symptoms + anatomical terms + top rule-out differentials) to search textbooks like Harrison, Cecil, Sabiston, Lawrence, and WHO.\n'
            '- "persian_queries": list of 2 concise Persian clinical search queries to search Iranian Ministry of Health (وزارت بهداشت) guidelines (ایراپن، تریاژ اورژانس، کد 247، کد 724، آسم، احیای قلبی، مانا).\n'
            '- "extracted_red_flags": list of urgent warning signs in Persian spotted in the patient presentation.\n'
            '- "clarifying_questions": list of 3 key clinical follow-up questions in Persian.\n'
            '- "summary_fa": 2-sentence Persian clinical summary of the patient intake.'
        )
        extracted = await self._call_openai_json(
            settings.model_1_name, system_prompt, patient_ctx, max_tokens=900
        )

        queries_to_run: list[str] = []
        for q in extracted.get("english_queries", [])[:3]:
            if isinstance(q, str) and q.strip():
                queries_to_run.append(q.strip())
        for q in extracted.get("persian_queries", [])[:2]:
            if isinstance(q, str) and q.strip():
                queries_to_run.append(q.strip())
        if not queries_to_run:
            queries_to_run = [self._build_clinical_query(intake)]

        # Merge unique chunks across English textbooks and Persian MOHME guidelines
        by_chunk: dict[str, EvidenceCitation] = {}
        all_expanded: list[str] = []
        for q in queries_to_run:
            exp, hits = self._retrieval.search(
                RetrievalQuery(query=q, top_k=4, specialties=intake.preferred_specialties)
            )
            all_expanded.extend(exp)
            for hit in hits:
                existing = by_chunk.get(hit.chunk_id)
                if existing is None or hit.score > existing.score:
                    by_chunk[hit.chunk_id] = hit

        merged = sorted(by_chunk.values(), key=lambda c: c.score, reverse=True)[:8]
        return list(dict.fromkeys(all_expanded)), merged, extracted

    async def _cloud_evidence_assistant(
        self,
        intake: PatientIntake,
        evidence: list[EvidenceCitation],
    ) -> tuple[ModelClinicalOpinion, str, list[str], str]:
        """Stage 2 (Cloud): Grounded Clinical Reasoning, Candidate Medications & Conclusion."""
        settings = get_settings()
        valid_ids = {e.chunk_id for e in evidence}
        system_prompt = (
            "You are Stage 2: Medical Evidence Assistant supporting a physician.\n"
            "STRICT RULES:\n"
            "1. Ground EVERY clinical claim ONLY in the retrieved evidence chunks provided below. Never fabricate citations or invent book pages.\n"
            "2. If evidence is insufficient for part of the case, explicitly state that.\n"
            "3. Write medical content in fluent Persian (with English medical diagnosis names in parentheses).\n"
            "4. Check the patient's current medications against the clinical scenario and acute hemodynamic/organ risks.\n"
            "5. Candidate medications MUST be presented strictly as options for physician review/contraindication check, never as patient self-medication.\n"
            "Return STRICT JSON with keys:\n"
            '- "differential_diagnoses": list of 3-5 prioritized differentials in Persian (+ English term) ordered by urgency/likelihood.\n'
            '- "recommended_questions": list of 3-5 targeted clinical history questions in Persian.\n'
            '- "recommended_workup": list of 3-5 diagnostic tests/ECG/imaging recommendations in Persian.\n'
            '- "red_flags": list of urgent red flags in Persian.\n'
            '- "drug_interaction_notice": detailed Persian review of current medications, contraindications, and acute adjustments needed (doctor-verified).\n'
            '- "potential_medications": list of 2-5 candidate therapeutic classes/medications in Persian (+ English name) supported by the retrieved guidelines/textbooks, noting key cautions for physician consideration.\n'
            '- "clinical_conclusion": concise 2-4 sentence Persian final clinical conclusion & triage recommendation for the physician.\n'
            '- "cited_chunk_ids": list of exact chunk_id strings from the provided evidence that support your analysis.\n'
            '- "summary": concise Persian clinical synthesis mentioning cited books/chapters/pages.'
        )
        user_prompt = (
            f"PATIENT CASE:\n{self._format_patient_context(intake)}\n\n"
            f"RETRIEVED RAG EVIDENCE:\n{self._format_evidence_context(evidence)}"
        )
        raw = await self._call_openai_json(
            settings.model_2_name, system_prompt, user_prompt, max_tokens=2000
        )
        cited = [cid for cid in raw.get("cited_chunk_ids", []) if cid in valid_ids]
        if not cited and evidence:
            cited = [e.chunk_id for e in evidence[:3]]

        opinion = ModelClinicalOpinion(
            model_name=settings.model_2_name,
            role="Medical Evidence Assistant",
            differential_diagnoses=_coerce_str_list(raw.get("differential_diagnoses")) or ["نیازمند بررسی بیشتر بالینی"],
            recommended_questions=_coerce_str_list(raw.get("recommended_questions")),
            recommended_workup=_coerce_str_list(raw.get("recommended_workup")),
            red_flags=_coerce_str_list(raw.get("red_flags")),
            cited_chunk_ids=cited,
            summary=str(raw.get("summary") or "تحلیل بالینی مبتنی بر شواهد RAG انجام شد."),
        )
        drug_notice = str(raw.get("drug_interaction_notice") or "").strip()
        potential_meds = _coerce_str_list(raw.get("potential_medications"))
        conclusion = str(raw.get("clinical_conclusion") or "").strip()
        return opinion, drug_notice, potential_meds, conclusion

    async def _cloud_second_opinion(
        self,
        intake: PatientIntake,
        evidence: list[EvidenceCitation],
    ) -> ModelClinicalOpinion:
        """Stage 2B (Cloud): Independent Second-Opinion Clinical Specialist grounded in RAG evidence."""
        settings = get_settings()
        valid_ids = {e.chunk_id for e in evidence}
        system_prompt = (
            "You are an Independent Second-Opinion Clinical Specialist reviewing the same patient and RAG evidence.\n"
            "Do NOT assume a single obvious diagnosis prematurely; actively check alternative high-risk differentials, "
            "atypical presentations, and missed red flags grounded ONLY in the retrieved evidence.\n"
            "Return STRICT JSON with keys:\n"
            '- "differential_diagnoses": list of 3-5 prioritized differentials in Persian (+ English term).\n'
            '- "recommended_questions": list of 2-4 targeted clinical history questions in Persian.\n'
            '- "recommended_workup": list of 2-4 essential diagnostic tests/imaging in Persian.\n'
            '- "red_flags": list of urgent red flags in Persian.\n'
            '- "cited_chunk_ids": list of exact chunk_id strings from the provided evidence.\n'
            '- "summary": concise Persian second-opinion clinical synthesis mentioning cited evidence.'
        )
        user_prompt = (
            f"PATIENT CASE:\n{self._format_patient_context(intake)}\n\n"
            f"RETRIEVED RAG EVIDENCE:\n{self._format_evidence_context(evidence)}"
        )
        raw = await self._call_openai_json(
            settings.model_3_name,
            system_prompt,
            user_prompt,
            max_tokens=1600,
            base_url_override=settings.model_3_base_url or None,
            api_key_override=settings.model_3_api_key or None,
        )
        cited = [cid for cid in raw.get("cited_chunk_ids", []) if cid in valid_ids]
        if not cited and evidence:
            cited = [e.chunk_id for e in evidence[:3]]

        return ModelClinicalOpinion(
            model_name=settings.model_3_name,
            role="Second Opinion Clinical Specialist",
            differential_diagnoses=_coerce_str_list(raw.get("differential_diagnoses")) or ["نیازمند بررسی بیشتر بالینی"],
            recommended_questions=_coerce_str_list(raw.get("recommended_questions")),
            recommended_workup=_coerce_str_list(raw.get("recommended_workup")),
            red_flags=_coerce_str_list(raw.get("red_flags")),
            cited_chunk_ids=cited,
            summary=str(raw.get("summary") or "ارزیابی مستقل دوم مبتنی بر شواهد RAG انجام شد."),
        )

    async def _cloud_medgemma_specialist(
        self,
        intake: PatientIntake,
        evidence: list[EvidenceCitation],
    ) -> ModelClinicalOpinion | None:
        """Optional Specialist C (Cloud/Colab): MedGemma 2 medical specialist when tunnel is live."""
        base_url, api_key, model_name = self.get_medgemma_config()
        if not base_url:
            return None
        valid_ids = {e.chunk_id for e in evidence}
        system_prompt = (
            "You are MedGemma 2 Medical Specialist reviewing the patient and retrieved RAG evidence.\n"
            "Provide focused medical differential diagnoses, urgent red flags, and key diagnostic steps grounded ONLY in the evidence.\n"
            "Return STRICT JSON with keys:\n"
            '- "differential_diagnoses": list of 3-5 prioritized differentials in Persian (+ English term).\n'
            '- "recommended_questions": list of 2-3 clinical questions in Persian.\n'
            '- "recommended_workup": list of 2-4 essential diagnostic tests in Persian.\n'
            '- "red_flags": list of urgent red flags in Persian.\n'
            '- "cited_chunk_ids": list of exact chunk_id strings from the provided evidence.\n'
            '- "summary": concise Persian medical synthesis citing retrieved evidence.'
        )
        user_prompt = (
            f"PATIENT CASE:\n{self._format_patient_context(intake)}\n\n"
            f"RETRIEVED RAG EVIDENCE:\n{self._format_evidence_context(evidence)}"
        )
        raw = await self._call_openai_json(
            model_name,
            system_prompt,
            user_prompt,
            max_tokens=1600,
            base_url_override=base_url,
            api_key_override=api_key,
            allow_default_fallbacks=False,
        )
        cited = [cid for cid in raw.get("cited_chunk_ids", []) if cid in valid_ids]
        if not cited and evidence:
            cited = [e.chunk_id for e in evidence[:3]]

        return ModelClinicalOpinion(
            model_name=model_name,
            role="MedGemma 2 Medical Specialist",
            differential_diagnoses=_coerce_str_list(raw.get("differential_diagnoses")) or ["نیازمند بررسی بیشتر بالینی"],
            recommended_questions=_coerce_str_list(raw.get("recommended_questions")),
            recommended_workup=_coerce_str_list(raw.get("recommended_workup")),
            red_flags=_coerce_str_list(raw.get("red_flags")),
            cited_chunk_ids=cited,
            summary=str(raw.get("summary") or "تحلیل تخصصی MedGemma 2 مبتنی بر شواهد RAG انجام شد."),
        )

    async def _cloud_quality_reviewer(
        self,
        intake: PatientIntake,
        evidence: list[EvidenceCitation],
        assistant_opinion: ModelClinicalOpinion,
        second_opinion: ModelClinicalOpinion | None = None,
        medgemma_opinion: ModelClinicalOpinion | None = None,
        draft_medications: list[str] | None = None,
        draft_conclusion: str = "",
    ) -> tuple[ModelClinicalOpinion, list[str], str, list[str]]:
        """Stage 4 (Cloud): Independent Medical Quality, Safety & Conflict Auditor."""
        settings = get_settings()
        reviewer_model = settings.model_4_name.strip() or settings.model_3_name
        valid_ids = {e.chunk_id for e in evidence}
        system_prompt = (
            "You are Stage 4: Independent Medical Quality, Safety & Conflict Auditor.\n"
            "You receive TWO independent specialist opinions grounded in the same RAG evidence.\n"
            "Check whether:\n"
            "1. The two specialists disagree on top differential priority, workup urgency, or medication safety. "
            "Explicitly list every meaningful disagreement AND how you resolve it in 'diagnostic_conflicts' (in Persian).\n"
            "2. Any critical life-threatening differential (ACS, aortic dissection, PE, stroke, sepsis, surgical acute abdomen) was missed.\n"
            "3. All claims align strictly with the retrieved evidence chunks.\n"
            "4. Candidate medications do not conflict with patient allergies, current drugs, or acute red flags.\n"
            "Return STRICT JSON with keys:\n"
            '- "differential_diagnoses": verified/refined list of top differentials in Persian (+ English).\n'
            '- "diagnostic_conflicts": list of 1-4 concise Persian statements describing any disagreement between Specialist A and Specialist B and the clinical resolution (or stating consensus if fully aligned).\n'
            '- "recommended_questions": list of 2-3 high-priority safety/diagnostic questions in Persian.\n'
            '- "recommended_workup": list of essential immediate workup items in Persian.\n'
            '- "red_flags": list of verified urgent red flags in Persian.\n'
            '- "potential_medications": verified/refined list of candidate medications/classes in Persian (+ English) with safety notes for the physician.\n'
            '- "clinical_conclusion": verified/refined 2-4 sentence Persian clinical conclusion resolving any conflicts for the physician.\n'
            '- "cited_chunk_ids": list of exact chunk_id strings verified from the evidence.\n'
            '- "summary": concise Persian audit summary confirming citation grounding, conflict resolution, and clinical safety.'
        )
        second_block = (
            f"SPECIALIST B (SECOND OPINION):\n{second_opinion.model_dump_json(indent=2)}\n\n"
            if second_opinion is not None
            else ""
        )
        medgemma_block = (
            f"SPECIALIST C (MEDGEMMA 2):\n{medgemma_opinion.model_dump_json(indent=2)}\n\n"
            if medgemma_opinion is not None
            else ""
        )
        user_prompt = (
            f"PATIENT CASE:\n{self._format_patient_context(intake)}\n\n"
            f"SPECIALIST A (EVIDENCE ASSISTANT):\n{assistant_opinion.model_dump_json(indent=2)}\n\n"
            f"{second_block}"
            f"{medgemma_block}"
            f"STAGE 2 CANDIDATE MEDICATIONS:\n{json.dumps(draft_medications or [], ensure_ascii=False)}\n\n"
            f"STAGE 2 CONCLUSION:\n{draft_conclusion}\n\n"
            f"RETRIEVED RAG EVIDENCE:\n{self._format_evidence_context(evidence)}"
        )
        raw = await self._call_openai_json(
            reviewer_model, system_prompt, user_prompt, max_tokens=1800
        )
        cited = [cid for cid in raw.get("cited_chunk_ids", []) if cid in valid_ids]
        if not cited and evidence:
            cited = [e.chunk_id for e in evidence[:3]]

        opinion = ModelClinicalOpinion(
            model_name=reviewer_model,
            role="Medical Quality Reviewer",
            differential_diagnoses=_coerce_str_list(raw.get("differential_diagnoses")) or assistant_opinion.differential_diagnoses,
            recommended_questions=_coerce_str_list(raw.get("recommended_questions")),
            recommended_workup=_coerce_str_list(raw.get("recommended_workup")),
            red_flags=_coerce_str_list(raw.get("red_flags")),
            cited_chunk_ids=cited,
            summary=str(raw.get("summary") or "ممیزی کیفیت، تضاد نظرها و ایمنی استنادها انجام شد."),
        )
        reviewed_meds = _coerce_str_list(raw.get("potential_medications"))
        reviewed_conclusion = str(raw.get("clinical_conclusion") or "").strip()
        conflicts = _coerce_str_list(raw.get("diagnostic_conflicts"))
        return opinion, reviewed_meds, reviewed_conclusion, conflicts

    async def _run_model_role(
        self,
        model_name: str,
        role: str,
        intake: PatientIntake,
        evidence: list[EvidenceCitation],
    ) -> ModelClinicalOpinion:
        """Offline/mock fallback role execution for tests or when cloud key is absent."""
        await asyncio.sleep(0)
        cited_ids = [e.chunk_id for e in evidence[:3]]
        source_titles = ", ".join(dict.fromkeys(e.full_title for e in evidence[:3])) or "No operational sources"

        avatar_ids = {loc.body_region for loc in intake.avatar_locations}
        text_blob = f"{intake.chief_complaint} {intake.history_of_present_illness} {' '.join(avatar_ids)}".lower()
        differentials: list[str] = []
        red_flags: list[str] = []

        if any(k in text_blob for k in ("قفسه سینه", "chest", "angina", "سکته", "precordial", "substernal", "suprasternal", "xiphoid", "jaw", "shoulder_left")):
            differentials.extend([
                "سندرم حاد کرونری (Acute Coronary Syndrome)",
                "آنژین پایدار / ناپایدار (Stable / Unstable Angina)",
                "دیسکسیون آئورت / پریکاردیت (Aortic Dissection / Pericarditis)",
            ])
            red_flags.append("ارزیابی فوری ECG و تروپونین برای رد سندرم حاد کرونری و دیسکسیون آئورت")
        if any(k in text_blob for k in ("تنگی نفس", "نارسایی", "dyspnea", "heart failure", "axillary")):
            differentials.extend([
                "نارسایی حاد قلبی جبران‌نشده (Acute Decompensated Heart Failure)",
                "آمبولی ریه (Pulmonary Embolism)",
            ])
            red_flags.append("پایش اشباع اکسیژن (SpO2) و علائم ادم حاد ریه یا آمبولی")
        if any(k in text_blob for k in ("شکم", "آپاندیسیت", "abdomen", "rlq", "ruq", "epigastric", "periumbilical", "appendicitis")):
            differentials.extend([
                "آپاندیسیت حاد (Acute Appendicitis)",
                "کله‌سیستیت حاد (Acute Cholecystitis)",
                "زخم پپتیک / پانکراتیت (Peptic Ulcer / Pancreatitis)",
            ])
            red_flags.append("بررسی علائم تحریک صفاقی، گاردینگ و تب برای مداخله جراحی به‌موقع")
        if any(k in text_blob for k in ("cva_renal", "flank", "پهلو", "کلیه", "suprapubic")):
            differentials.extend([
                "سنگ کلیه / کولیک کلیوی (Nephrolithiasis / Renal Colic)",
                "پیلونفریت حاد / عفونت ادراری (Acute Pyelonephritis / UTI)",
            ])
            red_flags.append("بررسی تب، لرز، تندرنس زاویه CVA و احتباس ادرار یا سپسیس ادراری")
        if any(k in text_blob for k in ("occipital", "posterior_cervical", "head_", "orbital", "سردرد", "درد سر", "سرگیجه", "ضربه به سر", "headache")):
            differentials.extend([
                "میگرن / سردرد خوشه‌ای (Migraine / Cluster Headache)",
                "خونریزی زیرعنکبوتیه / مننژیت — نیازمند رد فوری (SAH / Meningitis Rule Out)",
            ])
            red_flags.append("رد سردرد ناگهانی صاعقه‌آسا، سفتی گردن، تب و علائم عصبی کانونی")
        if any(k in text_blob for k in ("back_lumbar", "sacral", "gluteal", "leg_calf", "thigh_hip")):
            differentials.extend([
                "فتق دیسک کمری / سیاتیک (Lumbar Disc Herniation / Sciatica)",
                "ترومبوز ورید عمقی (Deep Vein Thrombosis - DVT)",
            ])
            red_flags.append("بررسی بی‌حسی زینی (نشانگان دم اسب) یا تورم یک‌طرفه ساق پا (DVT)")

        if not differentials:
            differentials = ["Insufficient Evidence — General Clinical Evaluation Required"]

        if role == "Medical Quality Reviewer":
            summary = (
                f"[{role}] ممیزی استنادها انجام شد: {len(cited_ids)} استناد معتبر بررسی و "
                f"وضعیت شواهد ({'کافی' if evidence else 'ناکافی'}) علامتگذاری شد."
            )
        else:
            summary = f"[{role}] تحلیل بر اساس {len(evidence)} شاهد از منابع: {source_titles}."

        return ModelClinicalOpinion(
            model_name=model_name,
            role=role,
            differential_diagnoses=differentials,
            recommended_questions=[
                "شروع دقیق علائم، مدت زمان و عوامل تشدیدکننده یا تسکیندهنده چیست؟",
                "سابقه بیماری قلبی، دیابت یا جراحی اخیر در بیمار یا خانواده وجود دارد؟",
            ],
            recommended_workup=[
                "CBC, Electrolytes, Renal/Liver function panel",
                "بررسی تخصصی تصویربرداری یا نوار قلب متناسب با محل علامت در آواتار",
            ],
            red_flags=red_flags or ["پایش علائم حیاتی و ارزیابی بالینی مستقیم توسط پزشک"],
            cited_chunk_ids=cited_ids,
            summary=summary,
        )

    def _build_offline_medications_and_conclusion(
        self,
        intake: PatientIntake,
        consensus: list[str],
        evidence: list[EvidenceCitation],
    ) -> tuple[list[str], str]:
        """Derive structured candidate medication notes and clinical conclusion when cloud fields are absent."""
        avatar_ids = {loc.body_region for loc in intake.avatar_locations}
        text_blob = f"{intake.chief_complaint} {intake.history_of_present_illness} {' '.join(avatar_ids)}".lower()
        meds: list[str] = []

        if any(k in text_blob for k in ("قفسه سینه", "chest", "angina", "سکته", "precordial", "substernal", "suprasternal", "xiphoid")):
            meds.extend([
                "آسپرین جویدنی (Aspirin) در صورت نبود منع مصرف یا خونریزی فعال — نیازمند تأیید پزشک پس از ECG",
                "نیتروگلیسیرین زیرزبانی (Nitroglycerin) جهت کنترل درد ایسکمیک با پایش فشار خون و رد انفارکتوس بطن راست",
                "مسدودکننده بتا یا استاتین با دوز بالا (Beta-blocker / High-intensity Statin) پس از ارزیابی همودینامیک",
            ])
        if any(k in text_blob for k in ("تنگی نفس", "آسم", "نارسایی", "dyspnea", "asthma", "heart failure", "axillary")):
            meds.extend([
                "گشادکننده برونش سریع‌الاثر استنشاقی (SABA - Salbutamol) در صورت ویزینگ/آسم با بررسی افتراق از ادم ریه",
                "اکسیژن‌تراپی هدفمند (در صورت SpO2 پایین) و بررسی دیورتیک وریدی (Furosemide) در صورت شواهد احتقان قلبی",
            ])
        if any(k in text_blob for k in ("شکم", "آپاندیسیت", "abdomen", "rlq", "ruq", "epigastric", "periumbilical")):
            meds.extend([
                "سرم‌تراپی وریدی (IV Crystalloid) و وضعیت ناشتا (NPO) تا تعیین تکلیف جراحی",
                "مهارکننده پمپ پروتون (PPI مثل Pantoprazole) در شک به زخم پپتیک/گاستریت پس از رد شکم حاد جراحی",
            ])
        if any(k in text_blob for k in ("cva_renal", "flank", "پهلو", "کلیه", "suprapubic")):
            meds.extend([
                "مسکن مناسب (NSAID مثل Ketorolac یا استامینوفن وریدی با توجه به عملکرد کلیه) برای کولیک کلیوی",
                "آنتی‌بیوتیک تجربی (Empiric Antibiotic) صرفاً در صورت تب، لرز یا کشت/آزمایش ادرار مثبت برای پیلونفریت",
            ])
        if any(k in text_blob for k in ("occipital", "posterior_cervical", "head_", "orbital", "سردرد", "درد سر", "سرگیجه", "ضربه به سر", "headache")):
            meds.extend([
                "درمان حاد میگرن (مانند Sumatriptan یا NSAID) تنها پس از رد کامل خونریزی زیرعنکبوتیه (SAH) و مننژیت",
            ])

        if not meds:
            meds.append("تجویز دارو منوط به معاینه مستقیم، بررسی علائم حیاتی و نتایج آزمایش‌های اولیه توسط پزشک است.")

        top_diffs = "، ".join(consensus[:3]) if consensus else "نیازمند ارزیابی تکمیلی"
        top_sources = "، ".join(dict.fromkeys(e.full_title for e in evidence[:3])) or "منابع مرجع پایگاه دانش"
        sex_fa = "مرد" if intake.sex == "male" else ("زن" if intake.sex == "female" else "سایر")
        conclusion = (
            f"بیمار {intake.age} ساله ({sex_fa}) با شکایت اصلی «{intake.chief_complaint}» ارزیابی شد. "
            f"محتمل‌ترین تشخیص‌های افتراقی اولویت‌دار عبارت‌اند از: {top_diffs}. "
            f"با توجه به شرح حال و شواهد استخراج‌شده از {top_sources}، انجام اقدامات تشخیصی فوری و پایش علائم هشدار توسط پزشک معالج توصیه می‌شود."
        )
        return meds, conclusion

    async def generate_pre_visit_report(self, intake: PatientIntake) -> PreVisitReport:
        """Run Extractor -> RAG Retrieval -> Evidence Assistant + Quality Reviewer."""
        settings = get_settings()
        opinions: list[ModelClinicalOpinion] = []
        cloud_drug_notice = ""
        cloud_meds: list[str] = []
        cloud_conclusion = ""
        cloud_conflicts: list[str] = []

        if self._use_cloud():
            try:
                expanded_queries, evidence, extracted = await self._cloud_extract_and_search(intake)
                extractor_op = ModelClinicalOpinion(
                    model_name=settings.model_1_name,
                    role="Medical Information Extractor",
                    differential_diagnoses=[],
                    recommended_questions=_coerce_str_list(extracted.get("clarifying_questions")),
                    recommended_workup=[],
                    red_flags=_coerce_str_list(extracted.get("extracted_red_flags")),
                    cited_chunk_ids=[e.chunk_id for e in evidence[:3]],
                    summary=str(extracted.get("summary_fa") or "اطلاعات بالینی استخراج و به کوئری دوزبانه ترجمه شد."),
                )
                primary_res, second_res, medgemma_res = await asyncio.gather(
                    self._cloud_evidence_assistant(intake, evidence),
                    self._cloud_second_opinion(intake, evidence),
                    self._cloud_medgemma_specialist(intake, evidence),
                    return_exceptions=True,
                )
                if isinstance(primary_res, Exception):
                    raise primary_res
                assistant_op, cloud_drug_notice, draft_meds, draft_conc = primary_res
                second_op: ModelClinicalOpinion | None = None
                if isinstance(second_res, Exception):
                    logger.warning("Second opinion specialist failed (%s); continuing with primary + auditor.", second_res)
                    second_op = await self._run_model_role(
                        settings.model_3_name, "Second Opinion Clinical Specialist", intake, evidence
                    )
                else:
                    second_op = second_res

                medgemma_op: ModelClinicalOpinion | None = None
                if isinstance(medgemma_res, Exception):
                    logger.warning("MedGemma 2 tunnel specialist unavailable (%s); continuing without MedGemma 2.", medgemma_res)
                elif medgemma_res is not None:
                    medgemma_op = medgemma_res

                try:
                    reviewer_op, reviewed_meds, reviewed_conc, cloud_conflicts = await self._cloud_quality_reviewer(
                        intake, evidence, assistant_op, second_op, medgemma_op, draft_meds, draft_conc
                    )
                except Exception as rev_exc:
                    logger.warning("Cloud conflict auditor failed (%s); keeping specialist opinions and using local reviewer fallback.", rev_exc)
                    reviewer_op = await self._run_model_role(
                        settings.model_4_name.strip() or settings.model_3_name,
                        "Medical Quality Reviewer",
                        intake,
                        evidence,
                    )
                    reviewed_meds, reviewed_conc = [], ""
                opinions = [extractor_op, assistant_op, second_op]
                if medgemma_op is not None:
                    opinions.append(medgemma_op)
                opinions.append(reviewer_op)
                cloud_meds = reviewed_meds or draft_meds
                cloud_conclusion = reviewed_conc or draft_conc
            except Exception as exc:
                logger.warning("Cloud clinical AI failed (%s); falling back to local mock mode.", exc)
                opinions = []

        if not opinions:
            query_text = self._build_clinical_query(intake)
            expanded_queries, raw_evidence = self._retrieval.search(
                RetrievalQuery(
                    query=query_text,
                    top_k=8,
                    specialties=intake.preferred_specialties,
                )
            )
            if intake.sex == "male":
                filtered = [
                    ev for ev in raw_evidence
                    if "PREG" not in ev.source_id.upper() and "بارداری" not in ev.full_title
                ]
                evidence = (filtered or raw_evidence)[:5]
            else:
                evidence = raw_evidence[:5]
            extractor_op = await self._run_model_role(
                settings.model_1_name, "Medical Information Extractor", intake, evidence
            )
            assistant_op, second_op, reviewer_op = await asyncio.gather(
                self._run_model_role(settings.model_2_name, "Medical Evidence Assistant", intake, evidence),
                self._run_model_role(settings.model_3_name, "Second Opinion Clinical Specialist", intake, evidence),
                self._run_model_role(
                    settings.model_4_name.strip() or settings.model_3_name,
                    "Medical Quality Reviewer",
                    intake,
                    evidence,
                ),
            )
            opinions = [extractor_op, assistant_op, second_op, reviewer_op]

        all_red_flags: list[str] = []
        for op in opinions:
            all_red_flags.extend(op.red_flags)

        consensus = _build_consensus_differentials(opinions)
        fallback_meds, fallback_conclusion = self._build_offline_medications_and_conclusion(
            intake, consensus, evidence
        )
        potential_meds = cloud_meds or fallback_meds
        clinical_conclusion = cloud_conclusion or fallback_conclusion

        meds_notice = cloud_drug_notice or (
            f"داروهای فعلی ثبت‌شده ({', '.join(intake.current_medications)}) پیش از ثبت نسخه جدید باید از نظر تداخل دارویی بررسی شوند."
            if intake.current_medications
            else "داروی فعلی توسط بیمار ثبت نشده است؛ در ویزیت مجدداً پرسش شود."
        )

        return PreVisitReport(
            expanded_queries=expanded_queries,
            retrieved_evidence=evidence,
            model_opinions=opinions,
            consensus_differentials=consensus,
            diagnostic_conflicts=cloud_conflicts,
            aggregated_red_flags=list(dict.fromkeys(all_red_flags)),
            drug_interaction_notice=meds_notice,
            potential_medications=potential_meds,
            clinical_conclusion=clinical_conclusion,
        )
