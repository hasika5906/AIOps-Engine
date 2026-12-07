"""Unified LLM client behind one interface (Claude, OpenAI, local Ollama/vLLM, or deterministic mock) with call caching."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Literal

import instructor

from aiops.agent.schemas import ChecklistItem, DiagnosisOutput, LocatorReport, RetrievedPassage
from aiops.data.schemas import LogWindow
from aiops.rag.bm25 import log_tokenize


LLMProvider = Literal["mock", "anthropic", "openai", "local"]


def _extract_passage_steps(passage_text: str) -> list[str]:
    """Extract numbered or bulleted remediation steps from a runbook passage."""
    steps: list[str] = []
    for line in passage_text.splitlines():
        m = re.match(r"^\s*(?:\d+\.|-|\*)\s+(.+)$", line.strip())
        if m:
            steps.append(m.group(1).strip())
    return steps


def _passage_matches_evidence(locator: LocatorReport, passage: RetrievedPassage) -> float:
    """Compute lexical + error-code alignment score between Locator evidence and a retrieved passage."""
    evidence_text = " ".join(
        [locator.summary_query, *locator.top_error_codes, *locator.rare_templates]
    ).lower()
    ev_tokens = set(log_tokenize(evidence_text))

    # Direct error-code hit check
    code_hits = sum(
        1
        for ec in locator.top_error_codes
        if ec.lower() in passage.text.lower()
        or any(ec.lower() in pec.lower() or pec.lower() in ec.lower() for pec in passage.error_codes)
    )
    if locator.top_error_codes and code_hits > 0:
        return min(1.0, 0.55 + 0.2 * code_hits)

    # Fallback lexical token overlap excluding generic dataset/log boilerplate
    stopwords = {
        "hdfs", "hdfs_v1", "bgl", "openstack", "info", "warn", "error", "fatal",
        "block", "node", "instance", "root", "cause", "remediation", "checklist",
        "overview", "symptoms", "verification", "runbook", "postmortem", "num", "ip", "blk",
    }
    p_tokens = set(log_tokenize(passage.text)) - stopwords
    q_tokens = (set(log_tokenize(" ".join(locator.top_error_codes or locator.rare_templates))) - stopwords)
    if not q_tokens:
        q_tokens = ev_tokens - stopwords
    overlap = len(p_tokens & q_tokens) / max(1, len(q_tokens))
    return float(overlap)


DEFAULT_MODELS_BY_PROVIDER: dict[LLMProvider, str] = {
    "mock": "mock-aiops-v1",
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4o-mini",
    "local": "llama3.1",
}


class LLMClient:
    """Single swappable LLM interface with disk response caching and Instructor validation."""

    def __init__(
        self,
        provider: LLMProvider = "mock",
        model: str | None = None,
        cache_dir: str | Path | None = "artifacts/llm_cache",
        base_url: str | None = None,
        api_key: str | None = None,
        simulate_ungrounded_once: bool = False,
        ungrounded_rate: float = 1.0,
    ) -> None:
        self.provider = provider
        self.model = model or DEFAULT_MODELS_BY_PROVIDER[provider]
        self.base_url = base_url
        self.api_key = api_key
        self.simulate_ungrounded_once = simulate_ungrounded_once
        self.ungrounded_rate = ungrounded_rate
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, payload: dict) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _read_cache(self, key: str) -> DiagnosisOutput | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return DiagnosisOutput.model_validate(json.load(f))
        return None

    def _write_cache(self, key: str, out: DiagnosisOutput) -> None:
        if self.cache_dir is None:
            return
        path = self.cache_dir / f"{key}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out.model_dump(), f, indent=2)

    def _build_prompt(
        self,
        window: LogWindow,
        locator: LocatorReport,
        passages: list[RetrievedPassage],
        feedback: str = "",
    ) -> str:
        lines_str = "\n".join(
            f"[line_id={lid}] {raw}" for lid, raw in zip(window.line_ids, window.raw_lines)
        )
        ranges_str = "\n".join(f"- {sr.rationale}" for sr in locator.suspicious_ranges[:4])
        passages_str = "\n\n".join(
            f"### passage_id={p.passage_id} (runbook={p.runbook_id}, heading={p.heading})\n{p.text}"
            for p in passages
        )
        fb_block = f"\n\nPREVIOUS EVALUATOR FEEDBACK TO FIX:\n{feedback}" if feedback else ""
        return (
            f"You are an AIOps SRE diagnosis agent.\n"
            f"Dataset: {window.dataset} | Window: {window.window_id}\n\n"
            f"LOCATOR NUMERICAL DIAGNOSTICS:\n{ranges_str}\n"
            f"Top Error Codes: {locator.top_error_codes}\n\n"
            f"RAW LOG WINDOW:\n{lines_str[:4000]}\n\n"
            f"RETRIEVED RUNBOOK PASSAGES:\n{passages_str}\n\n"
            f"INSTRUCTIONS:\n"
            f"1. Cite ONLY existing line_ids from RAW LOG WINDOW and passage_ids from RETRIEVED RUNBOOK PASSAGES.\n"
            f"2. Every remediation checklist step MUST be directly supported by its cited_passage_id.\n"
            f"3. If NO retrieved runbook passage matches the observed error signature/evidence, "
            f"set status='no_match', confidence<=0.35, and remediation_checklist=[].{fb_block}"
        )

    def _mock_generate(
        self,
        window: LogWindow,
        locator: LocatorReport,
        passages: list[RetrievedPassage],
        feedback: str = "",
        attempt: int = 0,
    ) -> DiagnosisOutput:
        # Optional test hook: emit a deliberately ungrounded citation on first attempt to verify retry loop
        should_corrupt = self.simulate_ungrounded_once and attempt == 0 and not feedback
        if should_corrupt and getattr(self, "ungrounded_rate", 1.0) < 1.0:
            bucket = sum(ord(ch) for ch in window.window_id) % 100
            should_corrupt = bucket < int(self.ungrounded_rate * 100)
        if should_corrupt:
            return DiagnosisOutput(
                root_cause="Unverified hypothesis without matching evidence",
                confidence=0.88,
                status="grounded",
                remediation_checklist=[
                    ChecklistItem(
                        step="Restart unrelated service immediately",
                        cited_passage_id="RB-NONEXISTENT-999::remediation_checklist",
                    )
                ],
                cited_log_line_ids=[99999999],
                cited_runbook_passage_ids=["RB-NONEXISTENT-999::remediation_checklist"],
            )

        top_range = locator.suspicious_ranges[0] if locator.suspicious_ranges else None
        cited_lines = list(top_range.line_ids[:5]) if top_range else window.line_ids[:2]

        # Check whether retrieved passages match the window's error signature
        scored_passages = sorted(
            [(p, _passage_matches_evidence(locator, p)) for p in passages],
            key=lambda x: x[1],
            reverse=True,
        )
        best_p, best_align = scored_passages[0] if scored_passages else (None, 0.0)

        if best_p is None or best_align < 0.30:
            codes_str = ", ".join(locator.top_error_codes) if locator.top_error_codes else "anomalous template spike"
            return DiagnosisOutput(
                root_cause=(
                    f"No matching runbook found for observed {window.dataset} evidence ({codes_str}). "
                    f"Suspicious lines {cited_lines[0]}-{cited_lines[-1]} show novel failure pattern."
                ),
                confidence=0.22,
                status="no_match",
                remediation_checklist=[],
                cited_log_line_ids=cited_lines,
                cited_runbook_passage_ids=[],
            )

        # Prefer passages from the matching runbook that contain Remediation Checklist / Root Cause
        best_rb = best_p.runbook_id
        rb_passages = [p for p, _ in scored_passages if p.runbook_id == best_rb]
        rem_passages = [p for p in rb_passages if "remediation" in p.heading.lower()]
        root_passages = [p for p in rb_passages if "root cause" in p.heading.lower()]

        checklist: list[ChecklistItem] = []
        cited_pids: list[str] = []

        for p in rem_passages or rb_passages:
            steps = _extract_passage_steps(p.text)
            for st in steps[:3]:
                checklist.append(ChecklistItem(step=st, cited_passage_id=p.passage_id))
            if steps and p.passage_id not in cited_pids:
                cited_pids.append(p.passage_id)

        if not checklist:
            checklist.append(
                ChecklistItem(
                    step=f"Investigate {best_p.heading} guidance in {best_p.runbook_id}: {best_p.text.splitlines()[-1][:140]}",
                    cited_passage_id=best_p.passage_id,
                )
            )
            if best_p.passage_id not in cited_pids:
                cited_pids.append(best_p.passage_id)

        cause_passage = root_passages[0] if root_passages else best_p
        if cause_passage.passage_id not in cited_pids:
            cited_pids.append(cause_passage.passage_id)

        cause_lines = [ln.strip() for ln in cause_passage.text.splitlines() if ln.strip() and not ln.startswith("[")]
        cause_desc = cause_lines[-1] if cause_lines else cause_passage.title
        codes_str = ", ".join(locator.top_error_codes) if locator.top_error_codes else "template frequency anomaly"
        root_cause = (
            f"{cause_desc} Evidenced in {window.dataset} lines {cited_lines} "
            f"(codes: {codes_str}; max_z={top_range.max_z_score if top_range else 0.0:.2f})."
        )
        conf = round(min(0.95, max(0.60, best_align + 0.15)), 3)

        return DiagnosisOutput(
            root_cause=root_cause,
            confidence=conf,
            status="grounded",
            remediation_checklist=checklist,
            cited_log_line_ids=cited_lines,
            cited_runbook_passage_ids=cited_pids,
        )

    def generate_diagnosis(
        self,
        window: LogWindow,
        locator: LocatorReport,
        passages: list[RetrievedPassage],
        feedback: str = "",
        attempt: int = 0,
    ) -> DiagnosisOutput:
        """Generate a Pydantic-validated DiagnosisOutput via Instructor or deterministic mock."""
        cache_payload = {
            "provider": self.provider,
            "model": self.model,
            "window_id": window.window_id,
            "line_ids": window.line_ids,
            "passage_ids": [p.passage_id for p in passages],
            "feedback": feedback,
            "attempt": attempt if self.simulate_ungrounded_once else 0,
        }
        key = self._cache_key(cache_payload)
        cached = self._read_cache(key)
        if cached is not None:
            return cached

        if self.provider == "mock":
            out = self._mock_generate(window, locator, passages, feedback=feedback, attempt=attempt)
            self._write_cache(key, out)
            return out

        prompt = self._build_prompt(window, locator, passages, feedback=feedback)

        if self.provider == "anthropic":
            import anthropic

            key_val = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key_val:
                raise ValueError(
                    "ANTHROPIC_API_KEY is not set. Provide an API key or switch LLM Provider to 'mock'."
                )
            client = instructor.from_anthropic(anthropic.Anthropic(api_key=key_val))
            out = client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
                response_model=DiagnosisOutput,
            )
        elif self.provider in ("openai", "local"):
            import openai

            kwargs = {}
            if self.provider == "local":
                kwargs["base_url"] = self.base_url or os.environ.get("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
                kwargs["api_key"] = self.api_key or os.environ.get("OPENAI_API_KEY", "local")
            else:
                key_val = self.api_key or os.environ.get("OPENAI_API_KEY")
                if not key_val:
                    raise ValueError(
                        "OPENAI_API_KEY is not set. Provide an API key or switch LLM Provider to 'mock'."
                    )
                kwargs["api_key"] = key_val
            client = instructor.from_openai(openai.OpenAI(**kwargs))
            out = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_model=DiagnosisOutput,
                temperature=0.0,
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

        self._write_cache(key, out)
        return out
