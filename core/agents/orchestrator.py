import json
import os
import re
import time
from typing import Any, Optional

from openai import APIStatusError, OpenAI

from core.agents.prompts import (
    CODER_SYSTEM_PROMPT,
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    REPAIR_SYSTEM_PROMPT,
)
from core.agents.state import CADPipelineState
from core.cad_engine import execute_and_validate_ocp
from core.rag_indexer import CADRagIndexer

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OLLAMA_BASE_URL = "http://localhost:11434/v1/"
LOCAL_DEFAULT_MODEL = "ollama/qwen2.5-coder:7b"

COMPLEX_FEATURE_KEYWORDS = {
    "flange",
    "bolt circle",
    "counterbore",
    "countersink",
    "bracket",
    "housing",
    "enclosure",
    "gear",
    "thread",
    "rib",
    "gusset",
    "nema",
    "manifold",
    "impeller",
    "assembly",
    "revolve",
    "loft",
    "sweep",
    "shell",
    "slot",
    "keyway",
    "stepped",
}


def strip_code_fences(raw: str) -> str:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return raw.strip()


def parse_json_payload(raw: str) -> dict[str, Any]:
    cleaned = strip_code_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


class MultiAgentCADOrchestrator:
    """Adaptive multi-agent orchestrator wrapping deterministic RAG + OpenCASCADE tools."""

    def __init__(
        self,
        rag_indexer: Optional[CADRagIndexer] = None,
        planner_model: str = LOCAL_DEFAULT_MODEL,
        coder_model: str = LOCAL_DEFAULT_MODEL,
        critic_model: str = LOCAL_DEFAULT_MODEL,
        api_key: str = "",
        auto_fallback_local: bool = True,
        max_repair_attempts: int = 3,
        max_critic_revisions: int = 1,
    ):
        self.rag = rag_indexer or CADRagIndexer()
        self.planner_model = planner_model
        self.coder_model = coder_model
        self.critic_model = critic_model
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip().strip('"').strip("'")
        self.auto_fallback_local = auto_fallback_local
        self.max_repair_attempts = max_repair_attempts
        self.max_critic_revisions = max_critic_revisions

    def _create_client(self, model_name: str) -> tuple[OpenAI, str]:
        if model_name.startswith("ollama/"):
            return OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL), model_name.removeprefix("ollama/")
        if not self.api_key:
            raise ValueError(
                f"Missing GEMINI_API_KEY for '{model_name}'. "
                "Set GEMINI_API_KEY in .env or select local `ollama/qwen2.5-coder:7b`."
            )
        return OpenAI(api_key=self.api_key, base_url=GEMINI_BASE_URL), model_name.replace("models/", "").strip()

    def _chat(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        reasoning_effort: Optional[str] = None,
    ) -> tuple[str, str]:
        client, clean_id = self._create_client(model_name)
        kwargs: dict[str, Any] = {
            "model": clean_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if not model_name.startswith("ollama/") and reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

        try:
            resp = client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip(), model_name
        except APIStatusError as e:
            if (
                not model_name.startswith("ollama/")
                and e.status_code in (429, 503)
                and self.auto_fallback_local
            ):
                local_client, local_id = self._create_client(LOCAL_DEFAULT_MODEL)
                resp = local_client.chat.completions.create(
                    model=local_id,
                    messages=kwargs["messages"],
                    temperature=temperature,
                )
                return (
                    (resp.choices[0].message.content or "").strip(),
                    f"{LOCAL_DEFAULT_MODEL} (failover from {model_name})",
                )
            raise

    def classify_complexity(self, user_prompt: str, force_full_pipeline: bool = False) -> str:
        """Routes simple explicit-dimension prompts to fast-path and complex parts to full 4-agent flow."""
        if force_full_pipeline:
            return "full_multi_agent"

        lower = user_prompt.lower()
        words = lower.split()
        numeric_tokens = re.findall(r"\b\d+(?:\.\d+)?\s*(?:mm|cm|in|deg|x)?\b", lower)
        matched_keywords = [kw for kw in COMPLEX_FEATURE_KEYWORDS if kw in lower]

        # Complex if multi-feature keywords appear, prompt is lengthy, or dimensions are underspecified
        if len(matched_keywords) >= 2 or len(words) >= 24 or len(numeric_tokens) == 0:
            return "full_multi_agent"
        return "fast_path"

    def _run_planner_agent(self, state: CADPipelineState) -> None:
        t0 = time.perf_counter()
        raw, used_model = self._chat(
            model_name=self.planner_model,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=f"Create an engineering Feature Plan JSON for:\n{state.user_prompt}",
            temperature=0.1,
            reasoning_effort="high",
        )
        elapsed = time.perf_counter() - t0
        try:
            plan = parse_json_payload(raw)
            state.feature_plan = plan
            bbox = plan.get("expected_bbox_mm", "N/A")
            steps = len(plan.get("feature_tree", []))
            state.add_trace(
                step="plan",
                agent=f"Agent 1: CAD Planner ({used_model})",
                status="OK",
                duration_sec=elapsed,
                summary=f"Generated {steps}-step feature tree | Expected BBox: {bbox} mm",
                details=json.dumps(plan, indent=2),
            )
        except Exception as e:
            state.feature_plan = None
            state.add_trace(
                step="plan",
                agent=f"Agent 1: CAD Planner ({used_model})",
                status="FALLBACK",
                duration_sec=elapsed,
                summary=f"Planner JSON parse failed ({e}); continuing directly to Coder.",
            )

    def _retrieve_rag_context(self, state: CADPipelineState) -> None:
        t0 = time.perf_counter()
        queries = [state.user_prompt]
        if state.feature_plan:
            queries.extend(state.feature_plan.get("rag_search_queries", [])[:2])

        seen_blocks = []
        for q in dict.fromkeys(queries):
            ctx = self.rag.format_prompt_context(q, top_k=2)
            if ctx and ctx not in seen_blocks:
                seen_blocks.append(ctx)

        state.rag_context = "\n\n".join(seen_blocks)
        elapsed = time.perf_counter() - t0
        state.add_trace(
            step="rag_lookup",
            agent="Tool: ChromaDB RAG Retriever",
            status="OK",
            duration_sec=elapsed,
            summary=f"Retrieved context across {len(seen_blocks)} feature query block(s).",
        )

    def _run_coder_agent(self, state: CADPipelineState, revision_note: str = "") -> None:
        t0 = time.perf_counter()
        plan_section = (
            f"### APPROVED ENGINEERING FEATURE PLAN:\n{json.dumps(state.feature_plan, indent=2)}\n\n"
            if state.feature_plan
            else ""
        )
        revision_section = (
            f"### DESIGN CRITIC REVISION FEEDBACK:\n{revision_note}\n\n"
            f"### PREVIOUS CODE TO REVISE:\n{state.current_code}\n\n"
            if revision_note
            else ""
        )
        user_msg = (
            f"{state.rag_context}\n\n"
            f"{plan_section}"
            f"{revision_section}"
            f"### USER REQUEST:\nCreate a parametric 3D CAD model in build123d for: {state.user_prompt}"
        )
        raw, used_model = self._chat(
            model_name=self.coder_model,
            system_prompt=CODER_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.1,
        )
        state.current_code = strip_code_fences(raw)
        elapsed = time.perf_counter() - t0
        state.add_trace(
            step="synthesize_code",
            agent=f"Agent 2: Parametric Coder ({used_model})",
            status="OK",
            duration_sec=elapsed,
            summary=f"Generated {len(state.current_code.splitlines())} lines of build123d code.",
        )

    def _run_repair_agent(self, state: CADPipelineState, kernel_error: str, attempt: int) -> None:
        t0 = time.perf_counter()
        error_docs = self.rag.format_prompt_context(kernel_error, top_k=2)
        user_msg = (
            f"### FAILING PYTHON SCRIPT:\n{state.current_code}\n\n"
            f"### OPENCASCADE / PYTHON KERNEL ERROR:\n{kernel_error}\n\n"
            f"### RELEVANT BUILD123D REFERENCE DOCS:\n{error_docs}\n\n"
            "Fix the script and return ONLY valid executable Python code."
        )
        raw, used_model = self._chat(
            model_name=self.coder_model,
            system_prompt=REPAIR_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.1,
        )
        state.current_code = strip_code_fences(raw)
        elapsed = time.perf_counter() - t0
        state.add_trace(
            step=f"repair_{attempt}",
            agent=f"Agent 3: Kernel Inspector & Repair ({used_model})",
            status="PATCHED",
            duration_sec=elapsed,
            summary=f"Patched script after kernel error: {kernel_error.splitlines()[0][:100]}",
        )

    def _check_bbox_deviation(self, state: CADPipelineState) -> tuple[bool, str]:
        """Deterministic <5ms check comparing actual BBox against Planner expected_bbox_mm."""
        if not state.feature_plan or "expected_bbox_mm" not in state.feature_plan:
            return True, "No expected_bbox_mm constraint specified."

        expected = state.feature_plan["expected_bbox_mm"]
        actual = state.ocp_result.get("bbox")
        if not actual or len(expected) != 3 or len(actual) != 3:
            return True, "BBox comparison skipped."

        # Compare sorted extents to tolerate XY orientation swaps while catching scale/height bugs
        exp_sorted = sorted(float(v) for v in expected)
        act_sorted = sorted(float(v) for v in actual)
        mismatches = []
        for idx, (e_val, a_val) in enumerate(zip(exp_sorted, act_sorted)):
            tol = max(2.0, e_val * 0.15)
            if abs(e_val - a_val) > tol:
                mismatches.append(f"axis[{idx}]: expected ~{e_val}mm, got {a_val}mm")

        if mismatches:
            return False, "Bounding box deviation detected: " + "; ".join(mismatches)
        return True, f"Actual BBox {actual} matches expected {expected} within tolerance."

    def _run_critic_agent(self, state: CADPipelineState) -> tuple[bool, str]:
        t0 = time.perf_counter()
        bbox_ok, bbox_msg = self._check_bbox_deviation(state)

        # Fast-path: if deterministic BBox passes and route is fast_path, skip LLM critic call
        if bbox_ok and state.route == "fast_path":
            state.add_trace(
                step="critic_gate",
                agent="Agent 4: Design Critic (Deterministic Check)",
                status="PASS",
                duration_sec=time.perf_counter() - t0,
                summary=bbox_msg,
            )
            return True, ""

        telemetry = {
            "bbox_mm": state.ocp_result.get("bbox"),
            "volume_mm3": state.ocp_result.get("volume"),
            "solids": state.ocp_result.get("solids"),
            "faces": state.ocp_result.get("faces"),
            "edges": state.ocp_result.get("edges"),
            "deterministic_bbox_check": bbox_msg,
        }
        user_msg = (
            f"### USER PROMPT:\n{state.user_prompt}\n\n"
            f"### FEATURE PLAN:\n{json.dumps(state.feature_plan, indent=2) if state.feature_plan else 'N/A'}\n\n"
            f"### OPENCASCADE TELEMETRY:\n{json.dumps(telemetry, indent=2)}\n\n"
            f"### GENERATED CODE:\n{state.current_code}"
        )
        raw, used_model = self._chat(
            model_name=self.critic_model,
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.0,
        )
        elapsed = time.perf_counter() - t0
        try:
            verdict_data = parse_json_payload(raw)
            verdict = str(verdict_data.get("verdict", "PASS")).upper()
            instructions = str(verdict_data.get("revision_instructions", "")).strip()
            issues = verdict_data.get("issues", [])
            if verdict == "REVISE" and instructions:
                state.add_trace(
                    step="critic_gate",
                    agent=f"Agent 4: Design Critic ({used_model})",
                    status="REVISE",
                    duration_sec=elapsed,
                    summary="; ".join(issues) or "Geometric defect flagged.",
                    details=instructions,
                )
                return False, instructions

            state.add_trace(
                step="critic_gate",
                agent=f"Agent 4: Design Critic ({used_model})",
                status="PASS",
                duration_sec=elapsed,
                summary=f"Verified geometry & feature completeness ({bbox_msg}).",
            )
            return True, ""
        except Exception:
            # Do not block a valid B-Rep solid if critic JSON formatting fails
            state.add_trace(
                step="critic_gate",
                agent=f"Agent 4: Design Critic ({used_model})",
                status="PASS (Fallback)",
                duration_sec=elapsed,
                summary="B-Rep valid; skipped malformed critic JSON.",
            )
            return True, ""

    def run(self, user_prompt: str, force_full_pipeline: bool = False) -> CADPipelineState:
        state = CADPipelineState(user_prompt=user_prompt.strip())

        # Step 0: Complexity Router
        t0 = time.perf_counter()
        state.route = self.classify_complexity(state.user_prompt, force_full_pipeline=force_full_pipeline)
        state.add_trace(
            step="route",
            agent="Router: Complexity Classifier",
            status=state.route.upper(),
            duration_sec=time.perf_counter() - t0,
            summary=(
                "Multi-feature/underspecified prompt -> activating CAD Planner + Design Critic."
                if state.route == "full_multi_agent"
                else "Explicit single-part prompt -> using fast-path Coder + OCP Gate."
            ),
        )

        # Step 1: CAD Planner (only on full_multi_agent route)
        if state.route == "full_multi_agent":
            self._run_planner_agent(state)

        # Step 2: ChromaDB RAG Tool
        self._retrieve_rag_context(state)

        # Step 3: Parametric Coder + OpenCASCADE Gate + Kernel Repair + Design Critic
        revision_note = ""
        for rev_cycle in range(self.max_critic_revisions + 1):
            self._run_coder_agent(state, revision_note=revision_note)

            # Inner B-Rep validation & self-healing repair loop
            ocp_passed = False
            for attempt in range(1, self.max_repair_attempts + 1):
                t_val = time.perf_counter()
                result = execute_and_validate_ocp(state.current_code)
                state.ocp_result = result
                val_elapsed = time.perf_counter() - t_val

                if result["success"]:
                    dx, dy, dz = result["bbox"]
                    state.add_trace(
                        step=f"ocp_validate_{attempt}",
                        agent="Tool: OpenCASCADE B-Rep Gate",
                        status="PASS",
                        duration_sec=val_elapsed,
                        summary=(
                            f"Manifold solid verified | Vol: {result['volume']} mm³ | "
                            f"BBox: {dx} × {dy} × {dz} mm"
                        ),
                    )
                    ocp_passed = True
                    break

                err = result.get("error", "Unknown OpenCASCADE validation error")
                state.add_trace(
                    step=f"ocp_validate_{attempt}",
                    agent="Tool: OpenCASCADE B-Rep Gate",
                    status="FAIL",
                    duration_sec=val_elapsed,
                    summary=err.splitlines()[0][:120],
                )
                if attempt < self.max_repair_attempts:
                    state.repair_attempts += 1
                    self._run_repair_agent(state, kernel_error=err, attempt=attempt)

            if not ocp_passed:
                state.success = False
                state.final_status = (
                    f"Failed OpenCASCADE B-Rep validation after {self.max_repair_attempts} attempt(s): "
                    f"{state.ocp_result.get('error', 'Unknown error')}"
                )
                return state

            # Step 4: Design Critic Gate
            critic_passed, feedback = self._run_critic_agent(state)
            if critic_passed or rev_cycle >= self.max_critic_revisions:
                state.success = True
                dx, dy, dz = state.ocp_result["bbox"]
                state.final_status = (
                    f"Success ({state.route}) | "
                    f"Vol: {state.ocp_result['volume']} mm³ | "
                    f"BBox: {dx} × {dy} × {dz} mm | "
                    f"Solids: {state.ocp_result['solids']}, "
                    f"Faces: {state.ocp_result['faces']}, "
                    f"Edges: {state.ocp_result['edges']}"
                )
                return state

            state.critic_revisions += 1
            revision_note = feedback

        return state