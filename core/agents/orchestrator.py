import json
import os
import re
import time
from typing import Any, Literal, Optional

from langgraph.graph import END, START, StateGraph
from openai import APIStatusError, OpenAI

from core.agents.prompts import (
    CODER_SYSTEM_PROMPT,
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    REPAIR_SYSTEM_PROMPT,
)
from core.agents.state import AgentTraceEvent, CADGraphState, format_trace_log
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


class CADPipelineResult:
    """Compatibility wrapper matching the interface expected by app.py."""

    def __init__(self, state: CADGraphState):
        self.state = state
        self.success: bool = bool(state.get("success", False))
        self.final_status: str = state.get("final_status", "")
        self.current_code: str = state.get("current_code", "")
        self.ocp_result: dict[str, Any] = state.get("ocp_result", {})
        self.route: str = state.get("route", "fast_path")
        self.trace: list[AgentTraceEvent] = state.get("trace", [])

    def format_trace_log(self) -> str:
        return format_trace_log(self.route, self.trace)


class MultiAgentCADOrchestrator:
    """LangGraph StateGraph orchestrator for adaptive multi-agent parametric CAD generation."""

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
        self.graph = self._build_graph()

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

    # ------------------------------------------------------------------
    # LangGraph Nodes
    # ------------------------------------------------------------------

    def _node_route(self, state: CADGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = state["user_prompt"]
        force_full = state.get("force_full_pipeline", False)

        lower = prompt.lower()
        words = lower.split()
        numeric_tokens = re.findall(r"\b\d+(?:\.\d+)?\s*(?:mm|cm|in|deg|x)?\b", lower)
        matched_keywords = [kw for kw in COMPLEX_FEATURE_KEYWORDS if kw in lower]

        if force_full or len(matched_keywords) >= 2 or len(words) >= 24 or len(numeric_tokens) == 0:
            route = "full_multi_agent"
            summary = "Multi-feature/underspecified prompt -> activating CAD Planner + Design Critic."
        else:
            route = "fast_path"
            summary = "Explicit single-part prompt -> using fast-path Coder + OCP Gate."

        return {
            "route": route,
            "trace": [
                AgentTraceEvent(
                    step="route",
                    agent="Router: Complexity Classifier",
                    status=route.upper(),
                    duration_sec=round(time.perf_counter() - t0, 2),
                    summary=summary,
                )
            ],
        }

    def _node_planner(self, state: CADGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw, used_model = self._chat(
            model_name=self.planner_model,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=f"Create an engineering Feature Plan JSON for:\n{state['user_prompt']}",
            temperature=0.1,
            reasoning_effort="high",
        )
        elapsed = round(time.perf_counter() - t0, 2)
        try:
            plan = parse_json_payload(raw)
            bbox = plan.get("expected_bbox_mm", "N/A")
            steps = len(plan.get("feature_tree", []))
            return {
                "feature_plan": plan,
                "trace": [
                    AgentTraceEvent(
                        step="plan",
                        agent=f"Agent 1: CAD Planner ({used_model})",
                        status="OK",
                        duration_sec=elapsed,
                        summary=f"Generated {steps}-step feature tree | Expected BBox: {bbox} mm",
                        details=json.dumps(plan, indent=2),
                    )
                ],
            }
        except Exception as exc:
            return {
                "feature_plan": None,
                "trace": [
                    AgentTraceEvent(
                        step="plan",
                        agent=f"Agent 1: CAD Planner ({used_model})",
                        status="FALLBACK",
                        duration_sec=elapsed,
                        summary=f"Planner JSON parse failed ({exc}); continuing directly to Coder.",
                    )
                ],
            }

    def _node_rag_lookup(self, state: CADGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        queries = [state["user_prompt"]]
        plan = state.get("feature_plan")
        if plan:
            queries.extend(plan.get("rag_search_queries", [])[:2])

        seen_blocks = []
        for q in dict.fromkeys(queries):
            ctx = self.rag.format_prompt_context(q, top_k=2)
            if ctx and ctx not in seen_blocks:
                seen_blocks.append(ctx)

        return {
            "rag_context": "\n\n".join(seen_blocks),
            "trace": [
                AgentTraceEvent(
                    step="rag_lookup",
                    agent="Tool: ChromaDB RAG Retriever",
                    status="OK",
                    duration_sec=round(time.perf_counter() - t0, 2),
                    summary=f"Retrieved context across {len(seen_blocks)} feature query block(s).",
                )
            ],
        }

    def _node_coder(self, state: CADGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        plan = state.get("feature_plan")
        revision_note = state.get("critique_feedback", "")

        plan_section = (
            f"### APPROVED ENGINEERING FEATURE PLAN:\n{json.dumps(plan, indent=2)}\n\n"
            if plan
            else ""
        )
        revision_section = (
            f"### DESIGN CRITIC REVISION FEEDBACK:\n{revision_note}\n\n"
            f"### PREVIOUS CODE TO REVISE:\n{state.get('current_code', '')}\n\n"
            if revision_note
            else ""
        )
        user_msg = (
            f"{state.get('rag_context', '')}\n\n"
            f"{plan_section}"
            f"{revision_section}"
            f"### USER REQUEST:\nCreate a parametric 3D CAD model in build123d for: {state['user_prompt']}"
        )
        raw, used_model = self._chat(
            model_name=self.coder_model,
            system_prompt=CODER_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.1,
        )
        code = strip_code_fences(raw)
        return {
            "current_code": code,
            "repair_attempts": 0,  # Reset inner repair counter for this synthesis pass
            "critique_feedback": "",
            "trace": [
                AgentTraceEvent(
                    step="synthesize_code",
                    agent=f"Agent 2: Parametric Coder ({used_model})",
                    status="OK",
                    duration_sec=round(time.perf_counter() - t0, 2),
                    summary=f"Generated {len(code.splitlines())} lines of build123d code.",
                )
            ],
        }

    def _node_ocp_gate(self, state: CADGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        attempt = state.get("repair_attempts", 0) + 1
        result = execute_and_validate_ocp(state["current_code"])
        elapsed = round(time.perf_counter() - t0, 2)

        if result["success"]:
            dx, dy, dz = result["bbox"]
            return {
                "ocp_result": result,
                "ocp_passed": True,
                "trace": [
                    AgentTraceEvent(
                        step=f"ocp_validate_{attempt}",
                        agent="Tool: OpenCASCADE B-Rep Gate",
                        status="PASS",
                        duration_sec=elapsed,
                        summary=(
                            f"Manifold solid verified | Vol: {result['volume']} mm³ | "
                            f"BBox: {dx} × {dy} × {dz} mm"
                        ),
                    )
                ],
            }

        err = result.get("error", "Unknown OpenCASCADE validation error")
        return {
            "ocp_result": result,
            "ocp_passed": False,
            "trace": [
                AgentTraceEvent(
                    step=f"ocp_validate_{attempt}",
                    agent="Tool: OpenCASCADE B-Rep Gate",
                    status="FAIL",
                    duration_sec=elapsed,
                    summary=err.splitlines()[0][:120],
                )
            ],
        }

    def _node_repair(self, state: CADGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        attempt = state.get("repair_attempts", 0) + 1
        kernel_error = state.get("ocp_result", {}).get("error", "Unknown OpenCASCADE error")
        error_docs = self.rag.format_prompt_context(kernel_error, top_k=2)

        user_msg = (
            f"### FAILING PYTHON SCRIPT:\n{state['current_code']}\n\n"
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
        patched_code = strip_code_fences(raw)
        return {
            "current_code": patched_code,
            "repair_attempts": attempt,
            "trace": [
                AgentTraceEvent(
                    step=f"repair_{attempt}",
                    agent=f"Agent 3: Kernel Inspector & Repair ({used_model})",
                    status="PATCHED",
                    duration_sec=round(time.perf_counter() - t0, 2),
                    summary=f"Patched script after kernel error: {kernel_error.splitlines()[0][:100]}",
                )
            ],
        }

    def _check_bbox_deviation(self, state: CADGraphState) -> tuple[bool, str]:
        plan = state.get("feature_plan")
        if not plan or "expected_bbox_mm" not in plan:
            return True, "No expected_bbox_mm constraint specified."

        expected = plan["expected_bbox_mm"]
        actual = state.get("ocp_result", {}).get("bbox")
        if not actual or len(expected) != 3 or len(actual) != 3:
            return True, "BBox comparison skipped."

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

    def _node_critic(self, state: CADGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        bbox_ok, bbox_msg = self._check_bbox_deviation(state)

        if bbox_ok and state.get("route") == "fast_path":
            return {
                "critic_passed": True,
                "critique_feedback": "",
                "trace": [
                    AgentTraceEvent(
                        step="critic_gate",
                        agent="Agent 4: Design Critic (Deterministic Check)",
                        status="PASS",
                        duration_sec=round(time.perf_counter() - t0, 2),
                        summary=bbox_msg,
                    )
                ],
            }

        ocp = state.get("ocp_result", {})
        telemetry = {
            "bbox_mm": ocp.get("bbox"),
            "volume_mm3": ocp.get("volume"),
            "solids": ocp.get("solids"),
            "faces": ocp.get("faces"),
            "edges": ocp.get("edges"),
            "deterministic_bbox_check": bbox_msg,
        }
        plan = state.get("feature_plan")
        user_msg = (
            f"### USER PROMPT:\n{state['user_prompt']}\n\n"
            f"### FEATURE PLAN:\n{json.dumps(plan, indent=2) if plan else 'N/A'}\n\n"
            f"### OPENCASCADE TELEMETRY:\n{json.dumps(telemetry, indent=2)}\n\n"
            f"### GENERATED CODE:\n{state['current_code']}"
        )
        raw, used_model = self._chat(
            model_name=self.critic_model,
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.0,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        try:
            verdict_data = parse_json_payload(raw)
            verdict = str(verdict_data.get("verdict", "PASS")).upper()
            instructions = str(verdict_data.get("revision_instructions", "")).strip()
            issues = verdict_data.get("issues", [])
            if verdict == "REVISE" and instructions:
                return {
                    "critic_passed": False,
                    "critique_feedback": instructions,
                    "critic_revisions": state.get("critic_revisions", 0) + 1,
                    "trace": [
                        AgentTraceEvent(
                            step="critic_gate",
                            agent=f"Agent 4: Design Critic ({used_model})",
                            status="REVISE",
                            duration_sec=elapsed,
                            summary="; ".join(issues) or "Geometric defect flagged.",
                            details=instructions,
                        )
                    ],
                }

            return {
                "critic_passed": True,
                "critique_feedback": "",
                "trace": [
                    AgentTraceEvent(
                        step="critic_gate",
                        agent=f"Agent 4: Design Critic ({used_model})",
                        status="PASS",
                        duration_sec=elapsed,
                        summary=f"Verified geometry & feature completeness ({bbox_msg}).",
                    )
                ],
            }
        except Exception:
            return {
                "critic_passed": True,
                "critique_feedback": "",
                "trace": [
                    AgentTraceEvent(
                        step="critic_gate",
                        agent=f"Agent 4: Design Critic ({used_model})",
                        status="PASS (Fallback)",
                        duration_sec=elapsed,
                        summary="B-Rep valid; skipped malformed critic JSON.",
                    )
                ],
            }

    def _node_finalize(self, state: CADGraphState) -> dict[str, Any]:
        ocp = state.get("ocp_result", {})
        if state.get("ocp_passed"):
            dx, dy, dz = ocp["bbox"]
            return {
                "success": True,
                "final_status": (
                    f"Success ({state.get('route', 'fast_path')}) | "
                    f"Vol: {ocp['volume']} mm³ | "
                    f"BBox: {dx} × {dy} × {dz} mm | "
                    f"Solids: {ocp['solids']}, "
                    f"Faces: {ocp['faces']}, "
                    f"Edges: {ocp['edges']}"
                ),
            }

        return {
            "success": False,
            "final_status": (
                f"Failed OpenCASCADE B-Rep validation after {self.max_repair_attempts} attempt(s): "
                f"{ocp.get('error', 'Unknown error')}"
            ),
        }

    # ------------------------------------------------------------------
    # Conditional Edge Routers
    # ------------------------------------------------------------------

    def _edge_after_route(self, state: CADGraphState) -> Literal["planner", "rag_lookup"]:
        return "planner" if state.get("route") == "full_multi_agent" else "rag_lookup"

    def _edge_after_ocp_gate(self, state: CADGraphState) -> Literal["critic", "repair", "finalize"]:
        if state.get("ocp_passed"):
            return "critic"
        # repair_attempts counts completed repair runs; allow up to (max_repair_attempts - 1) patches
        if state.get("repair_attempts", 0) < (self.max_repair_attempts - 1):
            return "repair"
        return "finalize"

    def _edge_after_critic(self, state: CADGraphState) -> Literal["coder", "finalize"]:
        if not state.get("critic_passed") and state.get("critic_revisions", 0) <= self.max_critic_revisions:
            return "coder"
        return "finalize"

    # ------------------------------------------------------------------
    # Graph Compilation & Public Entrypoint
    # ------------------------------------------------------------------

    def _build_graph(self):
        builder = StateGraph(CADGraphState)

        builder.add_node("route", self._node_route)
        builder.add_node("planner", self._node_planner)
        builder.add_node("rag_lookup", self._node_rag_lookup)
        builder.add_node("coder", self._node_coder)
        builder.add_node("ocp_gate", self._node_ocp_gate)
        builder.add_node("repair", self._node_repair)
        builder.add_node("critic", self._node_critic)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "route")
        builder.add_conditional_edges(
            "route",
            self._edge_after_route,
            {"planner": "planner", "rag_lookup": "rag_lookup"},
        )
        builder.add_edge("planner", "rag_lookup")
        builder.add_edge("rag_lookup", "coder")
        builder.add_edge("coder", "ocp_gate")
        builder.add_conditional_edges(
            "ocp_gate",
            self._edge_after_ocp_gate,
            {"critic": "critic", "repair": "repair", "finalize": "finalize"},
        )
        builder.add_edge("repair", "ocp_gate")
        builder.add_conditional_edges(
            "critic",
            self._edge_after_critic,
            {"coder": "coder", "finalize": "finalize"},
        )
        builder.add_edge("finalize", END)

        return builder.compile()

    def run(self, user_prompt: str, force_full_pipeline: bool = False) -> CADPipelineResult:
        initial_state: CADGraphState = {
            "user_prompt": user_prompt.strip(),
            "force_full_pipeline": force_full_pipeline,
            "repair_attempts": 0,
            "critic_revisions": 0,
            "trace": [],
        }
        final_state = self.graph.invoke(initial_state)
        return CADPipelineResult(final_state)