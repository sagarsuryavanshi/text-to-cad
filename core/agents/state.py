import operator
from dataclasses import dataclass
from typing import Annotated, Any, Optional, TypedDict


@dataclass
class AgentTraceEvent:
    step: str
    agent: str
    status: str
    duration_sec: float
    summary: str
    details: str = ""


class CADGraphState(TypedDict, total=False):
    user_prompt: str
    force_full_pipeline: bool
    route: str  # "fast_path" | "full_multi_agent"
    feature_plan: Optional[dict[str, Any]]
    rag_context: str
    current_code: str
    ocp_result: dict[str, Any]
    ocp_passed: bool
    critic_passed: bool
    critique_feedback: str
    repair_attempts: int
    critic_revisions: int
    success: bool
    final_status: str
    trace: Annotated[list[AgentTraceEvent], operator.add]


def format_trace_log(route: str, trace: list[AgentTraceEvent]) -> str:
    if not trace:
        return "No agent events recorded."
    lines = [f"Route: {route.upper()} (LangGraph StateGraph)", "-" * 52]
    for idx, ev in enumerate(trace, start=1):
        lines.append(
            f"[{idx}] {ev.agent} ({ev.step}) -> {ev.status} [{ev.duration_sec}s]\n"
            f"    {ev.summary}"
        )
        if ev.details:
            indented = "\n".join(f"    | {line}" for line in ev.details.strip().splitlines())
            lines.append(indented)
    return "\n".join(lines)