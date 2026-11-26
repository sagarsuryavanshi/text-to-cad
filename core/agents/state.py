from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class AgentTraceEvent:
    step: str
    agent: str
    status: str
    duration_sec: float
    summary: str
    details: str = ""


@dataclass
class CADPipelineState:
    user_prompt: str
    route: str = "fast_path"  # "fast_path" | "full_multi_agent"
    feature_plan: Optional[dict[str, Any]] = None
    rag_context: str = ""
    current_code: str = ""
    ocp_result: dict[str, Any] = field(default_factory=dict)
    critique_feedback: str = ""
    repair_attempts: int = 0
    critic_revisions: int = 0
    success: bool = False
    final_status: str = ""
    trace: list[AgentTraceEvent] = field(default_factory=list)

    def add_trace(
        self,
        step: str,
        agent: str,
        status: str,
        duration_sec: float,
        summary: str,
        details: str = "",
    ) -> None:
        self.trace.append(
            AgentTraceEvent(
                step=step,
                agent=agent,
                status=status,
                duration_sec=round(duration_sec, 2),
                summary=summary,
                details=details,
            )
        )

    def format_trace_log(self) -> str:
        if not self.trace:
            return "No agent events recorded."
        lines = [f"Route: {self.route.upper()}", "-" * 52]
        for idx, ev in enumerate(self.trace, start=1):
            lines.append(
                f"[{idx}] {ev.agent} ({ev.step}) -> {ev.status} [{ev.duration_sec}s]\n"
                f"    {ev.summary}"
            )
            if ev.details:
                indented = "\n".join(f"    | {line}" for line in ev.details.strip().splitlines())
                lines.append(indented)
        return "\n".join(lines)