import asyncio
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import grpc

from core.agents.orchestrator import MultiAgentCADOrchestrator
from core.agents.state import AgentTraceEvent, CADGraphState, format_trace_log
from core.cad_engine import execute_and_validate_ocp
from core.rag_indexer import CADRagIndexer
from grpc_service.generated import cad_service_pb2, cad_service_pb2_grpc

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = Path(os.getenv("CAD_OUTPUTS_DIR", str(PROJECT_ROOT / "outputs")))


def _persist_artifacts(ocp_result: dict[str, Any]) -> tuple[str, str, str]:
    """Copy generated .glb and .step files into outputs/<artifact_id>/ for HTTP serving."""
    glb_src = ocp_result.get("glb_path")
    step_src = ocp_result.get("step_path")
    if not glb_src or not step_src:
        return "", "", ""

    artifact_id = uuid.uuid4().hex[:12]
    target_dir = OUTPUTS_DIR / artifact_id
    target_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(glb_src, target_dir / "model.glb")
    shutil.copy2(step_src, target_dir / "model.step")
    return artifact_id, f"/outputs/{artifact_id}/model.glb", f"/outputs/{artifact_id}/model.step"


class CADServiceServicer(cad_service_pb2_grpc.CADServiceServicer):
    """Async gRPC servicer wrapping core/ orchestrator, OCP validator, and ChromaDB RAG."""

    def __init__(self, rag_indexer: CADRagIndexer | None = None):
        self.rag_indexer = rag_indexer or CADRagIndexer()

    async def GenerateCAD(self, request, context):
        prompt = (request.prompt or "").strip()
        if not prompt:
            yield cad_service_pb2.GenerateEvent(
                event_type="error",
                error_message="Please enter a parametric CAD description.",
            )
            return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()
        sentinel = object()

        def _worker():
            try:
                orchestrator = MultiAgentCADOrchestrator(
                    rag_indexer=self.rag_indexer,
                    planner_model=request.planner_model or "ollama/qwen2.5-coder:7b",
                    coder_model=request.coder_model or "ollama/qwen2.5-coder:7b",
                    critic_model=request.critic_model or "ollama/qwen2.5-coder:7b",
                    api_key=request.api_key or "",
                    auto_fallback_local=request.auto_fallback_local,
                )
                initial_state: CADGraphState = {
                    "user_prompt": prompt,
                    "force_full_pipeline": request.force_full_pipeline,
                    "repair_attempts": 0,
                    "critic_revisions": 0,
                    "trace": [],
                }

                accumulated: dict[str, Any] = dict(initial_state)
                accumulated_trace: list[AgentTraceEvent] = []

                for update in orchestrator.graph.stream(initial_state, stream_mode="updates"):
                    for _node_name, node_state in update.items():
                        if not isinstance(node_state, dict):
                            continue
                        for ev in node_state.get("trace") or []:
                            accumulated_trace.append(ev)
                            pb_trace = cad_service_pb2.TraceEvent(
                                step=ev.step,
                                agent=ev.agent,
                                status=ev.status,
                                duration_sec=float(ev.duration_sec),
                                summary=ev.summary,
                                details=ev.details or "",
                            )
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                cad_service_pb2.GenerateEvent(event_type="trace", trace=pb_trace),
                            )

                        for key, val in node_state.items():
                            if key != "trace":
                                accumulated[key] = val

                ocp_result = accumulated.get("ocp_result") or {}
                success = bool(accumulated.get("success", False))
                artifact_id, glb_url, step_url = ("", "", "")
                if success and ocp_result.get("success"):
                    artifact_id, glb_url, step_url = _persist_artifacts(ocp_result)

                route = accumulated.get("route", "fast_path")
                result_msg = cad_service_pb2.GenerateResult(
                    success=success,
                    final_status=accumulated.get("final_status", "") or "",
                    code=accumulated.get("current_code", "") or "",
                    route=route,
                    artifact_id=artifact_id,
                    glb_url=glb_url,
                    step_url=step_url,
                    volume=float(ocp_result.get("volume") or 0.0),
                    bbox=[float(x) for x in (ocp_result.get("bbox") or ())],
                    solids=int(ocp_result.get("solids") or 0),
                    faces=int(ocp_result.get("faces") or 0),
                    edges=int(ocp_result.get("edges") or 0),
                    trace_log=format_trace_log(route, accumulated_trace),
                    error=ocp_result.get("error", "") or "",
                )
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    cad_service_pb2.GenerateEvent(event_type="result", result=result_msg),
                )
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    cad_service_pb2.GenerateEvent(
                        event_type="error",
                        error_message=f"Pipeline Error: {exc}",
                    ),
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, sentinel)

        threading.Thread(target=_worker, daemon=True).start()

        while True:
            item = await queue.get()
            if item is sentinel:
                break
            yield item

    async def ValidateCode(self, request, context):
        code = request.code or ""
        if not code.strip():
            return cad_service_pb2.ValidateResponse(success=False, error="Code editor is empty.")

        res = await asyncio.to_thread(execute_and_validate_ocp, code)
        if not res.get("success"):
            return cad_service_pb2.ValidateResponse(
                success=False,
                error=res.get("error", "OpenCASCADE validation failed."),
            )

        artifact_id, glb_url, step_url = _persist_artifacts(res)
        return cad_service_pb2.ValidateResponse(
            success=True,
            artifact_id=artifact_id,
            glb_url=glb_url,
            step_url=step_url,
            volume=float(res.get("volume") or 0.0),
            bbox=[float(x) for x in (res.get("bbox") or ())],
            solids=int(res.get("solids") or 0),
            faces=int(res.get("faces") or 0),
            edges=int(res.get("edges") or 0),
        )

    async def ApproveRag(self, request, context):
        prompt = (request.prompt or "").strip()
        code = (request.code or "").strip()
        if not prompt or not code:
            return cad_service_pb2.ApproveRagResponse(
                success=False,
                message="Generate a validated CAD model first before saving to RAG.",
            )

        vol = request.volume_mm3 if request.volume_mm3 > 0 else None
        doc_id = await asyncio.to_thread(
            self.rag_indexer.add_verified_part,
            prompt,
            code,
            "user_approved",
            vol,
        )
        return cad_service_pb2.ApproveRagResponse(
            success=True,
            doc_id=doc_id,
            message=f"Saved verified part to ChromaDB RAG store (ID: {doc_id[:12]}...).",
        )


async def serve() -> None:
    host = os.getenv("GRPC_HOST", "0.0.0.0")
    port = os.getenv("GRPC_PORT", "50051")
    listen_addr = f"{host}:{port}"

    server = grpc.aio.server()
    cad_service_pb2_grpc.add_CADServiceServicer_to_server(CADServiceServicer(), server)
    server.add_insecure_port(listen_addr)

    print(f"[gRPC] CADService listening on {listen_addr}")
    await server.start()
    await server.wait_for_termination()


if __name__ == "__main__":
    asyncio.run(serve())
