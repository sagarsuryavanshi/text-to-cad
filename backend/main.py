import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
import grpc
from pydantic import BaseModel, Field

from grpc_service.generated import cad_service_pb2, cad_service_pb2_grpc

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = Path(os.getenv("CAD_OUTPUTS_DIR", str(PROJECT_ROOT / "outputs")))
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
GRPC_TARGET = os.getenv("CAD_GRPC_TARGET", "localhost:50051")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    planner_model: str = "ollama/qwen2.5-coder:7b"
    coder_model: str = "ollama/qwen2.5-coder:7b"
    critic_model: str = "ollama/qwen2.5-coder:7b"
    force_full_pipeline: bool = False
    auto_fallback_local: bool = True
    api_key: str = ""


class ValidateRequest(BaseModel):
    code: str = Field(..., min_length=1)


class ValidateResponse(BaseModel):
    success: bool
    error: str = ""
    artifact_id: str = ""
    glb_url: str = ""
    step_url: str = ""
    volume: float = 0.0
    bbox: list[float] = []
    solids: int = 0
    faces: int = 0
    edges: int = 0


class ApproveRagRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    code: str = Field(..., min_length=1)
    volume_mm3: float = 0.0


class ApproveRagResponse(BaseModel):
    success: bool
    doc_id: str = ""
    message: str = ""


app = FastAPI(
    title="Text-to-CAD API Gateway",
    description="FastAPI BFF bridging React/Three.js to the gRPC CAD Core Service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/api/health")
async def health():
    return {"status": "ok", "grpc_target": GRPC_TARGET}


@app.post("/api/generate")
async def generate_cad(payload: GenerateRequest):
    async def event_stream():
        try:
            async with grpc.aio.insecure_channel(GRPC_TARGET) as channel:
                stub = cad_service_pb2_grpc.CADServiceStub(channel)
                req = cad_service_pb2.GenerateRequest(
                    prompt=payload.prompt,
                    planner_model=payload.planner_model,
                    coder_model=payload.coder_model,
                    critic_model=payload.critic_model,
                    force_full_pipeline=payload.force_full_pipeline,
                    auto_fallback_local=payload.auto_fallback_local,
                    api_key=payload.api_key,
                )
                async for ev in stub.GenerateCAD(req):
                    if ev.event_type == "trace":
                        yield _sse(
                            "trace",
                            {
                                "step": ev.trace.step,
                                "agent": ev.trace.agent,
                                "status": ev.trace.status,
                                "duration_sec": ev.trace.duration_sec,
                                "summary": ev.trace.summary,
                                "details": ev.trace.details,
                            },
                        )
                    elif ev.event_type == "result":
                        r = ev.result
                        yield _sse(
                            "result",
                            {
                                "success": r.success,
                                "final_status": r.final_status,
                                "code": r.code,
                                "route": r.route,
                                "artifact_id": r.artifact_id,
                                "glb_url": r.glb_url,
                                "step_url": r.step_url,
                                "volume": r.volume,
                                "bbox": list(r.bbox),
                                "solids": r.solids,
                                "faces": r.faces,
                                "edges": r.edges,
                                "trace_log": r.trace_log,
                                "error": r.error,
                            },
                        )
                    elif ev.event_type == "error":
                        yield _sse("error", {"message": ev.error_message})
        except grpc.aio.AioRpcError as exc:
            yield _sse(
                "error",
                {"message": f"gRPC service unavailable ({exc.code().name}): {exc.details()}"},
            )
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.post("/api/validate", response_model=ValidateResponse)
async def validate_code(payload: ValidateRequest):
    try:
        async with grpc.aio.insecure_channel(GRPC_TARGET) as channel:
            stub = cad_service_pb2_grpc.CADServiceStub(channel)
            resp = await stub.ValidateCode(cad_service_pb2.ValidateRequest(code=payload.code))
            return ValidateResponse(
                success=resp.success,
                error=resp.error,
                artifact_id=resp.artifact_id,
                glb_url=resp.glb_url,
                step_url=resp.step_url,
                volume=resp.volume,
                bbox=list(resp.bbox),
                solids=resp.solids,
                faces=resp.faces,
                edges=resp.edges,
            )
    except grpc.aio.AioRpcError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"gRPC service unavailable ({exc.code().name}): {exc.details()}",
        )


@app.post("/api/rag/approve", response_model=ApproveRagResponse)
async def approve_rag(payload: ApproveRagRequest):
    try:
        async with grpc.aio.insecure_channel(GRPC_TARGET) as channel:
            stub = cad_service_pb2_grpc.CADServiceStub(channel)
            resp = await stub.ApproveRag(
                cad_service_pb2.ApproveRagRequest(
                    prompt=payload.prompt,
                    code=payload.code,
                    volume_mm3=payload.volume_mm3,
                )
            )
            return ApproveRagResponse(
                success=resp.success,
                doc_id=resp.doc_id,
                message=resp.message,
            )
    except grpc.aio.AioRpcError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"gRPC service unavailable ({exc.code().name}): {exc.details()}",
        )
