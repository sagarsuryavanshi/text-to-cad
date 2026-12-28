from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class GenerateRequest(_message.Message):
    __slots__ = ("prompt", "planner_model", "coder_model", "critic_model", "force_full_pipeline", "auto_fallback_local", "api_key")
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    PLANNER_MODEL_FIELD_NUMBER: _ClassVar[int]
    CODER_MODEL_FIELD_NUMBER: _ClassVar[int]
    CRITIC_MODEL_FIELD_NUMBER: _ClassVar[int]
    FORCE_FULL_PIPELINE_FIELD_NUMBER: _ClassVar[int]
    AUTO_FALLBACK_LOCAL_FIELD_NUMBER: _ClassVar[int]
    API_KEY_FIELD_NUMBER: _ClassVar[int]
    prompt: str
    planner_model: str
    coder_model: str
    critic_model: str
    force_full_pipeline: bool
    auto_fallback_local: bool
    api_key: str
    def __init__(self, prompt: _Optional[str] = ..., planner_model: _Optional[str] = ..., coder_model: _Optional[str] = ..., critic_model: _Optional[str] = ..., force_full_pipeline: _Optional[bool] = ..., auto_fallback_local: _Optional[bool] = ..., api_key: _Optional[str] = ...) -> None: ...

class TraceEvent(_message.Message):
    __slots__ = ("step", "agent", "status", "duration_sec", "summary", "details")
    STEP_FIELD_NUMBER: _ClassVar[int]
    AGENT_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    DURATION_SEC_FIELD_NUMBER: _ClassVar[int]
    SUMMARY_FIELD_NUMBER: _ClassVar[int]
    DETAILS_FIELD_NUMBER: _ClassVar[int]
    step: str
    agent: str
    status: str
    duration_sec: float
    summary: str
    details: str
    def __init__(self, step: _Optional[str] = ..., agent: _Optional[str] = ..., status: _Optional[str] = ..., duration_sec: _Optional[float] = ..., summary: _Optional[str] = ..., details: _Optional[str] = ...) -> None: ...

class GenerateResult(_message.Message):
    __slots__ = ("success", "final_status", "code", "route", "artifact_id", "glb_url", "step_url", "volume", "bbox", "solids", "faces", "edges", "trace_log", "error")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    FINAL_STATUS_FIELD_NUMBER: _ClassVar[int]
    CODE_FIELD_NUMBER: _ClassVar[int]
    ROUTE_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_ID_FIELD_NUMBER: _ClassVar[int]
    GLB_URL_FIELD_NUMBER: _ClassVar[int]
    STEP_URL_FIELD_NUMBER: _ClassVar[int]
    VOLUME_FIELD_NUMBER: _ClassVar[int]
    BBOX_FIELD_NUMBER: _ClassVar[int]
    SOLIDS_FIELD_NUMBER: _ClassVar[int]
    FACES_FIELD_NUMBER: _ClassVar[int]
    EDGES_FIELD_NUMBER: _ClassVar[int]
    TRACE_LOG_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    success: bool
    final_status: str
    code: str
    route: str
    artifact_id: str
    glb_url: str
    step_url: str
    volume: float
    bbox: _containers.RepeatedScalarFieldContainer[float]
    solids: int
    faces: int
    edges: int
    trace_log: str
    error: str
    def __init__(self, success: _Optional[bool] = ..., final_status: _Optional[str] = ..., code: _Optional[str] = ..., route: _Optional[str] = ..., artifact_id: _Optional[str] = ..., glb_url: _Optional[str] = ..., step_url: _Optional[str] = ..., volume: _Optional[float] = ..., bbox: _Optional[_Iterable[float]] = ..., solids: _Optional[int] = ..., faces: _Optional[int] = ..., edges: _Optional[int] = ..., trace_log: _Optional[str] = ..., error: _Optional[str] = ...) -> None: ...

class GenerateEvent(_message.Message):
    __slots__ = ("event_type", "trace", "result", "error_message")
    EVENT_TYPE_FIELD_NUMBER: _ClassVar[int]
    TRACE_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    event_type: str
    trace: TraceEvent
    result: GenerateResult
    error_message: str
    def __init__(self, event_type: _Optional[str] = ..., trace: _Optional[_Union[TraceEvent, _Mapping]] = ..., result: _Optional[_Union[GenerateResult, _Mapping]] = ..., error_message: _Optional[str] = ...) -> None: ...

class ValidateRequest(_message.Message):
    __slots__ = ("code",)
    CODE_FIELD_NUMBER: _ClassVar[int]
    code: str
    def __init__(self, code: _Optional[str] = ...) -> None: ...

class ValidateResponse(_message.Message):
    __slots__ = ("success", "error", "artifact_id", "glb_url", "step_url", "volume", "bbox", "solids", "faces", "edges")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_ID_FIELD_NUMBER: _ClassVar[int]
    GLB_URL_FIELD_NUMBER: _ClassVar[int]
    STEP_URL_FIELD_NUMBER: _ClassVar[int]
    VOLUME_FIELD_NUMBER: _ClassVar[int]
    BBOX_FIELD_NUMBER: _ClassVar[int]
    SOLIDS_FIELD_NUMBER: _ClassVar[int]
    FACES_FIELD_NUMBER: _ClassVar[int]
    EDGES_FIELD_NUMBER: _ClassVar[int]
    success: bool
    error: str
    artifact_id: str
    glb_url: str
    step_url: str
    volume: float
    bbox: _containers.RepeatedScalarFieldContainer[float]
    solids: int
    faces: int
    edges: int
    def __init__(self, success: _Optional[bool] = ..., error: _Optional[str] = ..., artifact_id: _Optional[str] = ..., glb_url: _Optional[str] = ..., step_url: _Optional[str] = ..., volume: _Optional[float] = ..., bbox: _Optional[_Iterable[float]] = ..., solids: _Optional[int] = ..., faces: _Optional[int] = ..., edges: _Optional[int] = ...) -> None: ...

class ApproveRagRequest(_message.Message):
    __slots__ = ("prompt", "code", "volume_mm3")
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    CODE_FIELD_NUMBER: _ClassVar[int]
    VOLUME_MM3_FIELD_NUMBER: _ClassVar[int]
    prompt: str
    code: str
    volume_mm3: float
    def __init__(self, prompt: _Optional[str] = ..., code: _Optional[str] = ..., volume_mm3: _Optional[float] = ...) -> None: ...

class ApproveRagResponse(_message.Message):
    __slots__ = ("success", "doc_id", "message")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    DOC_ID_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    success: bool
    doc_id: str
    message: str
    def __init__(self, success: _Optional[bool] = ..., doc_id: _Optional[str] = ..., message: _Optional[str] = ...) -> None: ...
