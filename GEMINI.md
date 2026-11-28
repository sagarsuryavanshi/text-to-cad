# text-to-cad — Project Context & Engineering Rules

## Architecture Overview
- `core/agents/orchestrator.py`: LangGraph `StateGraph` (`route` -> `planner` -> `rag_lookup` -> `coder` -> `ocp_gate` <-> `repair` -> `critic` <-> `coder` -> `finalize`).
- `core/agents/prompts.py`: System prompts for Planner, Coder, Repair, and Design Critic.
- `core/agents/state.py`: `CADGraphState` and `AgentTraceEvent` definitions.
- `core/cad_engine.py`: OpenCASCADE (`OCP` + `build123d`) B-Rep validation (`execute_and_validate_ocp`), adaptive meshing (`BRepMesh_IncrementalMesh`), and `.glb` / `.step` export.
- `core/rag_indexer.py`: ChromaDB (`hnsw:space: cosine`) vector store (`CADRagIndexer`) anchored at `cad_rag_db/`.
- `app.py`: Legacy Gradio UI (being replaced by FastAPI + React/TypeScript/Three.js).
- `tests/test_cad_engine.py`: Smoke test verifying ChromaDB retrieval, analytical volume, bounding box, and `.glb`/`.step` exports.

## Hard Invariants (Do Not Break)
1. Every generated `build123d` script MUST declare top-level `snake_case` numeric constants and assign `result_shape = part.part.wrapped` (an OCP `TopoDS_Shape`).
2. `validate_geometry()` requires a single watertight solid (`TopAbs_SOLID == 1`), passing `BRepCheck_Analyzer`, non-zero volume, and valid bounding box.
3. Preserve loop budgets: max 3 total `OCP_GATE` runs (1 initial + up to 2 repair patches) and max 1 Design Critic revision (`previous_code == current_code` Convergence Guard).
4. Keep `core/` completely decoupled from web frameworks (Gradio or FastAPI).

## Current Goal
Migrate the frontend from Gradio (`app.py`) to a **FastAPI (`backend/`) + React/TypeScript/Three.js (`frontend/`)** architecture with SSE node streaming, a `.glb` 3D viewport, a Monaco code editor with direct `/api/validate` re-execution, and `POST /api/rag/approve`.