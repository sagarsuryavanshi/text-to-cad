# Text-to-CAD: Adaptive Multi-Agent Parametric 3D CAD Generator

![Flanged Pipe Collar Preview](assets/flanged_collar_preview.png)

An adaptive multi-agent parametric 3D CAD generation pipeline powered by **LangGraph**, **build123d / OpenCASCADE**, and **ChromaDB RAG**. It translates natural language part descriptions into validated, watertight B-Rep solids with interactive `.glb` 3D previews, execution trace logs, and downloadable `.step` CAD files.

Unlike naive code-generation wrappers, every generated script passes through a deterministic **OpenCASCADE topological and geometric validation gate** (`ocp_gate`), with RAG-assisted kernel repair and Design-for-Manufacturing (DFM) critique.

---

## Key Features

- **Adaptive Multi-Agent LangGraph Pipeline (`core/agents/orchestrator.py`):**
  - **Complexity Router (`route`):** Classifies prompts into `fast_path` (explicit single-part requests) or `full_multi_agent` (multi-feature or underspecified requests with ≥2 complex feature keywords, ≥24 words, no numeric dimensions, or when forced via the UI).
  - **Agent 1 — CAD Planner (`planner`):** Converts prompts into a coordinate-locked JSON Feature Plan (`expected_bbox_mm`, engineering parameters, feature tree, and RAG search queries).
  - **RAG Retriever (`rag_lookup`):** Queries ChromaDB (`CADRagIndexer`) using the user prompt and planner queries to inject verified `build123d` idioms.
  - **Agent 2 — Parametric Coder (`coder`):** Generates parametric `build123d` Python scripts with top-level `snake_case` numeric constants and `result_shape = part.part.wrapped`.
  - **Agent 3 — Kernel Inspector & Repair (`repair`):** Captures Python tracebacks or OpenCASCADE kernel errors, fetches targeted `build123d` reference snippets from RAG, and applies surgical fixes (up to 3 total `ocp_gate` runs: 1 initial + up to 2 repair patches).
  - **Agent 4 — Design Critic (`critic`):** Runs a deterministic bounding-box deviation check against `expected_bbox_mm`, and on `full_multi_agent` inspects OpenCASCADE telemetry and code for missing features or boolean defects (up to 1 revision loop back to `coder`).
- **Deterministic B-Rep Validation Gate (`core/cad_engine.py`):**
  - Verifies manifold B-Rep topology via `OCP.BRepCheck.BRepCheck_Analyzer`.
  - Enforces a single unified 3D solid (`TopAbs_SOLID == 1`), rejecting unextruded 2D sketches, open shells, or disconnected multi-body fragments.
  - Computes exact B-Rep volume (`GProp_GProps`) and axis-aligned bounding box (`Bnd_Box`) prior to meshing.
  - Performs adaptive tessellation (`BRepMesh_IncrementalMesh`) and exports binary `.glb` meshes for 3D web preview alongside exact `.step` CAD files.
- **Human-in-the-Loop ChromaDB RAG Store (`core/rag_indexer.py`):**
  - Uses cosine similarity (`hnsw:space: cosine`) with deterministic SHA-256 document IDs to prevent duplicate entries.
  - Auto-seeds starter `build123d` idioms (flanged pipe collar, L-shaped mounting bracket) when empty.
  - **Approve & Save to RAG** persists user-verified prompt-script pairs into `./cad_rag_db` (or `CHROMA_DB_PATH`) for future grounding.
- **Per-Agent Hybrid Local + Cloud LLM Routing (`app.py`):**
  - Configure models independently for the **CAD Planner**, **Coder / Repair**, and **Design Critic**.
  - Supports local inference via **Ollama** (`ollama/qwen2.5-coder:7b` default) and cloud models via **Google Gemini** (`GEMINI_API_KEY`), with automatic local failover on HTTP `429`/`503` rate limits.

---

## Multi-Agent Workflow

```mermaid
flowchart LR
    START((Start)) --> route[Router]
    route -- full_multi_agent --> planner[Agent 1: CAD Planner]
    route -- fast_path --> rag_lookup[ChromaDB RAG Lookup]
    planner --> rag_lookup
    rag_lookup --> coder[Agent 2: Parametric Coder]
    coder --> ocp_gate{OpenCASCADE B-Rep Gate}
    ocp_gate -- "FAIL (budget left)" --> repair[Agent 3: Kernel Repair]
    repair --> ocp_gate
    ocp_gate -- PASS --> critic{Agent 4: Design Critic}
    ocp_gate -- "FAIL (exhausted)" --> finalize[Finalize]
    critic -- "REVISE (<= 1)" --> coder
    critic -- PASS --> finalize
    finalize --> END((End))
```

---

## Project Structure

```text
text-to-cad/
├── core/                         # Decoupled domain logic (zero web framework dependencies)
│   ├── __init__.py
│   ├── cad_engine.py             # OpenCASCADE B-Rep validation, adaptive meshing & STEP/GLB export
│   ├── rag_indexer.py            # ChromaDB vector store, auto-seeding & context retrieval
│   └── agents/
│       ├── __init__.py           # Public exports (MultiAgentCADOrchestrator, CADGraphState, etc.)
│       ├── orchestrator.py       # LangGraph StateGraph routing, LLM failover & loop budgets
│       ├── prompts.py            # System prompts for Planner, Coder, Repair & Design Critic
│       └── state.py              # CADGraphState, AgentTraceEvent & trace log formatter
├── tests/
│   └── test_cad_engine.py        # Smoke test for RAG retrieval, B-Rep checks & analytical volume
├── assets/
│   └── flanged_collar_preview.png
├── app.py                        # Gradio UI with 3D .glb viewer, .step download, code & trace tabs
├── GEMINI.md                     # Project invariants and architecture context
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/sagar-suryavanshi/text-to-cad.git
cd text-to-cad

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (Git Bash):
# source venv/Scripts/activate
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure LLM Backend

- **Option A — Local Inference (Ollama):**
  Install [Ollama](https://ollama.com/) and pull the default coding model:
  ```bash
  ollama pull qwen2.5-coder:7b
  ```
- **Option B — Cloud Inference (Google Gemini):**
  Copy `.env.example` to `.env` and set your API key (optional `CHROMA_DB_PATH` defaults to `./cad_rag_db`):
  ```bash
  cp .env.example .env
  # Edit .env and set GEMINI_API_KEY=your_gemini_api_key_here
  ```

### 3. Run Verification Tests

Verify ChromaDB RAG retrieval, OpenCASCADE B-Rep validation, analytical volume calculation, and `.glb` / `.step` exports:

```bash
python -m tests.test_cad_engine
```

### 4. Launch the Application

```bash
python app.py
```

Open the local Gradio URL shown in your terminal (typically `http://127.0.0.1:7860`), enter a parametric part description, inspect the 3D `.glb` preview, OpenCASCADE status, and **Agent Execution Trace**, and download the `.step` solid.

---

## Example Prompts

- *"Create a flanged pipe collar with a 100mm diameter base flange (10mm thick), a 45mm diameter central hub extending 35mm above the flange, a 32mm central through-bore, and 6 bolt holes (8mm diameter) on a 75mm pitch circle."*
- *"A stepped cylindrical shaft 80mm total length: bottom 40mm dia x 25mm, middle 25mm dia x 35mm, top 15mm dia x 20mm."*
- *"Design a sturdy NEMA-17 stepper motor L-bracket with mounting holes and corner fillets."*

---

## Roadmap

- Migrate the UI from Gradio (`app.py`) to a **FastAPI (`backend/`) + React / TypeScript / Three.js (`frontend/`)** architecture with SSE node streaming, a Monaco code editor with direct `/api/validate` re-execution, and `POST /api/rag/approve`.

---

## License

Licensed under the terms specified in [LICENSE](LICENSE).
