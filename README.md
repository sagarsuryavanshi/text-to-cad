# Text-to-CAD: Parametric 3D CAD Generator with RAG & OpenCASCADE Verification

![Flanged Pipe Collar Preview](assets/flanged_collar_preview.png)

An AI-powered parametric 3D CAD generation pipeline that translates natural language part descriptions into validated, watertight B-Rep solids (`build123d` / OpenCASCADE) with interactive `.glb` previews and downloadable `.step` CAD files.

Unlike naive code-generation wrappers, every generated script passes through a deterministic **OpenCASCADE topological and geometric validation gate** with self-healing error feedback and a **ChromaDB RAG knowledge base** that improves with user-approved parts.

---

## Key Features

- **Deterministic B-Rep Validation Gate (`core/cad_engine.py`):**
  - Verifies manifold B-Rep topology via `OCP.BRepCheck.BRepCheck_Analyzer`.
  - Enforces single unified 3D solid output (rejects unextruded 2D sketches, open shells, or disconnected multi-body fragments).
  - Computes exact B-Rep volume (`GProp_GProps`) and axis-aligned bounding boxes (`Bnd_Box`) prior to meshing.
  - Exports adaptive-deflection binary `.glb` meshes for 3D web inspection and exact `.step` files for downstream CAD/CAM workflows.
- **Self-Healing Iterative Code Repair:** Automatically captures Python tracebacks or OpenCASCADE kernel errors, retrieves targeted `build123d` documentation idioms from RAG, and retries generation up to 3 attempts.
- **Human-in-the-Loop RAG Store (`core/rag_indexer.py`):**
  - Built on ChromaDB with deterministic SHA-256 document IDs to prevent duplicate entries.
  - Auto-seeds starter `build123d` parametric idioms on a fresh clone.
  - **Approve & Save to RAG** persists verified prompt-script pairs into the local vector store (`./cad_rag_db`) for future grounding.
- **Hybrid Local + Cloud LLM Routing (`app.py`):**
  - Supports local inference via **Ollama** (`ollama/qwen2.5-coder:7b` by default) and cloud reasoning models via **Google Gemini** (`GEMINI_API_KEY`), with automatic local failover on HTTP `429`/`503` rate limits.

---

## Architecture & Project Structure

```text
text-to-cad/
├── core/                         # Decoupled domain logic (zero UI dependencies)
│   ├── __init__.py
│   ├── cad_engine.py             # OpenCASCADE B-Rep validation, execution & STEP/GLB export
│   └── rag_indexer.py            # ChromaDB vector store, auto-seeding & context retrieval
├── tests/
│   └── test_cad_engine.py        # End-to-end RAG + B-Rep + analytical volume verification
├── assets/
│   └── flanged_collar_preview.png
├── app.py                        # Gradio UI & multi-attempt LLM orchestration entrypoint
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
git clone [https://github.com/sagar-suryavanshi/text-to-cad.git](https://github.com/sagar-suryavanshi/text-to-cad.git)
cd text-to-cad

python -m venv venv
# Windows (Git Bash):
source venv/Scripts/activate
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
  Copy `.env.example` to `.env` and add your API key:
  ```bash
  cp .env.example .env
  # Edit .env and set GEMINI_API_KEY=your_api_key_here
  ```

### 3. Run Verification Tests

Verify the RAG indexer, OpenCASCADE B-Rep checks, and analytical volume calculation:

```bash
python -m tests.test_cad_engine
```

### 4. Launch the Application

```bash
python app.py
```

Open the local Gradio URL shown in your terminal (typically `http://127.0.0.1:7860`), enter a parametric part description, inspect the 3D `.glb` preview and kernel telemetry, and download the `.step` file.

---

## Example Prompts

- *"Create a flanged pipe collar with a 100mm diameter base flange (10mm thick), a 45mm diameter central hub extending 35mm above the flange, a 32mm central through-bore, and 6 bolt holes (8mm diameter) on a 75mm pitch circle."*
- *"A stepped cylindrical shaft 80mm total length: bottom 40mm dia x 25mm, middle 25mm dia x 35mm, top 15mm dia x 20mm."*
- *"Create an L-shaped mounting bracket 60mm x 40mm x 8mm base, 50mm vertical wall, 4mm inner corner fillet, and two 6.5mm mounting holes."*

---

## License

Licensed under the terms specified in [LICENSE](LICENSE).