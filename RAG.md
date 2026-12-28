# RAG Architecture (`CADRagIndexer`)

This project uses **ChromaDB** as a local vector store to ground the Coder agent with verified `build123d` CAD scripts and idioms.

---

## 1. Storage & Configuration
- **Implementation:** `CADRagIndexer` in `core/rag_indexer.py`
- **Vector Database Path:** `cad_rag_db/` (overridable via `CHROMA_DB_PATH` env var), or remote Chroma via `chroma_host` / `chroma_port`.
- **Collection Name:** `build123d_verified_parts`
- **Distance Metric:** Cosine similarity (`{"hnsw:space": "cosine"}`)
- **Auto-Seeding:** When the collection is empty (`count() == 0`) and `auto_seed=True`, `seed_defaults()` inserts `STARTER_SEED_PARTS` (a flanged pipe collar and an L-shaped mounting bracket).

---

## 2. Document Schema & Deduplication
Each indexed entry is stored via `add_verified_part(prompt, code, category="user_approved", volume_mm3=None)`:

- **Deterministic ID:** `cad_<sha256(prompt.strip() + "::" + code.strip())[:16]>`
  - Calling `collection.upsert(...)` with this ID prevents duplicate entries if the same prompt/script pair is approved more than once.
- **Document Text:**
  ```text
  Prompt: <user prompt>

  Verified build123d Code:
  <python build123d script>
  ```
- **Metadata:** `{"category": category, "prompt": prompt.strip()}` (plus `"volume_mm3"` when provided).

---

## 3. Retrieval Flow (Generation Time)
1. In `core/agents/orchestrator.py`, the `rag_lookup` node runs before `coder` (on both `fast_path` and `full_multi_agent` routes).
2. `rag_lookup` calls `CADRagIndexer.format_prompt_context(query, top_k=3)`, which calls `retrieve_context(...)` to fetch the top-3 closest verified examples from ChromaDB.
3. The formatted `--- Reference Example N (<category>) ---` blocks are injected into the Coder agent's prompt so it follows verified `build123d` patterns.

---

## 4. Human-in-the-Loop Indexing (Approve & Save to RAG)
Verified CAD scripts can be saved back into `cad_rag_db/` from either UI:

- **Gradio (`app.py`):** `approve_and_save_to_rag(...)` → `rag_indexer.add_verified_part(...)`
- **React + FastAPI + gRPC:**
  1. React (`frontend/src/App.tsx`) → `POST /api/rag/approve`
  2. FastAPI (`backend/main.py`) → `CADService.ApproveRag`
  3. gRPC (`grpc_service/server.py`) → `CADRagIndexer.add_verified_part(...)`

---

## 5. Verification & Stats
- `CADRagIndexer.get_stats()` returns `{"collection": ..., "total_indexed_parts": ...}`.
- `tests/test_cad_engine.py` includes a smoke test verifying ChromaDB initialization and retrieval alongside OpenCASCADE `.glb`/`.step` export.
