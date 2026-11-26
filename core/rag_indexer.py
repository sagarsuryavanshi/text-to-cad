import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb

# Anchor default DB path to the project root (parent of core/), never inside core/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = os.getenv("CHROMA_DB_PATH", str(PROJECT_ROOT / "cad_rag_db"))

STARTER_SEED_PARTS = [
    {
        "prompt": "Create a flanged pipe collar with a circular base flange, central hub, through-bore, and bolt circle holes.",
        "category": "seed_idiom",
        "code": """from build123d import *

with BuildPart() as part:
    Cylinder(radius=50.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 0, 10.0)):
        Cylinder(radius=22.5, height=35.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    Cylinder(radius=16.0, height=45.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    with PolarLocations(radius=37.5, count=6):
        Cylinder(radius=4.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

result = part.part""",
    },
    {
        "prompt": "Create an L-shaped mounting bracket with two counterbored mounting holes and a fillet at the inner corner.",
        "category": "seed_idiom",
        "code": """from build123d import *

with BuildPart() as part:
    Box(60.0, 40.0, 8.0, align=(Align.MIN, Align.CENTER, Align.MIN))
    Box(8.0, 40.0, 50.0, align=(Align.MIN, Align.CENTER, Align.MIN))
    inner_edge = part.edges().filter_by(Axis.Y).sort_by(Axis.X)[1]
    fillet(inner_edge, radius=4.0)
    with Locations((38.0, -10.0, 0.0), (38.0, 10.0, 0.0)):
        Cylinder(radius=3.25, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

result = part.part""",
    },
]


class CADRagIndexer:
    """
    Domain-grounded RAG store for build123d idioms and verified parametric scripts.
    Decoupled from UI frameworks so it can serve both local Gradio and cloud FastAPI/React backends.
    """

    def __init__(
        self,
        persist_dir: str = DEFAULT_DB_PATH,
        collection_name: str = "build123d_verified_parts",
        chroma_host: Optional[str] = None,
        chroma_port: int = 8000,
        auto_seed: bool = True,
    ):
        if chroma_host:
            self.client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        else:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=persist_dir)

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        if auto_seed and self.collection.count() == 0:
            self.seed_defaults()

    @staticmethod
    def _generate_doc_id(prompt: str, code: str) -> str:
        """Deterministic ID prevents duplicate entries when approving the same script twice."""
        digest = hashlib.sha256(f"{prompt.strip()}::{code.strip()}".encode("utf-8")).hexdigest()
        return f"cad_{digest[:16]}"

    def seed_defaults(self) -> int:
        """Populates starter build123d idioms on a fresh repository clone."""
        for item in STARTER_SEED_PARTS:
            self.add_verified_part(
                prompt=item["prompt"],
                code=item["code"],
                category=item["category"],
            )
        return self.collection.count()

    def add_verified_part(
        self,
        prompt: str,
        code: str,
        category: str = "user_approved",
        volume_mm3: Optional[float] = None,
    ) -> str:
        """
        Persists a validated prompt + build123d script pair into the vector store.
        Called by Gradio's 'Approve & Save to RAG' button today, or POST /api/rag/approve in React.
        """
        doc_id = self._generate_doc_id(prompt, code)
        document_text = f"Prompt: {prompt.strip()}\n\nVerified build123d Code:\n{code.strip()}"
        metadata: Dict[str, Any] = {"category": category, "prompt": prompt.strip()}
        if volume_mm3 is not None:
            metadata["volume_mm3"] = float(volume_mm3)

        self.collection.upsert(
            ids=[doc_id],
            documents=[document_text],
            metadatas=[metadata],
        )
        return doc_id

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieves the top-k closest verified build123d examples for prompt grounding."""
        count = self.collection.count()
        if count == 0:
            return []

        results = self.collection.query(query_texts=[query], n_results=min(top_k, count))

        formatted_hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        for doc, meta in zip(docs, metas):
            formatted_hits.append({
                "document": doc,
                "category": meta.get("category", "general"),
                "prompt": meta.get("prompt", ""),
            })
        return formatted_hits

    def format_prompt_context(self, query: str, top_k: int = 3) -> str:
        """Returns a clean string block ready to inject into the LLM system/user prompt."""
        hits = self.retrieve_context(query, top_k=top_k)
        if not hits:
            return ""
        blocks = [f"--- Reference Example {i+1} ({h['category']}) ---\n{h['document']}" for i, h in enumerate(hits)]
        return "\n\n".join(blocks)

    def get_stats(self) -> Dict[str, Any]:
        """Returns collection metadata for UI status indicators or /api/health checks."""
        return {
            "collection": self.collection.name,
            "total_indexed_parts": self.collection.count(),
        }