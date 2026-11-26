import math
import os
import shutil
import tempfile

from core.cad_engine import execute_and_validate_ocp
from core.rag_indexer import CADRagIndexer


def test_hollow_cylinder_pipeline():
    prompt = "Create a hollow cylinder spacer with outer radius 20mm, inner radius 10mm, and height 10mm."

    # 1. Verify RAG retrieval using an isolated temp DB so your local cad_rag_db stays clean
    temp_db = tempfile.mkdtemp(prefix="test_rag_db_")
    try:
        indexer = CADRagIndexer(persist_dir=temp_db, auto_seed=True)
        context = indexer.format_prompt_context(prompt, top_k=2)
        assert len(context) > 0, "Expected non-empty RAG context for prompt"
    finally:
        shutil.rmtree(temp_db, ignore_errors=True)

    # 2. Deterministic build123d script assigning result_shape = part.part.wrapped
    code = """from build123d import *

with BuildPart() as part:
    Cylinder(radius=20.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    Cylinder(radius=10.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

result_shape = part.part.wrapped
"""

    # 3. Execute in cad_engine and verify B-Rep validity, bounding box, exports, and analytical volume
    res = execute_and_validate_ocp(code)
    assert res["success"] is True, f"CAD execution failed: {res.get('error')}"

    expected_volume = round(math.pi * (20.0**2 - 10.0**2) * 10.0, 2)  # 9424.78 mm³
    actual_volume = res["volume"]
    assert math.isclose(actual_volume, expected_volume, rel_tol=1e-4), (
        f"Volume mismatch: expected {expected_volume} mm³, got {actual_volume} mm³"
    )
    assert res["bbox"] == (40.0, 40.0, 10.0), f"Unexpected bounding box: {res['bbox']}"
    assert os.path.exists(res["glb_path"]), "GLB file was not exported"
    assert os.path.exists(res["step_path"]), "STEP file was not exported"

    # Clean up generated temp export directory
    shutil.rmtree(os.path.dirname(res["glb_path"]), ignore_errors=True)

    print(
        f"PASSED: Valid B-Rep solid | Volume = {actual_volume} mm³ "
        f"(Expected {expected_volume} mm³) | BBox = {res['bbox']}"
    )


if __name__ == "__main__":
    test_hollow_cylinder_pipeline()