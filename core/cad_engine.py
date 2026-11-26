import os
import tempfile
import traceback
from build123d import Color, Shape, export_gltf, export_step
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Shape


def _count_subshapes(shape: TopoDS_Shape, shape_type) -> int:
    explorer = TopExp_Explorer(shape, shape_type)
    count = 0
    while explorer.More():
        count += 1
        explorer.Next()
    return count


def validate_geometry(shape: TopoDS_Shape) -> dict:
    """Runs B-Rep, topology, volume, and bounding-box checks prior to meshing/export."""
    if shape is None or not isinstance(shape, TopoDS_Shape) or shape.IsNull():
        return {
            "valid": False,
            "error": "result_shape is None, null, or not an OCP TopoDS_Shape.",
        }

    # 1. Low-level OpenCASCADE B-Rep manifold validity
    analyzer = BRepCheck_Analyzer(shape, True)
    if not analyzer.IsValid():
        return {
            "valid": False,
            "error": (
                "BRepCheck_Analyzer failed: invalid B-Rep topology "
                "(open shell, self-intersecting wire, or collapsed fillet/chamfer)."
            ),
        }

    # 2. Sub-shape topology counts
    solids = _count_subshapes(shape, TopAbs_SOLID)
    faces = _count_subshapes(shape, TopAbs_FACE)
    edges = _count_subshapes(shape, TopAbs_EDGE)

    if solids == 0:
        return {
            "valid": False,
            "error": (
                "Geometry contains 0 solids (likely an unextruded 2D sketch or open shell). "
                "Extrude, revolve, loft, or sweep the profile into a closed 3D solid."
            ),
        }
    if solids > 1:
        return {
            "valid": False,
            "error": (
                f"Geometry produced {solids} disconnected solids instead of 1 unified body. "
                "Ensure all features overlap or share a common face so they fuse into a single solid."
            ),
        }

    # 3. Exact B-Rep volume check
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    volume = round(props.Mass(), 2)
    if volume <= 1e-6:
        return {
            "valid": False,
            "error": f"Degenerate solid with near-zero volume ({volume} mm³).",
        }

    # 4. Exact Axis-Aligned Bounding Box (useTriangulation=False for B-Rep precision)
    bbox = Bnd_Box()
    BRepBndLib.Add_s(shape, bbox, False)
    if bbox.IsVoid():
        return {
            "valid": False,
            "error": "Bounding box is void: shape contains no valid geometry.",
        }

    p_min = bbox.CornerMin()
    p_max = bbox.CornerMax()
    dx = round(p_max.X() - p_min.X(), 2)
    dy = round(p_max.Y() - p_min.Y(), 2)
    dz = round(p_max.Z() - p_min.Z(), 2)

    if dx <= 1e-4 or dy <= 1e-4 or dz <= 1e-4:
        return {
            "valid": False,
            "error": (
                f"Collapsed bounding box ({dx} × {dy} × {dz} mm): "
                "part has zero thickness along at least one axis."
            ),
        }

    diagonal = (dx**2 + dy**2 + dz**2) ** 0.5

    return {
        "valid": True,
        "volume": volume,
        "bbox": (dx, dy, dz),
        "diagonal": diagonal,
        "solids": solids,
        "faces": faces,
        "edges": edges,
    }


def execute_and_validate_ocp(code: str) -> dict:
    # Step 1: Execute generated build123d script
    namespace = {}
    try:
        exec(code, namespace)
    except Exception:
        return {
            "success": False,
            "error": f"Python Execution Error:\n{traceback.format_exc()}",
        }

    if "result_shape" not in namespace:
        return {
            "success": False,
            "error": "Script did not assign `result_shape = part.part.wrapped`.",
        }

    shape = namespace["result_shape"]

    # Step 2: Run all geometric and topological gates BEFORE tessellating or exporting files
    check = validate_geometry(shape)
    if not check["valid"]:
        return {"success": False, "error": check["error"]}

    # Step 3: Adaptive tessellation & export (.glb for Gradio Model3D, .step for CAD download)
    try:
        linear_deflection = max(check["diagonal"] * 0.002, 1e-4)
        BRepMesh_IncrementalMesh(shape, linear_deflection, False, 0.5, True)

        b123d_shape = Shape(shape)
        b123d_shape.color = Color(0.28, 0.56, 0.85)  # Steel blue PBR tint for 3D viewer contrast
        out_dir = tempfile.mkdtemp(prefix="cad_out_")
        glb_path = os.path.join(out_dir, "model.glb")
        step_path = os.path.join(out_dir, "model.step")

        export_gltf(b123d_shape, glb_path, binary=True)
        export_step(b123d_shape, step_path)

        return {
            "success": True,
            "glb_path": glb_path,
            "step_path": step_path,
            "volume": check["volume"],
            "bbox": check["bbox"],
            "solids": check["solids"],
            "faces": check["faces"],
            "edges": check["edges"],
        }
    except Exception:
        return {
            "success": False,
            "error": f"Mesh/Export Error:\n{traceback.format_exc()}",
        }