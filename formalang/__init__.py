"""FormaLang v1.2.0 — AI-native declarative, typed, parametric 3D modelling language."""

from .diagnostics import Diagnostic, ExitCode, FormaError, GeometryError, ParseError, ResourceLimitError, TypeAndSemaError
from .domains import (
    build_bird,
    build_designer_armchair,
    build_fish,
    build_human_figure,
    build_quadruped_animal,
    build_sports_coupe,
)
from .eval import EvaluationReport, GeometryEvaluator
from .implicit import (
    SDFNode,
    extract_sdf_mesh,
    sdf_box,
    sdf_capsule,
    sdf_ellipsoid,
    sdf_intersect,
    sdf_mirror_x,
    sdf_smooth_union,
    sdf_sphere,
    sdf_subtract,
    sdf_tube,
    sdf_union,
)
from .mcp_server import FormaMCPServer
from .ai_sdk import FormaAgentSDK, export_agent_tool_schemas
from .bom import bom_to_csv, check_assembly_interference, generate_bom
from .drawing import export_drawing_dxf, export_drawing_svg, validate_dxf
from .brep_adapter import compute_precision_metrology, detect_occt_backend, occt_export_analytic_step
from .export import export_glb, export_obj, export_step, export_stl, pack_formapack, validate_glb, validate_step, verify_formapack
from .fir import FIRDocument, FIRNode
from .geometry import GeometryBudget, IndexedMesh, detect_csg_backend, validate_mesh
from .patch import PatchPreview, preview_patch, source_revision_id
from .preview import generate_html_preview
from .rigging import (
    Joint,
    MorphTarget,
    RiggedAsset,
    bird_skeleton,
    build_rigged_asset,
    compute_distance_skin_weights,
    compute_swim_wave_morph,
    export_rigged_glb,
    fish_spine_skeleton,
    humanoid_skeleton,
    quadruped_skeleton,
)
from .surface import (
    compute_rmf_frames,
    loft_rings_closed,
    make_feather_blade,
    make_fin_blade,
    make_fusiform_loft,
    make_swept_wing,
    naca4_airfoil,
    rmf_sweep_profile,
)
from .uv_lod import build_lod_chain, unwrap_grain_aligned_box_uvs, uv_diagnostics
from .arch_bridge import ArchComponentResult, instantiate_arch_component
from .lsp import FormaLSPServer
from .sema import SemanticCompiler
from .studio import FormaStudioSession, create_studio_server, generate_standalone_studio_html
from .syntax import format_document, parse_source

__version__ = "1.2.0"
__all__ = [
    "__version__",
    "Diagnostic",
    "ExitCode",
    "FormaError",
    "ParseError",
    "TypeAndSemaError",
    "GeometryError",
    "ResourceLimitError",
    "FIRDocument",
    "FIRNode",
    "SemanticCompiler",
    "GeometryBudget",
    "GeometryEvaluator",
    "EvaluationReport",
    "IndexedMesh",
    "detect_csg_backend",
    "validate_mesh",
    "preview_patch",
    "PatchPreview",
    "source_revision_id",
    "export_glb",
    "export_obj",
    "export_stl",
    "pack_formapack",
    "verify_formapack",
    "FormaMCPServer",
    "FormaAgentSDK",
    "export_agent_tool_schemas",
    "compute_precision_metrology",
    "detect_occt_backend",
    "occt_export_analytic_step",
    "bom_to_csv",
    "check_assembly_interference",
    "generate_bom",
    "export_drawing_svg",
    "export_drawing_dxf",
    "validate_dxf",
    "export_step",
    "validate_glb",
    "validate_step",
    "generate_html_preview",
    "parse_source",
    "format_document",
    "create_studio_server",
    "generate_standalone_studio_html",
    "SDFNode",
    "sdf_sphere",
    "sdf_ellipsoid",
    "sdf_capsule",
    "sdf_box",
    "sdf_tube",
    "sdf_union",
    "sdf_smooth_union",
    "sdf_subtract",
    "sdf_intersect",
    "sdf_mirror_x",
    "extract_sdf_mesh",
    "compute_rmf_frames",
    "loft_rings_closed",
    "rmf_sweep_profile",
    "naca4_airfoil",
    "make_swept_wing",
    "make_feather_blade",
    "make_fusiform_loft",
    "make_fin_blade",
    "Joint",
    "MorphTarget",
    "RiggedAsset",
    "humanoid_skeleton",
    "quadruped_skeleton",
    "bird_skeleton",
    "fish_spine_skeleton",
    "compute_distance_skin_weights",
    "compute_swim_wave_morph",
    "build_rigged_asset",
    "export_rigged_glb",
    "unwrap_grain_aligned_box_uvs",
    "uv_diagnostics",
    "build_lod_chain",
    "build_human_figure",
    "build_quadruped_animal",
    "build_bird",
    "build_fish",
    "build_designer_armchair",
    "build_sports_coupe",
]
