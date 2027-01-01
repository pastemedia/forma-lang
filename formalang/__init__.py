"""FormaLang v0.2 — AI-native declarative, typed, parametric 3D modelling language."""

from .diagnostics import Diagnostic, ExitCode, FormaError, GeometryError, ParseError, ResourceLimitError, TypeAndSemaError
from .eval import EvaluationReport, GeometryEvaluator
from .mcp_server import FormaMCPServer
from .ai_sdk import FormaAgentSDK, export_agent_tool_schemas
from .bom import bom_to_csv, check_assembly_interference, generate_bom
from .drawing import export_drawing_dxf, export_drawing_svg, validate_dxf
from .brep_adapter import compute_precision_metrology, detect_occt_backend
from .export import export_glb, export_obj, export_step, export_stl, pack_formapack, validate_glb, validate_step, verify_formapack
from .fir import FIRDocument, FIRNode
from .geometry import GeometryBudget, IndexedMesh, validate_mesh
from .patch import PatchPreview, preview_patch, source_revision_id
from .preview import generate_html_preview
from .arch_bridge import ArchComponentResult, instantiate_arch_component
from .lsp import FormaLSPServer
from .sema import SemanticCompiler
from .studio import FormaStudioSession, generate_standalone_studio_html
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
    "validate_mesh",
    "preview_patch",
    "PatchPreview",
    "source_revision_id",
    "export_glb",
    "export_obj",
    "export_stl",
    "pack_formapack",
    "verify_formapack",
    "FormaMCPServer", "FormaAgentSDK", "export_agent_tool_schemas", "compute_precision_metrology", "detect_occt_backend", "bom_to_csv", "check_assembly_interference", "generate_bom", "export_drawing_svg", "export_drawing_dxf", "validate_dxf", "export_step", "validate_glb", "validate_step",
    "generate_html_preview",
    "parse_source",
    "format_document",
]
