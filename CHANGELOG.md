# Changelog

All notable changes to FormaLang and FormaStudio are documented in this file.

## [1.3.0] - 2027-01-02
### Added
- **Expanded Open CASCADE Analytic B-Rep Evaluator (`formalang/brep_adapter.py`, `forma export --format step --prefer-occt`)**: 21-operation FIR-to-OCCT evaluator (`box`, `cylinder`, `sphere`, `polygon`, `rounded_rect`, `bezier_profile`, `fillet_profile`, `svg_profile`, `extrude`, `revolve` partial & full angles, `loft`, `move`, `rotate`, uniform & non-uniform `scale`, `mirror`, `linear_array`, `radial_array`, `union`, `difference`, `intersect`, `group`, plus `uv_unwrap`/`grain_uv` pass-throughs) verified with `BRepCheck_Analyzer` and exact `occt_shape_volume_m3`.
- **Hybrid Implicit SDF, RMF Surface, Rigging & Domain Engine (`formalang/implicit.py`, `surface.py`, `rigging.py`, `uv_lod.py`, `domains.py`)**: Kuhn 6-tet Marching Tetrahedra with analytical SDF normals, NACA airfoils/feathers/fusiform lofts/fins, grain-aligned UVs & LOD chains, and 11 new `.forma` DSL builtins (`grain_uv`, `airfoil_wing`, `feather_blade`, `fusiform`, `fin_blade`, `human_figure`, `quadruped_figure`, `bird_figure`, `fish_figure`, `armchair`, `sports_coupe` — 42 total builtins, all in LSP & VS Code syntax highlighting).
- **Anatomical Joint Limits & CPU Dual-Quaternion Skinning (`omega.kine.rig/1.1`)**: Populated `DEFAULT_ROTATION_LIMITS_DEG` across humanoid, quadruped, bird, and fish skeletons, plus forward-kinematics `compute_joint_skinning_matrices` and volume-preserving `pose_skinned_vertices` (`mode="dqs" | "lbs"`).
- **Hardware WebGL 3D FormaStudio & Preview (`formalang/studio.py`, `formalang/preview.py`)**: Zero-CDN WebGL2/WebGL1 depth-buffered Z-up 3D viewport with automatic 2D Canvas fallback, live `/api/state` parameter editing, and accessible `role="img"` canvas labels.
- **11-Tool MCP Server, Multi-Material Mass Model, Oracles & Rust Foundation**: Added `forma_domain`, `forma_lod`, and `forma_uv_check` MCP tools; area-weighted composite density (`effective_density_g_cm3`, `mass_model`) for multi-slot CSG parts; Khronos glTF 2.0 skinning/morph `validate_glb` and multi-line OCCT `validate_step`; `manifold3d` `Mesh64` CSG backend; `trimesh` & `cadquery-ocp` CI oracles (`pip install ".[all]"`); `benchmarks/ai_benchmark.py`; `rust/omega-geometry-rs` crate; `spec/FORMALANG_SPEC_v1.3.md`; and `formalang-vscode-1.3.0.vsix`.

### Fixed
- Fixed OCCT evaluator reading `report.fir.output_id` instead of `output_node_id`, `p["angle"]` instead of `angle_rad` in `rotate` and `revolve`, and `p["factor"]` instead of `factors` in `scale`, and silenced OCCT stdout transfer banners that polluted JSON/MCP output.
- Fixed `UnboundLocalError` on `FIRDocument` in `forma inspect` caused by a local import inside `cli.py`, and populated `#m-mass` in standalone FormaStudio.

## [1.2.0] - 2027-01-01
### Added
- 2D multi-view orthographic engineering drawing exporter (`formalang/drawing.py`, `forma drawing --format svg|dxf`): ISO third-angle A3 SVG sheets with feature-edge extraction, auto-fitted standard scales, dimensions, and title block, plus 1:1 SI mm AutoCAD R12 DXF export and independent `validate_dxf`.
- MCP `forma_drawing` tool (8 total live MCP tools).
- Expanded parametric standard library: `stdlib/bearings.forma` (`ball_bearing`) and `stdlib/extrusions.forma` (`tslot_2020`).
- `formalang-vscode-1.2.0.vsix` and 77-test conformance suite.

## [1.1.0] - 2027-01-01
### Added
- Zero-dependency JSON-RPC 2.0 MCP stdio server (`formalang/mcp_server.py`, `forma mcp`) exposing 7 live tools (`forma_inspect`, `forma_patch`, `forma_solve_param`, `forma_bom`, `forma_metrology`, `forma_check_interference`, `forma_export`).
- Parametric Standard Library (`stdlib/fasteners.forma`, `stdlib/gears.forma`, `stdlib/brackets.forma`) with secure `stdlib/` import resolver and `examples/gearbox_subassembly.forma`.
- `@version 1.1;` support, `formalang-vscode-1.1.0.vsix`, and 68-test conformance suite.

## [1.0.0] - 2027-01-01
### Added
- **AI-Native Agent SDK (`formalang/ai_sdk.py`)**: `FormaAgentSDK` for closed-loop inspect, transactional verified patching with automatic rollback on constraint/watertight/interference failures, deterministic 1D parameter goal-seeking (`forma solve-param`), and MCP/function-calling JSON tool schemas (`forma agent-schema`).
- **Precision Metrology & B-Rep / OCCT Adapter (`formalang/brep_adapter.py`, `forma metrology`)**: Exact tetrahedral integration for centre of mass, 3×3 inertia tensor, and principal moments across multi-part assemblies, analytic-vs-tessellation chord/volume error audit, and automatic Open CASCADE (`OCP`/`OCC.Core`) detection.
- **FormaStudio v1.0.0**: Live estimated mass readout and AI Goal-Seek CLI integration in the zero-CDN offline HTML workspace.
- `@version 1.0;` / `1.0.0` support with full backward compatibility (`0.1`–`0.5`), `spec/FORMALANG_SPEC_v1.0.md`, `formalang-vscode-1.0.0.vsix`, and 60-test conformance suite.

## [0.5.0] - 2027-01-01
### Added
- `align_socket(shape, from_pt, to_pt)`, parametric BOM & mass metrology (`forma bom`), assembly interference checker (`forma check-interference`), `examples/modular_enclosure_assembly.forma`, MIT `LICENSE`, `CHANGELOG.md`, and CI workflow.

## [0.4.0] - 2027-01-01
### Added
- `rounded_rect`, `bezier_profile`, `fillet_profile`, exact plane-offset `shell`, ISO-10303-21 STEP AP214 exporter & validator (`forma export --format step`, `forma validate *.step`), VS Code `.vsix` extension, and `examples/precision_enclosure.forma`.

## [0.3.0] - 2027-01-01
### Added
- JSON-RPC 2.0 stdio LSP server (`forma lsp`), live/offline FormaStudio (`forma studio`), `subdivide`/`twist`/`taper`, and ArchLang component bridge (`omega.arch.component/0.3`).

## [0.2.0] - 2027-01-01
### Added
- Cross-file `import` component instantiation, `socket` declarations, `revolve`/`sweep`/`loft`/`bevel`/`mirror`/`linear_array`/`radial_array`/`uv_unwrap`/`simplify`/`heightfield`/`svg_profile`, and `.formapack` bundler/verifier.

## [0.1.0] - 2027-01-01
### Added
- Reference compiler, dimensional type system, FormaIR (`.fir`), compiled C++17 `libomega_geometry.so` BSP CSG & topology kernel, transactional `.formapatch.json`, `.glb`/OBJ/STL exporters, offline HTML previewer, and benchmark harness.
