# FormaLang Language Specification v1.3.0

## 1. Overview & Canonical Conventions
FormaLang (`.forma`) is an offline-first, CPU-first, declarative, typed, parametric 3D modelling language uniting precision mechanical CAD, organic SDF/surface sculpting, and game-ready rigged glTF 2.0 assets.
- **Coordinate System**: Canonical right-handed Z-up (`+X` right, `+Y` depth/back, `+Z` up).
- **Units**: Internal SI canonical units (`m`, `rad`, `m^2`, `m^3`). Source literals support `mm`, `cm`, `m`, `in`, `ft`, `mm2`, `m2`, `mm3`, `m3`, `deg`, `rad`, `%`.
- **Delivery Conversion**: Binary glTF 2.0 (`.glb`) applies a single deterministic Z-up → Y-up transform `(x, y, z) -> (x, z, -y)` across geometry, normals, joint positions, inverse bind matrices, and morph target deltas. ISO-10303-21 STEP AP214 exports in canonical Z-up SI millimetres.
- **Determinism**: Every compiled FormaIR (`.fir`, schema `forma.ir/0.2`) node receives a deterministic UUIDv5 `stable_id` and SHA-256 `semantic_hash`.

## 2. Core Syntax & Version Compatibility
`@version` supports `0.1` through `1.3` (`1.3.0`).
```ebnf
Document  := "@version" Version ";" Import* Model+
Import    := "import" String "as" Ident ";"
Model     := "model" Ident "{" Statement* "}"
Statement := ParamDecl | LetDecl | ShapeDecl | RequireStmt | SlotStmt | SocketStmt | OutputStmt
```
Scalar/vector expressions bind with `let`; geometry (`Profile2D`, `Mesh`, `MeshSolid`, `Group`) binds with `shape`.

## 3. Built-in Operations (42 Total)
- **Mechanical & Terrain Primitives (8)**: `box`, `sphere`, `cylinder`, `polygon`, `rounded_rect`, `bezier_profile`, `heightfield`, `svg_profile`.
- **Organic & Aerodynamic Surface Primitives (4)**: `airfoil_wing` (swept NACA 4-digit wing solid), `feather_blade` (cambered vane solid), `fusiform` (streamlined biological loft), `fin_blade` (tapered aquatic fin solid).
- **Parametric Domain Asset Builders (6)**: `human_figure`, `quadruped_figure`, `bird_figure`, `fish_figure`, `armchair`, `sports_coupe` — first-class FIR nodes supporting inspection, caching, `.formapatch.json` edits, BOM, and `forma solve-param` goal-seeking.
- **Profile & Solid Builders (5)**: `fillet_profile`, `extrude`, `revolve`, `sweep`, `loft`.
- **Modifiers (5)**: `bevel`, `subdivide` ($1 \le L \le 3$, preflight $4^L$ budget), `twist`, `taper`, `shell` (exact plane-intersection inward offset).
- **Transforms & Assembly (8)**: `move`, `align_socket`, `rotate`, `scale`, `mirror`, `linear_array` ($\le 1{,}000$), `radial_array` ($\le 1{,}000$), `group`.
- **CSG Booleans (3)**: `union`, `difference`, `intersect` (`FORMA_CSG_BACKEND=auto|manifold|omega_bsp`: `manifold3d` `Mesh64` f64 primary backend with `face_id` material-slot preservation, falling back to hardened C++17 `libomega_geometry.so` BSP).
- **UV & LOD Delivery (3)**: `uv_unwrap` (`TEXCOORD_0`), `grain_uv` (dominant-axis grain-aligned box UVs), `simplify` (LOD reduction with Hausdorff/clustering error bound).

## 4. Analytic B-Rep / Open CASCADE Evaluator (`formalang/brep_adapter.py`)
When `cadquery-ocp` (`OCP`) is installed, `export_step(..., prefer_occt=True)` (`forma export --format step --prefer-occt`) evaluates the FIR DAG into an exact Open CASCADE `TopoDS_Shape` validated by `BRepCheck_Analyzer`:
- **Supported FIR Operations (21)**: `box`, `cylinder`, `sphere`, `polygon`, `rounded_rect`, `bezier_profile`, `fillet_profile`, `svg_profile`, `extrude`, `revolve` (full & partial angles), `loft` (`BRepOffsetAPI_ThruSections`), `move`, `rotate`, `scale` (uniform & non-uniform `gp_GTrsf`), `mirror`, `linear_array`, `radial_array`, `union`, `difference`, `intersect`, `group`, plus appearance pass-throughs `uv_unwrap` and `grain_uv`.
- **Honest Fallback**: Any unsupported freeform modifier (`twist`, `taper`, `subdivide`, `heightfield`, SDF/domain figures) or absent `OCP` cleanly records `occt_last_fallback_reason()` and falls back to the explicitly labeled faceted STEP AP214 exporter without raising or writing partial geometry.

## 5. Rigging, Skinning & Morph Contract (`omega.kine.rig/1.1`, `formalang/rigging.py`)
- **Anatomical Skeleton Templates**: `humanoid_skeleton` (19 joints), `quadruped_skeleton` (15 joints), `bird_skeleton` (11 joints), and `fish_spine_skeleton` ($N$ joints), with `DEFAULT_ROTATION_LIMITS_DEG` flexion ranges populated automatically on every articulated joint.
- **CPU Forward Kinematics & Dual-Quaternion Skinning (DQS)**: `compute_joint_skinning_matrices` clamps local joint rotations to `rotation_limits_deg`; `pose_skinned_vertices` evaluates either Linear Blend Skinning (`mode="lbs"`) or volume-preserving Dual-Quaternion Skinning (`mode="dqs"`, Kavan et al. 2007 with shortest-arc antipodality alignment).
- **Khronos glTF 2.0 Validation (`validate_glb`)**: Offline structural and binary accessor validator verifying 4-byte alignment, disjoint acyclic node trees, unit `NORMAL` vectors, `skins` / `inverseBindMatrices` (`MAT4` without GPU buffer target), `JOINTS_0` bounds, `WEIGHTS_0` non-negativity and $\sum w_i = 1$, and morph `targets` bounds.

## 6. Metrology, Multi-Material BOM, Studio WebGL & MCP Server
- **BOM & Metrology (`forma.bom/0.5`, `forma.metrology/1.0`)**: Single-material parts report exact density (`mass_model: "single_slot"`). Multi-slot boolean solids compute surface-area-weighted composite density (`effective_density_g_cm3`, `mass_model: "area_weighted_slot_estimate"`) consistently across `forma bom` and `forma metrology`.
- **FormaStudio & Preview v1.3.0**: Zero-CDN hardware-accelerated WebGL2/WebGL1 depth-buffered Z-up 3D viewport with automatic 2D Canvas fallback, accessible `role="img"` canvas labels, and live `/api/state` + `/api/patch` + undo/redo sync.
- **MCP Server (`forma mcp`, 11 Tools)**: Sandboxed (`allowed_roots`, `E5022`) JSON-RPC 2.0 server exposing `forma_inspect`, `forma_patch`, `forma_solve_param`, `forma_bom`, `forma_metrology`, `forma_check_interference`, `forma_export`, `forma_drawing`, `forma_domain`, `forma_lod`, and `forma_uv_check`.
- **LSP (`forma lsp`) & VS Code Extension**: Completion, hover docs, diagnostics, and canonical formatting for all 42 builtins (`editors/vscode/formalang-vscode-1.3.0.vsix`).
