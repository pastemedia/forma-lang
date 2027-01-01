# FormaLang Language Specification v1.0.0

## 1. Overview & Canonical Conventions
FormaLang (`.forma`) is an offline-first, CPU-first, declarative, typed, parametric 3D modelling language.
- **Coordinate System**: Canonical right-handed Z-up (`+X` right, `+Y` depth/back, `+Z` up).
- **Units**: Internal SI canonical units (`m`, `rad`, `m^2`, `m^3`). Source literals support `mm`, `cm`, `m`, `in`, `ft`, `mm2`, `m2`, `mm3`, `m3`, `deg`, `rad`, `%`.
- **Delivery Conversion**: Binary glTF 2.0 (`.glb`) applies a single deterministic Z-up → Y-up transform `(x, y, z) -> (x, z, -y)`. ISO-10303-21 STEP AP214 exports in canonical Z-up SI millimetres.
- **Determinism**: Every compiled FormaIR (`.fir`) node receives a deterministic UUIDv5 `stable_id` and SHA-256 `semantic_hash`.

## 2. Core Syntax & Compatibility
`@version` supports `0.1` through `1.0` (`1.0.0`).
```ebnf
Document  := "@version" Version ";" Import* Model+
Import    := "import" String "as" Ident ";"
Model     := "model" Ident "{" Statement* "}"
Statement := ParamDecl | LetDecl | ShapeDecl | RequireStmt | SlotStmt | SocketStmt | OutputStmt
```
Scalar/vector expressions bind with `let`; geometry (`Profile2D`, `Mesh`, `MeshSolid`, `Group`) binds with `shape`.

## 3. Built-in Operations (31 Total)
- **Primitives (8)**: `box`, `sphere`, `cylinder`, `polygon`, `rounded_rect`, `bezier_profile`, `heightfield`, `svg_profile`.
- **Profile & Solid Builders (5)**: `fillet_profile`, `extrude`, `revolve`, `sweep`, `loft`.
- **Modifiers (5)**: `bevel`, `subdivide` ($1 \le L \le 3$, preflight $4^L$ budget), `twist`, `taper`, `shell` (exact plane-intersection inward offset).
- **Transforms & Assembly (8)**: `move`, `align_socket`, `rotate`, `scale`, `mirror`, `linear_array` ($\le 1{,}000$), `radial_array` ($\le 1{,}000$), `group`.
- **CSG Booleans (3)**: `union`, `difference`, `intersect` (native C++17 f64 BSP with T-junction edge stitching and half-edge manifold validator).
- **Mesh Delivery (2)**: `uv_unwrap` (`TEXCOORD_0`), `simplify` (LOD with error bound).

## 4. Interchange, Metrology & AI Agent Contracts (v1.0.0)
- **FormaIR (`.fir`)**: Canonical JSON DAG with `graph_hash`, parameters, sockets, and topological node order.
- **AI-Native Patching (`forma.patch/0.1`) & Agent SDK (`forma.agent.inspect/1.0`, `forma.agent.solve/1.0`, `forma.agent.tools/1.0`)**: SHA-256 `base_revision` lock, surgical CST span edits, automatic rollback on constraint/topology/interference failure, deterministic 1D parameter goal-seeking (`forma solve-param`), and MCP/function-calling JSON tool schemas (`forma agent-schema`).
- **Precision Metrology & B-Rep Bridge (`forma.metrology/1.0`, `forma metrology`)**: Exact tetrahedral volume, centre of mass, 3×3 inertia tensor and principal moments (parallel-axis assembly integration), analytic-vs-tessellation chord/volume audit, and automatic OCCT (`OCP`/`OCC.Core`) backend detection.
- **Asset Bundle (`.formapack`, `forma.pack/0.2`)**: Security-hardened archive rejecting path traversal (`E5022`), symlinks, and zip bombs.
- **STEP AP214 (`.step`) & glTF 2.0 (`.glb`)**: Validated CAD and realtime delivery exporters (`forma validate`).
- **BOM & Interference (`forma.bom/0.5`, `forma.interference/0.5`)**: Multi-material mass metrology and pairwise collision/clearance checks.
- **LSP (`forma lsp`) & VS Code Extension**: Zero-dependency JSON-RPC 2.0 stdio server paired with `editors/vscode/formalang-vscode-1.0.0.vsix`.

## 5. v1.2.0 Updates & Optional Backends
- **CSG Backends (`FORMA_CSG_BACKEND=auto|manifold|omega_bsp`)**: Defaults to official `elalish/manifold` (`manifold3d` `Mesh64` with `face_id` slot preservation) when installed; falls back cleanly to the hardened C++17 `libomega_geometry.so` BSP kernel (`MAX_BSP_DEPTH = 128`, finite coordinate validation, polygon/triangle budgets).
- **Interference Checking (`forma.interference/0.5`)**: Uses AABB broadphase followed by exact `Manifold` narrowphase intersection when available; reports `check_method` (`narrowphase_manifold`, `hybrid_manifold_aabb`, or `aabb_broadphase`), `narrowphase_pairs`, and `aabb_fallback_pairs`.
- **STEP AP214 & Optional OCCT (`prefer_occt=True`)**: Default STEP export emits explicitly labeled faceted `MANIFOLD_SOLID_BREP` meshes; when `OCP` is installed and all FIR DAG nodes are supported (`box`, `cylinder`, `sphere`, `move`, `rotate`, `scale`, `union`, `difference`, `intersect`, `group`), `occt_export_analytic_step` emits analytic B-Rep solids.
- **2D Drawings & MCP (`forma drawing`, `forma mcp`)**: ISO third-angle A3 SVG and 1:1 SI mm AutoCAD R12 DXF exporters plus sandboxed 8-tool JSON-RPC 2.0 MCP server (`allowed_roots`, `E5022`, `-32700` parse errors).

