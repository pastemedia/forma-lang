# FormaLang Language Specification v0.5.0

## 1. Overview & Canonical Conventions
FormaLang (`.forma`) is an offline-first, CPU-first, declarative, typed, parametric 3D modelling language.
- **Coordinate System**: Canonical right-handed Z-up (`+X` right, `+Y` depth/back, `+Z` up).
- **Units**: Internal SI canonical units (`m`, `rad`, `m^2`, `m^3`). Source literals support `mm`, `cm`, `m`, `in`, `ft`, `mm2`, `m2`, `mm3`, `m3`, `deg`, `rad`, `%`.
- **Delivery Conversion**: Binary glTF 2.0 (`.glb`) applies a single deterministic Z-up → Y-up transform `(x, y, z) -> (x, z, -y)`. ISO-10303-21 STEP AP214 exports in canonical Z-up SI millimetres.
- **Determinism**: Every compiled FormaIR (`.fir`) node receives a deterministic UUIDv5 `stable_id` and SHA-256 `semantic_hash`.

## 2. Core Syntax
```ebnf
Document  := "@version" Version ";" Import* Model+
Import    := "import" String "as" Ident ";"
Model     := "model" Ident "{" Statement* "}"
Statement := ParamDecl | LetDecl | ShapeDecl | RequireStmt | SlotStmt | SocketStmt | OutputStmt
ParamDecl := "param" Ident ":" Type "=" Expr ";"
LetDecl   := "let" Ident "=" Expr ";"
ShapeDecl := "shape" Ident "=" Expr ";"
Require   := "require" Expr ";"
SlotStmt  := "slot" Ident "=" String ";"
Socket    := "socket" Ident "=" Expr ";"
Output    := "output" Ident ";"
```
- Scalar/vector expressions bind with `let`; geometry (`Profile2D`, `Mesh`, `MeshSolid`, `Group`) binds with `shape`.

## 3. Static Dimensional Type System
- Physical types: `length`, `angle`, `area`, `volume`, `scalar`, `int`, `bool`, `string`, `vec2`, `vec3`.
- Geometry types: `Profile2D`, `Mesh`, `MeshSolid`, `Group`, `EmptySolid`.
- Dimensional algebra enforces unit compatibility at compile time (e.g., `length + scalar` raises `E2022`; `length * length -> area`; `area * length -> volume`).

## 4. Built-in Operations (31 Total)
- **Primitives (7)**: `box`, `sphere`, `cylinder`, `polygon`, `rounded_rect`, `bezier_profile`, `heightfield`, plus GSL `svg_profile`.
- **Profile & Solid Builders (5)**: `fillet_profile`, `extrude`, `revolve`, `sweep` (Bishop parallel-transport frames), `loft` (arc-length resampled).
- **Modifiers (5)**: `bevel`, `subdivide` ($4^L$ preflight budget, $1 \le L \le 3$), `twist`, `taper`, `shell` (exact plane-intersection inward offset).
- **Transforms & Assembly (7)**: `move`, `align_socket`, `rotate`, `scale`, `mirror`, `linear_array` ($\le 1{,}000$), `radial_array` ($\le 1{,}000$), `group`.
- **CSG Booleans (3)**: `union`, `difference`, `intersect` (native C++17 f64 BSP with T-junction edge stitching and half-edge manifold validator).
- **Mesh Delivery (2)**: `uv_unwrap` (`TEXCOORD_0`), `simplify` (LOD with error bound).

## 5. Interchange, Patching & Tooling Contracts
- **FormaIR (`.fir`)**: Canonical JSON DAG with `graph_hash`, parameters, sockets, and topological node order.
- **AI-Native Patching (`.formapatch.json`, `forma.patch/0.1`)**: SHA-256 `base_revision` lock with surgical CST span edits preserving comments and formatting.
- **Asset Bundle (`.formapack`, `forma.pack/0.2`)**: Deterministic archive containing source, `.fir`, `.glb`, and `omega.geometry.asset/0.1` manifest; verifier rejects path traversal (`E5022`), symlinks, and zip bombs.
- **STEP AP214 (`.step`)**: ISO-10303-21 `MANIFOLD_SOLID_BREP` in SI millimetres with independent `validate_step` structural & reference verification.
- **BOM & Interference (`forma.bom/0.5`, `forma.interference/0.5`)**: Per-part dimensions, volume, surface area, material-slot density, mass (g/kg), and pairwise AABB interference/clearance checks.
- **ArchLang Bridge (`omega.arch.component/0.3`)**: Shared parametric component instantiation contract exposing bounds, watertight status, sockets, and BIM class.
- **LSP (`forma lsp`)**: Zero-dependency JSON-RPC 2.0 stdio server paired with `editors/vscode/formalang-vscode-0.5.0.vsix`.
