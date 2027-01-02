# FormaLang v1.3.0

**AI-native declarative, typed, parametric 3D modelling language** — offline-first, CPU-first compiler, immutable FormaIR (`.fir`), hybrid CAD + SDF + RMF surface + rigged character engine, 42 built-in operations, `manifold3d` f64 CSG + C++17 BSP fallback + Rust `omega-geometry-rs` kernel crate, Open CASCADE (`OCP`) analytic B-Rep STEP AP214 & Khronos-validated glTF 2.0 (`.glb`) exporters, Dual-Quaternion Skinning (DQS) & joint rotation limits (`omega.kine.rig/1.1`), area-weighted multi-material BOM & exact tetrahedral inertia metrology, AI Agent SDK + 11-tool sandboxed MCP server, JSON-RPC 2.0 LSP + VS Code `.vsix` extension, and zero-CDN WebGL 3D FormaStudio v1.3.0.

See [`spec/FORMALANG_SPEC_v1.3.md`](spec/FORMALANG_SPEC_v1.3.md) (and [`spec/FORMALANG_SPEC_v1.0.md`](spec/FORMALANG_SPEC_v1.0.md)) for the language and interchange specification.

## Quickstart

```bash
# 1. Build the native C++17 Omega Geometry shared library
cd native/omega_geometry
g++ -O3 -std=c++17 -shared -fPIC omega_geometry.cpp -o libomega_geometry.so
cd ../..

# 2. Optional: install manifold3d (f64 CSG), cadquery-ocp (analytic B-Rep STEP), and trimesh (oracle)
pip install ".[all]"
# Override with FORMA_CSG_BACKEND=omega_bsp to force the built-in C++17 BSP fallback

# 3. Run the conformance & property suite (Manifold, Open CASCADE, and Trimesh oracles) + Rust crate tests
python3 -m unittest tests/test_conformance.py -v
cargo test --manifest-path rust/omega-geometry-rs/Cargo.toml

# 4. Generate hybrid SDF/surface/rigged domain assets (human, animal, bird, fish, armchair, coupe)
python3 -m formalang domain human --out build/human.glb --json
python3 -m formalang domain fish --out build/salmon.glb --json
python3 -m formalang validate build/salmon.glb --json

# 5. Export analytic OCCT STEP & GLB, inspect BOM, interference, metrology, and AI goal-seeking
python3 -m formalang check examples/modular_enclosure_assembly.forma --json
python3 -m formalang export examples/modular_enclosure_assembly.forma --format glb --out build/modular.glb
python3 -m formalang export examples/flange.forma --format step --prefer-occt --out build/flange.step
python3 -m formalang validate build/flange.step --json
python3 -m formalang bom examples/modular_enclosure_assembly.forma --format csv --out build/modular_bom.csv
python3 -m formalang check-interference examples/modular_enclosure_assembly.forma --json
python3 -m formalang metrology examples/modular_enclosure_assembly.forma --json
python3 -m formalang solve-param examples/modular_enclosure_assembly.forma --param base_h --metric mass_g --target 350 --min 15 --max 80 --json
python3 -m formalang agent-schema

# 6. Launch WebGL 3D FormaStudio v1.3.0, 11-tool MCP server, or LSP / VS Code extension
python3 -m formalang studio examples/table.forma --port 8765
python3 -m formalang studio --standalone-out build/forma_studio_v1_3.html
python3 -m formalang lsp
python3 -m formalang mcp
code --install-extension editors/vscode/formalang-vscode-1.3.0.vsix

# 7. Run reproducible performance and AI patch-token benchmarks
python3 benchmarks/run_benchmarks.py
python3 benchmarks/ai_benchmark.py
```

## Model Library (32 `.forma` Examples + 6 Parametric Domain Builders)

- **Core Examples (`examples/`)**: 13 parametric mechanical, architectural, and assembly models (`table.forma`, `modular_enclosure_assembly.forma`, `gearbox_subassembly.forma`, `precision_enclosure.forma`, etc.).
- **Standard Library (`stdlib/`)**: 5 reusable parametric modules (`fasteners.forma`, `gears.forma`, `brackets.forma`, `bearings.forma`, `extrusions.forma`).
- **Multi-Domain Gallery (`examples/gallery/`)**: 6 watertight models (`quadcopter_frame`, `spiral_staircase`, `heatsink_extrusion`, `bookshelf_unit`, `chess_rook`, `cnc_gantry_frame`).
- **Furniture Collection (`examples/furniture/`)**: 8 watertight multi-material models (`dining_table`, `dining_chair`, `standing_desk`, `lounge_armchair`, `coffee_table`, `bed_frame`, `wardrobe_cabinet`, `bar_stool`).
- **Domain Asset Builtins (`formalang/domains.py` & `.forma` DSL)**: `human_figure`, `quadruped_figure`, `bird_figure`, `fish_figure`, `armchair`, and `sports_coupe`.

## Engineering Drawings (ISO A3 SVG & AutoCAD R12 DXF)

```bash
python3 -m formalang drawing examples/furniture/dining_table.forma --format svg --out build/dining_table.svg
python3 -m formalang drawing examples/furniture/dining_table.forma --format dxf --out build/dining_table.dxf
```
