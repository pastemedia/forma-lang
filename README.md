# FormaLang v1.2.0

**AI-native declarative, typed, parametric 3D modelling language** — offline-first, CPU-first reference compiler, immutable FormaIR (`.fir`), native C++17 Omega Geometry CSG & topology kernel, 31 built-in geometry/curve/solid operations, ISO-10303-21 STEP AP214 & glTF 2.0 (`.glb`) exporters/validators, parametric BOM & interference checking, exact tetrahedral mass/inertia metrology & B-Rep/OCCT adapter, AI-native closed-loop Agent SDK + parameter goal-seeker, JSON-RPC 2.0 LSP server, VS Code `.vsix` extension, and 100% offline FormaStudio v1.0.0.

See [`spec/FORMALANG_SPEC_v1.0.md`](spec/FORMALANG_SPEC_v1.0.md) for the complete v1.0.0 specification.

## Quickstart

```bash
# 1. Build the native C++17 Omega Geometry shared library
cd native/omega_geometry
g++ -O3 -std=c++17 -shared -fPIC omega_geometry.cpp -o libomega_geometry.so
cd ../..

# 2. Optional: install official elalish/manifold CSG & narrowphase backend (f64 Mesh64)
pip install ".[manifold]"
# Override with FORMA_CSG_BACKEND=omega_bsp to force the built-in C++17 BSP fallback

# 3. Run the 96-test conformance & property suite (includes external trimesh oracle)
python3 -m unittest tests/test_conformance.py -v

# 4. Generate hybrid SDF/surface/rigged domain assets (human, animal, bird, fish, armchair, coupe)
python3 -m formalang domain fish --out build/salmon.glb --json

# 3. Export, validate, inspect BOM, interference, metrology, and AI goal-seeking
python3 -m formalang check examples/modular_enclosure_assembly.forma --json
python3 -m formalang export examples/modular_enclosure_assembly.forma --format glb --out build/modular.glb
python3 -m formalang export examples/modular_enclosure_assembly.forma --format step --out build/modular.step
python3 -m formalang validate build/modular.step --json
python3 -m formalang bom examples/modular_enclosure_assembly.forma --format csv --out build/modular_bom.csv
python3 -m formalang check-interference examples/modular_enclosure_assembly.forma --json
python3 -m formalang metrology examples/modular_enclosure_assembly.forma --json
python3 -m formalang solve-param examples/modular_enclosure_assembly.forma --param base_h --metric mass_g --target 350 --min 15 --max 80 --json
python3 -m formalang agent-schema

# 4. Launch FormaStudio v1.0.0 or LSP / VS Code extension
python3 -m formalang studio examples/table.forma --port 8765
python3 -m formalang studio --standalone-out build/forma_studio_v1_0.html
python3 -m formalang lsp
python3 -m formalang mcp
code --install-extension editors/vscode/formalang-vscode-1.2.0.vsix

# 5. Run reproducible benchmarks
python3 benchmarks/run_benchmarks.py
```

## Model Library (32 `.forma` Examples)

- **Core Examples (`examples/`)**: 13 parametric mechanical, architectural, and assembly models (`table.forma`, `modular_enclosure_assembly.forma`, `gearbox_subassembly.forma`, `precision_enclosure.forma`, etc.).
- **Standard Library (`stdlib/`)**: 5 reusable parametric modules (`fasteners.forma`, `gears.forma`, `brackets.forma`, `bearings.forma`, `extrusions.forma`).
- **Multi-Domain Gallery (`examples/gallery/`)**: 6 watertight models (`quadcopter_frame`, `spiral_staircase`, `heatsink_extrusion`, `bookshelf_unit`, `chess_rook`, `cnc_gantry_frame`).
- **Furniture Collection (`examples/furniture/`)**: 8 watertight multi-material models (`dining_table`, `dining_chair`, `standing_desk`, `lounge_armchair`, `coffee_table`, `bed_frame`, `wardrobe_cabinet`, `bar_stool`).

## Engineering Drawings (ISO A3 SVG & AutoCAD R12 DXF)

```bash
python3 -m formalang drawing examples/furniture/dining_table.forma --format svg --out build/dining_table.svg
python3 -m formalang drawing examples/furniture/dining_table.forma --format dxf --out build/dining_table.dxf
```
