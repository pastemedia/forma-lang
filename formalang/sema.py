"""Semantic analysis, safe imports, component instantiation, DAG cycle detection, and FIR v0.2 lowering."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .diagnostics import ResourceLimitError, SecurityIOError, SourceSpan, TypeAndSemaError
from .fir import FIR_SCHEMA_VERSION, FIRDocument, FIRNode, compute_semantic_hash, stable_node_id
from .syntax import (
    BinaryExpr,
    BoolExpr,
    CallExpr,
    Document,
    Expr,
    LetDecl,
    ListExpr,
    ModelDecl,
    NameExpr,
    NumberExpr,
    ParamDecl,
    QuantityExpr,
    RequireDecl,
    ShapeDecl,
    SlotDecl,
    SocketDecl,
    StringExpr,
    TupleExpr,
    UnaryExpr,
    parse_source,
)
from .types import (
    TypeKind,
    TypedValue,
    check_declared_type,
    ensure_finite,
    eval_binary,
    eval_unary,
    is_geometry_type,
    make_quantity,
)

SUPPORTED_VERSIONS = {"0.1", "0.1.0", "0.2", "0.2.0", "0.3", "0.3.0", "0.4", "0.4.0", "0.5", "0.5.0", "1.0", "1.0.0", "1.1", "1.1.0", "1.2", "1.2.0", "1.3", "1.3.0"}
MAX_ARRAY_COUNT = 1000


def _collect_refs(expr: Expr, out: Set[str]) -> None:
    if isinstance(expr, NameExpr):
        out.add(expr.parts[0])
    elif isinstance(expr, CallExpr):
        for a in expr.args:
            _collect_refs(a.expr, out)
    elif isinstance(expr, (TupleExpr, ListExpr)):
        for e in expr.elements:
            _collect_refs(e, out)
    elif isinstance(expr, UnaryExpr):
        _collect_refs(expr.operand, out)
    elif isinstance(expr, BinaryExpr):
        _collect_refs(expr.left, out)
        _collect_refs(expr.right, out)


def validate_import_path(import_path: str, project_root: Path, span: SourceSpan) -> Path:
    """Enforce Section 10 security: no traversal, absolute paths, symlinks, or remote URIs."""
    if "://" in import_path or import_path.startswith("/") or import_path.startswith("\\"):
        raise SecurityIOError("E5001", f"Import path '{import_path}' must be a local relative path", span=span)
    rel = Path(import_path)
    if ".." in rel.parts:
        raise SecurityIOError("E5002", f"Path traversal rejected in import '{import_path}'", span=span)
    if import_path.startswith("stdlib/"):
        stdlib_root = (Path(__file__).resolve().parent.parent / "stdlib").resolve()
        sub = Path(import_path[len("stdlib/"):])
        candidate = stdlib_root / sub
        if candidate.is_symlink():
            raise SecurityIOError("E5003", f"Symlink rejected in stdlib import '{import_path}'", span=span)
        resolved = candidate.resolve()
        try:
            resolved.relative_to(stdlib_root)
        except ValueError:
            raise SecurityIOError("E5004", f"Stdlib import '{import_path}' escapes stdlib root", span=span)
        if not resolved.is_file():
            raise SecurityIOError("E5005", f"Stdlib file not found: '{import_path}'", span=span)
        return resolved
    candidate = project_root / rel
    if candidate.is_symlink():
        raise SecurityIOError("E5003", f"Symlink rejected in import '{import_path}'", span=span)
    resolved = candidate.resolve()
    root_resolved = project_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        raise SecurityIOError("E5004", f"Import '{import_path}' escapes project root", span=span)
    if not resolved.is_file():
        raise SecurityIOError("E5005", f"Imported file not found: '{import_path}'", span=span)
    return resolved


# Domain asset builtins (formalang/domains.py) exposed as patchable FIR nodes:
#   op -> ([(param, "length"|"scalar"|"int", required)], result TypeKind name, error code)
DOMAIN_BUILTINS: Dict[str, Tuple[List[Tuple[str, str, bool]], str, str]] = {
    "human_figure": ([("height", "length", True), ("build", "scalar", False), ("resolution", "int", False)], "MESH", "E2151"),
    "quadruped_figure": ([("body_length", "length", True), ("hip_height", "length", True), ("resolution", "int", False)], "MESH", "E2152"),
    "bird_figure": ([("body_length", "length", True), ("wing_span", "length", True), ("feather_count", "int", False)], "MESH", "E2153"),
    "fish_figure": ([("length", "length", True), ("body_height", "length", True)], "MESH", "E2154"),
    "armchair": ([("width", "length", True), ("depth", "length", True), ("height", "length", True)], "GROUP", "E2155"),
    "sports_coupe": ([("length", "length", True), ("width", "length", True), ("height", "length", True)], "GROUP", "E2156"),
}


class SemanticCompiler:
    def __init__(self, max_nodes: int = 10000):
        self.max_nodes = max_nodes
        self._anon_counter = 0

    def compile_source(
        self,
        source: str,
        filename: str = "<input>",
        entry: Optional[str] = None,
        project_root: Optional[Path] = None,
        param_overrides: Optional[Dict[str, TypedValue]] = None,
    ) -> FIRDocument:
        doc = parse_source(source, filename=filename)
        return self.compile_document(
            doc,
            source=source,
            filename=filename,
            entry=entry,
            project_root=project_root,
            param_overrides=param_overrides,
        )

    def compile_document(
        self,
        doc: Document,
        source: str,
        filename: str = "<input>",
        entry: Optional[str] = None,
        project_root: Optional[Path] = None,
        param_overrides: Optional[Dict[str, TypedValue]] = None,
    ) -> FIRDocument:
        if doc.version not in SUPPORTED_VERSIONS:
            raise TypeAndSemaError(
                "E2000",
                f"Unsupported @version '{doc.version}'. Supported: {', '.join(sorted(SUPPORTED_VERSIONS))}",
                span=doc.span,
            )

        root = project_root or (Path(filename).parent if filename != "<input>" else Path.cwd())
        imported_modules: Dict[str, Tuple[Document, str, Path]] = {}
        for imp in doc.imports:
            if imp.alias in imported_modules:
                raise TypeAndSemaError("E2004", f"Duplicate import alias '{imp.alias}'", span=imp.span)
            imp_path = validate_import_path(imp.path, root, imp.span)
            imp_src = imp_path.read_text(encoding="utf-8")
            imp_doc = parse_source(imp_src, filename=str(imp_path))
            imported_modules[imp.alias] = (imp_doc, imp_src, imp_path)

        if not doc.models:
            raise TypeAndSemaError("E2005", "Document contains no model declarations", span=doc.span)

        model_map: Dict[str, ModelDecl] = {}
        for m in doc.models:
            if m.name in model_map:
                raise TypeAndSemaError("E2006", f"Duplicate model declaration '{m.name}'", span=m.span)
            model_map[m.name] = m

        if entry is not None:
            if entry not in model_map:
                raise TypeAndSemaError(
                    "E2007",
                    f"Entry model '{entry}' not found. Available: {', '.join(model_map.keys())}",
                    span=doc.span,
                )
            model = model_map[entry]
        else:
            if len(model_map) > 1:
                raise TypeAndSemaError(
                    "E2008",
                    f"Multiple models declared ({', '.join(model_map.keys())}); specify --entry <model_name>",
                    span=doc.span,
                )
            model = doc.models[0]

        return self._compile_model(
            model=model,
            source_version=doc.version,
            source=source,
            filename=filename,
            project_root=root,
            local_models=model_map,
            imported_modules=imported_modules,
            param_overrides=param_overrides or {},
        )

    def _compile_model(
        self,
        model: ModelDecl,
        source_version: str,
        source: str,
        filename: str,
        project_root: Path,
        local_models: Dict[str, ModelDecl],
        imported_modules: Dict[str, Tuple[Document, str, Path]],
        param_overrides: Dict[str, TypedValue],
        id_prefix: str = "",
        call_depth: int = 0,
    ) -> FIRDocument:
        if call_depth > 8:
            raise TypeAndSemaError("E2048", "Maximum component instantiation depth (8) exceeded", span=model.span)
        self._anon_counter = 0

        decls: Dict[str, Any] = {}
        decl_order: List[str] = []
        requires: List[RequireDecl] = []
        slots: List[SlotDecl] = []
        socket_decls: List[SocketDecl] = []

        for st in model.stmts:
            if isinstance(st, (ParamDecl, LetDecl, ShapeDecl)):
                if st.name in decls:
                    raise TypeAndSemaError(
                        "E2040", f"Duplicate declaration '{st.name}' in model '{model.name}'", span=st.span
                    )
                decls[st.name] = st
                decl_order.append(st.name)
            elif isinstance(st, RequireDecl):
                requires.append(st)
            elif isinstance(st, SlotDecl):
                slots.append(st)
            elif isinstance(st, SocketDecl):
                socket_decls.append(st)

        deps: Dict[str, Set[str]] = {}
        for name in decl_order:
            st = decls[name]
            refs: Set[str] = set()
            _collect_refs(st.default_expr if isinstance(st, ParamDecl) else st.expr, refs)
            deps[name] = {r for r in refs if r in decls}

        topo: List[str] = []
        state: Dict[str, int] = {}

        def dfs(n: str, stack: List[str]) -> None:
            sc = state.get(n, 0)
            if sc == 1:
                cycle = " -> ".join(stack[stack.index(n) :] + [n])
                raise TypeAndSemaError(
                    "E2041",
                    f"Dependency cycle detected: {cycle}",
                    span=decls[n].span,
                    repair_hint="Break the circular reference so every declaration forms an acyclic DAG.",
                )
            if sc == 2:
                return
            state[n] = 1
            stack.append(n)
            for dep in sorted(deps[n]):
                dfs(dep, stack)
            stack.pop()
            state[n] = 2
            topo.append(n)

        for name in decl_order:
            dfs(name, [])

        slot_by_name: Dict[str, str] = {}
        for sl in slots:
            if sl.target not in decls or not isinstance(decls[sl.target], ShapeDecl):
                raise TypeAndSemaError("E2042", f"Slot target '{sl.target}' must be a declared shape", span=sl.span)
            slot_by_name[sl.target] = sl.slot_name

        env: Dict[str, TypedValue] = {}
        params_meta: Dict[str, Dict[str, Any]] = {}
        fir_nodes: List[FIRNode] = []
        node_hashes: Dict[str, str] = {}
        node_slots: Dict[str, Dict[str, str]] = {}

        def next_anon_name(prefix: str) -> str:
            self._anon_counter += 1
            return f"__anon_{prefix}_{self._anon_counter}"

        def add_fir_node(
            name: str,
            op: str,
            operand_ids: List[str],
            typed_params: Dict[str, Any],
            representation: str,
            span: SourceSpan,
            inherited_slots: Dict[str, str],
        ) -> Tuple[str, TypedValue]:
            if len(fir_nodes) >= self.max_nodes:
                raise ResourceLimitError("E6001", f"Model exceeded maximum FIR node budget ({self.max_nodes})", operation=op)
            scoped_name = f"{id_prefix}{name}"
            sid = stable_node_id(model.name, scoped_name)
            merged_slots = dict(inherited_slots)
            if name in slot_by_name:
                merged_slots["default"] = slot_by_name[name]
            node = FIRNode(
                name=scoped_name,
                stable_id=sid,
                operation_kind=op,
                operand_ids=operand_ids,
                typed_parameters=typed_params,
                representation=representation,
                slot_bindings=merged_slots,
                source_span=span.to_dict(),
                provenance={"model": model.name, "decl": scoped_name},
            )
            node.finalize_hash(node_hashes)
            fir_nodes.append(node)
            node_hashes[sid] = node.semantic_hash
            node_slots[sid] = merged_slots
            return sid, TypedValue(TypeKind(representation), sid)

        def eval_expr(expr: Expr, target_name: Optional[str] = None) -> TypedValue:
            if isinstance(expr, QuantityExpr):
                return make_quantity(expr.number, expr.unit, span=expr.span)
            if isinstance(expr, NumberExpr):
                if expr.is_int:
                    return TypedValue(TypeKind.INT, int(expr.value))
                return TypedValue(TypeKind.SCALAR, ensure_finite(float(expr.value), span=expr.span))
            if isinstance(expr, StringExpr):
                return TypedValue(TypeKind.STRING, expr.value)
            if isinstance(expr, BoolExpr):
                return TypedValue(TypeKind.BOOL, expr.value)
            if isinstance(expr, NameExpr):
                if len(expr.parts) > 1:
                    raise TypeAndSemaError("E2043", f"Qualified reference '{expr.full_name}' is only valid in template calls", span=expr.span)
                nm = expr.parts[0]
                if nm not in env:
                    raise TypeAndSemaError("E2044", f"Undefined identifier '{nm}'", span=expr.span)
                return env[nm]
            if isinstance(expr, UnaryExpr):
                return eval_unary(expr.op, eval_expr(expr.operand), span=expr.span)
            if isinstance(expr, BinaryExpr):
                return eval_binary(expr.op, eval_expr(expr.left), eval_expr(expr.right), span=expr.span)
            if isinstance(expr, TupleExpr):
                elems = tuple(eval_expr(e) for e in expr.elements)
                if len(elems) == 2:
                    if all(e.kind == TypeKind.LENGTH for e in elems) or all(e.kind in (TypeKind.SCALAR, TypeKind.INT) for e in elems):
                        return TypedValue(TypeKind.VEC2, elems)
                    raise TypeAndSemaError("E2045", "2-tuple must have homogeneous length or scalar elements", span=expr.span)
                if len(elems) == 3:
                    if all(e.kind == TypeKind.LENGTH for e in elems) or all(e.kind in (TypeKind.SCALAR, TypeKind.INT) for e in elems):
                        return TypedValue(TypeKind.VEC3, elems)
                    raise TypeAndSemaError("E2046", "3-tuple must have homogeneous length or scalar elements", span=expr.span)
                raise TypeAndSemaError("E2047", f"Unsupported tuple arity {len(elems)} (expected 2 or 3)", span=expr.span)
            if isinstance(expr, ListExpr):
                return TypedValue(TypeKind.LIST, [eval_expr(e) for e in expr.elements])
            if isinstance(expr, CallExpr):
                return eval_call(expr, target_name=target_name)
            raise TypeAndSemaError("E2049", f"Unsupported expression node {type(expr).__name__}", span=expr.span)

        def _require_length(val: TypedValue, arg_name: str, op: str, span: SourceSpan, positive: bool = False) -> float:
            if val.kind != TypeKind.LENGTH:
                raise TypeAndSemaError("E2050", f"{op}() argument '{arg_name}' requires length, got {val.kind.value}", span=span, operation=op)
            v = val.as_float(span)
            if positive and v <= 0.0:
                raise TypeAndSemaError("E2051", f"{op}() argument '{arg_name}' must be > 0, got {v}m", span=span, operation=op)
            return v

        def _require_vec3_length(val: TypedValue, arg_name: str, op: str, span: SourceSpan) -> List[float]:
            if val.kind != TypeKind.VEC3 or not all(c.kind == TypeKind.LENGTH for c in val.value):
                raise TypeAndSemaError("E2052", f"{op}() argument '{arg_name}' requires vec3 of length, got {val.kind.value}", span=span, operation=op)
            return [c.as_float(span) for c in val.value]

        def _require_vec3_scalar(val: TypedValue, arg_name: str, op: str, span: SourceSpan) -> List[float]:
            if val.kind != TypeKind.VEC3 or not all(c.kind in (TypeKind.SCALAR, TypeKind.INT) for c in val.value):
                raise TypeAndSemaError("E2053", f"{op}() argument '{arg_name}' requires vec3 of scalar, got {val.kind.value}", span=span, operation=op)
            return [c.as_float(span) for c in val.value]

        def _instantiate_model(
            target_model: ModelDecl,
            target_doc_version: str,
            target_source: str,
            target_file: str,
            target_root: Path,
            target_local_models: Dict[str, ModelDecl],
            call: CallExpr,
            node_name: str,
        ) -> TypedValue:
            # Resolve positional and named overrides against target_model's param declarations
            param_decls = [s for s in target_model.stmts if isinstance(s, ParamDecl)]
            overrides: Dict[str, TypedValue] = {}
            for idx, arg in enumerate(call.args):
                val = eval_expr(arg.expr)
                if arg.name is not None:
                    if not any(pd.name == arg.name for pd in param_decls):
                        raise TypeAndSemaError(
                            "E2097", f"Template '{target_model.name}' has no parameter '{arg.name}'", span=arg.span
                        )
                    overrides[arg.name] = val
                else:
                    if idx >= len(param_decls):
                        raise TypeAndSemaError(
                            "E2098", f"Too many positional arguments for template '{target_model.name}'", span=arg.span
                        )
                    overrides[param_decls[idx].name] = val

            sub_compiler = SemanticCompiler(max_nodes=self.max_nodes)
            sub_fir = sub_compiler._compile_model(
                model=target_model,
                source_version=target_doc_version,
                source=target_source,
                filename=target_file,
                project_root=target_root,
                local_models=target_local_models,
                imported_modules={},
                param_overrides=overrides,
                id_prefix=f"{id_prefix}{node_name}::",
                call_depth=call_depth + 1,
            )
            # Inline subgraph nodes into parent FIR
            for n in sub_fir.nodes:
                if len(fir_nodes) >= self.max_nodes:
                    raise ResourceLimitError("E6001", f"Model exceeded maximum FIR node budget ({self.max_nodes})")
                if node_name in slot_by_name and "default" not in n.slot_bindings:
                    n.slot_bindings["default"] = slot_by_name[node_name]
                fir_nodes.append(n)
                node_hashes[n.stable_id] = n.semantic_hash
                node_slots[n.stable_id] = dict(n.slot_bindings)

            out_node = sub_fir.node_map()[sub_fir.output_node_id]
            return TypedValue(TypeKind(out_node.representation), sub_fir.output_node_id)

        def eval_call(call: CallExpr, target_name: Optional[str] = None) -> TypedValue:
            parts = call.callee.parts
            node_name = target_name or next_anon_name(parts[-1])

            # v0.2 Component instantiation: imported_alias.model_name(...)
            if len(parts) == 2 and parts[0] in imported_modules:
                imp_doc, imp_src, imp_path = imported_modules[parts[0]]
                imp_models = {m.name: m for m in imp_doc.models}
                if parts[1] not in imp_models:
                    raise TypeAndSemaError(
                        "E2099", f"Model '{parts[1]}' not found in imported module '{parts[0]}'", span=call.span
                    )
                return _instantiate_model(
                    imp_models[parts[1]],
                    imp_doc.version,
                    imp_src,
                    str(imp_path),
                    imp_path.parent,
                    imp_models,
                    call,
                    node_name,
                )

            # Local model instantiation within same file
            if len(parts) == 1 and parts[0] in local_models and parts[0] != model.name:
                return _instantiate_model(
                    local_models[parts[0]],
                    source_version,
                    source,
                    filename,
                    project_root,
                    local_models,
                    call,
                    node_name,
                )

            op = call.callee.full_name
            # Built-in calls: evaluate positional/named args
            args = [eval_expr(a.expr) for a in call.args]

            if op == "box":
                if len(args) != 3:
                    raise TypeAndSemaError("E2060", "box(x, y, z) expects 3 arguments", span=call.span, operation=op)
                x = _require_length(args[0], "x", op, call.span, positive=True)
                y = _require_length(args[1], "y", op, call.span, positive=True)
                z = _require_length(args[2], "z", op, call.span, positive=True)
                _, tv = add_fir_node(node_name, "box", [], {"x": x, "y": y, "z": z}, TypeKind.MESH_SOLID.value, call.span, {})
                return tv

            if op == "sphere":
                if len(args) != 3:
                    raise TypeAndSemaError("E2061", "sphere(r, segments, rings) expects 3 arguments", span=call.span, operation=op)
                r = _require_length(args[0], "r", op, call.span, positive=True)
                segs, rings = args[1].as_int(call.span), args[2].as_int(call.span)
                if segs < 3 or rings < 2:
                    raise TypeAndSemaError("E2062", "sphere requires segments >= 3 and rings >= 2", span=call.span, operation=op)
                _, tv = add_fir_node(node_name, "sphere", [], {"r": r, "segments": segs, "rings": rings}, TypeKind.MESH_SOLID.value, call.span, {})
                return tv

            if op == "cylinder":
                if len(args) != 3:
                    raise TypeAndSemaError("E2063", "cylinder(r, h, segments) expects 3 arguments", span=call.span, operation=op)
                r = _require_length(args[0], "r", op, call.span, positive=True)
                h = _require_length(args[1], "h", op, call.span, positive=True)
                segs = args[2].as_int(call.span)
                if segs < 3:
                    raise TypeAndSemaError("E2064", "cylinder requires segments >= 3", span=call.span, operation=op)
                _, tv = add_fir_node(node_name, "cylinder", [], {"r": r, "h": h, "segments": segs}, TypeKind.MESH_SOLID.value, call.span, {})
                return tv

            if op == "polygon":
                if len(args) != 1 or args[0].kind != TypeKind.LIST:
                    raise TypeAndSemaError("E2065", "polygon(points) expects a list of 2D length tuples", span=call.span, operation=op)
                pts: List[List[float]] = []
                for idx, item in enumerate(args[0].value):
                    if item.kind != TypeKind.VEC2 or not all(c.kind == TypeKind.LENGTH for c in item.value):
                        raise TypeAndSemaError("E2066", f"polygon point {idx} must be a 2D length tuple", span=call.span, operation=op)
                    pts.append([item.value[0].as_float(call.span), item.value[1].as_float(call.span)])
                if len(pts) < 3:
                    raise TypeAndSemaError("E2067", "polygon requires at least 3 points", span=call.span, operation=op)
                _, tv = add_fir_node(node_name, "polygon", [], {"points": pts}, TypeKind.PROFILE2D.value, call.span, {})
                return tv

            if op == "rounded_rect":
                if len(args) not in (3, 4):
                    raise TypeAndSemaError("E2140", "rounded_rect(w, d, radius[, segments]) expects 3 or 4 arguments", span=call.span, operation=op)
                w = _require_length(args[0], "w", op, call.span, positive=True)
                d = _require_length(args[1], "d", op, call.span, positive=True)
                r = _require_length(args[2], "radius", op, call.span, positive=False)
                segs = args[3].as_int(call.span) if len(args) == 4 else 8
                _, tv = add_fir_node(node_name, "rounded_rect", [], {"w": w, "d": d, "radius": r, "segments": segs}, TypeKind.PROFILE2D.value, call.span, {})
                return tv

            if op == "bezier_profile":
                if len(args) not in (1, 2) or args[0].kind != TypeKind.LIST:
                    raise TypeAndSemaError("E2141", "bezier_profile(points[, segments]) expects (List<Vec2>[, int])", span=call.span, operation=op)
                pts_b: List[List[float]] = []
                for idx, item in enumerate(args[0].value):
                    if item.kind != TypeKind.VEC2 or not all(c.kind == TypeKind.LENGTH for c in item.value):
                        raise TypeAndSemaError("E2142", f"bezier_profile point {idx} must be a 2D length tuple", span=call.span, operation=op)
                    pts_b.append([item.value[0].as_float(call.span), item.value[1].as_float(call.span)])
                segs = args[1].as_int(call.span) if len(args) == 2 else 12
                _, tv = add_fir_node(node_name, "bezier_profile", [], {"points": pts_b, "segments": segs}, TypeKind.PROFILE2D.value, call.span, {})
                return tv

            if op == "fillet_profile":
                if len(args) not in (2, 3) or args[0].kind != TypeKind.PROFILE2D:
                    raise TypeAndSemaError("E2143", "fillet_profile(profile, radius[, segments]) expects (Profile2D, length[, int])", span=call.span, operation=op)
                r = _require_length(args[1], "radius", op, call.span, positive=True)
                segs = args[2].as_int(call.span) if len(args) == 3 else 6
                _, tv = add_fir_node(node_name, "fillet_profile", [args[0].value], {"radius": r, "segments": segs}, TypeKind.PROFILE2D.value, call.span, {})
                return tv

            if op == "shell":
                if len(args) != 2 or args[0].kind != TypeKind.MESH_SOLID:
                    raise TypeAndSemaError("E2144", "shell(solid, thickness) expects (MeshSolid, length)", span=call.span, operation=op)
                t = _require_length(args[1], "thickness", op, call.span, positive=True)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(node_name, "shell", [args[0].value], {"thickness": t}, TypeKind.MESH_SOLID.value, call.span, inherited)
                return tv

            if op == "svg_profile":
                if len(args) not in (1, 2) or args[0].kind != TypeKind.STRING:
                    raise TypeAndSemaError("E2110", "svg_profile(path[, scale]) expects SVG path string and optional length/unit scale", span=call.span, operation=op)
                svg_p = validate_import_path(args[0].value, project_root, call.span)
                scale_m = _require_length(args[1], "scale", op, call.span, positive=True) if len(args) == 2 else 1e-3
                _, tv = add_fir_node(
                    node_name, "svg_profile", [], {"path": str(svg_p), "scale_m": scale_m}, TypeKind.PROFILE2D.value, call.span, {}
                )
                return tv

            if op == "extrude":
                if len(args) != 2 or args[0].kind != TypeKind.PROFILE2D:
                    raise TypeAndSemaError("E2068", "extrude(profile, h) expects (Profile2D, length)", span=call.span, operation=op)
                h = _require_length(args[1], "h", op, call.span, positive=True)
                _, tv = add_fir_node(node_name, "extrude", [args[0].value], {"h": h}, TypeKind.MESH_SOLID.value, call.span, {})
                return tv

            if op == "revolve":
                if len(args) != 3 or args[0].kind != TypeKind.PROFILE2D:
                    raise TypeAndSemaError("E2111", "revolve(profile, angle, segments) expects (Profile2D, angle, int)", span=call.span, operation=op)
                if args[1].kind != TypeKind.ANGLE:
                    raise TypeAndSemaError("E2112", f"revolve() angle requires angle type, got {args[1].kind.value}", span=call.span, operation=op)
                ang = args[1].as_float(call.span)
                segs = args[2].as_int(call.span)
                _, tv = add_fir_node(
                    node_name, "revolve", [args[0].value], {"angle_rad": ang, "segments": segs}, TypeKind.MESH_SOLID.value, call.span, {}
                )
                return tv

            if op == "sweep":
                if len(args) != 2 or args[0].kind != TypeKind.PROFILE2D or args[1].kind != TypeKind.LIST:
                    raise TypeAndSemaError("E2113", "sweep(profile, path) expects (Profile2D, List<Vec3>)", span=call.span, operation=op)
                path_pts = [_require_vec3_length(pt, f"path[{i}]", op, call.span) for i, pt in enumerate(args[1].value)]
                _, tv = add_fir_node(
                    node_name, "sweep", [args[0].value], {"path": path_pts}, TypeKind.MESH_SOLID.value, call.span, {}
                )
                return tv

            if op == "loft":
                if len(args) != 2 or args[0].kind != TypeKind.LIST or args[1].kind != TypeKind.LIST:
                    raise TypeAndSemaError("E2114", "loft(profiles, heights) expects (List<Profile2D>, List<length>)", span=call.span, operation=op)
                prof_ids = []
                for idx, item in enumerate(args[0].value):
                    if item.kind != TypeKind.PROFILE2D:
                        raise TypeAndSemaError("E2115", f"loft profile {idx} must be Profile2D", span=call.span, operation=op)
                    prof_ids.append(item.value)
                heights = [_require_length(h, f"heights[{i}]", op, call.span) for i, h in enumerate(args[1].value)]
                _, tv = add_fir_node(node_name, "loft", prof_ids, {"heights": heights}, TypeKind.MESH_SOLID.value, call.span, {})
                return tv

            if op == "subdivide":
                if len(args) != 2 or args[0].kind != TypeKind.MESH_SOLID:
                    raise TypeAndSemaError("E2130", "subdivide(solid, levels) expects (MeshSolid, int)", span=call.span, operation=op)
                levels = args[1].as_int(call.span)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "subdivide", [args[0].value], {"levels": levels}, TypeKind.MESH_SOLID.value, call.span, inherited
                )
                return tv

            if op == "twist":
                if len(args) != 2 or args[0].kind != TypeKind.MESH_SOLID or args[1].kind != TypeKind.ANGLE:
                    raise TypeAndSemaError("E2131", "twist(solid, total_angle) expects (MeshSolid, angle)", span=call.span, operation=op)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "twist", [args[0].value], {"angle_rad": args[1].as_float(call.span)}, TypeKind.MESH_SOLID.value, call.span, inherited
                )
                return tv

            if op == "taper":
                if len(args) != 2 or args[0].kind != TypeKind.MESH_SOLID or args[1].kind not in (TypeKind.SCALAR, TypeKind.INT):
                    raise TypeAndSemaError("E2132", "taper(solid, top_scale) expects (MeshSolid, scalar)", span=call.span, operation=op)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "taper", [args[0].value], {"top_scale": args[1].as_float(call.span)}, TypeKind.MESH_SOLID.value, call.span, inherited
                )
                return tv

            if op == "bevel":
                if len(args) not in (2, 3) or args[0].kind != TypeKind.MESH_SOLID:
                    raise TypeAndSemaError("E2116", "bevel(solid, width[, segments]) expects (MeshSolid, length[, int])", span=call.span, operation=op)
                w = _require_length(args[1], "width", op, call.span, positive=True)
                segs = args[2].as_int(call.span) if len(args) == 3 else 1
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "bevel", [args[0].value], {"width": w, "segments": segs}, TypeKind.MESH_SOLID.value, call.span, inherited
                )
                return tv

            if op == "uv_unwrap":
                if len(args) not in (1, 2) or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2117", "uv_unwrap(shape[, scale]) expects (shape[, length])", span=call.span, operation=op)
                scale_m = _require_length(args[1], "scale", op, call.span, positive=True) if len(args) == 2 else 1.0
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "uv_unwrap", [args[0].value], {"scale_m": scale_m}, args[0].kind.value, call.span, inherited
                )
                return tv

            if op == "simplify":
                if len(args) != 2 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH):
                    raise TypeAndSemaError("E2118", "simplify(mesh, ratio) expects (MeshSolid|Mesh, scalar)", span=call.span, operation=op)
                ratio = args[1].as_float(call.span)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "simplify", [args[0].value], {"target_ratio": ratio}, TypeKind.MESH.value, call.span, inherited
                )
                return tv

            if op == "grain_uv":
                if len(args) not in (1, 2) or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2140", "grain_uv(shape[, tile_size]) expects (shape[, length])", span=call.span, operation=op)
                tile_m = _require_length(args[1], "tile_size", op, call.span, positive=True) if len(args) == 2 else 0.5
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "grain_uv", [args[0].value], {"tile_size_m": tile_m}, args[0].kind.value, call.span, inherited
                )
                return tv

            if op == "airfoil_wing":
                if len(args) != 5:
                    raise TypeAndSemaError(
                        "E2141", "airfoil_wing(span, root_chord, tip_chord, sweep_back, dihedral) expects 5 lengths", span=call.span, operation=op
                    )
                span_m = _require_length(args[0], "span", op, call.span, positive=True)
                rc = _require_length(args[1], "root_chord", op, call.span, positive=True)
                tc = _require_length(args[2], "tip_chord", op, call.span, positive=True)
                sw = _require_length(args[3], "sweep_back", op, call.span, positive=False)
                di = _require_length(args[4], "dihedral", op, call.span, positive=False)
                _, tv = add_fir_node(
                    node_name,
                    "airfoil_wing",
                    [],
                    {"span": span_m, "root_chord": rc, "tip_chord": tc, "sweep_back": sw, "dihedral": di},
                    TypeKind.MESH_SOLID.value,
                    call.span,
                    {},
                )
                return tv

            if op == "feather_blade":
                if len(args) != 4:
                    raise TypeAndSemaError(
                        "E2142", "feather_blade(length, width, thickness, camber) expects 4 lengths", span=call.span, operation=op
                    )
                ln = _require_length(args[0], "length", op, call.span, positive=True)
                wd = _require_length(args[1], "width", op, call.span, positive=True)
                th = _require_length(args[2], "thickness", op, call.span, positive=True)
                cb = _require_length(args[3], "camber", op, call.span, positive=False)
                _, tv = add_fir_node(
                    node_name,
                    "feather_blade",
                    [],
                    {"length": ln, "width": wd, "thickness": th, "camber": cb},
                    TypeKind.MESH_SOLID.value,
                    call.span,
                    {},
                )
                return tv

            if op == "fusiform":
                if len(args) != 4:
                    raise TypeAndSemaError(
                        "E2143", "fusiform(length, max_width, max_height, stations) expects (length, length, length, int)", span=call.span, operation=op
                    )
                ln = _require_length(args[0], "length", op, call.span, positive=True)
                mw = _require_length(args[1], "max_width", op, call.span, positive=True)
                mh = _require_length(args[2], "max_height", op, call.span, positive=True)
                st = args[3].as_int(call.span)
                if st < 4:
                    raise TypeAndSemaError("E2143", "fusiform requires stations >= 4", span=call.span, operation=op)
                _, tv = add_fir_node(
                    node_name,
                    "fusiform",
                    [],
                    {"length": ln, "max_width": mw, "max_height": mh, "stations": min(st, 64)},
                    TypeKind.MESH_SOLID.value,
                    call.span,
                    {},
                )
                return tv

            if op == "fin_blade":
                if len(args) != 4:
                    raise TypeAndSemaError(
                        "E2144", "fin_blade(base_length, height, thickness, sweep) expects 4 lengths", span=call.span, operation=op
                    )
                bl = _require_length(args[0], "base_length", op, call.span, positive=True)
                ht = _require_length(args[1], "height", op, call.span, positive=True)
                th = _require_length(args[2], "thickness", op, call.span, positive=True)
                sw = _require_length(args[3], "sweep", op, call.span, positive=False)
                _, tv = add_fir_node(
                    node_name,
                    "fin_blade",
                    [],
                    {"base_length": bl, "height": ht, "thickness": th, "sweep": sw},
                    TypeKind.MESH_SOLID.value,
                    call.span,
                    {},
                )
                return tv

            if op in DOMAIN_BUILTINS:
                spec_params, kind_name, code = DOMAIN_BUILTINS[op]
                n_req = sum(1 for _, _, req in spec_params if req)
                if not (n_req <= len(args) <= len(spec_params)):
                    sig = ", ".join(f"{pn}: {pk}" + ("" if req else "?") for pn, pk, req in spec_params)
                    raise TypeAndSemaError(code, f"{op}({sig}) got {len(args)} argument(s)", span=call.span, operation=op)
                dparams: Dict[str, Any] = {}
                for (pn, pk, _req), av in zip(spec_params, args):
                    if pk == "length":
                        dparams[pn] = _require_length(av, pn, op, call.span, positive=True)
                    elif pk == "int":
                        iv = av.as_int(call.span)
                        if iv < 1:
                            raise TypeAndSemaError(code, f"{op}() {pn} must be >= 1", span=call.span, operation=op)
                        dparams[pn] = iv
                    else:
                        fv = av.as_float(call.span)
                        if not (math.isfinite(fv) and fv > 0.0):
                            raise TypeAndSemaError(code, f"{op}() {pn} must be a positive finite scalar", span=call.span, operation=op)
                        dparams[pn] = fv
                _, tv = add_fir_node(node_name, op, [], dparams, getattr(TypeKind, kind_name).value, call.span, {})
                return tv

            if op == "heightfield":
                if len(args) != 6:
                    raise TypeAndSemaError(
                        "E2119", "heightfield(width, depth, max_height, rows, cols, seed) expects 6 arguments", span=call.span, operation=op
                    )
                w = _require_length(args[0], "width", op, call.span, positive=True)
                d = _require_length(args[1], "depth", op, call.span, positive=True)
                mh = _require_length(args[2], "max_height", op, call.span, positive=True)
                rows, cols, seed = args[3].as_int(call.span), args[4].as_int(call.span), args[5].as_int(call.span)
                _, tv = add_fir_node(
                    node_name,
                    "heightfield",
                    [],
                    {"width": w, "depth": d, "max_height": mh, "rows": rows, "cols": cols, "seed": seed},
                    TypeKind.MESH_SOLID.value,
                    call.span,
                    {},
                )
                return tv

            if op == "align_socket":
                if len(args) != 3 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError(
                        "E2150",
                        "align_socket(shape, from_pt, to_pt) expects (shape, Vec3<length>, Vec3<length>)",
                        span=call.span,
                        operation=op,
                    )
                frm = _require_vec3_length(args[1], "from_pt", op, call.span)
                to = _require_vec3_length(args[2], "to_pt", op, call.span)
                delta = [to[0] - frm[0], to[1] - frm[1], to[2] - frm[2]]
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name,
                    "move",
                    [args[0].value],
                    {"delta": delta},
                    args[0].kind.value,
                    call.span,
                    inherited,
                )
                return tv

            if op == "move":
                if len(args) != 2 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2070", "move(shape, delta) expects (shape, vec3<length>)", span=call.span, operation=op)
                delta = _require_vec3_length(args[1], "delta", op, call.span)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(node_name, "move", [args[0].value], {"delta": delta}, args[0].kind.value, call.span, inherited)
                return tv

            if op == "rotate":
                if len(args) != 3 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2072", "rotate(shape, axis, angle) expects (shape, vec3<scalar>, angle)", span=call.span, operation=op)
                axis = _require_vec3_scalar(args[1], "axis", op, call.span)
                norm = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
                if norm < 1e-12:
                    raise TypeAndSemaError("E2074", "rotate() axis vector cannot be zero", span=call.span, operation=op)
                axis = [a / norm for a in axis]
                if args[2].kind != TypeKind.ANGLE:
                    raise TypeAndSemaError("E2075", f"rotate() angle requires angle type, got {args[2].kind.value}", span=call.span, operation=op)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "rotate", [args[0].value], {"axis": axis, "angle_rad": args[2].as_float(call.span)}, args[0].kind.value, call.span, inherited
                )
                return tv

            if op == "scale":
                if len(args) != 2 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2076", "scale(shape, factor) expects (shape, scalar|vec3)", span=call.span, operation=op)
                if args[1].kind in (TypeKind.SCALAR, TypeKind.INT):
                    s = args[1].as_float(call.span)
                    factors = [s, s, s]
                elif args[1].kind == TypeKind.VEC3:
                    factors = _require_vec3_scalar(args[1], "factor", op, call.span)
                else:
                    raise TypeAndSemaError("E2078", "scale() factor must be scalar or vec3 of scalars", span=call.span, operation=op)
                if any(abs(f) < 1e-12 for f in factors):
                    raise TypeAndSemaError("E2079", "scale() factor cannot be zero", span=call.span, operation=op)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(node_name, "scale", [args[0].value], {"factors": factors}, args[0].kind.value, call.span, inherited)
                return tv

            if op == "mirror":
                if len(args) != 2 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2120", "mirror(shape, plane_normal) expects (shape, vec3<scalar>)", span=call.span, operation=op)
                normal = _require_vec3_scalar(args[1], "plane_normal", op, call.span)
                norm = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
                if norm < 1e-12:
                    raise TypeAndSemaError("E2121", "mirror() plane normal cannot be zero", span=call.span, operation=op)
                normal = [a / norm for a in normal]
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(node_name, "mirror", [args[0].value], {"normal": normal}, args[0].kind.value, call.span, inherited)
                return tv

            if op == "linear_array":
                if len(args) != 3 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2122", "linear_array(shape, count, step) expects (shape, int, vec3<length>)", span=call.span, operation=op)
                count = args[1].as_int(call.span)
                if not (1 <= count <= MAX_ARRAY_COUNT):
                    raise ResourceLimitError("E6006", f"linear_array count ({count}) must be in [1, {MAX_ARRAY_COUNT}]", operation=op)
                step = _require_vec3_length(args[2], "step", op, call.span)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name, "linear_array", [args[0].value], {"count": count, "step": step}, TypeKind.GROUP.value, call.span, inherited
                )
                return tv

            if op == "radial_array":
                if len(args) != 4 or args[0].kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                    raise TypeAndSemaError("E2123", "radial_array(shape, count, axis, total_angle) expects 4 arguments", span=call.span, operation=op)
                count = args[1].as_int(call.span)
                if not (1 <= count <= MAX_ARRAY_COUNT):
                    raise ResourceLimitError("E6007", f"radial_array count ({count}) must be in [1, {MAX_ARRAY_COUNT}]", operation=op)
                axis = _require_vec3_scalar(args[2], "axis", op, call.span)
                norm = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
                if norm < 1e-12:
                    raise TypeAndSemaError("E2124", "radial_array() axis cannot be zero", span=call.span, operation=op)
                axis = [a / norm for a in axis]
                if args[3].kind != TypeKind.ANGLE:
                    raise TypeAndSemaError("E2125", "radial_array() total_angle must be an angle", span=call.span, operation=op)
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(
                    node_name,
                    "radial_array",
                    [args[0].value],
                    {"count": count, "axis": axis, "total_angle_rad": args[3].as_float(call.span)},
                    TypeKind.GROUP.value,
                    call.span,
                    inherited,
                )
                return tv

            if op == "group":
                if len(args) != 1 or args[0].kind != TypeKind.LIST:
                    raise TypeAndSemaError("E2080", "group(shapes) expects a list of shapes", span=call.span, operation=op)
                child_ids: List[str] = []
                for idx, item in enumerate(args[0].value):
                    if item.kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
                        raise TypeAndSemaError("E2081", f"group() item {idx} must be a 3D shape", span=call.span, operation=op)
                    child_ids.append(item.value)
                if not child_ids:
                    raise TypeAndSemaError("E2082", "group() requires at least one child shape", span=call.span, operation=op)
                _, tv = add_fir_node(node_name, "group", child_ids, {}, TypeKind.GROUP.value, call.span, {})
                return tv

            if op in ("union", "difference", "intersect"):
                if len(args) != 2:
                    raise TypeAndSemaError("E2083", f"{op}(a, b) expects 2 MeshSolid arguments", span=call.span, operation=op)
                if args[0].kind != TypeKind.MESH_SOLID or args[1].kind != TypeKind.MESH_SOLID:
                    raise TypeAndSemaError(
                        "E2084",
                        f"{op}() requires MeshSolid operands, got ({args[0].kind.value}, {args[1].kind.value})",
                        span=call.span,
                        operation=op,
                    )
                inherited = node_slots.get(args[0].value, {})
                _, tv = add_fir_node(node_name, op, [args[0].value, args[1].value], {}, TypeKind.MESH_SOLID.value, call.span, inherited)
                return tv

            raise TypeAndSemaError("E2090", f"Unknown operation '{op}' in FormaLang v0.2", span=call.span, operation=op)

        # Evaluate declarations in topological order
        for name in topo:
            st = decls[name]
            if isinstance(st, ParamDecl):
                declared = TypeKind(st.type_name)
                if name in param_overrides:
                    val = check_declared_type(declared, param_overrides[name], span=st.span)
                else:
                    val = check_declared_type(declared, eval_expr(st.default_expr), span=st.span)
                env[name] = val
                params_meta[name] = {
                    "type": st.type_name,
                    "value": val.to_serializable()["value"],
                    "span": st.span.to_dict(),
                }
            elif isinstance(st, LetDecl):
                val = eval_expr(st.expr)
                if is_geometry_type(val.kind):
                    raise TypeAndSemaError("E2091", f"'let {name}' cannot bind geometry ({val.kind.value}); use 'shape'", span=st.span)
                env[name] = val
            elif isinstance(st, ShapeDecl):
                val = eval_expr(st.expr, target_name=name)
                if not is_geometry_type(val.kind):
                    raise TypeAndSemaError("E2092", f"'shape {name}' must produce geometry, got {val.kind.value}", span=st.span)
                env[name] = val

        # Evaluate requirements
        for req in requires:
            res = eval_expr(req.expr)
            if res.kind != TypeKind.BOOL:
                raise TypeAndSemaError("E2093", f"'require' condition must evaluate to bool, got {res.kind.value}", span=req.span)
            if not res.value:
                raise TypeAndSemaError(
                    "E2094", f"Requirement failed at line {req.span.start_line}", span=req.span, operation="require"
                )

        # Evaluate named sockets
        sockets_out: Dict[str, List[float]] = {}
        for sk in socket_decls:
            sval = eval_expr(sk.position_expr)
            sockets_out[sk.name] = _require_vec3_length(sval, sk.name, "socket", sk.span)

        out_name = model.output.target
        if out_name not in env:
            raise TypeAndSemaError("E2095", f"Output target '{out_name}' is not defined", span=model.output.span)
        out_val = env[out_name]
        if out_val.kind not in (TypeKind.MESH_SOLID, TypeKind.MESH, TypeKind.GROUP):
            raise TypeAndSemaError("E2096", f"Model output '{out_name}' must be a 3D solid, mesh, or group", span=model.output.span)

        # Prune unreachable nodes
        node_by_id = {n.stable_id: n for n in fir_nodes}
        reachable: Set[str] = set()
        stack = [out_val.value]
        while stack:
            cid = stack.pop()
            if cid in reachable:
                continue
            reachable.add(cid)
            if cid in node_by_id:
                for oid in node_by_id[cid].operand_ids:
                    stack.append(oid)
        pruned_nodes = [n for n in fir_nodes if n.stable_id in reachable]

        source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
        graph_hash = compute_semantic_hash(
            {
                "schema_version": FIR_SCHEMA_VERSION,
                "model_name": model.name,
                "output_node_id": out_val.value,
                "sockets": sockets_out,
                "node_hashes": [n.semantic_hash for n in pruned_nodes],
            }
        )

        return FIRDocument(
            schema_version=FIR_SCHEMA_VERSION,
            source_version=source_version,
            model_name=model.name,
            source_file=filename,
            source_sha256=source_sha256,
            coordinate_frame={"handedness": "right", "up": "Z", "length_unit": "m"},
            parameters=params_meta,
            nodes=pruned_nodes,
            output_node_id=out_val.value,
            output_node_name=out_name,
            graph_hash=graph_hash,
            sockets=sockets_out,
        )
