"""Dimensional type system, SI canonical units, and numeric checks for FormaLang v0.1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Tuple

from .diagnostics import SourceSpan, TypeAndSemaError


class TypeKind(str, Enum):
    LENGTH = "length"
    ANGLE = "angle"
    AREA = "area"
    VOLUME = "volume"
    SCALAR = "scalar"
    INT = "int"
    BOOL = "bool"
    STRING = "string"
    VEC2 = "vec2"
    VEC3 = "vec3"
    LIST = "list"
    PROFILE2D = "Profile2D"
    MESH = "Mesh"
    MESH_SOLID = "MeshSolid"
    GROUP = "Group"
    EMPTY_SOLID = "EmptySolid"
    AABB = "AABB"


# Canonical SI factors: length -> metre, area -> m^2, volume -> m^3, angle -> radian, % -> scalar
UNIT_CONVERSIONS: Dict[str, Tuple[TypeKind, float]] = {
    "mm": (TypeKind.LENGTH, 1e-3),
    "cm": (TypeKind.LENGTH, 1e-2),
    "m": (TypeKind.LENGTH, 1.0),
    "in": (TypeKind.LENGTH, 0.0254),
    "ft": (TypeKind.LENGTH, 0.3048),
    "mm2": (TypeKind.AREA, 1e-6),
    "m2": (TypeKind.AREA, 1.0),
    "mm3": (TypeKind.VOLUME, 1e-9),
    "m3": (TypeKind.VOLUME, 1.0),
    "deg": (TypeKind.ANGLE, math.pi / 180.0),
    "rad": (TypeKind.ANGLE, 1.0),
    "%": (TypeKind.SCALAR, 0.01),
}

# Dimensional exponents: (length_power, angle_power)
DIM_EXPONENTS: Dict[TypeKind, Tuple[int, int]] = {
    TypeKind.SCALAR: (0, 0),
    TypeKind.INT: (0, 0),
    TypeKind.LENGTH: (1, 0),
    TypeKind.AREA: (2, 0),
    TypeKind.VOLUME: (3, 0),
    TypeKind.ANGLE: (0, 1),
}

EXPONENTS_TO_TYPE: Dict[Tuple[int, int], TypeKind] = {
    (0, 0): TypeKind.SCALAR,
    (1, 0): TypeKind.LENGTH,
    (2, 0): TypeKind.AREA,
    (3, 0): TypeKind.VOLUME,
    (0, 1): TypeKind.ANGLE,
}


def ensure_finite(value: float, span: Optional[SourceSpan] = None, context: str = "numeric value") -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TypeAndSemaError(
            "E2001",
            f"Non-finite {context}: {value}",
            span=span,
            repair_hint="Use finite numeric values and avoid division by zero.",
        )
    return float(value)


@dataclass(frozen=True)
class TypedValue:
    kind: TypeKind
    value: Any  # float (SI canonical), int, bool, str, tuple, list, or geometry handle ID

    def as_float(self, span: Optional[SourceSpan] = None) -> float:
        return ensure_finite(float(self.value), span=span)

    def as_int(self, span: Optional[SourceSpan] = None) -> int:
        if self.kind == TypeKind.INT:
            return int(self.value)
        if self.kind == TypeKind.SCALAR and abs(self.value - round(self.value)) < 1e-12:
            return int(round(self.value))
        raise TypeAndSemaError(
            "E2002",
            f"Expected integer-compatible value, got {self.kind.value} ({self.value})",
            span=span,
        )

    def to_serializable(self) -> Dict[str, Any]:
        if isinstance(self.value, tuple):
            return {"type": self.kind.value, "value": [v.to_serializable() if isinstance(v, TypedValue) else v for v in self.value]}
        if isinstance(self.value, list):
            return {"type": self.kind.value, "value": [v.to_serializable() if isinstance(v, TypedValue) else v for v in self.value]}
        return {"type": self.kind.value, "value": self.value}


def make_quantity(number: float, unit: str, span: Optional[SourceSpan] = None) -> TypedValue:
    if unit not in UNIT_CONVERSIONS:
        raise TypeAndSemaError("E2003", f"Unknown unit '{unit}'", span=span)
    kind, factor = UNIT_CONVERSIONS[unit]
    val = ensure_finite(number * factor, span=span, context=f"quantity {number}{unit}")
    return TypedValue(kind=kind, value=val)


def is_numeric_type(kind: TypeKind) -> bool:
    return kind in DIM_EXPONENTS


def is_geometry_type(kind: TypeKind) -> bool:
    return kind in (TypeKind.PROFILE2D, TypeKind.MESH, TypeKind.MESH_SOLID, TypeKind.GROUP, TypeKind.EMPTY_SOLID)


def eval_unary(op: str, operand: TypedValue, span: Optional[SourceSpan] = None) -> TypedValue:
    if op == "-":
        if is_numeric_type(operand.kind):
            return TypedValue(operand.kind, -operand.value)
        if operand.kind in (TypeKind.VEC2, TypeKind.VEC3):
            return TypedValue(operand.kind, tuple(TypedValue(c.kind, -c.value) for c in operand.value))
        raise TypeAndSemaError("E2010", f"Cannot negate value of type {operand.kind.value}", span=span)
    if op == "!":
        if operand.kind != TypeKind.BOOL:
            raise TypeAndSemaError("E2011", f"Logical '!' requires bool, got {operand.kind.value}", span=span)
        return TypedValue(TypeKind.BOOL, not operand.value)
    raise TypeAndSemaError("E2012", f"Unsupported unary operator '{op}'", span=span)


def eval_binary(op: str, left: TypedValue, right: TypedValue, span: Optional[SourceSpan] = None) -> TypedValue:
    # Equality / comparison
    if op in ("==", "!=", "<", "<=", ">", ">="):
        if is_numeric_type(left.kind) and is_numeric_type(right.kind):
            if DIM_EXPONENTS[left.kind] != DIM_EXPONENTS[right.kind]:
                raise TypeAndSemaError(
                    "E2020",
                    f"Cannot compare incompatible dimensions: {left.kind.value} {op} {right.kind.value}",
                    span=span,
                    repair_hint="Ensure both sides of a comparison have the same physical dimension.",
                )
            lv, rv = float(left.value), float(right.value)
            tol = 1e-12
            if op == "==":
                res = abs(lv - rv) <= tol
            elif op == "!=":
                res = abs(lv - rv) > tol
            elif op == "<":
                res = lv < rv - tol
            elif op == "<=":
                res = lv <= rv + tol
            elif op == ">":
                res = lv > rv + tol
            else:
                res = lv >= rv - tol
            return TypedValue(TypeKind.BOOL, res)
        if op in ("==", "!=") and left.kind == right.kind:
            return TypedValue(TypeKind.BOOL, (left.value == right.value) if op == "==" else (left.value != right.value))
        raise TypeAndSemaError(
            "E2021",
            f"Operator '{op}' is not valid for {left.kind.value} and {right.kind.value}",
            span=span,
        )

    # Addition / subtraction
    if op in ("+", "-"):
        if is_numeric_type(left.kind) and is_numeric_type(right.kind):
            if DIM_EXPONENTS[left.kind] != DIM_EXPONENTS[right.kind]:
                raise TypeAndSemaError(
                    "E2022",
                    f"Incompatible dimensions for '{op}': {left.kind.value} and {right.kind.value}",
                    span=span,
                    repair_hint="Add or subtract only quantities of the same dimension (e.g., length + length).",
                )
            out_kind = TypeKind.INT if (left.kind == TypeKind.INT and right.kind == TypeKind.INT) else (
                TypeKind.SCALAR if DIM_EXPONENTS[left.kind] == (0, 0) else left.kind
            )
            val = (left.value + right.value) if op == "+" else (left.value - right.value)
            if out_kind == TypeKind.INT:
                return TypedValue(TypeKind.INT, int(val))
            return TypedValue(out_kind, ensure_finite(float(val), span=span))
        if left.kind in (TypeKind.VEC2, TypeKind.VEC3) and left.kind == right.kind:
            elems = tuple(eval_binary(op, a, b, span=span) for a, b in zip(left.value, right.value))
            return TypedValue(left.kind, elems)
        raise TypeAndSemaError(
            "E2023",
            f"Cannot apply '{op}' to {left.kind.value} and {right.kind.value}",
            span=span,
        )

    # Multiplication / division
    if op in ("*", "/"):
        if is_numeric_type(left.kind) and is_numeric_type(right.kind):
            l_len, l_ang = DIM_EXPONENTS[left.kind]
            r_len, r_ang = DIM_EXPONENTS[right.kind]
            if op == "*":
                new_exp = (l_len + r_len, l_ang + r_ang)
                if new_exp not in EXPONENTS_TO_TYPE:
                    raise TypeAndSemaError(
                        "E2024",
                        f"Unsupported derived dimension from {left.kind.value} * {right.kind.value}",
                        span=span,
                    )
                out_kind = TypeKind.INT if (left.kind == TypeKind.INT and right.kind == TypeKind.INT) else EXPONENTS_TO_TYPE[new_exp]
                val = left.value * right.value
                return TypedValue(out_kind, int(val) if out_kind == TypeKind.INT else ensure_finite(float(val), span=span))
            else:
                if abs(float(right.value)) == 0.0:
                    raise TypeAndSemaError("E2025", "Division by zero", span=span)
                new_exp = (l_len - r_len, l_ang - r_ang)
                if new_exp not in EXPONENTS_TO_TYPE:
                    raise TypeAndSemaError(
                        "E2026",
                        f"Unsupported derived dimension from {left.kind.value} / {right.kind.value}",
                        span=span,
                    )
                out_kind = EXPONENTS_TO_TYPE[new_exp]
                val = float(left.value) / float(right.value)
                return TypedValue(out_kind, ensure_finite(val, span=span))
        # Scalar * Vec or Vec * Scalar or Vec / Scalar
        if op == "*" and left.kind in (TypeKind.SCALAR, TypeKind.INT) and right.kind in (TypeKind.VEC2, TypeKind.VEC3):
            return TypedValue(right.kind, tuple(eval_binary("*", left, c, span=span) for c in right.value))
        if op in ("*", "/") and left.kind in (TypeKind.VEC2, TypeKind.VEC3) and right.kind in (TypeKind.SCALAR, TypeKind.INT):
            return TypedValue(left.kind, tuple(eval_binary(op, c, right, span=span) for c in left.value))
        raise TypeAndSemaError(
            "E2027",
            f"Cannot apply '{op}' to {left.kind.value} and {right.kind.value}",
            span=span,
        )

    raise TypeAndSemaError("E2028", f"Unknown binary operator '{op}'", span=span)


def check_declared_type(declared: TypeKind, actual: TypedValue, span: Optional[SourceSpan] = None) -> TypedValue:
    if declared == actual.kind:
        return actual
    if declared == TypeKind.SCALAR and actual.kind == TypeKind.INT:
        return TypedValue(TypeKind.SCALAR, float(actual.value))
    if declared == TypeKind.INT and actual.kind == TypeKind.SCALAR:
        if abs(actual.value - round(actual.value)) < 1e-12:
            return TypedValue(TypeKind.INT, int(round(actual.value)))
    raise TypeAndSemaError(
        "E2030",
        f"Type mismatch: expected {declared.value}, got {actual.kind.value}",
        span=span,
        repair_hint=f"Provide a value of type '{declared.value}'.",
    )
