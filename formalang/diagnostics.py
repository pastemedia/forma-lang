"""Structured diagnostics and Section 11 exit codes for FormaLang."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, Optional


class ExitCode(IntEnum):
    OK = 0
    PARSE_OR_TYPE_ERROR = 2
    GEOMETRY_OR_VALIDATION_ERROR = 3
    UNSUPPORTED_FORMAT_OR_BACKEND = 4
    IO_OR_PERMISSION_ERROR = 5
    CANCELLED_OR_RESOURCE_LIMIT = 6


@dataclass(frozen=True)
class SourceSpan:
    file: str
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    start_offset: int = 0
    end_offset: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "start_line": self.start_line,
            "start_col": self.start_col,
            "end_line": self.end_line,
            "end_col": self.end_col,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
        }


@dataclass
class Diagnostic:
    code: str
    severity: str  # "error" | "warning" | "info"
    message: str
    span: Optional[SourceSpan] = None
    object_id: Optional[str] = None
    operation: Optional[str] = None
    repair_hint: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.span:
            d["span"] = self.span.to_dict()
        if self.object_id:
            d["object_id"] = self.object_id
        if self.operation:
            d["operation"] = self.operation
        if self.repair_hint:
            d["repair_hint"] = self.repair_hint
        if self.details:
            d["details"] = self.details
        return d

    def format_human(self) -> str:
        loc = ""
        if self.span:
            loc = f"{self.span.file}:{self.span.start_line}:{self.span.start_col}: "
        out = f"{loc}{self.severity}[{self.code}]: {self.message}"
        if self.repair_hint:
            out += f"\n  hint: {self.repair_hint}"
        return out


class FormaError(Exception):
    def __init__(self, diagnostic: Diagnostic, exit_code: ExitCode):
        super().__init__(diagnostic.format_human())
        self.diagnostic = diagnostic
        self.exit_code = exit_code


class ParseError(FormaError):
    def __init__(self, code: str, message: str, span: Optional[SourceSpan] = None, repair_hint: Optional[str] = None):
        super().__init__(
            Diagnostic(code=code, severity="error", message=message, span=span, repair_hint=repair_hint),
            ExitCode.PARSE_OR_TYPE_ERROR,
        )


class TypeAndSemaError(FormaError):
    def __init__(
        self,
        code: str,
        message: str,
        span: Optional[SourceSpan] = None,
        object_id: Optional[str] = None,
        operation: Optional[str] = None,
        repair_hint: Optional[str] = None,
    ):
        super().__init__(
            Diagnostic(
                code=code,
                severity="error",
                message=message,
                span=span,
                object_id=object_id,
                operation=operation,
                repair_hint=repair_hint,
            ),
            ExitCode.PARSE_OR_TYPE_ERROR,
        )


class GeometryError(FormaError):
    def __init__(
        self,
        code: str,
        message: str,
        span: Optional[SourceSpan] = None,
        object_id: Optional[str] = None,
        operation: Optional[str] = None,
        repair_hint: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            Diagnostic(
                code=code,
                severity="error",
                message=message,
                span=span,
                object_id=object_id,
                operation=operation,
                repair_hint=repair_hint,
                details=details or {},
            ),
            ExitCode.GEOMETRY_OR_VALIDATION_ERROR,
        )


class ResourceLimitError(FormaError):
    def __init__(self, code: str, message: str, operation: Optional[str] = None):
        super().__init__(
            Diagnostic(code=code, severity="error", message=message, operation=operation),
            ExitCode.CANCELLED_OR_RESOURCE_LIMIT,
        )


class SecurityIOError(FormaError):
    def __init__(self, code: str, message: str, span: Optional[SourceSpan] = None):
        super().__init__(
            Diagnostic(code=code, severity="error", message=message, span=span),
            ExitCode.IO_OR_PERMISSION_ERROR,
        )
