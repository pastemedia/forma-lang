"""Lexer, lossless CST tokens, AST nodes, EBNF parser, and formatter for FormaLang v0.1–v0.2."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

from .diagnostics import ParseError, SourceSpan

# Longest-match unit tokens from Section 4.4 EBNF
UNITS = ("mm3", "mm2", "mm", "cm", "m3", "m2", "m", "in", "ft", "deg", "rad", "%")
KEYWORDS = {
    "import", "as", "model", "param", "let", "shape", "require", "slot", "socket", "output", "true", "false"
}
TYPE_NAMES = {"length", "angle", "scalar", "int", "bool", "string"}


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT, NUMBER, VERSIONNUM, UNIT, STRING, SYMBOL, KEYWORD, TRIVIA, EOF
    text: str
    span: SourceSpan


class Lexer:
    def __init__(self, source: str, filename: str = "<input>"):
        self.src = source
        self.filename = filename
        self.pos = 0
        self.line = 1
        self.col = 1
        self.length = len(source)
        self.expect_version = False

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.src[idx] if idx < self.length else ""

    def _advance(self, count: int = 1) -> str:
        chunk = self.src[self.pos : self.pos + count]
        for ch in chunk:
            if ch == "\n":
                self.line += 1
                self.col = 1
            else:
                self.col += 1
        self.pos += count
        return chunk

    def tokenize(self) -> Tuple[List[Token], List[Token]]:
        """Returns (significant_tokens, all_tokens_including_trivia)."""
        sig: List[Token] = []
        all_toks: List[Token] = []

        while self.pos < self.length:
            start_pos, start_line, start_col = self.pos, self.line, self.col
            ch = self._peek()

            # Whitespace
            if ch in " \t\r\n":
                while self.pos < self.length and self._peek() in " \t\r\n":
                    self._advance()
                tok = Token("TRIVIA", self.src[start_pos : self.pos], self._span(start_pos, start_line, start_col))
                all_toks.append(tok)
                continue

            # Line comment //
            if ch == "/" and self._peek(1) == "/":
                while self.pos < self.length and self._peek() != "\n":
                    self._advance()
                tok = Token("TRIVIA", self.src[start_pos : self.pos], self._span(start_pos, start_line, start_col))
                all_toks.append(tok)
                continue

            # Block comment /* ... */
            if ch == "/" and self._peek(1) == "*":
                self._advance(2)
                closed = False
                while self.pos < self.length:
                    if self._peek() == "*" and self._peek(1) == "/":
                        self._advance(2)
                        closed = True
                        break
                    self._advance()
                if not closed:
                    raise ParseError("E1001", "Unterminated block comment", self._span(start_pos, start_line, start_col))
                tok = Token("TRIVIA", self.src[start_pos : self.pos], self._span(start_pos, start_line, start_col))
                all_toks.append(tok)
                continue

            # @version directive
            if ch == "@":
                if self.src.startswith("@version", self.pos) and not (self._peek(8).isalnum() or self._peek(8) == "_"):
                    self._advance(8)
                    tok = Token("AT_VERSION", "@version", self._span(start_pos, start_line, start_col))
                    sig.append(tok)
                    all_toks.append(tok)
                    self.expect_version = True
                    continue
                raise ParseError("E1002", "Unexpected directive starting with '@'", self._span(start_pos, start_line, start_col))

            # Version number (only immediately after @version)
            if self.expect_version and ch.isdigit():
                m = re.match(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", self.src[self.pos :])
                if not m:
                    raise ParseError("E1003", "Invalid @version number format (expected X.Y or X.Y.Z)", self._span(start_pos, start_line, start_col))
                self._advance(len(m.group(0)))
                self.expect_version = False
                tok = Token("VERSIONNUM", m.group(0), self._span(start_pos, start_line, start_col))
                sig.append(tok)
                all_toks.append(tok)
                continue

            # String literal (JSON escapes)
            if ch == '"':
                self._advance()
                escaped = False
                closed = False
                while self.pos < self.length:
                    c = self._advance()
                    if escaped:
                        escaped = False
                    elif c == "\\":
                        escaped = True
                    elif c == '"':
                        closed = True
                        break
                    elif c == "\n":
                        raise ParseError("E1004", "Unterminated string literal", self._span(start_pos, start_line, start_col))
                if not closed:
                    raise ParseError("E1004", "Unterminated string literal", self._span(start_pos, start_line, start_col))
                raw = self.src[start_pos : self.pos]
                try:
                    json.loads(raw)
                except Exception as exc:
                    raise ParseError("E1005", f"Invalid string escape sequence: {exc}", self._span(start_pos, start_line, start_col))
                tok = Token("STRING", raw, self._span(start_pos, start_line, start_col))
                sig.append(tok)
                all_toks.append(tok)
                continue

            # Number (and optionally immediately-following unit token)
            if ch.isdigit():
                m = re.match(r"[0-9]+(?:\.[0-9]+)?", self.src[self.pos :])
                assert m is not None
                num_str = m.group(0)
                self._advance(len(num_str))
                num_tok = Token("NUMBER", num_str, self._span(start_pos, start_line, start_col))
                sig.append(num_tok)
                all_toks.append(num_tok)

                u_start_pos, u_start_line, u_start_col = self.pos, self.line, self.col
                matched_unit = None
                for u in UNITS:
                    if self.src.startswith(u, self.pos):
                        nxt = self._peek(len(u))
                        if u == "%" or not (nxt.isalnum() or nxt == "_"):
                            matched_unit = u
                            break
                if matched_unit is not None:
                    self._advance(len(matched_unit))
                    u_tok = Token("UNIT", matched_unit, self._span(u_start_pos, u_start_line, u_start_col))
                    sig.append(u_tok)
                    all_toks.append(u_tok)
                elif self._peek().isalpha() or self._peek() == "_":
                    bad_m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", self.src[self.pos :])
                    bad_u = bad_m.group(0) if bad_m else self._peek()
                    self._advance(len(bad_u))
                    raise ParseError(
                        "E1006",
                        f"Unknown unit '{bad_u}'",
                        self._span(u_start_pos, u_start_line, u_start_col),
                        repair_hint="Supported units: mm, cm, m, in, ft, mm2, m2, mm3, m3, deg, rad, %",
                    )
                continue

            # Identifiers & keywords (ASCII)
            if ch.isascii() and (ch.isalpha() or ch == "_"):
                m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", self.src[self.pos :])
                assert m is not None
                word = m.group(0)
                self._advance(len(word))
                kind = "KEYWORD" if word in KEYWORDS else "IDENT"
                tok = Token(kind, word, self._span(start_pos, start_line, start_col))
                sig.append(tok)
                all_toks.append(tok)
                continue

            # Two-char comparison symbols
            two = self.src[self.pos : self.pos + 2]
            if two in ("==", "!=", "<=", ">="):
                self._advance(2)
                tok = Token("SYMBOL", two, self._span(start_pos, start_line, start_col))
                sig.append(tok)
                all_toks.append(tok)
                continue

            # Single-char symbols
            if ch in "{}()[];:,=+-*/!.<>":
                self._advance(1)
                tok = Token("SYMBOL", ch, self._span(start_pos, start_line, start_col))
                sig.append(tok)
                all_toks.append(tok)
                continue

            raise ParseError("E1007", f"Unexpected character '{ch}'", self._span(start_pos, start_line, start_col))

        eof_span = SourceSpan(self.filename, self.line, self.col, self.line, self.col, self.pos, self.pos)
        eof_tok = Token("EOF", "", eof_span)
        sig.append(eof_tok)
        all_toks.append(eof_tok)
        return sig, all_toks

    def _span(self, start_pos: int, start_line: int, start_col: int) -> SourceSpan:
        return SourceSpan(self.filename, start_line, start_col, self.line, self.col, start_pos, self.pos)


# --- AST Nodes ---

@dataclass
class Expr:
    span: SourceSpan


@dataclass
class QuantityExpr(Expr):
    number: float
    unit: str
    raw_number: str = ""


@dataclass
class NumberExpr(Expr):
    value: Union[int, float]
    is_int: bool
    raw: str = ""


@dataclass
class StringExpr(Expr):
    value: str


@dataclass
class BoolExpr(Expr):
    value: bool


@dataclass
class NameExpr(Expr):
    parts: List[str]

    @property
    def full_name(self) -> str:
        return ".".join(self.parts)


@dataclass
class CallArg:
    name: Optional[str]  # None for positional, str for named argument (v0.2)
    expr: Expr
    span: SourceSpan


@dataclass
class CallExpr(Expr):
    callee: NameExpr
    args: List[CallArg]


@dataclass
class TupleExpr(Expr):
    elements: List[Expr]


@dataclass
class ListExpr(Expr):
    elements: List[Expr]


@dataclass
class UnaryExpr(Expr):
    op: str
    operand: Expr


@dataclass
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class ParamDecl:
    name: str
    type_name: str
    default_expr: Expr
    span: SourceSpan
    value_span: SourceSpan


@dataclass
class LetDecl:
    name: str
    expr: Expr
    span: SourceSpan


@dataclass
class ShapeDecl:
    name: str
    expr: Expr
    span: SourceSpan


@dataclass
class RequireDecl:
    expr: Expr
    span: SourceSpan


@dataclass
class SlotDecl:
    target: str
    slot_name: str
    span: SourceSpan
    value_span: SourceSpan


@dataclass
class SocketDecl:
    name: str
    position_expr: Expr
    span: SourceSpan


Stmt = Union[ParamDecl, LetDecl, ShapeDecl, RequireDecl, SlotDecl, SocketDecl]


@dataclass
class OutputDecl:
    target: str
    span: SourceSpan


@dataclass
class ImportDecl:
    path: str
    alias: str
    span: SourceSpan


@dataclass
class ModelDecl:
    name: str
    stmts: List[Stmt]
    output: OutputDecl
    span: SourceSpan


@dataclass
class Document:
    version: str
    imports: List[ImportDecl]
    models: List[ModelDecl]
    span: SourceSpan
    all_tokens: List[Token] = field(default_factory=list)


class Parser:
    def __init__(self, tokens: List[Token], all_tokens: List[Token], filename: str = "<input>"):
        self.tokens = tokens
        self.all_tokens = all_tokens
        self.filename = filename
        self.i = 0

    def _cur(self) -> Token:
        return self.tokens[self.i]

    def _peek(self, offset: int = 1) -> Token:
        idx = min(self.i + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def _consume(self, kind: Optional[str] = None, text: Optional[str] = None) -> Token:
        tok = self._cur()
        if kind is not None and tok.kind != kind:
            raise ParseError(
                "E1010",
                f"Expected {kind}" + (f" '{text}'" if text else "") + f", found {tok.kind} '{tok.text}'",
                tok.span,
            )
        if text is not None and tok.text != text:
            raise ParseError("E1011", f"Expected '{text}', found '{tok.text}'", tok.span)
        self.i += 1
        return tok

    def _match(self, kind: str, text: Optional[str] = None) -> bool:
        tok = self._cur()
        if tok.kind != kind:
            return False
        if text is not None and tok.text != text:
            return False
        return True

    def _merge_span(self, a: SourceSpan, b: SourceSpan) -> SourceSpan:
        return SourceSpan(a.file, a.start_line, a.start_col, b.end_line, b.end_col, a.start_offset, b.end_offset)

    def parse_document(self) -> Document:
        start_span = self._cur().span
        self._consume("AT_VERSION")
        ver_tok = self._consume("VERSIONNUM")
        self._consume("SYMBOL", ";")

        imports: List[ImportDecl] = []
        models: List[ModelDecl] = []

        while not self._match("EOF"):
            if self._match("KEYWORD", "import"):
                imports.append(self._parse_import())
            elif self._match("KEYWORD", "model"):
                models.append(self._parse_model())
            else:
                raise ParseError(
                    "E1012",
                    f"Expected 'import' or 'model' declaration, found '{self._cur().text}'",
                    self._cur().span,
                )

        end_span = self._cur().span
        return Document(
            version=ver_tok.text,
            imports=imports,
            models=models,
            span=self._merge_span(start_span, end_span),
            all_tokens=self.all_tokens,
        )

    def _parse_import(self) -> ImportDecl:
        kw = self._consume("KEYWORD", "import")
        path_tok = self._consume("STRING")
        self._consume("KEYWORD", "as")
        alias_tok = self._consume("IDENT")
        semi = self._consume("SYMBOL", ";")
        return ImportDecl(
            path=json.loads(path_tok.text),
            alias=alias_tok.text,
            span=self._merge_span(kw.span, semi.span),
        )

    def _parse_model(self) -> ModelDecl:
        kw = self._consume("KEYWORD", "model")
        name_tok = self._consume("IDENT")
        self._consume("SYMBOL", "{")

        stmts: List[Stmt] = []
        output_decl: Optional[OutputDecl] = None

        while not self._match("SYMBOL", "}") and not self._match("EOF"):
            if self._match("KEYWORD", "param"):
                stmts.append(self._parse_param())
            elif self._match("KEYWORD", "let"):
                stmts.append(self._parse_let())
            elif self._match("KEYWORD", "shape"):
                stmts.append(self._parse_shape())
            elif self._match("KEYWORD", "require"):
                stmts.append(self._parse_require())
            elif self._match("KEYWORD", "slot"):
                stmts.append(self._parse_slot())
            elif self._match("KEYWORD", "socket"):
                stmts.append(self._parse_socket())
            elif self._match("KEYWORD", "output"):
                if output_decl is not None:
                    raise ParseError("E1013", "Model may only have one 'output' statement", self._cur().span)
                output_decl = self._parse_output()
            else:
                raise ParseError(
                    "E1014",
                    f"Unexpected token '{self._cur().text}' inside model '{name_tok.text}'",
                    self._cur().span,
                )

        close_tok = self._consume("SYMBOL", "}")
        if output_decl is None:
            raise ParseError(
                "E1015",
                f"Model '{name_tok.text}' is missing an explicit 'output <ident>;' declaration",
                self._merge_span(kw.span, close_tok.span),
                repair_hint="Add 'output <shape_name>;' before the closing brace.",
            )
        return ModelDecl(
            name=name_tok.text,
            stmts=stmts,
            output=output_decl,
            span=self._merge_span(kw.span, close_tok.span),
        )

    def _parse_param(self) -> ParamDecl:
        kw = self._consume("KEYWORD", "param")
        name_tok = self._consume("IDENT")
        self._consume("SYMBOL", ":")
        type_tok = self._consume("IDENT")
        if type_tok.text not in TYPE_NAMES:
            raise ParseError(
                "E1016",
                f"Unknown parameter type '{type_tok.text}'",
                type_tok.span,
                repair_hint=f"Allowed parameter types: {', '.join(sorted(TYPE_NAMES))}",
            )
        self._consume("SYMBOL", "=")
        expr = self._parse_expr()
        semi = self._consume("SYMBOL", ";")
        return ParamDecl(
            name=name_tok.text,
            type_name=type_tok.text,
            default_expr=expr,
            span=self._merge_span(kw.span, semi.span),
            value_span=expr.span,
        )

    def _parse_let(self) -> LetDecl:
        kw = self._consume("KEYWORD", "let")
        name_tok = self._consume("IDENT")
        self._consume("SYMBOL", "=")
        expr = self._parse_expr()
        semi = self._consume("SYMBOL", ";")
        return LetDecl(name=name_tok.text, expr=expr, span=self._merge_span(kw.span, semi.span))

    def _parse_shape(self) -> ShapeDecl:
        kw = self._consume("KEYWORD", "shape")
        name_tok = self._consume("IDENT")
        self._consume("SYMBOL", "=")
        expr = self._parse_expr()
        semi = self._consume("SYMBOL", ";")
        return ShapeDecl(name=name_tok.text, expr=expr, span=self._merge_span(kw.span, semi.span))

    def _parse_require(self) -> RequireDecl:
        kw = self._consume("KEYWORD", "require")
        expr = self._parse_expr()
        semi = self._consume("SYMBOL", ";")
        return RequireDecl(expr=expr, span=self._merge_span(kw.span, semi.span))

    def _parse_slot(self) -> SlotDecl:
        kw = self._consume("KEYWORD", "slot")
        target_tok = self._consume("IDENT")
        self._consume("SYMBOL", "=")
        val_tok = self._consume("STRING")
        semi = self._consume("SYMBOL", ";")
        return SlotDecl(
            target=target_tok.text,
            slot_name=json.loads(val_tok.text),
            span=self._merge_span(kw.span, semi.span),
            value_span=val_tok.span,
        )

    def _parse_socket(self) -> SocketDecl:
        kw = self._consume("KEYWORD", "socket")
        name_tok = self._consume("IDENT")
        self._consume("SYMBOL", "=")
        expr = self._parse_expr()
        semi = self._consume("SYMBOL", ";")
        return SocketDecl(name=name_tok.text, position_expr=expr, span=self._merge_span(kw.span, semi.span))

    def _parse_output(self) -> OutputDecl:
        kw = self._consume("KEYWORD", "output")
        target_tok = self._consume("IDENT")
        semi = self._consume("SYMBOL", ";")
        return OutputDecl(target=target_tok.text, span=self._merge_span(kw.span, semi.span))

    def _parse_expr(self) -> Expr:
        return self._parse_compare()

    def _parse_compare(self) -> Expr:
        left = self._parse_sum()
        if self._cur().kind == "SYMBOL" and self._cur().text in ("==", "!=", "<", "<=", ">", ">="):
            op = self._consume("SYMBOL").text
            right = self._parse_sum()
            return BinaryExpr(span=self._merge_span(left.span, right.span), op=op, left=left, right=right)
        return left

    def _parse_sum(self) -> Expr:
        expr = self._parse_product()
        while self._cur().kind == "SYMBOL" and self._cur().text in ("+", "-"):
            op = self._consume("SYMBOL").text
            right = self._parse_product()
            expr = BinaryExpr(span=self._merge_span(expr.span, right.span), op=op, left=expr, right=right)
        return expr

    def _parse_product(self) -> Expr:
        expr = self._parse_unary()
        while self._cur().kind == "SYMBOL" and self._cur().text in ("*", "/"):
            op = self._consume("SYMBOL").text
            right = self._parse_unary()
            expr = BinaryExpr(span=self._merge_span(expr.span, right.span), op=op, left=expr, right=right)
        return expr

    def _parse_unary(self) -> Expr:
        if self._cur().kind == "SYMBOL" and self._cur().text in ("-", "!"):
            op_tok = self._consume("SYMBOL")
            operand = self._parse_unary()
            return UnaryExpr(span=self._merge_span(op_tok.span, operand.span), op=op_tok.text, operand=operand)
        return self._parse_primary()

    def _parse_call_arg(self) -> CallArg:
        if self._cur().kind == "IDENT" and self._peek().kind == "SYMBOL" and self._peek().text == "=":
            name_tok = self._consume("IDENT")
            self._consume("SYMBOL", "=")
            expr = self._parse_expr()
            return CallArg(name=name_tok.text, expr=expr, span=self._merge_span(name_tok.span, expr.span))
        expr = self._parse_expr()
        return CallArg(name=None, expr=expr, span=expr.span)

    def _parse_primary(self) -> Expr:
        tok = self._cur()

        if tok.kind == "NUMBER":
            self._consume("NUMBER")
            if self._cur().kind == "UNIT":
                u_tok = self._consume("UNIT")
                return QuantityExpr(
                    span=self._merge_span(tok.span, u_tok.span),
                    number=float(tok.text),
                    unit=u_tok.text,
                    raw_number=tok.text,
                )
            is_int = "." not in tok.text
            return NumberExpr(span=tok.span, value=int(tok.text) if is_int else float(tok.text), is_int=is_int, raw=tok.text)

        if tok.kind == "STRING":
            self._consume("STRING")
            return StringExpr(span=tok.span, value=json.loads(tok.text))

        if tok.kind == "KEYWORD" and tok.text in ("true", "false"):
            self._consume("KEYWORD")
            return BoolExpr(span=tok.span, value=(tok.text == "true"))

        if tok.kind == "IDENT":
            first = self._consume("IDENT")
            parts = [first.text]
            end_span = first.span
            while self._match("SYMBOL", "."):
                self._consume("SYMBOL", ".")
                nxt = self._consume("IDENT")
                parts.append(nxt.text)
                end_span = nxt.span
            name_expr = NameExpr(span=self._merge_span(first.span, end_span), parts=parts)
            if self._match("SYMBOL", "("):
                self._consume("SYMBOL", "(")
                args: List[CallArg] = []
                if not self._match("SYMBOL", ")"):
                    args.append(self._parse_call_arg())
                    while self._match("SYMBOL", ","):
                        self._consume("SYMBOL", ",")
                        args.append(self._parse_call_arg())
                close_p = self._consume("SYMBOL", ")")
                return CallExpr(span=self._merge_span(name_expr.span, close_p.span), callee=name_expr, args=args)
            return name_expr

        if self._match("SYMBOL", "["):
            open_b = self._consume("SYMBOL", "[")
            elems: List[Expr] = []
            if not self._match("SYMBOL", "]"):
                elems.append(self._parse_expr())
                while self._match("SYMBOL", ","):
                    self._consume("SYMBOL", ",")
                    elems.append(self._parse_expr())
            close_b = self._consume("SYMBOL", "]")
            return ListExpr(span=self._merge_span(open_b.span, close_b.span), elements=elems)

        if self._match("SYMBOL", "("):
            open_p = self._consume("SYMBOL", "(")
            first_expr = self._parse_expr()
            if self._match("SYMBOL", ","):
                elems = [first_expr]
                while self._match("SYMBOL", ","):
                    self._consume("SYMBOL", ",")
                    elems.append(self._parse_expr())
                close_p = self._consume("SYMBOL", ")")
                return TupleExpr(span=self._merge_span(open_p.span, close_p.span), elements=elems)
            close_p = self._consume("SYMBOL", ")")
            first_expr.span = self._merge_span(open_p.span, close_p.span)
            return first_expr

        raise ParseError("E1020", f"Unexpected token '{tok.text}' in expression", tok.span)


def parse_source(source: str, filename: str = "<input>") -> Document:
    lexer = Lexer(source, filename=filename)
    sig, all_toks = lexer.tokenize()
    parser = Parser(sig, all_toks, filename=filename)
    return parser.parse_document()


# --- Canonical Formatter ---

def _fmt_expr(expr: Expr) -> str:
    if isinstance(expr, QuantityExpr):
        num = expr.raw_number or (str(int(expr.number)) if expr.number.is_integer() else str(expr.number))
        return f"{num}{expr.unit}"
    if isinstance(expr, NumberExpr):
        return expr.raw or str(expr.value)
    if isinstance(expr, StringExpr):
        return json.dumps(expr.value)
    if isinstance(expr, BoolExpr):
        return "true" if expr.value else "false"
    if isinstance(expr, NameExpr):
        return expr.full_name
    if isinstance(expr, CallExpr):
        rendered_args = [
            f"{a.name}={_fmt_expr(a.expr)}" if a.name is not None else _fmt_expr(a.expr)
            for a in expr.args
        ]
        return f"{expr.callee.full_name}({', '.join(rendered_args)})"
    if isinstance(expr, TupleExpr):
        return f"({', '.join(_fmt_expr(e) for e in expr.elements)})"
    if isinstance(expr, ListExpr):
        return f"[{', '.join(_fmt_expr(e) for e in expr.elements)}]"
    if isinstance(expr, UnaryExpr):
        inner = _fmt_expr(expr.operand)
        if isinstance(expr.operand, BinaryExpr):
            return f"{expr.op}({inner})"
        return f"{expr.op}{inner}"
    if isinstance(expr, BinaryExpr):
        l = _fmt_expr(expr.left)
        r = _fmt_expr(expr.right)
        if isinstance(expr.left, BinaryExpr) and expr.op in ("*", "/") and expr.left.op in ("+", "-"):
            l = f"({l})"
        if isinstance(expr.right, BinaryExpr) and (
            (expr.op in ("*", "/") and expr.right.op in ("+", "-"))
            or (expr.op == "-" and expr.right.op in ("+", "-"))
            or (expr.op == "/" and expr.right.op in ("*", "/"))
        ):
            r = f"({r})"
        return f"{l} {expr.op} {r}"
    raise ValueError(f"Unknown expr type {type(expr)}")


def format_document(doc: Document) -> str:
    lines: List[str] = [f"@version {doc.version};"]
    for imp in doc.imports:
        lines.append(f"import {json.dumps(imp.path)} as {imp.alias};")
    for model in doc.models:
        lines.append(f"model {model.name} {{")
        for st in model.stmts:
            if isinstance(st, ParamDecl):
                lines.append(f"  param {st.name}: {st.type_name} = {_fmt_expr(st.default_expr)};")
            elif isinstance(st, LetDecl):
                lines.append(f"  let {st.name} = {_fmt_expr(st.expr)};")
            elif isinstance(st, ShapeDecl):
                lines.append(f"  shape {st.name} = {_fmt_expr(st.expr)};")
            elif isinstance(st, RequireDecl):
                lines.append(f"  require {_fmt_expr(st.expr)};")
            elif isinstance(st, SlotDecl):
                lines.append(f"  slot {st.target} = {json.dumps(st.slot_name)};")
            elif isinstance(st, SocketDecl):
                lines.append(f"  socket {st.name} = {_fmt_expr(st.position_expr)};")
        lines.append(f"  output {model.output.target};")
        lines.append("}")
    return "\n".join(lines) + "\n"
