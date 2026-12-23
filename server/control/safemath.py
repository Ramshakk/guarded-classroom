"""Safe maths parser: text -> SymPy without ever evaluating Python.

SymPy's own parse_expr calls eval(), so it must never see model or student
text. This is a small recursive-descent parser over a fixed grammar:
numbers, single-letter variables, + - * / ^, brackets, implicit multiplication
and a short list of functions. Anything else raises MathSyntaxError.
"""
import re

import sympy as sp

FUNCTIONS = {"sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": sp.log, "ln": sp.log,
             "exp": sp.exp, "abs": sp.Abs}
MAX_LENGTH = 200
MAX_DEPTH = 20
MAX_EXPONENT = 12
MAX_DIGITS = 12
MAX_BITS = 512                # size of any number a power may produce
MAX_POWER_LOAD = 24           # nested powers multiply: ((x + 1)^4 + 1)^4 counts as 16

_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|([A-Za-z]+)|(\*\*|[-+*/^()]))")


class MathSyntaxError(ValueError):
    pass


def clean_latex(text: str) -> str:
    """Reduce the LaTeX we use on the board to plain infix maths."""
    e = text.strip().strip("$")
    for old, new in (("\\left", ""), ("\\right", ""), ("\\cdot", "*"), ("\\times", "*"), ("\\,", " "),
                     ("−", "-"), ("×", "*")):
        e = e.replace(old, new)
    e = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", e)
    e = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", e)
    e = re.sub(r"\\(sin|cos|tan|log|ln|exp|pi)\b", r"\1", e)
    return e.replace("{", "(").replace("}", ")")


def _tokens(text: str):
    if len(text) > MAX_LENGTH:
        raise MathSyntaxError("expression too long")
    out, pos, text = [], 0, text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise MathSyntaxError(f"unexpected character {text[pos:].strip()[:1]!r}")
        pos = m.end()
        num, word, op = m.groups()
        if num:
            if len(num) > MAX_DIGITS:
                raise MathSyntaxError("number too long")
            out.append(("num", num))
        elif op:
            out.append(("op", "^" if op == "**" else op))
        elif word in FUNCTIONS:
            out.append(("fn", word))
        elif word == "pi":
            out.append(("pi", word))
        elif len(word) <= 3:                       # xy -> x * y
            out += [("var", c) for c in word]
        else:
            raise MathSyntaxError(f"unknown name {word[:20]!r}")
    return out


def _power_load(expr) -> float:
    if isinstance(expr, sp.Pow) and expr.exp.is_number:
        return _power_load(expr.base) * max(1.0, abs(float(expr.exp)))
    return max((_power_load(a) for a in expr.args), default=1.0)


class _Parser:
    def __init__(self, tokens):
        self.toks, self.i, self.depth = tokens, 0, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def accept(self, *ops):
        kind, val = self.peek()
        if kind == "op" and val in ops:
            self.i += 1
            return val
        return None

    def expression(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise MathSyntaxError("nested too deeply")
        value = self.term()
        while op := self.accept("+", "-"):
            rhs = self.term()
            value = value + rhs if op == "+" else value - rhs
        self.depth -= 1
        return value

    def term(self):
        value = self.unary()
        while True:
            if op := self.accept("*", "/"):
                rhs = self.unary()
                if op == "/" and rhs == 0:
                    raise MathSyntaxError("division by zero")
                value = value * rhs if op == "*" else value / rhs
            elif self.peek()[0] in ("num", "var", "fn", "pi") or self.peek() == ("op", "("):
                value = value * self.power()       # implicit multiplication
            else:
                return value

    def unary(self):
        sign = 1
        while op := self.accept("+", "-"):
            sign = -sign if op == "-" else sign
        return sign * self.power()

    def power(self):
        base = self.atom()
        if not self.accept("^"):
            return base
        sign = 1
        while op := self.accept("+", "-"):
            sign = -sign if op == "-" else sign
        exponent = sign * self.atom()
        if self.peek() == ("op", "^"):
            raise MathSyntaxError("stacked powers are not supported")
        if exponent.is_number:
            size = abs(float(exponent))
            if size > MAX_EXPONENT or _power_load(base) * max(1.0, size) > MAX_POWER_LOAD:
                raise MathSyntaxError("exponent too large")
            if base.is_Rational and max(abs(base.p), base.q).bit_length() * size > MAX_BITS:
                raise MathSyntaxError("number too large")
        elif not (base.is_number and exponent.is_polynomial()):
            raise MathSyntaxError("unsupported exponent")
        if base == 0 and exponent.is_negative:
            raise MathSyntaxError("division by zero")
        return base ** exponent

    def atom(self):
        kind, val = self.peek()
        self.i += 1
        if kind == "num":
            return sp.Rational(val)
        if kind == "var":
            return sp.Symbol(val)
        if kind == "pi":
            return sp.pi
        if kind == "fn":
            if not self.accept("("):
                raise MathSyntaxError(f"{val} needs brackets")
            return FUNCTIONS[val](self.close(self.expression()))
        if (kind, val) == ("op", "("):
            return self.close(self.expression())
        raise MathSyntaxError("unexpected end or operator")

    def close(self, value):
        if not self.accept(")"):
            raise MathSyntaxError("missing closing bracket")
        return value


def parse_math(text: str) -> sp.Expr:
    p = _Parser(_tokens(clean_latex(text)))
    value = p.expression()
    if p.i != len(p.toks):
        raise MathSyntaxError("unexpected text after expression")
    if value.has(sp.zoo, sp.nan, sp.oo):
        raise MathSyntaxError("undefined value")
    return value
