// Additional Official DataCut Plugins (100% browser-compatible with Pyodide/WASM):
//   - SymCut:     Symbolic algebra & step-by-step calculus (sympy) + CAS Workbench UI
//   - PhysicsCut: 2D physics & ODE simulations (scipy) + Physics Lab UI
//   - AlgoCut:    Graphs, trees & algorithm visualizations (networkx) + Graph Builder UI
//   - GeoCut:     Geospatial maps & routes (shapely) + Geo Studio UI
//   - SignalCut:  DSP, FFT & Fourier epicycles (scipy.signal/fft) + Signal Studio UI

import { el } from "../editor_dialog.js";

function makeTypstToggle(id) {
  const chk = el("input", { type: "checkbox", id });
  const wrap = el(
    "label",
    { style: "display:flex;align-items:center;gap:6px;font:500 11.5px Inter,system-ui,sans-serif;color:#cbd5e1;cursor:pointer;" },
    chk,
    el("span", { text: "Use Typst math labels (use_typst=True)" }),
  );
  return { chk, wrap };
}

// =========================================================================
// 1. SymCut (SymPy CAS + Calculus)
// =========================================================================
const SYMCUT_PY = `"""SymCut — Official Symbolic Math & Calculus Mobjects for DataCut."""
from __future__ import annotations

__editor_category__ = "SymCut"
__all__ = ["RiemannSumPlot", "TaylorApproxPlot", "SymPyExpr", "_sympy_to_typst", "step_by_step"]

from typing import Annotated
import numpy as np
import sympy as sp
from datacut import Axes, Line, Polygon, Rectangle, Text, Typst, UP, VGroup, VMobject, WHITE
from datacut.typing import Label, ManimColor, Range, Widget, editor_method

SymPyExpr = Annotated[str, Widget("sympy_expr"), Label("Expression f(x)")]


def _sympy_to_typst(expr) -> str:
    """Convert a SymPy expression into clean Typst math syntax (without outer $)."""
    if isinstance(expr, (list, tuple)):
        return "(" + ", ".join(_sympy_to_typst(e) for e in expr) + ")"
    if isinstance(expr, sp.Rational) and expr.q != 1:
        return f"({expr.p})/({expr.q})"
    if isinstance(expr, sp.Number):
        return str(expr)
    if expr is sp.pi:
        return "pi"
    if expr is sp.E:
        return "e"
    if expr is sp.oo:
        return "infinity"
    if isinstance(expr, sp.Symbol):
        return str(expr)
    if isinstance(expr, sp.Add):
        terms = list(expr.as_ordered_terms())
        out = []
        for idx, t in enumerate(terms):
            s = _sympy_to_typst(t)
            if idx == 0:
                out.append(s)
            elif s.startswith("-"):
                out.append("- " + s[1:].lstrip())
            else:
                out.append("+ " + s)
        return " ".join(out)
    if isinstance(expr, sp.Mul):
        num, den = sp.fraction(expr)
        if den != 1:
            ns = _sympy_to_typst(num)
            ds = _sympy_to_typst(den)
            if ns.startswith("-"):
                return f"-({ns[1:].lstrip()})/({ds})"
            return f"({ns})/({ds})"
        coeff, rest = expr.as_coeff_Mul()
        parts = []
        if coeff == -1:
            parts.append("-")
        elif coeff != 1:
            parts.append(_sympy_to_typst(coeff))
        factors = rest.args if isinstance(rest, sp.Mul) else (rest,)
        for fac in factors:
            fs = _sympy_to_typst(fac)
            if isinstance(fac, sp.Add):
                fs = f"({fs})"
            parts.append(fs)
        if parts and parts[0] == "-":
            return "-" + " ".join(parts[1:])
        return " ".join(parts)
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if exp == sp.Rational(1, 2):
            return f"sqrt({_sympy_to_typst(base)})"
        if exp == -1:
            return f"1/({_sympy_to_typst(base)})"
        bs = _sympy_to_typst(base)
        if isinstance(base, (sp.Add, sp.Mul, sp.Pow)):
            bs = f"({bs})"
        es = _sympy_to_typst(exp)
        return f"{bs}^({es})" if len(es) > 1 else f"{bs}^{es}"
    if isinstance(expr, sp.Function):
        fname = expr.func.__name__
        args = ", ".join(_sympy_to_typst(a) for a in expr.args)
        return f"{fname}({args})"
    return str(expr).replace("**", "^").replace("*", " ")


def _parse_expr_or_eq(expr_str: str, x):
    """Parse either an expression f(x) or an equation 'lhs = rhs' into (lhs, rhs, is_eq)."""
    s = str(expr_str or "x**2").strip()
    if "=" in s and "==" not in s and "!=" not in s and "<=" not in s and ">=" not in s:
        left_s, right_s = s.split("=", 1)
        return sp.sympify(left_s.strip()), sp.sympify(right_s.strip()), True
    return sp.sympify(s), sp.Integer(0), False


def _non_const_factors(factored, x):
    """Return non-constant factors of a factored SymPy expression (without multiplicities)."""
    factors = []
    args = factored.args if isinstance(factored, sp.Mul) else (factored,)
    for arg in args:
        base = arg.base if isinstance(arg, sp.Pow) else arg
        if base.has(x):
            factors.append(base)
    return factors


def _common_factor_poly(poly_expr, x):
    """Return (g, reduced_expr) when a polynomial has a nontrivial integer/rational common factor."""
    try:
        p = sp.Poly(poly_expr, x)
        coeffs = p.all_coeffs()
        if not coeffs:
            return sp.Integer(1), poly_expr
        g = coeffs[0]
        for c in coeffs[1:]:
            g = sp.gcd(g, c)
        if coeffs[0].is_negative and g.is_positive:
            g = -g
        if g != 1 and g != 0:
            reduced = sp.expand(poly_expr / g)
            return g, reduced
    except Exception:
        pass
    return sp.Integer(1), poly_expr


def step_by_step(expr_str: str, op: str = "solve", var: str = "x", verbosity: str = "detailed") -> list[dict]:
    """Generate step-by-step symbolic solutions as Typst + plain text steps.

    verbosity: 'concise' | 'standard' | 'detailed'
    """
    level = str(verbosity or "detailed").strip().lower()
    if level not in ("concise", "standard", "detailed"):
        level = "detailed"
    x = sp.Symbol(var)
    lhs, rhs, is_eq = _parse_expr_or_eq(expr_str, x)
    expr = sp.simplify(lhs - rhs) if (is_eq and op == "solve") else lhs
    steps: list[dict] = []

    def add_step(title: str, typst: str, text: str = ""):
        steps.append({"title": title, "typst": typst, "text": text or typst})

    if op == "solve":
        if is_eq:
            add_step("Original equation", f"{_sympy_to_typst(lhs)} = {_sympy_to_typst(rhs)}", f"{lhs} = {rhs}")
            if rhs != 0:
                moved = sp.expand(lhs - rhs)
                if level != "concise":
                    add_step("Move terms to one side", f"{_sympy_to_typst(moved)} = 0", f"{moved} = 0")
            else:
                moved = sp.expand(lhs)
        else:
            moved = sp.expand(lhs)
            add_step("Set equal to zero", f"{_sympy_to_typst(lhs)} = 0", f"{lhs} = 0")
            if moved != lhs and level != "concise":
                add_step("Expand", f"{_sympy_to_typst(moved)} = 0", f"{moved} = 0")

        poly = None
        try:
            poly = sp.Poly(moved, x)
        except Exception:
            poly = None

        if poly is not None and poly.degree() == 1:
            a, b = poly.all_coeffs()
            sol = sp.simplify(-b / a)
            if b != 0 and level != "concise":
                add_step("Isolate variable term", f"{_sympy_to_typst(a * x)} = {_sympy_to_typst(-b)}", f"{a*x} = {-b}")
            if a != 1 and level == "detailed":
                add_step("Divide by coefficient", f"{var} = ({_sympy_to_typst(-b)})/({_sympy_to_typst(a)})", f"{var} = ({-b})/({a})")
            add_step("Solution", f"{var} = {_sympy_to_typst(sol)}", f"{var} = {sol}")
        elif poly is not None and poly.degree() == 2:
            a, b, c = poly.all_coeffs()
            g, reduced = _common_factor_poly(moved, x)
            factored = sp.factor(moved)
            is_factored = factored != moved and isinstance(factored, sp.Mul) and len(_non_const_factors(factored, x)) >= 1
            if is_factored:
                if g != 1 and reduced != moved and level in ("standard", "detailed"):
                    add_step(
                        "Factor common terms",
                        f"{_sympy_to_typst(g)} ({_sympy_to_typst(reduced)}) = 0",
                        f"{g}*({reduced}) = 0",
                    )
                try:
                    is_monic_reduced = sp.Poly(reduced, x).LC() == 1
                except Exception:
                    is_monic_reduced = False
                fac_title = (
                    "Factor monic quadratic trinomial"
                    if (level == "detailed" and is_monic_reduced)
                    else "Factor quadratic"
                )
                add_step(fac_title, f"{_sympy_to_typst(factored)} = 0", f"{factored} = 0")
                if level == "detailed":
                    nf = _non_const_factors(factored, x)
                    if nf:
                        zpp_typst = ", quad ".join(f"{_sympy_to_typst(f)} = 0" for f in nf)
                        zpp_text = ", ".join(f"{f} = 0" for f in nf)
                        add_step("Zero product property", zpp_typst, zpp_text)
            else:
                work_poly = poly
                if g != 1 and reduced != moved and level in ("standard", "detailed"):
                    add_step(
                        "Factor common terms",
                        f"{_sympy_to_typst(g)} ({_sympy_to_typst(reduced)}) = 0",
                        f"{g}*({reduced}) = 0",
                    )
                    work_poly = sp.Poly(reduced, x)
                wa, wb, wc = work_poly.all_coeffs()
                disc = sp.simplify(wb**2 - 4 * wa * wc)
                if level == "detailed":
                    add_step(
                        "Identify coefficients",
                        f"a = {_sympy_to_typst(wa)}, quad b = {_sympy_to_typst(wb)}, quad c = {_sympy_to_typst(wc)}",
                        f"a = {wa}, b = {wb}, c = {wc}",
                    )
                if level in ("standard", "detailed"):
                    add_step(
                        "Compute discriminant",
                        f"Delta = ({_sympy_to_typst(wb)})^2 - 4({_sympy_to_typst(wa)})({_sympy_to_typst(wc)}) = {_sympy_to_typst(disc)}",
                        f"Delta = {disc}",
                    )
                add_step(
                    "Apply quadratic formula",
                    f"{var} = ({_sympy_to_typst(-wb)} plus.minus sqrt({_sympy_to_typst(disc)}))/({_sympy_to_typst(2 * wa)})",
                    f"{var} = ({-wb} +/- sqrt({disc})) / ({2*wa})",
                )
            sols = sp.solve(moved, x)
            if sols:
                sol_typst = ", quad ".join(f"{var} = {_sympy_to_typst(s)}" for s in sols)
                add_step("Solutions", sol_typst, ", ".join(f"{var} = {s}" for s in sols))
            else:
                add_step("No solutions", 'text("No real/symbolic solutions")', "No solutions")
        else:
            g, reduced = _common_factor_poly(moved, x)
            if g != 1 and reduced != moved and level in ("standard", "detailed"):
                add_step(
                    "Factor common terms",
                    f"{_sympy_to_typst(g)} ({_sympy_to_typst(reduced)}) = 0",
                    f"{g}*({reduced}) = 0",
                )
            factored = sp.factor(moved)
            if factored != moved:
                add_step("Factor expression", f"{_sympy_to_typst(factored)} = 0", f"{factored} = 0")
                if level == "detailed":
                    nf = _non_const_factors(factored, x)
                    if len(nf) > 1:
                        add_step(
                            "Zero product property",
                            ", quad ".join(f"{_sympy_to_typst(f)} = 0" for f in nf),
                            ", ".join(f"{f} = 0" for f in nf),
                        )
            sols = sp.solve(moved, x)
            if sols:
                sol_typst = ", quad ".join(f"{var} = {_sympy_to_typst(s)}" for s in sols)
                add_step("Solutions", sol_typst, ", ".join(f"{var} = {s}" for s in sols))
            else:
                add_step("No closed-form solution", 'text("No closed-form solution")', "No closed-form solution")
        return steps

    if op == "diff":
        add_step("Differentiate", f"d/(d {var}) ({_sympy_to_typst(expr)})", f"d/d{var} ({expr})")
        if level != "concise":
            if isinstance(expr, sp.Add):
                terms = list(expr.as_ordered_terms())
                rule_parts = [f"d/(d {var}) ({_sympy_to_typst(t)})" for t in terms]
                add_step("Apply sum rule", " + ".join(rule_parts), " + ".join(f"d/d{var}({t})" for t in terms))
                if level == "detailed":
                    d_terms = [sp.diff(t, x) for t in terms]
                    d_non_zero = [f"({_sympy_to_typst(dt)})" if dt != 0 else "0" for dt in d_terms]
                    add_step("Differentiate each term", " + ".join(d_non_zero), " + ".join(str(dt) for dt in d_terms))
            elif isinstance(expr, sp.Mul):
                coeff, rest = expr.as_coeff_Mul()
                if coeff != 1 and rest != 1:
                    add_step("Constant multiple rule", f"{_sympy_to_typst(coeff)} dot d/(d {var}) ({_sympy_to_typst(rest)})", f"{coeff} * d/d{var}({rest})")
                elif len(expr.args) == 2:
                    u, v = expr.args
                    du, dv = sp.diff(u, x), sp.diff(v, x)
                    if level == "detailed":
                        add_step("Product rule setup", f"d/(d {var})({_sympy_to_typst(u)}) dot ({_sympy_to_typst(v)}) + ({_sympy_to_typst(u)}) dot d/(d {var})({_sympy_to_typst(v)})", f"d/d{var}({u})*({v}) + ({u})*d/d{var}({v})")
                    add_step("Apply product rule", f"({_sympy_to_typst(du)})({_sympy_to_typst(v)}) + ({_sympy_to_typst(u)})({_sympy_to_typst(dv)})", f"({du})*({v}) + ({u})*({dv})")
            elif isinstance(expr, sp.Pow) and expr.args[0] != x and expr.args[0].has(x):
                u, n = expr.args
                du = sp.diff(u, x)
                add_step("Apply chain & power rule", f"{_sympy_to_typst(n)} ({_sympy_to_typst(u)})^({_sympy_to_typst(n - 1)}) dot ({_sympy_to_typst(du)})", f"{n}*({u})**({n-1}) * ({du})")
            elif isinstance(expr, sp.Function) and len(expr.args) == 1 and expr.args[0] != x:
                u = expr.args[0]
                du = sp.diff(u, x)
                u_sym = sp.Symbol("_u")
                outer_d = sp.diff(expr.func(u_sym), u_sym).subs(u_sym, u)
                add_step("Apply chain rule", f"({_sympy_to_typst(outer_d)}) dot ({_sympy_to_typst(du)})", f"({outer_d}) * ({du})")
        res = sp.simplify(sp.diff(expr, x))
        add_step("Simplify result", f"= {_sympy_to_typst(res)}", str(res))
        return steps

    if op == "integrate":
        add_step("Indefinite integral", f"integral ({_sympy_to_typst(expr)}) dif {var}", f"integral({expr}, {var})")
        if level != "concise":
            if isinstance(expr, sp.Add):
                terms = list(expr.as_ordered_terms())
                add_step("Apply linearity (sum rule)", " + ".join(f"integral ({_sympy_to_typst(t)}) dif {var}" for t in terms), " + ".join(f"int({t})" for t in terms))
                if level == "detailed":
                    i_terms = [sp.integrate(t, x) for t in terms]
                    add_step("Integrate each term", " + ".join(f"({_sympy_to_typst(it)})" for it in i_terms) + " + C", " + ".join(str(it) for it in i_terms) + " + C")
            elif isinstance(expr, sp.Mul):
                coeff, rest = expr.as_coeff_Mul()
                if coeff != 1 and rest != 1:
                    add_step("Pull out constant", f"{_sympy_to_typst(coeff)} integral ({_sympy_to_typst(rest)}) dif {var}", f"{coeff} * int({rest})")
        res = sp.simplify(sp.integrate(expr, x))
        add_step("Final antiderivative", f"= {_sympy_to_typst(res)} + C", f"{res} + C")
        return steps

    if op == "factor":
        add_step("Original expression", _sympy_to_typst(expr), str(expr))
        exp_e = sp.expand(expr)
        if exp_e != expr and level != "concise":
            add_step("Expand first", f"= {_sympy_to_typst(exp_e)}", str(exp_e))
        g, reduced = _common_factor_poly(exp_e, x)
        fac = sp.factor(exp_e)
        if g != 1 and reduced != exp_e and level in ("standard", "detailed") and sp.factor(reduced) != reduced:
            add_step("Factor common terms", f"= {_sympy_to_typst(g)} ({_sympy_to_typst(reduced)})", f"{g}*({reduced})")
        add_step("Factored form", f"= {_sympy_to_typst(fac)}", str(fac))
        return steps

    if op == "expand":
        add_step("Original expression", _sympy_to_typst(expr), str(expr))
        exp_e = sp.expand(expr)
        add_step("Expanded form", f"= {_sympy_to_typst(exp_e)}", str(exp_e))
        return steps

    if op == "taylor":
        add_step("Function", f"f({var}) = {_sympy_to_typst(expr)}", f"f({var}) = {expr}")
        if level == "detailed":
            add_step("Taylor series formula", f"P_5({var}) = sum_(k=0)^5 (f^((k))(0))/(k!) {var}^k", "P_5(x) = sum_{k=0}^5 f^(k)(0)/k! * x^k")
        if level != "concise":
            deriv_parts = []
            for k in range(4):
                dk = sp.diff(expr, x, k).subs(x, 0)
                if k == 0:
                    deriv_parts.append(f"f(0) = {_sympy_to_typst(dk)}")
                else:
                    primes = "'" * k
                    deriv_parts.append(f"f{primes}(0) = {_sympy_to_typst(dk)}")
            add_step("Derivatives at 0", ", quad ".join(deriv_parts), ", ".join(deriv_parts))
        poly = sp.series(expr, x, 0, 6).removeO()
        add_step("Taylor polynomial (order 5)", f"P_5({var}) = {_sympy_to_typst(poly)}", str(poly))
        return steps

    res = sp.simplify(expr)
    add_step("Result", _sympy_to_typst(res), str(res))
    return steps


class RiemannSumPlot(VGroup):
    """Plots f(x) from a SymPy expression string with n Riemann rectangles and Typst math title."""

    def __init__(
        self,
        expr_str: SymPyExpr = "x**2",
        a: Annotated[float, Range(-5.0, 5.0, 0.25), Label("Lower Bound (a)")] = 0.0,
        b: Annotated[float, Range(-4.0, 6.0, 0.25), Label("Upper Bound (b)")] = 2.0,
        n: Annotated[int, Range(2, 40, 1), Label("Rectangles (n)")] = 8,
        width: Annotated[float, Range(3.5, 9.5, 0.2), Label("Width")] = 6.0,
        height: Annotated[float, Range(2.2, 6.0, 0.2), Label("Height")] = 3.8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        x = sp.Symbol("x")
        expr = sp.sympify(expr_str)
        f = sp.lambdify(x, expr, "numpy")
        xs = np.linspace(a, b, 60)
        ys = np.broadcast_to(np.asarray(f(xs), dtype=float), xs.shape).copy()
        ymin, ymax = min(0.0, float(np.min(ys))), max(0.5, float(np.max(ys)) * 1.15)
        axes = Axes(
            x_range=(a - 0.2, b + 0.2, max(0.25, (b - a) / 4)),
            y_range=(ymin, ymax, max(0.25, (ymax - ymin) / 4)),
            width=width,
            height=height,
            axis_config={"stroke_color": "#7C86B0", "stroke_width": 2},
        )
        self.axes = axes
        self.add(axes)

        dx = (b - a) / max(1, int(n))
        approx = 0.0
        rects = VGroup()
        for i in range(int(n)):
            xi = a + (i + 0.5) * dx
            yi = float(f(xi))
            approx += yi * dx
            p0 = axes.c2p(a + i * dx, 0.0)
            p1 = axes.c2p(a + (i + 1) * dx, yi)
            rw = max(0.02, abs(p1[0] - p0[0]))
            rh = max(0.01, abs(p1[1] - p0[1]))
            r = Rectangle(width=rw, height=rh, fill_color="#5EEAD4", fill_opacity=0.38, stroke_color="#5EEAD4", stroke_width=1.2)
            r.move_to([(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, 0])
            rects.add(r)
        self.rects = rects
        self.add(rects)

        curve = VMobject(stroke_color="#F472B6", stroke_width=3.2)
        curve.set_points_as_corners([axes.c2p(float(gx), float(gy)) for gx, gy in zip(xs, ys)])
        self.add(curve)

        exact = float(sp.integrate(expr, (x, a, b)).evalf())
        tex_expr = _sympy_to_typst(expr)
        lbl = Typst(
            f'integral_({a:g})^({b:g}) {tex_expr} dif x approx {approx:.3f} quad ("exact" = {exact:.3f}, space n = {int(n)})',
            font_size=36,
            color=WHITE,
        )
        lbl.next_to(axes, UP, buff=0.22)
        self.add(lbl)


class TaylorApproxPlot(VGroup):
    """Plots f(x) alongside its SymPy Taylor polynomial of given order around x0 with Typst math title."""

    def __init__(
        self,
        expr_str: SymPyExpr = "sin(x)",
        order: Annotated[int, Range(1, 11, 1), Label("Degree")] = 5,
        x0: Annotated[float, Range(-3.0, 3.0, 0.25), Label("Center (x0)")] = 0.0,
        width: Annotated[float, Range(3.5, 9.5, 0.2), Label("Width")] = 6.2,
        height: Annotated[float, Range(2.2, 6.0, 0.2), Label("Height")] = 3.8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        x = sp.Symbol("x")
        expr = sp.sympify(expr_str)
        poly = sp.series(expr, x, x0, int(order) + 1).removeO()
        f = sp.lambdify(x, expr, "numpy")
        p = sp.lambdify(x, poly, "numpy")
        xs = np.linspace(x0 - 3.5, x0 + 3.5, 80)
        ys = np.clip(np.broadcast_to(np.asarray(f(xs), dtype=float), xs.shape).copy(), -3.5, 3.5)
        py = np.clip(np.broadcast_to(np.asarray(p(xs), dtype=float), xs.shape).copy(), -3.5, 3.5)
        axes = Axes(x_range=(x0 - 3.5, x0 + 3.5, 1.0), y_range=(-3.5, 3.5, 1.0), width=width, height=height, axis_config={"stroke_color": "#7C86B0"})
        c_true = VMobject(stroke_color="#5EEAD4", stroke_width=3.0)
        c_true.set_points_as_corners([axes.c2p(float(gx), float(gy)) for gx, gy in zip(xs, ys)])
        c_poly = VMobject(stroke_color="#FBBF24", stroke_width=3.0)
        c_poly.set_points_as_corners([axes.c2p(float(gx), float(gy)) for gx, gy in zip(xs, py)])
        poly_typst = _sympy_to_typst(poly)
        lbl = Typst(f"P_({int(order)})(x) = {poly_typst}", font_size=36, color=WHITE).next_to(axes, UP, buff=0.22)
        self.add(axes, c_true, c_poly, lbl)
`;

export const symCutPlugin = {
  id: "symcut",
  name: "SymCut",
  version: "0.4.0",
  official: true,
  icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 4c-2 0-3 1.5-3.4 4L11.4 16c-.4 2.5-1.4 4-3.4 4"/><line x1="8" y1="12" x2="16" y2="12"/></svg>`,
  category: "Symbolic Math",
  description: "Symbolic algebra & step-by-step calculus powered by SymPy: interactive CAS Workbench panel, Riemann sums, and Taylor polynomial visualizers.",
  pythonPackages: ["sympy"],
  pythonModule: { name: "symcut", code: SYMCUT_PY },
  mobjects: [
    { name: "RiemannSumPlot", category: "SymCut", positional: ['"x**2"'], defaults: { a: "0.0", b: "2.0", n: "8" }, desc: "SymPy Riemann sum rectangles + exact integral", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><rect x="8" y="15" width="7" height="6" fill="rgba(94,234,212,0.4)" stroke="#5eead4" stroke-width="1"/><rect x="16" y="11" width="7" height="10" fill="rgba(94,234,212,0.4)" stroke="#5eead4" stroke-width="1"/><rect x="24" y="7" width="7" height="14" fill="rgba(94,234,212,0.4)" stroke="#5eead4" stroke-width="1"/><rect x="32" y="4" width="7" height="17" fill="rgba(94,234,212,0.4)" stroke="#5eead4" stroke-width="1"/><path d="M6 20 Q24 14 42 3" fill="none" stroke="#f472b6" stroke-width="1.6"/></svg>` },
    { name: "TaylorApproxPlot", category: "SymCut", positional: ['"sin(x)"'], defaults: { order: "5", x0: "0.0" }, desc: "Function vs SymPy Taylor polynomial", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><path d="M4 16 Q14 4 24 12 T44 8" fill="none" stroke="#5eead4" stroke-width="1.6"/><path d="M4 20 Q16 2 24 12 T44 4" fill="none" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="3 2"/></svg>` },
  ],
  exampleScene: `from datacut import *\nfrom symcut import RiemannSumPlot, TaylorApproxPlot\n\nclass SymCutDemo(Scene):\n    def construct(self):\n        r = RiemannSumPlot("x**2", a=0, b=2, n=10)\n        self.play(FadeIn(r), run_time=0.7)\n        self.wait(1.0)\n        t = TaylorApproxPlot("sin(x)", order=5)\n        self.play(FadeOut(r), run_time=0.4)\n        self.play(FadeIn(t), run_time=0.7)\n        self.wait(1.2)\n`,
  async setup(api) {
    // Dedicated Visual Inspector widget for SymPyExpr
    api.registerParamWidget("sympy_expr", (container, { value, commit }) => {
      const clean = String(value || '"x**2"').replace(/^["']|["']$/g, "");
      const inp = el("input", { class: "adc-input", value: clean, placeholder: "e.g. sin(x) or x**2" });
      inp.addEventListener("change", () => commit(JSON.stringify(inp.value.trim() || "x**2")));
      const chips = el("div", { class: "adc-actions", style: "margin-top:4px;" });
      for (const expr of ["x**2", "sin(x)", "cos(x)", "exp(-x**2)"]) {
        const b = el("button", { class: "adc-btn", type: "button", text: expr, style: "padding:2px 6px;font-size:10.5px;" });
        b.addEventListener("click", () => {
          inp.value = expr;
          commit(JSON.stringify(expr));
        });
        chips.append(b);
      }
      container.append(inp, chips);
    });
    const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M10.5 2.5c-1.5 0-2 1-2.2 2.5L7.7 11c-.2 1.5-.7 2.5-2.2 2.5"/><line x1="5.5" y1="8" x2="10.5" y2="8"/></svg>`;
    api.registerSidebarPanel({
      id: "cas",
      title: "CAS Workbench",
      icon,
      description: "Compute derivatives, integrals, Taylor series, and factorizations in SymPy and insert them into your scene.",
      mount(body) {
        const exprIn = el("input", { class: "adc-input", value: "2*x**2 - 10*x + 12 = 0", placeholder: "Expression f(x) or equation lhs = rhs", "aria-label": "SymPy expression or equation" });
        const verbSel = el("select", { class: "adc-input", "aria-label": "Step verbosity" },
          el("option", { value: "concise", text: "Concise (key steps)" }),
          el("option", { value: "standard", text: "Standard" }),
          el("option", { value: "detailed", text: "Detailed (expanded)", selected: true }),
        );
        verbSel.value = "detailed";
        const outBox = el("div", { class: "adc-output", style: "max-height:190px;overflow-y:auto;white-space:pre-wrap;line-height:1.45;" }, "Click an operation to see step-by-step solution…");
        const ops = [
          ["Solve = 0", "solve"],
          ["Diff d/dx", "diff"],
          ["Integrate ∫", "integrate"],
          ["Factor", "factor"],
          ["Expand", "expand"],
          ["Taylor (5)", "taylor"],
        ];
        const btnGrid = el("div", { class: "adc-grid-3" });
        let lastSteps = [];
        let lastTypst = "";
        let lastOp = null;

        async function runStepOp(op) {
          lastOp = op;
          const expr = exprIn.value.trim() || "x**2";
          const verbosity = verbSel.value || "detailed";
          try {
            const raw = await api.runPython(`
import json
from symcut import step_by_step
steps = step_by_step(${JSON.stringify(expr)}, ${JSON.stringify(op)}, verbosity=${JSON.stringify(verbosity)})
json.dumps(steps)
`);
            const steps = JSON.parse(String(raw));
            lastSteps = Array.isArray(steps) ? steps : [];
            lastTypst = lastSteps.length ? lastSteps[lastSteps.length - 1].typst : "";
            outBox.textContent = lastSteps.length
              ? lastSteps.map((s, i) => `${i + 1}. ${s.title}\n   ${s.text}`).join("\n\n")
              : "No steps generated.";
          } catch (err) {
            lastSteps = [];
            outBox.textContent = "Error: " + (err?.message || err);
          }
        }

        verbSel.addEventListener("change", () => {
          if (lastOp) runStepOp(lastOp);
        });

        for (const [lbl, op] of ops) {
          const b = el("button", { class: "adc-btn", type: "button", text: lbl });
          b.addEventListener("click", () => runStepOp(op));
          btnGrid.append(b);
        }
        const insStepsBtn = el("button", { class: "adc-btn primary full", type: "button", text: "+ Insert Step-by-Step (Typst)" });
        insStepsBtn.addEventListener("click", async () => {
          if (!lastSteps.length) {
            await runStepOp(lastOp || "solve");
          }
          if (!lastSteps.length) return;
          const lines = [];
          const vars = [];
          lastSteps.forEach((st, i) => {
            const v = `step_${i + 1}`;
            vars.push(v);
            const col = i === lastSteps.length - 1 ? '"#5EEAD4"' : "WHITE";
            lines.push(`${v} = Typst(${JSON.stringify(st.typst)}, font_size=36, color=${col})`);
          });
          lines.push(`steps_group = VGroup(${vars.join(", ")}).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(ORIGIN)`);
          vars.forEach((v, i) => {
            lines.push(`self.play(Write(${v}), run_time=0.8)`);
            if (i < vars.length - 1) lines.push("self.wait(0.35)");
          });
          api.insertCode(lines.join("\n"));
          api.showToast(`Inserted ${lastSteps.length} Typst steps into scene.`, 2200);
        });
        const insBtn = el("button", { class: "adc-btn full", type: "button", text: "+ Insert Final Result (Typst)" });
        insBtn.addEventListener("click", () => {
          const formula = lastTypst || (exprIn.value.trim() || "x^2").replace(/\*\*/g, "^").replace(/\*/g, " ");
          api.insertCode(`sym_res = Typst(${JSON.stringify(formula)}, font_size=40, color="#5EEAD4")\nself.play(Write(sym_res))`);
          api.showToast("Inserted SymPy Typst formula into scene.", 2000);
        });
        const riemannBtn = el("button", { class: "adc-btn full", type: "button", text: "+ Insert RiemannSumPlot" });
        riemannBtn.addEventListener("click", () => {
          const rawExpr = (exprIn.value.trim() || "x**2").split("=")[0].trim() || "x**2";
          api.insertCode(`from symcut import RiemannSumPlot\nriemann = RiemannSumPlot(${JSON.stringify(rawExpr)}, a=0, b=2, n=10)\nself.play(FadeIn(riemann))`);
          api.showToast("Inserted RiemannSumPlot.", 2000);
        });
        body.append(
          el("div", { class: "adc-field" },
            el("label", { class: "adc-field-label", text: "Expression f(x) or Equation" }),
            exprIn,
          ),
          el("div", { class: "adc-field" },
            el("label", { class: "adc-field-label", text: "Verbosity" }),
            verbSel,
          ),
          btnGrid,
          el("div", { class: "adc-field" },
            el("label", { class: "adc-field-label", text: "Step-by-Step Solution" }),
            outBox,
          ),
          insStepsBtn,
          insBtn,
          riemannBtn,
        );
      },
    });
  },
};

// =========================================================================
// 2. PhysicsCut (ODE & 2D Mechanics Simulations via SciPy)
// =========================================================================
const PHYSICSCUT_PY = `"""PhysicsCut — Official 3D Rigid-Body & ODE Mechanics Mobjects for DataCut."""
from __future__ import annotations

__editor_category__ = "PhysicsCut"
__all__ = [
    "RigidBodySimulation3D",
    "ODESystemPlot",
    "RunODE",
    "PhysicsWorld3D",
]

import math
from typing import Annotated, Any, Literal
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from datacut import Animation, Axes, Circle, Cube, Dot, Group, Line, Mobject, RoundedRectangle, Sphere, Square, Text, Typst, UP, VGroup, VMobject, ValueTracker, WHITE
from datacut.typing import Hidden, Label, ManimColor, Range, Vect3, Widget, editor_method

ODEExpr = Annotated[str, Widget("sympy_expr"), Label("Expression")]


class ODESystemPlot(Group):
    """General-purpose animated 2D ODE system solver (SciPy solve_ivp + SymPy).
    Integrates any dx/dt = dx_expr, dy/dt = dy_expr (or custom Python callable rhs(t, [x, y]))
    with a live moving state particle, growing trajectory trail, velocity tangent vector,
    and timeline-scrubbable ValueTracker."""

    def __init__(
        self,
        dx_expr: Annotated[str, Label("dx/dt (x, y, t)")] = "y",
        dy_expr: Annotated[str, Label("dy/dt (x, y, t)")] = "-4.0 * x - 0.35 * y",
        x0: Annotated[float, Range(-10.0, 10.0, 0.1), Label("Initial x₀")] = 2.0,
        y0: Annotated[float, Range(-10.0, 10.0, 0.1), Label("Initial y₀")] = 0.0,
        duration: Annotated[float, Range(1.0, 30.0, 0.5), Label("Duration (s)")] = 10.0,
        mode: Annotated[Literal["phase", "time_x"], Label("Plot Mode")] = "phase",
        t: Annotated[float, Range(0.0, 30.0, 0.05), Label("Time (s)")] = 0.0,
        auto_play: Annotated[bool, Label("Auto Play")] = True,
        speed: Annotated[float, Range(0.2, 5.0, 0.1), Label("Speed")] = 1.0,
        loop: Annotated[bool, Label("Loop")] = False,
        show_velocity: Annotated[bool, Label("Velocity Vector")] = True,
        width: Annotated[float, Range(3.5, 9.5, 0.2), Label("Width")] = 6.2,
        height: Annotated[float, Range(2.2, 6.0, 0.2), Label("Height")] = 3.8,
        trail_color: ManimColor = "#5EEAD4",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        rhs: Annotated[Any, Hidden()] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.duration = float(duration)
        self._auto_play = bool(auto_play)
        self._speed = float(speed)
        self._loop = bool(loop)
        self._show_velocity = bool(show_velocity)
        self._mode = mode

        if callable(rhs):
            ode_fn = rhs
            title_plain = "ODE System"
            title_typst = 'bold("ODE System")'
        else:
            x_sym, y_sym, t_sym = sp.symbols("x y t")
            fx = sp.sympify(dx_expr)
            fy = sp.sympify(dy_expr)
            fn_x = sp.lambdify((t_sym, x_sym, y_sym), fx, "numpy")
            fn_y = sp.lambdify((t_sym, x_sym, y_sym), fy, "numpy")

            def ode_fn(ti, s):
                return [float(fn_x(ti, s[0], s[1])), float(fn_y(ti, s[0], s[1]))]

            title_plain = f"dx/dt = {dx_expr},  dy/dt = {dy_expr}"
            title_typst = f"x' = {dx_expr.replace('**', '^').replace('*', ' ')}, quad y' = {dy_expr.replace('**', '^').replace('*', ' ')}"

        sol = solve_ivp(ode_fn, (0.0, self.duration), [float(x0), float(y0)], t_eval=np.linspace(0.0, self.duration, 240))
        self._ts = sol.t.astype(float)
        self._xs = sol.y[0].astype(float)
        self._ys = sol.y[1].astype(float)
        # Derivatives along the solution for velocity tangent arrows
        dxy = np.array([ode_fn(float(ti), [float(xi), float(yi)]) for ti, xi, yi in zip(self._ts, self._xs, self._ys)], dtype=float)
        self._dxs = dxy[:, 0]
        self._dys = dxy[:, 1]
        self._v_scale = max(1e-3, float(np.max(np.hypot(self._dxs, self._dys))))

        if mode == "time_x":
            px_vals, py_vals = self._ts, self._xs
        else:
            px_vals, py_vals = self._xs, self._ys

        xmin, xmax = float(np.min(px_vals)), float(np.max(px_vals))
        ymin, ymax = float(np.min(py_vals)), float(np.max(py_vals))
        xpad = max(0.35, (xmax - xmin) * 0.14)
        ypad = max(0.35, (ymax - ymin) * 0.14)
        x0_b, x1_b = xmin - xpad, xmax + xpad
        y0_b, y1_b = ymin - ypad, ymax + ypad

        axes = Axes(
            x_range=(x0_b, x1_b, max(0.25, (x1_b - x0_b) / 5)),
            y_range=(y0_b, y1_b, max(0.25, (y1_b - y0_b) / 4)),
            width=width,
            height=height,
            axis_config={"stroke_color": "#7C86B0"},
        )
        self.axes = axes
        self._px_vals = px_vals
        self._py_vals = py_vals

        guide = VMobject(stroke_color="#334155", stroke_width=2.0, stroke_opacity=0.65)
        guide.set_points_as_corners([axes.c2p(float(gx), float(gy)) for gx, gy in zip(px_vals, py_vals)])
        self.guide = guide
        self.trail = VMobject(stroke_color=trail_color, stroke_width=3.2)
        self.particle = Dot(axes.c2p(float(px_vals[0]), float(py_vals[0])), radius=0.11, fill_color="#F472B6")
        self.vel_arrow = Line(axes.c2p(float(px_vals[0]), float(py_vals[0])), axes.c2p(float(px_vals[0]), float(py_vals[0])) + np.array([0.4, 0.0, 0.0]), stroke_color="#FBBF24", stroke_width=2.8)
        self.t_tracker = ValueTracker(float(t))

        if use_typst:
            lbl = Typst(title_typst, font_size=30, color=WHITE).next_to(axes, UP, buff=0.2)
        else:
            lbl = Text(title_plain[:58], font_size=18, color=WHITE, weight="BOLD").next_to(axes, UP, buff=0.18)

        self.add(axes, guide, self.trail, self.vel_arrow, self.particle, lbl, self.t_tracker)
        self._sync_time(float(t))

        def _ode_updater(m, dt):
            if m._auto_play and dt > 0:
                nt = float(m.t_tracker.get_value()) + float(dt) * m._speed
                if m._loop and m.duration > 0:
                    nt = nt % m.duration
                else:
                    nt = min(m.duration, nt)
                m.t_tracker.set_value(nt)
            m._sync_time(float(m.t_tracker.get_value()))

        self.add_updater(_ode_updater)

    def _sync_time(self, t_val: float):
        tc = max(0.0, min(self.duration, float(t_val)))
        px = float(np.interp(tc, self._ts, self._px_vals))
        py = float(np.interp(tc, self._ts, self._py_vals))
        pos = self.axes.c2p(px, py)
        self.particle.move_to(pos)
        mask = self._ts <= tc
        pts = [self.axes.c2p(float(gx), float(gy)) for gx, gy in zip(self._px_vals[mask], self._py_vals[mask])]
        pts.append(pos)
        if len(pts) < 2:
            pts = [pos, pos + np.array([1e-4, 0.0, 0.0])]
        self.trail.set_points_as_corners(pts)
        if self._show_velocity and self._mode == "phase":
            vx = float(np.interp(tc, self._ts, self._dxs))
            vy = float(np.interp(tc, self._ts, self._dys))
            v_vec = np.array([vx / self._v_scale, vy / self._v_scale, 0.0]) * 1.1
            self.vel_arrow.put_start_and_end_on(pos, pos + v_vec)
            self.vel_arrow.set_stroke(opacity=0.95)
        else:
            self.vel_arrow.set_stroke(opacity=0.0)

    @editor_method(category="Simulation", label="Set Time")
    def set_time(self, t: Annotated[float, Range(0.0, 30.0, 0.05), Label("Time (s)")] = 0.0):
        self.t_tracker.set_value(max(0.0, min(self.duration, float(t))))
        self._sync_time(float(self.t_tracker.get_value()))
        return self


class RunODE(Animation):
    """Animate an ODESystemPlot along its integrated trajectory."""

    def __init__(
        self,
        mobject: ODESystemPlot,
        run_time: Annotated[float, Range(0.5, 15.0, 0.25), Label("Run Time")] = 3.5,
        **kwargs,
    ):
        super().__init__(mobject, run_time=run_time, **kwargs)

    def begin(self) -> None:
        self._prev_auto = getattr(self.mobject, "_auto_play", False)
        self.mobject._auto_play = False
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        t_val = float(alpha) * float(getattr(self.mobject, "duration", 10.0))
        self.mobject.set_time(t_val)
class PhysicsWorld3D:
    """Real 3D rigid-body physics world powered by Rapier3D (WASM) in the browser,
    with an automatic pure-NumPy 3D fallback for offline/desktop runs.
    Uses DataCut's 3D coordinate system where +Z is UP."""

    def __init__(self, gravity=(0.0, 0.0, -9.81)):
        self.gravity = tuple(float(c) for c in gravity)
        self._rapier = None
        self._world = None
        self._bodies = []
        try:
            from js import window, Object as JsObject
            from pyodide.ffi import to_js
            R = getattr(window, "__datacutRapier3D", None)
            if R is not None:
                self._rapier = R
                grav = to_js(
                    {"x": self.gravity[0], "y": self.gravity[1], "z": self.gravity[2]},
                    dict_converter=JsObject.fromEntries,
                )
                self._world = R.World.new(grav)
        except Exception:
            self._rapier = None
            self._world = None
        self._ground_z = -1.5

    def add_ground(self, z: float = -1.5, restitution: float = 0.55, friction: float = 0.65):
        self._ground_z = float(z)
        if self._rapier is not None and self._world is not None:
            cd = (
                self._rapier.ColliderDesc.cuboid(20.0, 20.0, 0.1)
                .setTranslation(0.0, 0.0, float(z) - 0.1)
                .setRestitution(float(restitution))
                .setFriction(float(friction))
            )
            self._world.createCollider(cd)
        return self

    def add_sphere(self, pos=(0.0, 0.0, 2.0), radius: float = 0.45, restitution: float = 0.72, velocity=(0.0, 0.0, 0.0), density: float = 1.5, friction: float = 0.5, static: bool = False):
        pos = [float(p) for p in pos]
        vel = [float(v) for v in velocity]
        if self._rapier is not None and self._world is not None:
            rb_desc = self._rapier.RigidBodyDesc.fixed() if static else self._rapier.RigidBodyDesc.dynamic()
            rb_desc = rb_desc.setTranslation(pos[0], pos[1], pos[2])
            if not static:
                rb_desc = rb_desc.setLinvel(vel[0], vel[1], vel[2])
            rb = self._world.createRigidBody(rb_desc)
            cd = self._rapier.ColliderDesc.ball(float(radius)).setRestitution(float(restitution)).setDensity(float(density)).setFriction(float(friction))
            self._world.createCollider(cd, rb)
            entry = {"kind": "sphere", "radius": float(radius), "rb": rb, "pos": pos, "vel": vel, "e": float(restitution), "static": bool(static), "mob": None, "base_pts": None, "removed": False}
        else:
            entry = {"kind": "sphere", "radius": float(radius), "rb": None, "pos": list(pos), "vel": list(vel), "e": float(restitution), "static": bool(static), "mob": None, "base_pts": None, "removed": False}
        self._bodies.append(entry)
        return len(self._bodies) - 1

    def add_box(self, pos=(0.0, 0.0, 2.0), half_extents=(0.35, 0.35, 0.35), restitution: float = 0.45, velocity=(0.0, 0.0, 0.0), density: float = 1.0, friction: float = 0.6, static: bool = False):
        pos = [float(p) for p in pos]
        vel = [float(v) for v in velocity]
        he = [float(h) for h in half_extents]
        if self._rapier is not None and self._world is not None:
            rb_desc = self._rapier.RigidBodyDesc.fixed() if static else self._rapier.RigidBodyDesc.dynamic()
            rb_desc = rb_desc.setTranslation(pos[0], pos[1], pos[2])
            if not static:
                rb_desc = rb_desc.setLinvel(vel[0], vel[1], vel[2])
            rb = self._world.createRigidBody(rb_desc)
            cd = self._rapier.ColliderDesc.cuboid(he[0], he[1], he[2]).setRestitution(float(restitution)).setDensity(float(density)).setFriction(float(friction))
            self._world.createCollider(cd, rb)
            entry = {"kind": "box", "he": he, "rb": rb, "pos": pos, "vel": vel, "e": float(restitution), "static": bool(static), "mob": None, "base_pts": None, "removed": False}
        else:
            entry = {"kind": "box", "he": he, "rb": None, "pos": list(pos), "vel": list(vel), "e": float(restitution), "static": bool(static), "mob": None, "base_pts": None, "removed": False}
        self._bodies.append(entry)
        return len(self._bodies) - 1

    def attach_mobject(self, idx: int, mobject):
        """Bind any 3D Mobject (regardless of its initial position) to rigid body idx."""
        b = self._bodies[idx]
        center = np.array(mobject.get_center(), dtype=float)
        members = list(mobject.family_members_with_points())
        b["mob"] = mobject
        b["members"] = members
        b["base_pts"] = [sm.get_points().copy() - center for sm in members]
        self._sync_one(idx)
        return mobject

    def find_body(self, mobject_or_idx):
        if isinstance(mobject_or_idx, int):
            if 0 <= mobject_or_idx < len(self._bodies) and not self._bodies[mobject_or_idx].get("removed"):
                return mobject_or_idx
            return None
        for i, b in enumerate(self._bodies):
            if not b.get("removed") and b.get("mob") is mobject_or_idx:
                return i
        return None

    def remove_body(self, mobject_or_idx):
        idx = self.find_body(mobject_or_idx)
        if idx is None:
            return False
        b = self._bodies[idx]
        if b.get("rb") is not None and self._world is not None:
            try:
                self._world.removeRigidBody(b["rb"])
            except Exception:
                pass
        b["rb"] = None
        b["mob"] = None
        b["removed"] = True
        return True

    def apply_impulse(self, mobject_or_idx, impulse=(0.0, 0.0, 5.0)):
        idx = self.find_body(mobject_or_idx)
        if idx is None:
            return False
        ix, iy, iz = [float(v) for v in impulse]
        b = self._bodies[idx]
        if b.get("rb") is not None:
            b["rb"].applyImpulse({"x": ix, "y": iy, "z": iz}, True)
        else:
            b["vel"][0] += ix
            b["vel"][1] += iy
            b["vel"][2] += iz
        return True

    def set_velocity(self, mobject_or_idx, velocity=(0.0, 0.0, 0.0)):
        idx = self.find_body(mobject_or_idx)
        if idx is None:
            return False
        vx, vy, vz = [float(v) for v in velocity]
        b = self._bodies[idx]
        if b.get("rb") is not None:
            b["rb"].setLinvel({"x": vx, "y": vy, "z": vz}, True)
        else:
            b["vel"] = [vx, vy, vz]
        return True

    def step(self, dt: float = 1.0 / 60.0):
        if self._world is not None:
            self._world.timestep = float(dt)
            self._world.step()
        else:
            gx, gy, gz = self.gravity
            for b in self._bodies:
                if b.get("removed") or b.get("static"):
                    continue
                b["vel"][0] += gx * dt
                b["vel"][1] += gy * dt
                b["vel"][2] += gz * dt
                for i in range(3):
                    b["pos"][i] += b["vel"][i] * dt
                r = b.get("radius", b.get("he", [0.35, 0.35, 0.35])[2])
                if b["pos"][2] - r < self._ground_z:
                    b["pos"][2] = self._ground_z + r
                    b["vel"][2] = abs(b["vel"][2]) * b["e"]

    def body_position(self, idx: int):
        b = self._bodies[idx]
        if b["rb"] is not None:
            t = b["rb"].translation()
            return np.array([float(t.x), float(t.y), float(t.z)], dtype=float)
        return np.array(b["pos"], dtype=float)

    def body_rot_matrix(self, idx: int):
        b = self._bodies[idx]
        if b["rb"] is not None:
            q = b["rb"].rotation()
            x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
            return np.array([
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ], dtype=float)
        return np.eye(3, dtype=float)

    def _sync_one(self, idx: int):
        b = self._bodies[idx]
        if b.get("removed") or b["mob"] is None:
            return
        pos = self.body_position(idx)
        rot_T = self.body_rot_matrix(idx).T
        for sm, base in zip(b["members"], b["base_pts"]):
            sm.set_points(base @ rot_T + pos)

    def sync_mobjects(self):
        for idx in range(len(self._bodies)):
            self._sync_one(idx)

    def capture_poses(self):
        """Capture a lightweight snapshot of all active body poses (pos, rot_T) for timeline scrubbing."""
        poses = {}
        for idx, b in enumerate(self._bodies):
            if b.get("removed") or b["mob"] is None:
                continue
            poses[idx] = (self.body_position(idx).copy(), self.body_rot_matrix(idx).T.copy())
        return poses

    def apply_poses(self, poses):
        """Apply a recorded pose dict (or interpolated poses) directly to bound Mobjects."""
        for idx, (pos, rot_T) in poses.items():
            if idx >= len(self._bodies):
                continue
            b = self._bodies[idx]
            if b.get("mob") is None or b.get("members") is None:
                continue
            for sm, base in zip(b["members"], b["base_pts"]):
                sm.set_points(base @ rot_T + pos)


class RigidBodySimulation3D(Group):
    """General-purpose 3D rigid-body physics simulation (Rapier3D WASM) with full timeline scrubbing support.
    Pass any Mobjects (Cube, Sphere, Prism, etc.) at initialization, and dynamically
    add_body() / remove_body() / apply_impulse() / set_velocity() at any time."""

    def __init__(
        self,
        *mobjects: Mobject,
        gravity: Annotated[float, Range(-25.0, 0.0, 0.1), Label("Gravity Z")] = -9.81,
        floor_z: Annotated[float, Range(-4.0, 1.0, 0.1), Label("Floor Z")] = -1.5,
        restitution: Annotated[float, Range(0.0, 0.98, 0.05), Label("Bounciness")] = 0.55,
        friction: Annotated[float, Range(0.0, 1.5, 0.05), Label("Friction")] = 0.6,
        show_floor: Annotated[bool, Label("Show Floor")] = True,
        floor_size: Annotated[float, Range(4.0, 18.0, 0.5), Label("Floor Size")] = 9.6,
        floor_color: ManimColor = "#1E293B",
        substeps: Annotated[int, Range(1, 6, 1), Label("Substeps")] = 2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.default_restitution = float(restitution)
        self.default_friction = float(friction)
        self.substeps = max(1, int(substeps))
        self.world = PhysicsWorld3D(gravity=(0.0, 0.0, float(gravity)))
        self.world.add_ground(z=float(floor_z), restitution=float(restitution), friction=float(friction))
        self.bodies = []
        # ValueTracker is a submobject so DataCut's Timeline snapshots automatically save & restore sim_t on scrub!
        self._sim_clock = ValueTracker(0.0)
        self.add(self._sim_clock)
        self._max_sim_t = 0.0
        self._history_t = [0.0]
        self._history_poses = [{}]

        if show_floor:
            floor = Square(side_length=float(floor_size), fill_color=floor_color, fill_opacity=0.88, stroke_color="#475569", stroke_width=1.5)
            floor.move_to([0.0, 0.0, float(floor_z)])
            half = float(floor_size) * 0.44
            grid = VGroup()
            for g in np.linspace(-half, half, 9):
                grid.add(Line([g, -half, float(floor_z) + 0.01], [g, half, float(floor_z) + 0.01], stroke_color="#334155", stroke_width=0.9))
                grid.add(Line([-half, g, float(floor_z) + 0.01], [half, g, float(floor_z) + 0.01], stroke_color="#334155", stroke_width=0.9))
            self.floor = floor
            self.grid = grid
            self.add(floor, grid)

        for mob in mobjects:
            self.add_body(mob)

        self._history_poses[0] = self.world.capture_poses()

        def _apply_history_at(t: float):
            ts = self._history_t
            if not ts:
                return
            if t <= ts[0]:
                self.world.apply_poses(self._history_poses[0])
                return
            if t >= ts[-1]:
                self.world.apply_poses(self._history_poses[-1])
                return
            lo, hi = 0, len(ts) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if ts[mid] <= t:
                    lo = mid
                else:
                    hi = mid
            t0, t1 = ts[lo], ts[hi]
            alpha = (t - t0) / max(1e-9, t1 - t0)
            p0 = self._history_poses[lo]
            p1 = self._history_poses[hi]
            blended = {}
            for idx, (pos1, rot1) in p1.items():
                if idx in p0:
                    pos0, rot0 = p0[idx]
                    pos = pos0 * (1.0 - alpha) + pos1 * alpha
                    rot = rot0 if alpha < 0.5 else rot1
                    blended[idx] = (pos, rot)
                else:
                    blended[idx] = (pos1, rot1)
            self.world.apply_poses(blended)

        def _step_updater(m, dt):
            dt_clamped = min(max(float(dt), 0.0), 0.05)
            if dt_clamped <= 0.0:
                return
            cur_t = float(self._sim_clock.get_value())
            next_t = cur_t + dt_clamped
            self._sim_clock.set_value(next_t)
            if next_t <= self._max_sim_t + 1e-6:
                _apply_history_at(next_t)
                return
            step_span = next_t - self._max_sim_t
            sub_dt = step_span / self.substeps
            for _ in range(self.substeps):
                self.world.step(sub_dt)
            self.world.sync_mobjects()
            self._max_sim_t = next_t
            self._history_t.append(next_t)
            self._history_poses.append(self.world.capture_poses())

        self.apply_depth_test()
        self._physics_updater = _step_updater

    @editor_method(category="Simulation", label="Add Body", animatable=False)
    def add_body(
        self,
        mobject: Mobject,
        shape: Annotated[Literal["auto", "box", "sphere"], Label("Collider Shape")] = "auto",
        velocity: Annotated[Vect3, Label("Initial Velocity")] = (0.0, 0.0, 0.0),
        density: Annotated[float, Range(0.1, 20.0, 0.1), Label("Density")] = 1.0,
        restitution: Annotated[float | None, Range(0.0, 0.98, 0.05), Label("Bounciness")] = None,
        friction: Annotated[float | None, Range(0.0, 1.5, 0.05), Label("Friction")] = None,
        static: Annotated[bool, Label("Static")] = False,
    ):
        """Add any Mobject to the 3D rigid-body simulation (auto-detects box/sphere collider)."""
        pos = tuple(float(v) for v in mobject.get_center())
        w = max(0.08, float(mobject.get_width()))
        h = max(0.08, float(mobject.get_height()))
        d = max(0.08, float(mobject.get_depth()))
        e = self.default_restitution if restitution is None else float(restitution)
        mu = self.default_friction if friction is None else float(friction)
        cls_name = type(mobject).__name__.lower()
        use_sphere = (shape == "sphere") or (shape == "auto" and ("sphere" in cls_name or "ball" in cls_name or "dot" in cls_name))
        if use_sphere:
            radius = max(w, h, d) / 2.0
            bid = self.world.add_sphere(pos=pos, radius=radius, restitution=e, velocity=velocity, density=float(density), friction=mu, static=bool(static))
        else:
            bid = self.world.add_box(pos=pos, half_extents=(w / 2.0, h / 2.0, d / 2.0), restitution=e, velocity=velocity, density=float(density), friction=mu, static=bool(static))
        self.world.attach_mobject(bid, mobject)
        mobject.apply_depth_test()
        if mobject not in self.submobjects:
            self.add(mobject)
        if mobject not in self.bodies:
            self.bodies.append(mobject)
        if self._history_poses:
            self._history_poses[-1] = self.world.capture_poses()
        return mobject

    @editor_method(category="Simulation", label="Remove Body", animatable=False)
    def remove_body(self, mobject: Mobject):
        """Remove a Mobject from both the 3D physics world and the scene group."""
        self.world.remove_body(mobject)
        if mobject in self.bodies:
            self.bodies.remove(mobject)
        if mobject in self.submobjects:
            self.remove(mobject)
        if self._history_poses:
            self._history_poses[-1] = self.world.capture_poses()
        return self

    @editor_method(category="Simulation", label="Apply Impulse", animatable=False)
    def apply_impulse(
        self,
        mobject: Mobject,
        impulse: Annotated[Vect3, Label("Impulse (X, Y, Z)")] = (0.0, 0.0, 5.0),
    ):
        """Apply an instantaneous 3D impulse (dx, dy, dz) to a simulated Mobject."""
        self.world.apply_impulse(mobject, impulse)
        return self

    @editor_method(category="Simulation", label="Set Velocity", animatable=False)
    def set_velocity(
        self,
        mobject: Mobject,
        velocity: Annotated[Vect3, Label("Velocity (X, Y, Z)")] = (0.0, 0.0, 0.0),
    ):
        """Set the 3D linear velocity (vx, vy, vz) of a simulated Mobject."""
        self.world.set_velocity(mobject, velocity)
        return self

    @editor_method(category="Simulation", label="Start", animatable=False)
    def start(self):
        self.add_updater(self._physics_updater)
        return self

    @editor_method(category="Simulation", label="Stop", animatable=False)
    def stop(self):
        self.remove_updater(self._physics_updater)
        return self
`;

export const physicsCutPlugin = {
  id: "physicscut",
  name: "PhysicsCut",
  version: "0.4.0",
  official: true,
  icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="2" fill="currentColor"/><ellipse cx="12" cy="12" rx="9" ry="3.8" transform="rotate(35 12 12)"/><ellipse cx="12" cy="12" rx="9" ry="3.8" transform="rotate(-35 12 12)"/></svg>`,
  category: "Physics",
  description: "Live 3D rigid-body physics engine (Rapier3D WASM) + ODE mechanics (SciPy & SymPy): real-time 3D collisions, tumbling cubes, gravity, and Physics Lab panel.",
  pythonPackages: ["scipy", "sympy"],
  pythonModule: { name: "physicscut", code: PHYSICSCUT_PY },
  mobjects: [
    { name: "RigidBodySimulation3D", category: "PhysicsCut", positional: [], defaults: { floor_z: "-1.5", gravity: "-9.81" }, desc: "General 3D Rapier3D rigid-body simulation for any Mobjects (add_body / remove_body)", is_vmobject: false, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><line x1="4" y1="21" x2="44" y2="21" stroke="#64748b" stroke-width="1.4"/><circle cx="11" cy="12" r="4.5" fill="#fbbf24"/><rect x="24" y="14" width="6" height="6" fill="#38bdf8" stroke="#0f172a" stroke-width="0.8"/><rect x="31" y="14" width="6" height="6" fill="#818cf8" stroke="#0f172a" stroke-width="0.8"/><rect x="27.5" y="7.5" width="6" height="6" fill="#f472b6" stroke="#0f172a" stroke-width="0.8"/></svg>` },
    { name: "ODESystemPlot", category: "PhysicsCut", positional: [], defaults: { dx_expr: '"y"', dy_expr: '"-4.0 * x - 0.35 * y"' }, desc: "General 2D ODE solver (SciPy solve_ivp + SymPy) with live animated trajectory", is_vmobject: false, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><path d="M8 18 C14 4, 34 4, 34 12 C34 18, 20 18, 20 12 C20 9, 27 9, 27 12" fill="none" stroke="#5eead4" stroke-width="1.7"/><circle cx="27" cy="12" r="2.3" fill="#f472b6"/></svg>` },
  ],
  animations: [
    { name: "RunODE", category: "PhysicsCut", desc: "Animate any ODESystemPlot along its integrated trajectory" },
  ],
  exampleScene: `from datacut import *\nfrom physicscut import RigidBodySimulation3D\n\nclass PhysicsDemo(Scene):\n    def construct(self):\n        # Build any 3D Mobjects and pass them into RigidBodySimulation3D\n        floor_z = -1.5\n        side, gap = 0.68, 0.04\n        h = side / 2.0\n        palette = ["#38BDF8", "#60A5FA", "#818CF8", "#A78BFA", "#C084FC", "#F472B6"]\n        positions = [\n            (1.3, -(side + gap), floor_z + h + 0.01),\n            (1.3, 0.0, floor_z + h + 0.01),\n            (1.3, (side + gap), floor_z + h + 0.01),\n            (1.3, -(side + gap) * 0.5, floor_z + 3 * h + 0.02),\n            (1.3, (side + gap) * 0.5, floor_z + 3 * h + 0.02),\n            (1.3, 0.0, floor_z + 5 * h + 0.03),\n        ]\n        cubes = [Cube(side_length=side, color=c, opacity=0.94).move_to(p) for p, c in zip(positions, palette)]\n\n        sim = RigidBodySimulation3D(*cubes, floor_z=floor_z, restitution=0.55)\n        ball = Sphere(radius=0.52, color="#FBBF24", resolution=(22, 22)).move_to((-3.1, -0.08, floor_z + 1.35))\n        sim.add_body(ball, velocity=(6.8, 0.12, 1.45), density=4.5, restitution=0.72)\n\n        self.frame.reorient(26, 68, 0)\n        self.add(sim)\n        sim.start()\n        self.play(self.frame.animate.reorient(2, 65, 0), run_time=1.8, rate_func=smooth)\n\n        # Dynamically add another Mobject mid-simulation!\n        drop_ball = Sphere(radius=0.38, color="#34D399", resolution=(20, 20)).move_to((0.4, -2.0, floor_z + 3.2))\n        sim.add_body(drop_ball, velocity=(0.6, 1.35, 0.0), density=1.8, restitution=0.82)\n        self.play(self.frame.animate.reorient(-18, 62, 0), run_time=2.2, rate_func=smooth)\n        sim.stop()\n        self.wait(0.4)\n`,
  async setup(api) {
    // Load Rapier3D WASM 3D rigid-body physics engine in the browser
    if (!window.__datacutRapier3D) {
      try {
        const RAPIER = await import("https://cdn.jsdelivr.net/npm/@dimforge/rapier3d-compat@0.14.0/+esm");
        await RAPIER.init();
        window.__datacutRapier3D = RAPIER;
      } catch (err) {
        console.warn("[PhysicsCut] Rapier3D WASM unavailable, using NumPy 3D fallback:", err);
      }
    }
    const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="1.5" fill="currentColor"/><ellipse cx="8" cy="8" rx="6" ry="2.6" transform="rotate(35 8 8)"/><ellipse cx="8" cy="8" rx="6" ry="2.6" transform="rotate(-35 8 8)"/></svg>`;
    api.registerSidebarPanel({
      id: "physics-lab",
      title: "Physics Lab",
      icon,
      description: "Run 3D rigid-body simulations (Rapier3D WASM) and SciPy-integrated mechanics.",
      mount(body) {
        const dxIn = el("input", { class: "adc-input", value: "y", "aria-label": "dx/dt expression" });
        const dyIn = el("input", { class: "adc-input", value: "-4.0 * x - 0.35 * y", "aria-label": "dy/dt expression" });
        const ins3d = el("button", { class: "adc-btn primary full", type: "button", text: "+ Insert RigidBodySimulation3D" });
        ins3d.addEventListener("click", () => {
          api.insertCode(`from physicscut import RigidBodySimulation3D\nc1 = Cube(side_length=0.7, color="#38BDF8").move_to((0, 0, 0.5))\nb1 = Sphere(radius=0.45, color="#FBBF24").move_to((-2.5, 0, 0.8))\nsim = RigidBodySimulation3D(c1, floor_z=-1.5)\nsim.add_body(b1, velocity=(6.0, 0, 1.0), density=3.0)\nself.frame.reorient(26, 68, 0)\nself.add(sim)\nsim.start()\nself.wait(3.5)\nsim.stop()`);
          api.showToast("Inserted RigidBodySimulation3D (Rapier3D WASM).", 2000);
        });
        const { chk: typstChk, wrap: typstWrap } = makeTypstToggle("phys-use-typst");
        const insOde = el("button", { class: "adc-btn full", type: "button", text: "+ Insert ODESystemPlot" });
        insOde.addEventListener("click", () => {
          api.insertCode(`from physicscut import ODESystemPlot\node = ODESystemPlot(dx_expr=${JSON.stringify(dxIn.value || "y")}, dy_expr=${JSON.stringify(dyIn.value || "-4*x - 0.35*y")}, x0=2.0, y0=0.0${typstChk.checked ? ", use_typst=True" : ""})\nself.add(ode)\nself.wait(4.0)`);
          api.showToast("Inserted animated ODESystemPlot.", 2000);
        });
        body.append(
          el("div", { class: "adc-section-h", text: "3D Rigid-Body Engine (Rapier3D WASM)" }),
          ins3d,
          el("div", { class: "adc-section-h", text: "General 2D ODE Solver (SciPy + SymPy)" }),
          el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "dx/dt =" }), dxIn),
          el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "dy/dt =" }), dyIn),
          typstWrap,
          insOde,
        );
      },
    });
  },
};

// =========================================================================
// 3. AlgoCut (NetworkX Graphs, Trees & Array Visualizer)
// =========================================================================
const ALGOCUT_PY = `"""AlgoCut — Official Graph, Tree & Algorithm Visualization Mobjects for DataCut."""
from __future__ import annotations

__editor_category__ = "AlgoCut"
__all__ = ["GraphMobject", "ArrayVisualizer", "GraphPreset", "IntList"]

from typing import Annotated, Any, Literal
import networkx as nx
from datacut import Circle, Line, Rectangle, RoundedRectangle, Text, Typst, UP, VGroup, WHITE
from datacut.typing import Label, ManimColor, Range, Widget, editor_method

GraphPreset = Annotated[Any, Widget("nx_graph"), Label("NetworkX Graph")]
IntList = Annotated[Any, Widget("int_list"), Label("Values / Indices")]


class GraphMobject(VGroup):
    """Renders any NetworkX graph with spring/circular layout and optional highlighted shortest path."""

    def __init__(
        self,
        G: GraphPreset = None,
        layout: Annotated[Literal["spring", "circular"], Label("Layout")] = "spring",
        highlight_path: IntList = None,
        scale_factor: Annotated[float, Range(1.0, 4.0, 0.1), Label("Scale")] = 2.4,
        title: Annotated[str, Label("Title")] = "Graph",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if G is None:
            G = nx.petersen_graph()
        pos = nx.circular_layout(G) if layout == "circular" else nx.spring_layout(G, seed=42)
        path_edges = set()
        path_nodes = set(highlight_path or [])
        if highlight_path and len(highlight_path) > 1:
            for a, b in zip(highlight_path[:-1], highlight_path[1:]):
                path_edges.add((a, b))
                path_edges.add((b, a))

        coords = {n: [float(p[0]) * scale_factor, float(p[1]) * scale_factor, 0.0] for n, p in pos.items()}
        edges_grp = VGroup()
        for u, v in G.edges():
            is_hi = (u, v) in path_edges
            edges_grp.add(Line(coords[u], coords[v], stroke_color="#F472B6" if is_hi else "#64748B", stroke_width=3.6 if is_hi else 1.8))
        self.add(edges_grp)

        nodes_grp = VGroup()
        for n in G.nodes():
            is_hi = n in path_nodes
            c = Circle(radius=0.24, fill_color="#14B8A6" if is_hi else "#1E293B", fill_opacity=0.95, stroke_color="#5EEAD4" if is_hi else "#94A3B8", stroke_width=2.0).move_to(coords[n])
            t = Text(str(n)[:4], font_size=16, color=WHITE, weight="BOLD").move_to(coords[n])
            nodes_grp.add(VGroup(c, t))
        self.add(nodes_grp)

        if use_typst:
            hdr = Typst(f'bold("{title}") quad (|V| = {G.number_of_nodes()}, space |E| = {G.number_of_edges()})', font_size=34, color=WHITE).next_to(nodes_grp, UP, buff=0.25)
        else:
            hdr = Text(f"{title} (|V|={G.number_of_nodes()}, |E|={G.number_of_edges()})", font_size=21, color=WHITE, weight="BOLD").next_to(nodes_grp, UP, buff=0.25)
        self.add(hdr)


class ArrayVisualizer(VGroup):
    """Visualizes an array of numbers as cells with index labels and highlighted pointers."""

    def __init__(
        self,
        values: IntList = None,
        highlight: IntList = None,
        cell_size: Annotated[float, Range(0.4, 1.2, 0.04), Label("Cell Size")] = 0.72,
        title: Annotated[str, Label("Title")] = "Array",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        vals = list(values if values is not None else [5, 2, 8, 1, 9, 3, 7])
        hi = set(highlight or [])
        cells = VGroup()
        for i, v in enumerate(vals):
            x = (i - (len(vals) - 1) / 2) * (cell_size + 0.08)
            box = RoundedRectangle(
                width=cell_size,
                height=cell_size,
                corner_radius=0.08,
                fill_color="#0D9488" if i in hi else "#1E293B",
                fill_opacity=0.95,
                stroke_color="#5EEAD4" if i in hi else "#475569",
                stroke_width=2.0,
            ).move_to([x, 0, 0])
            txt = Text(str(v), font_size=22, color=WHITE, weight="BOLD").move_to(box)
            idx = Text(str(i), font_size=13, color="#94A3B8").move_to([x, -cell_size / 2 - 0.2, 0])
            cells.add(VGroup(box, txt, idx))
        self.cells = cells
        self.values = vals
        self.add(cells)
        if use_typst:
            hdr = Typst(f'bold("{title}")', font_size=34, color=WHITE).next_to(cells, UP, buff=0.22)
        else:
            hdr = Text(title, font_size=21, color=WHITE, weight="BOLD").next_to(cells, UP, buff=0.22)
        self.add(hdr)

    @editor_method(category="Array", label="Highlight Indices")
    def highlight_indices(self, indices: IntList = None, color: ManimColor = "#0D9488"):
        hi = set(indices or [])
        for idx, cell in enumerate(self.cells):
            cell[0].set_fill(color if idx in hi else "#1E293B", opacity=0.95)
            cell[0].set_stroke("#5EEAD4" if idx in hi else "#475569", width=2.0)
        return self

    @editor_method(category="Array", label="Swap Cells")
    def swap(
        self,
        i: Annotated[int, Range(0, 20, 1), Label("Index i")] = 0,
        j: Annotated[int, Range(0, 20, 1), Label("Index j")] = 1,
    ):
        if 0 <= i < len(self.cells) and 0 <= j < len(self.cells) and i != j:
            pi = self.cells[i].get_center().copy()
            pj = self.cells[j].get_center().copy()
            self.cells[i].move_to(pj)
            self.cells[j].move_to(pi)
            self.cells.submobjects[i], self.cells.submobjects[j] = self.cells.submobjects[j], self.cells.submobjects[i]
            self.values[i], self.values[j] = self.values[j], self.values[i]
        return self
`;

export const algoCutPlugin = {
  id: "algocut",
  name: "AlgoCut",
  version: "0.4.0",
  official: true,
  icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="6" r="2.5"/><circle cx="19" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><line x1="7.5" y1="6" x2="16.5" y2="6"/><line x1="6.3" y1="8.2" x2="10.7" y2="15.8"/><line x1="17.7" y1="8.2" x2="13.3" y2="15.8"/></svg>`,
  category: "Algorithms & CS",
  description: "Computer Science visualizations powered by NetworkX: interactive Graph & Algo Builder panel, shortest-path highlights, and ArrayVisualizer.",
  pythonPackages: ["networkx"],
  pythonModule: { name: "algocut", code: ALGOCUT_PY },
  mobjects: [
    { name: "GraphMobject", category: "AlgoCut", positional: [], defaults: { layout: '"spring"' }, desc: "NetworkX graph with path highlighting", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><line x1="12" y1="6" x2="36" y2="6" stroke="#64748b" stroke-width="1.4"/><line x1="12" y1="6" x2="24" y2="18" stroke="#f472b6" stroke-width="2"/><line x1="36" y1="6" x2="24" y2="18" stroke="#64748b" stroke-width="1.4"/><circle cx="12" cy="6" r="3.5" fill="#14b8a6"/><circle cx="36" cy="6" r="3.5" fill="#1e293b" stroke="#94a3b8" stroke-width="1.2"/><circle cx="24" cy="18" r="3.5" fill="#14b8a6"/></svg>` },
    { name: "ArrayVisualizer", category: "AlgoCut", positional: ["[5, 2, 8, 1, 9, 3]"], defaults: { highlight: "[1, 3]" }, desc: "Indexed array cells for sorting/search", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><rect x="4" y="6" width="9" height="12" rx="1.5" fill="#1e293b" stroke="#475569"/><rect x="14" y="6" width="9" height="12" rx="1.5" fill="#0d9488" stroke="#5eead4"/><rect x="24" y="6" width="9" height="12" rx="1.5" fill="#1e293b" stroke="#475569"/><rect x="34" y="6" width="9" height="12" rx="1.5" fill="#0d9488" stroke="#5eead4"/></svg>` },
  ],
  exampleScene: `from datacut import *\nimport networkx as nx\nfrom algocut import GraphMobject, ArrayVisualizer\n\nclass AlgoDemo(Scene):\n    def construct(self):\n        G = nx.petersen_graph()\n        path = nx.shortest_path(G, 0, 7)\n        g = GraphMobject(G, highlight_path=path, title="Shortest Path")\n        self.play(FadeIn(g), run_time=0.7)\n        self.wait(1.0)\n        arr = ArrayVisualizer([5, 2, 8, 1, 9, 3], highlight=[1, 3], title="Min Swap")\n        self.play(FadeOut(g), run_time=0.4)\n        self.play(FadeIn(arr), run_time=0.7)\n        self.wait(1.2)\n`,
  async setup(api) {
    // Dedicated Visual Inspector widgets for GraphPreset & IntList
    api.registerParamWidget("nx_graph", (container, { value, commit }) => {
      const sel = el("select", { class: "adc-select", style: "height:28px;" },
        el("option", { value: "None", text: "Default (Petersen Graph)" }),
        el("option", { value: "nx.petersen_graph()", text: "Petersen Graph (10 nodes)" }),
        el("option", { value: "nx.complete_graph(6)", text: "Complete Graph K6" }),
        el("option", { value: "nx.balanced_tree(2, 3)", text: "Binary Tree (depth 3)" }),
        el("option", { value: "nx.grid_2d_graph(3, 3)", text: "3×3 Grid Graph" }),
        el("option", { value: "nx.cycle_graph(8)", text: "Cycle Graph C8" }),
      );
      if ([...sel.options].some(o => o.value === value)) sel.value = value;
      sel.addEventListener("change", () => commit(sel.value));
      container.append(sel);
    });
    api.registerParamWidget("int_list", (container, { value, commit }) => {
      const clean = String(value || "").replace(/^\[|\]$/g, "").trim();
      const inp = el("input", { class: "adc-input", value: clean === "None" ? "" : clean, placeholder: "e.g. 5, 2, 8, 1, 9", style: "height:28px;" });
      inp.addEventListener("change", () => {
        const nums = inp.value.split(",").map(s => s.trim()).filter(s => /^-?\d+$/.test(s));
        commit(nums.length ? `[${nums.join(", ")}]` : "None");
      });
      container.append(inp);
    });
    const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="3.5" cy="4" r="1.6"/><circle cx="12.5" cy="4" r="1.6"/><circle cx="8" cy="12" r="1.6"/><line x1="4.8" y1="5" x2="7.2" y2="10.6"/><line x1="11.2" y1="5" x2="8.8" y2="10.6"/><line x1="5.1" y1="4" x2="10.9" y2="4"/></svg>`;
    api.registerSidebarPanel({
      id: "graph-builder",
      title: "Graph & Algo",
      icon,
      description: "Generate NetworkX graphs and shortest-path or array animations in one click.",
      mount(body) {
        const presetSel = el("select", { class: "adc-select", "aria-label": "Graph preset" },
          el("option", { value: "nx.petersen_graph()", text: "Petersen Graph (10 nodes)" }),
          el("option", { value: "nx.complete_graph(6)", text: "Complete Graph K6" }),
          el("option", { value: "nx.balanced_tree(2, 3)", text: "Binary Tree (depth 3)" }),
          el("option", { value: "nx.grid_2d_graph(3, 3)", text: "3×3 Grid Graph" }),
        );
        const { chk: typstChk, wrap: typstWrap } = makeTypstToggle("algo-use-typst");
        const insG = el("button", { class: "adc-btn primary full", type: "button", text: "+ Insert GraphMobject" });
        insG.addEventListener("click", () => {
          api.insertCode(`import networkx as nx\nfrom algocut import GraphMobject\nG = ${presetSel.value}\ng = GraphMobject(G${typstChk.checked ? ", use_typst=True" : ""})\nself.play(FadeIn(g))`);
          api.showToast("Inserted GraphMobject.", 2000);
        });
        const insArr = el("button", { class: "adc-btn full", type: "button", text: "+ Insert ArrayVisualizer" });
        insArr.addEventListener("click", () => {
          api.insertCode(`from algocut import ArrayVisualizer\narr = ArrayVisualizer([5, 2, 8, 1, 9, 3], highlight=[0, 3]${typstChk.checked ? ", use_typst=True" : ""})\nself.play(FadeIn(arr))`);
          api.showToast("Inserted ArrayVisualizer.", 2000);
        });
        body.append(
          el("div", { class: "adc-field" },
            el("label", { class: "adc-field-label", text: "Graph Preset (NetworkX)" }),
            presetSel,
          ),
          typstWrap,
          insG,
          insArr,
        );
      },
    });
  },
};

// =========================================================================
// 4. GeoCut (Natural Earth World Shapefile, 3D Earth Globe, OSM Streets + A*/Dijkstra)
// =========================================================================
const GEOCUT_PY = `"""GeoCut — Real Natural Earth World Maps, 3D Textured Earth Globe, OSMnx & A*/Dijkstra City Routing."""
from __future__ import annotations

__editor_category__ = "GeoCut"
__all__ = [
    "WorldChoroplethMap",
    "EarthGlobe3D",
    "StreetRoutingPlot",
    "CityStreetMap",
    "CountryList",
    "GeoRoutes",
    "load_world_gdf",
    "load_city_graph",
    "run_street_search",
]

import heapq
import json
import math
import os
from typing import Annotated, Any, Literal
import numpy as np
import networkx as nx
from datacut import (
    Dot,
    Group,
    Line,
    Polygon,
    RoundedRectangle,
    Sphere,
    Text,
    TexturedSurface,
    UP,
    VGroup,
    VMobject,
    WHITE,
)
from datacut.typing import Hidden, Label, Range, Widget

CountryList = Annotated[Any, Widget("country_list"), Label("Highlight Countries")]
GeoRoutes = Annotated[Any, Widget("geo_routes"), Label("Flight Routes")]

DATA_DIR = "/assets/_datacut_plugins/data"
WORLD_GEOJSON = os.path.join(DATA_DIR, "world_110m.geojson")
SANTIAGO_OSM = os.path.join(DATA_DIR, "santiago_streets.json")
EARTH_DAY_TEX = os.path.join(DATA_DIR, "earth_day.jpg")
EARTH_NIGHT_TEX = os.path.join(DATA_DIR, "earth_night.jpg")


def load_world_gdf():
    """Load the 176-country Natural Earth 110m world shapefile/GeoJSON into a GeoPandas GeoDataFrame."""
    import geopandas as gpd
    from shapely.geometry import shape

    with open(WORLD_GEOJSON, "r", encoding="utf-8") as fh:
        fc = json.load(fh)
    rows = []
    geoms = []
    for feat in fc["features"]:
        rows.append(feat["properties"])
        geoms.append(shape(feat["geometry"]))
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def load_city_graph(path: str = SANTIAGO_OSM) -> nx.Graph:
    """Load a real OpenStreetMap city street network as a NetworkX Graph (osmnx-compatible)."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    G = nx.Graph(city=data.get("city", "City"))
    nodes = data["nodes"]
    for nid, (lon, lat) in nodes.items():
        G.add_node(nid, x=float(lon), y=float(lat))
    for w in data["ways"]:
        hw = w.get("hw", "residential")
        w_name = w.get("name", "")
        nids = [str(n) for n in w["nodes"] if str(n) in nodes]
        for u, v in zip(nids[:-1], nids[1:]):
            lon1, lat1 = nodes[u]
            lon2, lat2 = nodes[v]
            dist = _haversine_m(lon1, lat1, lon2, lat2)
            G.add_edge(u, v, length=dist, weight=dist, highway=hw, name=w_name)
    # Keep largest connected component so every route is reachable
    if G.number_of_nodes() > 0:
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()
    return G


def run_street_search(G: nx.Graph, start, end, algorithm: str = "astar"):
    """Run real A* (Haversine heuristic) or Dijkstra on a city street graph,
    returning (path_nodes, explored_edges, total_meters)."""
    use_astar = str(algorithm).lower() in ("astar", "a*", "a_star")
    end_x, end_y = G.nodes[end]["x"], G.nodes[end]["y"]

    def h(n):
        if not use_astar:
            return 0.0
        return _haversine_m(G.nodes[n]["x"], G.nodes[n]["y"], end_x, end_y)

    pq = [(h(start), 0.0, start)]
    g_score = {start: 0.0}
    parent = {}
    explored_edges = []
    visited = set()

    while pq:
        _, cur_g, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if u in parent:
            explored_edges.append((parent[u], u))
        if u == end:
            break
        for v, edata in G[u].items():
            if v in visited:
                continue
            cand = cur_g + float(edata.get("weight", 1.0))
            if cand < g_score.get(v, float("inf")):
                g_score[v] = cand
                parent[v] = u
                heapq.heappush(pq, (cand + h(v), cand, v))

    path = []
    if end in g_score:
        cur = end
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()
    return path, explored_edges, g_score.get(end, 0.0)


class WorldChoroplethMap(VGroup):
    """Real 176-country Natural Earth world map rendered from a geopandas.GeoDataFrame."""

    def __init__(
        self,
        gdf: Annotated[Any, Hidden()] = None,
        value_col: Annotated[Literal["gdp_md", "pop_est", "none"], Label("Color Metric")] = "gdp_md",
        highlight_countries: CountryList = None,
        routes: Annotated[Any, Hidden()] = None,
        cities: Annotated[Any, Hidden()] = None,
        title: Annotated[str, Label("Title")] = "World Map · Natural Earth (GeoPandas)",
        width: Annotated[float, Range(6.0, 13.0, 0.2), Label("Width")] = 11.4,
        height: Annotated[float, Range(3.0, 7.0, 0.2), Label("Height")] = 5.6,
        **kwargs,
    ):
        super().__init__(**kwargs)
        mob = self
        if gdf is None:
            gdf = load_world_gdf()

        frame = RoundedRectangle(
            width=width + 0.3,
            height=height + 0.3,
            corner_radius=0.14,
            fill_color="#071324",
            fill_opacity=0.92,
            stroke_color="#334155",
            stroke_width=1.4,
        )
        mob.add(frame)

        def to_scene(lon, lat):
            return [(float(lon) / 180.0) * (width / 2.0), ((float(lat) - 10.0) / 85.0) * (height / 2.0), 0.0]

        hi_set = {str(c).lower() for c in (highlight_countries or ["Chile", "United States of America", "Japan", "Spain"])}
        vals = None
        vmin, vmax = 0.0, 1.0
        if value_col and value_col != "none" and value_col in gdf.columns:
            raw_v = np.maximum(0.0, gdf[value_col].fillna(0).astype(float).to_numpy())
            vals = np.log1p(raw_v)
            vmin, vmax = float(vals.min()), max(float(vals.max()), 1e-6)

        shapes = VGroup()
        for idx, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            cname = str(row.get("name", "")).lower()
            is_hi = cname in hi_set
            if is_hi:
                fill_c, alpha, stroke_c = "#F472B6", 0.78, "#FBCFE8"
            elif vals is not None:
                frac = (float(vals[idx]) - vmin) / max(1e-6, vmax - vmin)
                fill_c, alpha, stroke_c = "#14B8A6", 0.18 + 0.65 * frac, "#5EEAD4"
            else:
                fill_c, alpha, stroke_c = "#1E3A5F", 0.85, "#5EEAD4"

            polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else ([geom] if geom.geom_type == "Polygon" else [])
            for pg in polys:
                coords = list(pg.exterior.coords)
                if len(coords) >= 3:
                    shapes.add(
                        Polygon(
                            *[to_scene(c[0], c[1]) for c in coords],
                            fill_color=fill_c,
                            fill_opacity=alpha,
                            stroke_color=stroke_c,
                            stroke_width=0.75 if not is_hi else 1.4,
                        )
                    )
        mob.add(shapes)

        cities = cities or [("Santiago", -70.65, -33.44), ("NYC", -74.0, 40.7), ("Madrid", -3.7, 40.4), ("Tokyo", 139.7, 35.7)]
        cmap = {}
        for cname, lon, lat in cities:
            p = to_scene(lon, lat)
            cmap[cname] = p
            mob.add(Dot(p, radius=0.075, fill_color="#FBBF24"))
            mob.add(Text(cname, font_size=14, color=WHITE, weight="BOLD").move_to([p[0], p[1] + 0.22, 0]))

        for a, b in (routes or [("Santiago", "Madrid"), ("Madrid", "Tokyo"), ("Santiago", "NYC")]):
            if a in cmap and b in cmap:
                p0, p1 = cmap[a], cmap[b]
                mid = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.7, 0.0]
                arc = VMobject(stroke_color="#FBBF24", stroke_width=2.2)
                pts = [[(1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * mid[0] + t ** 2 * p1[0],
                        (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * mid[1] + t ** 2 * p1[1], 0.0] for t in np.linspace(0, 1, 24)]
                arc.set_points_as_corners(pts)
                mob.add(arc)

        hdr = Text(title, font_size=22, color=WHITE, weight="BOLD").next_to(frame, UP, buff=0.18)
        mob.add(hdr)


GeoDataFrameMap = WorldChoroplethMap
GeoRegionMap = WorldChoroplethMap


def _latlon_to_sphere(lon_deg: float, lat_deg: float, radius: float):
    """Map (lon, lat) in degrees to 3D sphere coordinates matching DataCut's Sphere UV."""
    u = (lon_deg + 180.0) / 360.0 * (2.0 * math.pi)
    v = (90.0 - lat_deg) / 180.0 * math.pi
    return np.array([
        radius * math.sin(v) * math.cos(u),
        radius * math.sin(v) * math.sin(u),
        radius * math.cos(v),
    ], dtype=float)


class EarthGlobe3D(Group):
    """3D Planet Earth textured with NASA Day/Night equirectangular textures + 3D great-circle routes."""

    def __init__(
        self,
        radius: Annotated[float, Range(1.0, 3.5, 0.1), Label("Radius")] = 2.35,
        texture: Annotated[Literal["day_night", "day", "night"], Label("NASA Texture")] = "day_night",
        routes: GeoRoutes = None,
        title: Annotated[str, Label("Title")] = "3D Earth Globe",
        **kwargs,
    ):
        super().__init__(**kwargs)
        sphere = Sphere(radius=radius, resolution=(44, 44))
        if texture == "night":
            globe = TexturedSurface(sphere, EARTH_NIGHT_TEX)
        elif texture == "day":
            globe = TexturedSurface(sphere, EARTH_DAY_TEX)
        else:
            globe = TexturedSurface(sphere, EARTH_DAY_TEX, EARTH_NIGHT_TEX)

        arcs = VGroup()
        default_routes = routes if routes is not None else [
            ((-70.65, -33.44), (-3.7, 40.4)),
            ((-74.0, 40.7), (139.7, 35.7)),
            ((-3.7, 40.4), (139.7, 35.7)),
        ]
        for (lon1, lat1), (lon2, lat2) in default_routes:
            p0 = _latlon_to_sphere(lon1, lat1, radius * 1.01)
            p1 = _latlon_to_sphere(lon2, lat2, radius * 1.01)
            pts = []
            for t in np.linspace(0, 1, 28):
                v = (1 - t) * p0 + t * p1
                norm = float(np.linalg.norm(v))
                if norm > 1e-6:
                    elev = radius * (1.015 + 0.16 * math.sin(math.pi * t))
                    pts.append((v / norm) * elev)
            if len(pts) >= 2:
                arc = VMobject(stroke_color="#FBBF24", stroke_width=3.0)
                arc.set_points_as_corners(pts)
                arcs.add(arc)

        self.add(globe, arcs)
        self.apply_depth_test()
        self.globe = globe
        self.arcs = arcs


def _batch_segments(segments, stroke_color: str, stroke_width: float, stroke_opacity: float = 1.0):
    """Packs N disconnected 3D line segments into a single VMobject for 60fps Pyodide rendering."""
    mob = VMobject(stroke_color=stroke_color, stroke_width=stroke_width, stroke_opacity=stroke_opacity)
    if not segments:
        return mob
    arr = np.asarray(segments, dtype=float)
    n = len(arr)
    p0 = arr[:, 0, :]
    p1 = arr[:, 1, :]
    mid = 0.5 * (p0 + p1)
    pts = np.empty((4 * n - 1, 3), dtype=float)
    pts[0] = p0[0]
    pts[1] = mid[0]
    pts[2] = p1[0]
    if n > 1:
        pts[3::4] = p1[:-1]
        pts[4::4] = p0[1:]
        pts[5::4] = mid[1:]
        pts[6::4] = p1[1:]
    mob.set_points(pts)
    return mob


class StreetRoutingPlot(VGroup):
    """Real A* or Dijkstra street routing on OpenStreetMap streets (Santiago, Chile by default),
    batched into single VMobjects per wave for lag-free 60fps browser animation."""

    def __init__(
        self,
        G: Annotated[Any, Hidden()] = None,
        algorithm: Annotated[Literal["astar", "dijkstra"], Label("Algorithm")] = "astar",
        show_explored: Annotated[bool, Label("Show Explored")] = True,
        title: Annotated[str | None, Label("Title")] = None,
        width: Annotated[float, Range(5.0, 12.0, 0.2), Label("Width")] = 9.2,
        height: Annotated[float, Range(3.0, 7.0, 0.2), Label("Height")] = 5.4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        mob = self
        if G is None:
            G = load_city_graph()

        xs = [d["x"] for _, d in G.nodes(data=True)]
        ys = [d["y"] for _, d in G.nodes(data=True)]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
        s = min(width / max(1e-6, maxx - minx), height / max(1e-6, maxy - miny))

        def to_pt(n):
            d = G.nodes[n]
            return [(d["x"] - cx) * s, (d["y"] - cy) * s, 0.0]

        nodes_list = list(G.nodes())
        start = min(nodes_list, key=lambda n: (G.nodes[n]["x"] - minx) ** 2 + (G.nodes[n]["y"] - miny) ** 2)
        end = min(nodes_list, key=lambda n: (G.nodes[n]["x"] - maxx) ** 2 + (G.nodes[n]["y"] - maxy) ** 2)

        path, explored, dist_m = run_street_search(G, start, end, algorithm=algorithm)
        mob.path = path
        mob.explored_count = len(explored)
        mob.distance_m = dist_m

        main_segs, minor_segs = [], []
        for u, v, ed in G.edges(data=True):
            hw = ed.get("highway", "")
            seg = (to_pt(u), to_pt(v))
            if hw in ("primary", "secondary"):
                main_segs.append(seg)
            else:
                minor_segs.append(seg)
        base_edges = VGroup(
            _batch_segments(minor_segs, stroke_color="#334155", stroke_width=1.1),
            _batch_segments(main_segs, stroke_color="#475569", stroke_width=2.0),
        )

        start_dot = Dot(to_pt(start), radius=0.12, fill_color="#34D399")
        end_dot = Dot(to_pt(end), radius=0.12, fill_color="#F43F5E")
        algo_lbl = "A*" if str(algorithm).lower() in ("astar", "a*", "a_star") else "Dijkstra"
        city_name = G.graph.get("city", "City")
        hdr_text = title or f"{city_name} · {algo_lbl}: {dist_m / 1000:.2f} km ({len(explored)} streets explored)"
        hdr = Text(hdr_text, font_size=21, color=WHITE, weight="BOLD").next_to(base_edges, UP, buff=0.2)

        mob.base_group = VGroup(base_edges, start_dot, end_dot, hdr)
        mob.add(mob.base_group)

        mob.explored_waves = VGroup()
        if show_explored and explored:
            n_waves = min(24, max(1, len(explored)))
            chunk = max(1, math.ceil(len(explored) / n_waves))
            wave_colors = ["#38BDF8", "#22D3EE", "#2DD4BF", "#FBBF24", "#F59E0B"]
            for wi in range(0, len(explored), chunk):
                frac = wi / max(1, len(explored) - 1)
                col = wave_colors[min(len(wave_colors) - 1, int(frac * len(wave_colors)))]
                segs = [(to_pt(u), to_pt(v)) for u, v in explored[wi:wi + chunk]]
                mob.explored_waves.add(_batch_segments(segs, stroke_color=col, stroke_width=2.1, stroke_opacity=0.8))
            mob.explored_group = mob.explored_waves
            mob.add(mob.explored_waves)

        if len(path) >= 2:
            route = VMobject(stroke_color="#F472B6", stroke_width=4.8)
            route.set_points_as_corners([to_pt(n) for n in path])
            mob.route = route
            mob.add(route)
        else:
            mob.route = VGroup()
`;

export const geoCutPlugin = {
  id: "geocut",
  name: "GeoCut",
  version: "0.4.0",
  official: true,
  icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><line x1="3" y1="12" x2="21" y2="12"/></svg>`,
  category: "Geospatial",
  description: "Real Natural Earth 176-country world maps (GeoPandas), 3D NASA-textured Earth Globe, and real OpenStreetMap city street routing (OSMnx + NetworkX A* & Dijkstra).",
  pythonPackages: [
    "pandas",
    "shapely",
    "pyproj",
    "packaging",
    "networkx",
    { name: "geopandas", noDeps: true },
    { name: "osmnx", noDeps: true },
  ],
  pythonModule: { name: "geocut", code: GEOCUT_PY },
  mobjects: [
    { name: "WorldChoroplethMap", category: "GeoCut", positional: [], defaults: { title: '"World Map (Natural Earth)"' }, desc: "Real 176-country Natural Earth map via GeoPandas", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><rect x="3" y="3" width="42" height="18" rx="2" fill="#071324" stroke="#334155"/><path d="M8 9 L14 7 L16 12 L11 16 Z" fill="#14b8a6"/><path d="M22 6 L34 7 L38 14 L25 16 Z" fill="#f472b6" fill-opacity="0.75"/></svg>` },
    { name: "EarthGlobe3D", category: "GeoCut", positional: [], defaults: { radius: "2.35", texture: '"day_night"' }, desc: "3D Earth sphere with NASA day/night textures & 3D arcs", is_vmobject: false, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><circle cx="24" cy="12" r="9" fill="#0c4a6e" stroke="#38bdf8" stroke-width="1.2"/><ellipse cx="24" cy="12" rx="4" ry="9" fill="none" stroke="#5eead4" stroke-width="0.9"/><path d="M16 14 Q24 4 32 10" fill="none" stroke="#fbbf24" stroke-width="1.4"/></svg>` },
    { name: "StreetRoutingPlot", category: "GeoCut", positional: [], defaults: { algorithm: '"astar"', show_explored: "True" }, desc: "Real OSM city streets with A* / Dijkstra routing", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><path d="M6 18 L18 18 L18 10 L32 10 L32 6 L42 6" fill="none" stroke="#f472b6" stroke-width="2"/><path d="M6 12 L42 12 M14 4 L14 20 M28 4 L28 20" stroke="#475569" stroke-width="1"/><circle cx="6" cy="18" r="2" fill="#34d399"/><circle cx="42" cy="6" r="2" fill="#f43f5e"/></svg>` },
  ],
  exampleScene: `from datacut import *\nfrom geocut import WorldChoroplethMap, StreetRoutingPlot, EarthGlobe3D\n\nclass GeoDemo(Scene):\n    def construct(self):\n        # 1. Real 176-country Natural Earth World Map (GeoPandas)\n        world = WorldChoroplethMap(\n            highlight_countries=["Chile", "Spain", "Japan", "United States of America"],\n            title="Natural Earth 110m · GeoPandas",\n        )\n        self.play(FadeIn(world), run_time=0.65)\n        self.wait(0.8)\n\n        # 2. Animated Dijkstra search wave on real Santiago, Chile OSM streets\n        dijk = StreetRoutingPlot(algorithm="dijkstra", show_explored=True)\n        self.play(FadeOut(world), run_time=0.35)\n        self.play(FadeIn(dijk.base_group), run_time=0.4)\n        self.play(LaggedStart(*(FadeIn(w, run_time=0.2) for w in dijk.explored_waves), lag_ratio=0.14), run_time=2.0)\n        self.play(ShowCreation(dijk.route), run_time=0.85)\n        self.wait(0.6)\n\n        # 3. Animated A* search wave (directed heuristic) on the same OSM streets\n        astar = StreetRoutingPlot(algorithm="astar", show_explored=True)\n        self.play(FadeOut(dijk.base_group), FadeOut(dijk.explored_waves), FadeOut(dijk.route), run_time=0.35)\n        self.play(FadeIn(astar.base_group), run_time=0.4)\n        self.play(LaggedStart(*(FadeIn(w, run_time=0.2) for w in astar.explored_waves), lag_ratio=0.14), run_time=1.5)\n        self.play(ShowCreation(astar.route), run_time=0.85)\n        self.wait(0.6)\n\n        # 4. 3D Textured Planet Earth Globe + 3D Flight Arcs (with depth testing)\n        globe = EarthGlobe3D(radius=2.35, texture="day_night")\n        globe.apply_depth_test()\n        self.play(FadeOut(astar.base_group), FadeOut(astar.explored_waves), FadeOut(astar.route), run_time=0.35)\n        self.frame.reorient(25, 70, 0)\n        self.play(FadeIn(globe), run_time=0.7)\n        self.play(Rotate(globe, angle=PI / 2, axis=OUT, about_point=ORIGIN), run_time=1.8)\n        self.wait(0.5)\n`,
  async setup(api) {
    // Dedicated Visual Inspector widgets for CountryList & GeoRoutes
    api.registerParamWidget("country_list", (container, { value, commit }) => {
      let items = ["Chile", "Spain", "Japan"];
      try {
        const parsed = JSON.parse(String(value || "[]").replace(/'/g, '"'));
        if (Array.isArray(parsed) && parsed.length) items = parsed.map(String);
      } catch (_) {}
      const popular = ["Chile", "Argentina", "Brazil", "United States of America", "Spain", "France", "Germany", "Japan", "Australia", "India", "China", "United Kingdom"];
      const renderCountries = () => {
        container.replaceChildren();
        const chips = el("div", { class: "adc-actions" });
        items.forEach((c, idx) => {
          const rm = el("button", { type: "button", text: "×", style: "background:none;border:none;color:#fca5a5;cursor:pointer;margin-left:4px;" });
          rm.addEventListener("click", () => {
            items.splice(idx, 1);
            commit(JSON.stringify(items));
            renderCountries();
          });
          chips.append(el("span", { class: "plg-pkg", style: "display:inline-flex;align-items:center;" }, el("span", { text: c }), rm));
        });
        const sel = el("select", { class: "adc-select", style: "height:26px;font-size:11px;margin-top:4px;" },
          el("option", { value: "", text: "+ Add country…" }),
          ...popular.filter(p => !items.includes(p)).map(p => el("option", { value: p, text: p })),
        );
        sel.addEventListener("change", () => {
          if (!sel.value) return;
          items.push(sel.value);
          commit(JSON.stringify(items));
          renderCountries();
        });
        container.append(chips, sel);
      };
      renderCountries();
    });

    api.registerParamWidget("geo_routes", (container, { value, commit }) => {
      const cityCoords = {
        Santiago: [-70.65, -33.44],
        Madrid: [-3.7, 40.4],
        NYC: [-74.0, 40.7],
        Tokyo: [139.7, 35.7],
        London: [-0.12, 51.5],
        Sydney: [151.2, -33.86],
      };
      const names = Object.keys(cityCoords);
      let pairs = [["Santiago", "Madrid"], ["NYC", "Tokyo"]];
      const sync = () => {
        const py = "[" + pairs.map(([a, b]) => `((${cityCoords[a][0]}, ${cityCoords[a][1]}), (${cityCoords[b][0]}, ${cityCoords[b][1]}))`).join(", ") + "]";
        commit(py);
      };
      const renderRoutes = () => {
        container.replaceChildren();
        const list = el("div", { style: "display:flex;flex-direction:column;gap:4px;" });
        pairs.forEach(([a, b], idx) => {
          const sa = el("select", { class: "adc-select", style: "height:26px;font-size:11px;" }, ...names.map(n => el("option", { value: n, text: n })));
          const sb = el("select", { class: "adc-select", style: "height:26px;font-size:11px;" }, ...names.map(n => el("option", { value: n, text: n })));
          sa.value = a; sb.value = b;
          sa.addEventListener("change", () => { pairs[idx][0] = sa.value; sync(); });
          sb.addEventListener("change", () => { pairs[idx][1] = sb.value; sync(); });
          const rm = el("button", { class: "adc-btn", type: "button", text: "×", style: "padding:2px 6px;" });
          rm.addEventListener("click", () => { pairs.splice(idx, 1); sync(); renderRoutes(); });
          list.append(el("div", { class: "adc-bar" }, sa, el("span", { text: "→", style: "color:#94a3b8;font-size:11px;" }), sb, rm));
        });
        const add = el("button", { class: "adc-btn", type: "button", text: "+ Route", style: "margin-top:4px;" });
        add.addEventListener("click", () => { pairs.push(["London", "Sydney"]); sync(); renderRoutes(); });
        container.append(list, add);
      };
      renderRoutes();
    });

    // Load bundled Natural Earth 110m GeoJSON, real Santiago OSM streets, and NASA Earth day/night textures into Pyodide FS
    const py = api.getPyodide();
    if (py) {
      await api.runPython(`import os\nos.makedirs("/assets/_datacut_plugins/data", exist_ok=True)`);
      const assets = [
        "world_110m.geojson",
        "santiago_streets.json",
        "earth_day.jpg",
        "earth_night.jpg",
      ];
      for (const fname of assets) {
        try {
          const res = await fetch(new URL(`./plugins/data/${fname}`, document.baseURI));
          if (res.ok) {
            const bytes = new Uint8Array(await res.arrayBuffer());
            py.FS.writeFile(`/assets/_datacut_plugins/data/${fname}`, bytes);
          }
        } catch (err) {
          console.warn(`[GeoCut] Could not preload ${fname}:`, err);
        }
      }
    }

    const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="5.8"/><ellipse cx="8" cy="8" rx="2.6" ry="5.8"/><line x1="2.2" y1="8" x2="13.8" y2="8"/></svg>`;
    api.registerSidebarPanel({
      id: "geo-studio",
      title: "Geo Studio",
      icon,
      description: "Natural Earth 176-country world maps (GeoPandas), 3D NASA-textured Earth globes, and real OSM city street routing (A* / Dijkstra).",
      mount(body) {
        const algoSel = el("select", { class: "adc-select", "aria-label": "Routing algorithm" },
          el("option", { value: "astar", text: "A* (Haversine heuristic)" }),
          el("option", { value: "dijkstra", text: "Dijkstra (exhaustive frontier)" }),
        );
        const texSel = el("select", { class: "adc-select", "aria-label": "Earth texture" },
          el("option", { value: "day_night", text: "NASA Day + Night Lights" }),
          el("option", { value: "day", text: "NASA Blue Marble (Day)" }),
          el("option", { value: "night", text: "Earth City Lights (Night)" }),
        );
        const insWorld = el("button", { class: "adc-btn primary", type: "button", text: "+ World Map (176 Countries)" });
        insWorld.addEventListener("click", () => {
          api.insertCode(`from geocut import WorldChoroplethMap\nworld = WorldChoroplethMap(highlight_countries=["Chile", "Spain", "Japan"])\nself.play(FadeIn(world))`);
          api.showToast("Inserted Natural Earth WorldChoroplethMap.", 2000);
        });
        const insRoute = el("button", { class: "adc-btn primary", type: "button", text: "+ City Street Routing (OSM)" });
        insRoute.addEventListener("click", () => {
          api.insertCode(`from geocut import StreetRoutingPlot\nroute = StreetRoutingPlot(algorithm=${JSON.stringify(algoSel.value)}, show_explored=True)\nself.play(FadeIn(route))`);
          api.showToast(`Inserted ${algoSel.value.toUpperCase()} street routing.`, 2000);
        });
        const insGlobe = el("button", { class: "adc-btn primary", type: "button", text: "+ 3D Earth Globe" });
        insGlobe.addEventListener("click", () => {
          api.insertCode(`from geocut import EarthGlobe3D\nglobe = EarthGlobe3D(radius=2.35, texture=${JSON.stringify(texSel.value)})\nself.frame.reorient(25, 70, 0)\nself.play(FadeIn(globe))`);
          api.showToast("Inserted 3D Textured EarthGlobe3D.", 2000);
        });
        const demoBtn = el("button", { class: "adc-btn", type: "button", text: "Load Full GeoCut Demo" });
        demoBtn.addEventListener("click", () => {
          api.setSceneCode(geoCutPlugin.exampleScene, { run: true, title: "GeoCut Demo" });
        });
        body.append(
          el("div", { class: "adc-section-h", text: "World Map (Natural Earth + GeoPandas)" }),
          insWorld,
          el("div", { class: "adc-section-h", text: "Real City Routing (Santiago OSM)" }),
          algoSel,
          insRoute,
          el("div", { class: "adc-section-h", text: "3D Planet Earth (NASA Textures)" }),
          texSel,
          insGlobe,
          demoBtn,
        );
      },
    });
  },
};

// =========================================================================
// 5. SignalCut (DSP, FFT Spectrum & Fourier Epicycles via SciPy)
// =========================================================================
const SIGNALCUT_PY = `"""SignalCut — General-purpose DSP, Waveform Filtering & FFT Mobjects for DataCut."""
from __future__ import annotations

__editor_category__ = "SignalCut"
__all__ = ["SignalWaveform", "FFTSpectrum", "SignalInput"]

from typing import Annotated, Any, Literal
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt
from datacut import Axes, Rectangle, Text, Typst, UP, VGroup, VMobject, WHITE
from datacut.typing import Label, ManimColor, Range, Widget

SignalInput = Annotated[Any, Widget("signal_expr"), Label("Signal (array or f(t))")]


def _eval_signal(signal: Any, sample_rate: float, duration: float):
    n = max(16, int(round(float(sample_rate) * float(duration))))
    t = np.linspace(0.0, float(duration), n, endpoint=False)
    if signal is None:
        return t, np.sin(2.0 * np.pi * 3.0 * t) + 0.6 * np.sin(2.0 * np.pi * 9.0 * t)
    if isinstance(signal, str):
        env = {
            "t": t, "pi": np.pi, "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs, "np": np,
        }
        y = eval(signal, {"__builtins__": {}}, env)
        arr = np.broadcast_to(np.asarray(y, dtype=float), t.shape).copy()
        return t, arr
    if callable(signal):
        arr = np.asarray(signal(t), dtype=float)
        return t, arr
    arr = np.asarray(signal, dtype=float).ravel()
    if len(arr) < 2:
        arr = np.zeros(n, dtype=float)
    t_arr = np.arange(len(arr), dtype=float) / max(1e-6, float(sample_rate))
    return t_arr, arr


class SignalWaveform(VGroup):
    """General time-domain 1D signal plotter with optional real SciPy Butterworth filtering."""

    def __init__(
        self,
        signal: SignalInput = "sin(2*pi*3*t) + 0.5*sin(2*pi*14*t)",
        sample_rate: Annotated[float, Range(16.0, 2000.0, 8.0), Label("Sample Rate (Hz)")] = 256.0,
        duration: Annotated[float, Range(0.2, 10.0, 0.1), Label("Duration (s)")] = 1.0,
        filter_type: Annotated[Literal["none", "lowpass", "highpass"], Label("Butterworth Filter")] = "none",
        cutoff_hz: Annotated[float, Range(1.0, 200.0, 0.5), Label("Cutoff (Hz)")] = 6.0,
        title: Annotated[str, Label("Title")] = "Signal Waveform",
        width: Annotated[float, Range(3.5, 9.5, 0.2), Label("Width")] = 6.4,
        height: Annotated[float, Range(2.0, 6.0, 0.2), Label("Height")] = 3.4,
        color: ManimColor = "#5EEAD4",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        t, y = _eval_signal(signal, sample_rate, duration)
        y_plot = y
        if filter_type != "none" and len(y) > 16:
            nyq = 0.5 * float(sample_rate)
            wn = min(0.95, max(0.01, float(cutoff_hz) / max(1e-6, nyq)))
            b, a = butter(4, wn, btype=filter_type)
            y_plot = filtfilt(b, a, y)

        ymax = max(1.0, float(np.max(np.abs(y_plot))) * 1.18)
        tmax = max(0.1, float(t[-1]))
        axes = Axes(x_range=(0, tmax, max(0.1, tmax / 5)), y_range=(-ymax, ymax, max(0.5, ymax / 2)), width=width, height=height, axis_config={"stroke_color": "#7C86B0"})
        self.axes = axes
        if filter_type != "none":
            raw_curve = VMobject(stroke_color="#475569", stroke_width=1.6, stroke_opacity=0.6)
            raw_curve.set_points_as_corners([axes.c2p(float(ti), float(yi)) for ti, yi in zip(t, y)])
            self.add(raw_curve)
        curve = VMobject(stroke_color=color, stroke_width=2.8)
        curve.set_points_as_corners([axes.c2p(float(ti), float(yi)) for ti, yi in zip(t, y_plot)])
        self.curve = curve
        if use_typst:
            lbl = Typst(f'bold("{title}")', font_size=32, color=WHITE).next_to(axes, UP, buff=0.2)
        else:
            lbl = Text(title, font_size=20, color=WHITE, weight="BOLD").next_to(axes, UP, buff=0.18)
        self.add(axes, curve, lbl)


class FFTSpectrum(VGroup):
    """General-purpose SciPy rfft magnitude spectrum for any 1D signal (array, callable, or f(t) expression)."""

    def __init__(
        self,
        signal: SignalInput = "sin(2*pi*3*t) + 0.6*sin(2*pi*9*t)",
        sample_rate: Annotated[float, Range(16.0, 2000.0, 8.0), Label("Sample Rate (Hz)")] = 128.0,
        duration: Annotated[float, Range(0.2, 10.0, 0.1), Label("Duration (s)")] = 1.0,
        max_bins: Annotated[int, Range(8, 64, 2), Label("FFT Bins")] = 24,
        title: Annotated[str, Label("Title")] = "FFT Magnitude Spectrum",
        width: Annotated[float, Range(3.5, 9.5, 0.2), Label("Width")] = 6.2,
        height: Annotated[float, Range(2.2, 6.0, 0.2), Label("Height")] = 3.6,
        bar_color: ManimColor = "#5EEAD4",
        peak_color: ManimColor = "#F472B6",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        _, y = _eval_signal(signal, sample_rate, duration)
        n_bins = max(4, int(max_bins))
        mag = np.abs(rfft(y))[:n_bins]
        mag = mag / max(1e-6, float(np.max(mag)))
        axes = Axes(x_range=(0, len(mag), max(1, len(mag) // 6)), y_range=(0, 1.15, 0.25), width=width, height=height, axis_config={"stroke_color": "#7C86B0"})
        bars = VGroup()
        for i, v in enumerate(mag):
            p0 = axes.c2p(i, 0.0)
            p1 = axes.c2p(i + 0.8, float(v))
            bw = max(0.03, abs(p1[0] - p0[0]))
            bh = max(0.02, abs(p1[1] - p0[1]))
            r = Rectangle(width=bw, height=bh, fill_color=peak_color if v >= 0.5 else bar_color, fill_opacity=0.84, stroke_width=0)
            r.move_to([(p0[0] + p1[0]) / 2, p0[1] + bh / 2, 0])
            bars.add(r)
        if use_typst:
            lbl = Typst(f'bold("{title}")', font_size=32, color=WHITE).next_to(axes, UP, buff=0.2)
        else:
            lbl = Text(title, font_size=20, color=WHITE, weight="BOLD").next_to(axes, UP, buff=0.18)
        self.add(axes, bars, lbl)
`;

export const signalCutPlugin = {
  id: "signalcut",
  name: "SignalCut",
  version: "0.4.0",
  official: true,
  icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="2 12 6 12 9 4 13 20 16 10 18 12 22 12"/></svg>`,
  category: "Signal & DSP",
  description: "General Digital Signal Processing & FFT visualizations powered by SciPy (scipy.fft / scipy.signal) with interactive Signal Studio panel.",
  pythonPackages: ["scipy"],
  pythonModule: { name: "signalcut", code: SIGNALCUT_PY },
  mobjects: [
    { name: "SignalWaveform", category: "SignalCut", positional: [], defaults: { signal: '"sin(2*pi*3*t) + 0.5*sin(2*pi*14*t)"', filter_type: '"lowpass"', cutoff_hz: "6.0" }, desc: "Plot any 1D signal with optional SciPy Butterworth filter", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><path d="M4 12 Q10 3 16 12 T28 12 T40 12 T44 12" fill="none" stroke="#5eead4" stroke-width="1.8"/></svg>` },
    { name: "FFTSpectrum", category: "SignalCut", positional: [], defaults: { signal: '"sin(2*pi*3*t) + 0.6*sin(2*pi*9*t)"', max_bins: "24" }, desc: "SciPy rfft magnitude spectrum for any 1D signal", is_vmobject: true, thumbnail: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><rect x="6" y="16" width="4" height="5" fill="#5eead4"/><rect x="12" y="5" width="4" height="16" fill="#f472b6"/><rect x="18" y="15" width="4" height="6" fill="#5eead4"/><rect x="24" y="17" width="4" height="4" fill="#5eead4"/><rect x="30" y="9" width="4" height="12" fill="#f472b6"/><rect x="36" y="16" width="4" height="5" fill="#5eead4"/></svg>` },
  ],
  exampleScene: `from datacut import *\nfrom signalcut import SignalWaveform, FFTSpectrum\n\nclass SignalDemo(Scene):\n    def construct(self):\n        expr = "sin(2*pi*3*t) + 0.6*sin(2*pi*11*t)"\n        wave = SignalWaveform(expr, filter_type="lowpass", cutoff_hz=6.0, title="Low-Pass Filtered Signal")\n        self.play(FadeIn(wave), run_time=0.7)\n        self.wait(1.0)\n        spec = FFTSpectrum(expr, max_bins=24, title="SciPy FFT Magnitude")\n        self.play(FadeOut(wave), run_time=0.4)\n        self.play(FadeIn(spec), run_time=0.7)\n        self.wait(1.2)\n`,
  async setup(api) {
    api.registerParamWidget("signal_expr", (container, { value, commit }) => {
      const clean = String(value || "").replace(/^['"]|['"]$/g, "");
      const inp = el("input", { class: "adc-input", value: clean, placeholder: "sin(2*pi*3*t) + 0.6*sin(2*pi*9*t) or array var", style: "height:28px;" });
      const apply = () => {
        const s = inp.value.trim();
        if (!s) return commit("None");
        if (/^[\[\(]/.test(s) || /^[A-Za-z_]\w*$/.test(s)) commit(s);
        else commit(JSON.stringify(s));
      };
      inp.addEventListener("change", apply);
      container.append(inp);
    });
    const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M2 8h2l1.5-4.5L8 12.5l2.5-7L12 8h2"/></svg>`;
    api.registerSidebarPanel({
      id: "signal-studio",
      title: "Signal & DSP",
      icon,
      description: "Plot, filter (Butterworth), and inspect the FFT spectrum of any 1D signal.",
      mount(body) {
        const sigIn = el("input", { class: "adc-input", value: "sin(2*pi*3*t) + 0.6*sin(2*pi*11*t)", "aria-label": "Signal expression f(t)" });
        const { chk: typstChk, wrap: typstWrap } = makeTypstToggle("sig-use-typst");
        const insWave = el("button", { class: "adc-btn full", type: "button", text: "+ Insert SignalWaveform" });
        insWave.addEventListener("click", () => {
          api.insertCode(`from signalcut import SignalWaveform\nwave = SignalWaveform(${JSON.stringify(sigIn.value || "sin(2*pi*3*t)")}, filter_type="lowpass", cutoff_hz=6.0${typstChk.checked ? ", use_typst=True" : ""})\nself.play(FadeIn(wave))`);
          api.showToast("Inserted SignalWaveform.", 2000);
        });
        const ins = el("button", { class: "adc-btn primary full", type: "button", text: "+ Insert FFTSpectrum" });
        ins.addEventListener("click", () => {
          api.insertCode(`from signalcut import FFTSpectrum\nspec = FFTSpectrum(${JSON.stringify(sigIn.value || "sin(2*pi*3*t)")}, max_bins=24${typstChk.checked ? ", use_typst=True" : ""})\nself.play(FadeIn(spec))`);
          api.showToast("Inserted FFTSpectrum.", 2000);
        });
        body.append(
          el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "Signal f(t)" }), sigIn),
          typstWrap,
          insWave,
          ins,
        );
      },
    });
  },
};

export const EXTRA_OFFICIAL_PLUGINS = [
  symCutPlugin,
  physicsCutPlugin,
  algoCutPlugin,
  geoCutPlugin,
  signalCutPlugin,
];
