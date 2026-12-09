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
import numpy as np
import sympy as sp
from datacut import Axes, Line, Polygon, Rectangle, Text, Typst, UP, VGroup, VMobject, WHITE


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


def RiemannSumPlot(expr_str: str = "x**2", a: float = 0.0, b: float = 2.0, n: int = 8, width: float = 6.0, height: float = 3.8, **kwargs):
    """Plots f(x) from a SymPy expression string with n Riemann rectangles and Typst math title."""
    mob = VGroup(**kwargs)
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
    mob.axes = axes
    mob.add(axes)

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
    mob.rects = rects
    mob.add(rects)

    curve = VMobject(stroke_color="#F472B6", stroke_width=3.2)
    curve.set_points_as_corners([axes.c2p(float(gx), float(gy)) for gx, gy in zip(xs, ys)])
    mob.add(curve)

    exact = float(sp.integrate(expr, (x, a, b)).evalf())
    tex_expr = _sympy_to_typst(expr)
    lbl = Typst(
        f'integral_({a:g})^({b:g}) {tex_expr} dif x approx {approx:.3f} quad ("exact" = {exact:.3f}, space n = {int(n)})',
        font_size=36,
        color=WHITE,
    )
    lbl.next_to(axes, UP, buff=0.22)
    mob.add(lbl)
    return mob


def TaylorApproxPlot(expr_str: str = "sin(x)", order: int = 5, x0: float = 0.0, width: float = 6.2, height: float = 3.8, **kwargs):
    """Plots f(x) alongside its SymPy Taylor polynomial of given order around x0 with Typst math title."""
    mob = VGroup(**kwargs)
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
    mob.add(axes, c_true, c_poly, lbl)
    return mob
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
    { name: "RiemannSumPlot", category: "SymCut", positional: ['"x**2"'], defaults: { a: "0.0", b: "2.0", n: "8" }, desc: "SymPy Riemann sum rectangles + exact integral", is_vmobject: true },
    { name: "TaylorApproxPlot", category: "SymCut", positional: ['"sin(x)"'], defaults: { order: "5", x0: "0.0" }, desc: "Function vs SymPy Taylor polynomial", is_vmobject: true },
  ],
  exampleScene: `from datacut import *\nfrom symcut import RiemannSumPlot, TaylorApproxPlot\n\nclass SymCutDemo(Scene):\n    def construct(self):\n        r = RiemannSumPlot("x**2", a=0, b=2, n=10)\n        self.play(FadeIn(r), run_time=0.7)\n        self.wait(1.0)\n        t = TaylorApproxPlot("sin(x)", order=5)\n        self.play(FadeOut(r), run_time=0.4)\n        self.play(FadeIn(t), run_time=0.7)\n        self.wait(1.2)\n`,
  async setup(api) {
    const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M10.5 2.5c-1.5 0-2 1-2.2 2.5L7.7 11c-.2 1.5-.7 2.5-2.2 2.5"/><line x1="5.5" y1="8" x2="10.5" y2="8"/></svg>`;
    api.registerSidebarPanel({
      id: "cas",
      title: "CAS Workbench",
      icon,
      description: "Compute derivatives, integrals, Taylor series, and factorizations in SymPy and insert them into your scene.",
      mount(body) {
        const exprIn = el("input", { class: "adc-input", value: "x**3 - 3*x + 1", placeholder: "SymPy expression in x", "aria-label": "SymPy expression" });
        const outBox = el("div", { class: "adc-output" }, "Result will appear here…");
        const ops = [
          ["Diff d/dx", "diff"],
          ["Integrate ∫", "integrate"],
          ["Factor", "factor"],
          ["Expand", "expand"],
          ["Taylor (5)", "taylor"],
          ["Solve = 0", "solve"],
        ];
        const btnGrid = el("div", { class: "adc-grid-3" });
        let lastTypst = "";
        let lastPy = "";
        for (const [lbl, op] of ops) {
          const b = el("button", { class: "adc-btn", type: "button", text: lbl });
          b.addEventListener("click", async () => {
            const expr = exprIn.value.trim() || "x**2";
            try {
              const raw = await api.runPython(`
import json, sympy as sp
from symcut import _sympy_to_typst
x = sp.Symbol("x")
e = sp.sympify(${JSON.stringify(expr)})
op = ${JSON.stringify(op)}
res = sp.diff(e, x) if op=="diff" else (sp.integrate(e, x) if op=="integrate" else (sp.factor(e) if op=="factor" else (sp.expand(e) if op=="expand" else (sp.series(e, x, 0, 6).removeO() if op=="taylor" else sp.solve(e, x)))))
json.dumps({"text": str(res), "typst": _sympy_to_typst(res)})
`);
              const data = JSON.parse(String(raw));
              lastPy = data.text;
              lastTypst = data.typst;
              outBox.textContent = data.text;
            } catch (err) {
              outBox.textContent = "Error: " + (err?.message || err);
            }
          });
          btnGrid.append(b);
        }
        const insBtn = el("button", { class: "adc-btn primary full", type: "button", text: "+ Insert Result as Typst" });
        insBtn.addEventListener("click", () => {
          const formula = lastTypst || (exprIn.value.trim() || "x^2").replace(/\*\*/g, "^").replace(/\*/g, " ");
          api.insertCode(`sym_res = Typst(${JSON.stringify(formula)}, font_size=40, color="#5EEAD4")\nself.play(Write(sym_res))`);
          api.showToast("Inserted SymPy Typst formula into scene.", 2000);
        });
        const riemannBtn = el("button", { class: "adc-btn full", type: "button", text: "+ Insert RiemannSumPlot" });
        riemannBtn.addEventListener("click", () => {
          api.insertCode(`from symcut import RiemannSumPlot\nriemann = RiemannSumPlot(${JSON.stringify(exprIn.value.trim() || "x**2")}, a=0, b=2, n=10)\nself.play(FadeIn(riemann))`);
          api.showToast("Inserted RiemannSumPlot.", 2000);
        });
        body.append(
          el("div", { class: "adc-field" },
            el("label", { class: "adc-field-label", text: "Expression f(x)" }),
            exprIn,
          ),
          btnGrid,
          el("div", { class: "adc-field" },
            el("label", { class: "adc-field-label", text: "Symbolic Output" }),
            outBox,
          ),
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
const PHYSICSCUT_PY = `"""PhysicsCut — Official 2D Physics & ODE Simulation Mobjects for DataCut."""
from __future__ import annotations
import math
import numpy as np
from scipy.integrate import solve_ivp
from datacut import Axes, Circle, Cube, Dot, Group, Line, Sphere, Square, Text, Typst, UP, VGroup, VMobject, WHITE


def ProjectileMotion(v0: float = 18.0, angle_deg: float = 48.0, g: float = 9.81, drag: float = 0.02, width: float = 6.2, height: float = 3.8, use_typst: bool = False, **kwargs):
    """Exact trajectory with optional quadratic air drag integrated via scipy.integrate.solve_ivp."""
    mob = VGroup(**kwargs)
    rad = math.radians(angle_deg)
    vx0, vy0 = v0 * math.cos(rad), v0 * math.sin(rad)

    def rhs(t, s):
        x, y, vx, vy = s
        spd = math.hypot(vx, vy)
        return [vx, vy, -drag * spd * vx, -g - drag * spd * vy]

    def hit_ground(t, s):
        return s[1] if t > 0.05 else 1.0
    hit_ground.terminal = True
    hit_ground.direction = -1

    sol = solve_ivp(rhs, (0, 20), [0.0, 0.0, vx0, vy0], events=hit_ground, max_step=0.08)
    xs, ys = sol.y[0], np.maximum(0.0, sol.y[1])
    xmax = max(2.0, float(np.max(xs)) * 1.12)
    ymax = max(2.0, float(np.max(ys)) * 1.2)

    axes = Axes(x_range=(0, xmax, max(1.0, xmax / 5)), y_range=(0, ymax, max(1.0, ymax / 4)), width=width, height=height, axis_config={"stroke_color": "#7C86B0"})
    traj = VMobject(stroke_color="#5EEAD4", stroke_width=3.2)
    traj.set_points_as_corners([axes.c2p(float(gx), float(gy)) for gx, gy in zip(xs, ys)])
    ball = Dot(axes.c2p(float(xs[-1]), float(ys[-1])), radius=0.11, fill_color="#F472B6")
    if use_typst:
        lbl = Typst(f'v_0 = {v0:g} " m/s", quad theta = {angle_deg:g} degree, quad R = {xs[-1]:.1f} " m"', font_size=34, color=WHITE).next_to(axes, UP, buff=0.2)
    else:
        lbl = Text(f"Projectile: v0={v0} m/s, angle={angle_deg} deg, range={xs[-1]:.1f} m", font_size=19, color=WHITE, weight="BOLD").next_to(axes, UP, buff=0.18)
    mob.add(axes, traj, ball, lbl)
    return mob


def SpringMassOscillator(k: float = 12.0, m: float = 1.0, damping: float = 0.45, x0: float = 2.0, width: float = 6.2, height: float = 3.6, use_typst: bool = False, **kwargs):
    """Damped harmonic oscillator phase/time plot integrated with SciPy."""
    mob = VGroup(**kwargs)
    sol = solve_ivp(lambda t, s: [s[1], -(k / m) * s[0] - (damping / m) * s[1]], (0, 10), [x0, 0.0], t_eval=np.linspace(0, 10, 120))
    ts, xs = sol.t, sol.y[0]
    ymax = max(1.0, float(np.max(np.abs(xs))) * 1.2)
    axes = Axes(x_range=(0, 10, 2), y_range=(-ymax, ymax, max(0.5, ymax / 2)), width=width, height=height, axis_config={"stroke_color": "#7C86B0"})
    curve = VMobject(stroke_color="#FBBF24", stroke_width=3.0)
    curve.set_points_as_corners([axes.c2p(float(t), float(x)) for t, x in zip(ts, xs)])
    if use_typst:
        lbl = Typst(f'bold("Damped Oscillator") quad (k = {k:g}, space m = {m:g}, space c = {damping:g})', font_size=34, color=WHITE).next_to(axes, UP, buff=0.2)
    else:
        lbl = Text(f"Damped Oscillator (k={k}, m={m}, c={damping})", font_size=19, color=WHITE, weight="BOLD").next_to(axes, UP, buff=0.18)
    mob.add(axes, curve, lbl)
    return mob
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

    def add_sphere(self, pos=(0.0, 0.0, 2.0), radius: float = 0.45, restitution: float = 0.72, velocity=(0.0, 0.0, 0.0), density: float = 1.5):
        pos = [float(p) for p in pos]
        vel = [float(v) for v in velocity]
        if self._rapier is not None and self._world is not None:
            rb_desc = self._rapier.RigidBodyDesc.dynamic().setTranslation(pos[0], pos[1], pos[2]).setLinvel(vel[0], vel[1], vel[2])
            rb = self._world.createRigidBody(rb_desc)
            cd = self._rapier.ColliderDesc.ball(float(radius)).setRestitution(float(restitution)).setDensity(float(density)).setFriction(0.5)
            self._world.createCollider(cd, rb)
            entry = {"kind": "sphere", "radius": float(radius), "rb": rb, "pos": pos, "vel": vel, "e": float(restitution), "mob": None, "base_pts": None}
        else:
            entry = {"kind": "sphere", "radius": float(radius), "rb": None, "pos": list(pos), "vel": list(vel), "e": float(restitution), "mob": None, "base_pts": None}
        self._bodies.append(entry)
        return len(self._bodies) - 1

    def add_box(self, pos=(0.0, 0.0, 2.0), half_extents=(0.35, 0.35, 0.35), restitution: float = 0.45, velocity=(0.0, 0.0, 0.0), density: float = 1.0):
        pos = [float(p) for p in pos]
        vel = [float(v) for v in velocity]
        he = [float(h) for h in half_extents]
        if self._rapier is not None and self._world is not None:
            rb_desc = self._rapier.RigidBodyDesc.dynamic().setTranslation(pos[0], pos[1], pos[2]).setLinvel(vel[0], vel[1], vel[2])
            rb = self._world.createRigidBody(rb_desc)
            cd = self._rapier.ColliderDesc.cuboid(he[0], he[1], he[2]).setRestitution(float(restitution)).setDensity(float(density)).setFriction(0.6)
            self._world.createCollider(cd, rb)
            entry = {"kind": "box", "he": he, "rb": rb, "pos": pos, "vel": vel, "e": float(restitution), "mob": None, "base_pts": None}
        else:
            entry = {"kind": "box", "he": he, "rb": None, "pos": list(pos), "vel": list(vel), "e": float(restitution), "mob": None, "base_pts": None}
        self._bodies.append(entry)
        return len(self._bodies) - 1

    def attach_mobject(self, idx: int, mobject):
        """Bind a 3D Mobject (centered at ORIGIN) to rigid body idx so sync_mobjects() updates its 3D pose."""
        b = self._bodies[idx]
        members = list(mobject.family_members_with_points())
        b["mob"] = mobject
        b["members"] = members
        b["base_pts"] = [sm.get_points().copy() for sm in members]
        self._sync_one(idx)
        return mobject

    def step(self, dt: float = 1.0 / 60.0):
        if self._world is not None:
            self._world.timestep = float(dt)
            self._world.step()
        else:
            gx, gy, gz = self.gravity
            for b in self._bodies:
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
        if b["mob"] is None:
            return
        pos = self.body_position(idx)
        rot_T = self.body_rot_matrix(idx).T
        for sm, base in zip(b["members"], b["base_pts"]):
            sm.set_points(base @ rot_T + pos)

    def sync_mobjects(self):
        for idx in range(len(self._bodies)):
            self._sync_one(idx)


def RigidBodyTower3D(floor_z: float = -1.5, **kwargs):
    """Real live 3D rigid-body physics simulation (Rapier3D WASM):
    a heavy golden wrecking sphere smashes into a 3D pyramid of cubes while a second sphere bounces in."""
    world = PhysicsWorld3D(gravity=(0.0, 0.0, -9.81))
    world.add_ground(z=floor_z, restitution=0.58, friction=0.65)

    floor = Square(side_length=9.6, fill_color="#1E293B", fill_opacity=0.88, stroke_color="#475569", stroke_width=1.5)
    floor.move_to([0.0, 0.0, floor_z])

    grid = VGroup()
    for g in np.linspace(-4.2, 4.2, 9):
        grid.add(Line([g, -4.2, floor_z + 0.01], [g, 4.2, floor_z + 0.01], stroke_color="#334155", stroke_width=0.9))
        grid.add(Line([-4.2, g, floor_z + 0.01], [4.2, g, floor_z + 0.01], stroke_color="#334155", stroke_width=0.9))

    grp = Group(floor, grid, **kwargs)
    grp.world = world

    # 3D Pyramid of 6 cubes on the right
    side = 0.68
    h = side / 2.0
    gap = 0.04
    palette = ["#38BDF8", "#60A5FA", "#818CF8", "#A78BFA", "#C084FC", "#F472B6"]
    tower_positions = [
        # Bottom row (3)
        (1.3, -(side + gap), floor_z + h + 0.01),
        (1.3, 0.0, floor_z + h + 0.01),
        (1.3, (side + gap), floor_z + h + 0.01),
        # Middle row (2)
        (1.3, -(side + gap) * 0.5, floor_z + 3 * h + 0.02),
        (1.3, (side + gap) * 0.5, floor_z + 3 * h + 0.02),
        # Top (1)
        (1.3, 0.0, floor_z + 5 * h + 0.03),
    ]
    for pos, col in zip(tower_positions, palette):
        bid = world.add_box(pos=pos, half_extents=(h, h, h), restitution=0.42, density=0.9)
        cube = Cube(side_length=side, color=col, opacity=0.94)
        world.attach_mobject(bid, cube)
        grp.add(cube)

    # Heavy golden wrecking sphere launched into the tower
    ball_r = 0.52
    b1 = world.add_sphere(pos=(-3.1, -0.08, floor_z + 1.35), radius=ball_r, restitution=0.72, velocity=(6.8, 0.12, 1.45), density=4.5)
    ball1 = Sphere(radius=ball_r, color="#FBBF24", resolution=(22, 22))
    world.attach_mobject(b1, ball1)
    grp.add(ball1)

    # Secondary emerald sphere dropping & bouncing into the fray
    ball2_r = 0.36
    b2 = world.add_sphere(pos=(0.4, -2.1, floor_z + 3.2), radius=ball2_r, restitution=0.82, velocity=(0.6, 1.35, 0.0), density=1.8)
    ball2 = Sphere(radius=ball2_r, color="#34D399", resolution=(20, 20))
    world.attach_mobject(b2, ball2)
    grp.add(ball2)

    def _step_updater(m, dt):
        dt_clamped = min(max(float(dt), 0.0), 0.05)
        if dt_clamped <= 0.0:
            return
        substeps = 2
        sub_dt = dt_clamped / substeps
        for _ in range(substeps):
            world.step(sub_dt)
        world.sync_mobjects()

    grp.apply_depth_test()
    grp._physics_updater = _step_updater
    grp.start = lambda: grp.add_updater(_step_updater)
    grp.stop = lambda: grp.remove_updater(_step_updater)
    return grp


def RigidBodyDrop3D(floor_z: float = -1.5, **kwargs):
    """Alias for RigidBodyTower3D live 3D rigid-body simulation (Rapier3D WASM)."""
    return RigidBodyTower3D(floor_z=floor_z, **kwargs)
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
    { name: "RigidBodyTower3D", category: "PhysicsCut", positional: [], defaults: { floor_z: "-1.5" }, desc: "Live 3D Rapier3D rigid-body wrecking-ball vs cube tower simulation", is_vmobject: false },
    { name: "ProjectileMotion", category: "PhysicsCut", positional: [], defaults: { v0: "18.0", angle_deg: "48.0", drag: "0.02" }, desc: "Projectile trajectory with quadratic air drag", is_vmobject: true },
    { name: "SpringMassOscillator", category: "PhysicsCut", positional: [], defaults: { k: "12.0", m: "1.0", damping: "0.45" }, desc: "Damped spring-mass ODE oscillator", is_vmobject: true },
  ],
  exampleScene: `from datacut import *\nfrom physicscut import RigidBodyTower3D\n\nclass PhysicsDemo(Scene):\n    def construct(self):\n        # Live 3D Rigid-Body Simulation powered by Rapier3D WASM\n        sim = RigidBodyTower3D(floor_z=-1.5)\n        self.frame.reorient(26, 68, 0)\n        self.add(sim)\n        sim.start()\n        self.play(self.frame.animate.reorient(-18, 62, 0), run_time=4.0, rate_func=smooth)\n        sim.stop()\n        self.wait(0.4)\n`,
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
        const v0 = el("input", { class: "adc-input", type: "number", value: "20", step: "1", "aria-label": "Initial speed v0" });
        const ang = el("input", { class: "adc-input", type: "number", value: "48", step: "1", "aria-label": "Launch angle degrees" });
        const drag = el("input", { class: "adc-input", type: "number", value: "0.02", step: "0.01", "aria-label": "Drag coefficient" });
        const ins3d = el("button", { class: "adc-btn primary full", type: "button", text: "+ Insert Live 3D Rigid-Body Sim" });
        ins3d.addEventListener("click", () => {
          api.insertCode(`from physicscut import RigidBodyTower3D\nsim = RigidBodyTower3D()\nself.frame.reorient(26, 68, 0)\nself.add(sim)\nsim.start()\nself.wait(3.5)\nsim.stop()`);
          api.showToast("Inserted RigidBodyTower3D (Rapier3D WASM).", 2000);
        });
        const { chk: typstChk, wrap: typstWrap } = makeTypstToggle("phys-use-typst");
        const insProj = el("button", { class: "adc-btn full", type: "button", text: "+ Insert ProjectileMotion" });
        insProj.addEventListener("click", () => {
          api.insertCode(`from physicscut import ProjectileMotion\nproj = ProjectileMotion(v0=${Number(v0.value) || 20}, angle_deg=${Number(ang.value) || 48}, drag=${Number(drag.value) || 0.02}${typstChk.checked ? ", use_typst=True" : ""})\nself.play(FadeIn(proj))`);
          api.showToast("Inserted ProjectileMotion.", 2000);
        });
        const insOsc = el("button", { class: "adc-btn full", type: "button", text: "+ Insert SpringMassOscillator" });
        insOsc.addEventListener("click", () => {
          api.insertCode(`from physicscut import SpringMassOscillator\nosc = SpringMassOscillator(k=12.0, m=1.0, damping=0.45${typstChk.checked ? ", use_typst=True" : ""})\nself.play(FadeIn(osc))`);
          api.showToast("Inserted SpringMassOscillator.", 2000);
        });
        body.append(
          el("div", { class: "adc-section-h", text: "3D Rigid-Body Engine (Rapier3D WASM)" }),
          ins3d,
          el("div", { class: "adc-section-h", text: "ODE Mechanics (SciPy)" }),
          el("div", { class: "adc-grid-3" },
            el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "v0 (m/s)" }), v0),
            el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "Angle (°)" }), ang),
            el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "Drag" }), drag),
          ),
          typstWrap,
          insProj,
          insOsc,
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
import networkx as nx
from datacut import Circle, Line, Rectangle, RoundedRectangle, Text, Typst, UP, VGroup, WHITE


def GraphMobject(G=None, layout: str = "spring", highlight_path=None, scale_factor: float = 2.4, title: str = "Graph", use_typst: bool = False, **kwargs):
    """Renders any NetworkX graph with spring/circular layout and optional highlighted shortest path."""
    mob = VGroup(**kwargs)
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
    mob.add(edges_grp)

    nodes_grp = VGroup()
    for n in G.nodes():
        is_hi = n in path_nodes
        c = Circle(radius=0.24, fill_color="#14B8A6" if is_hi else "#1E293B", fill_opacity=0.95, stroke_color="#5EEAD4" if is_hi else "#94A3B8", stroke_width=2.0).move_to(coords[n])
        t = Text(str(n)[:4], font_size=16, color=WHITE, weight="BOLD").move_to(coords[n])
        nodes_grp.add(VGroup(c, t))
    mob.add(nodes_grp)

    if use_typst:
        hdr = Typst(f'bold("{title}") quad (|V| = {G.number_of_nodes()}, space |E| = {G.number_of_edges()})', font_size=34, color=WHITE).next_to(nodes_grp, UP, buff=0.25)
    else:
        hdr = Text(f"{title} (|V|={G.number_of_nodes()}, |E|={G.number_of_edges()})", font_size=21, color=WHITE, weight="BOLD").next_to(nodes_grp, UP, buff=0.25)
    mob.add(hdr)
    return mob


def ArrayVisualizer(values=None, highlight=None, cell_size: float = 0.72, title: str = "Array", use_typst: bool = False, **kwargs):
    """Visualizes an array of numbers as cells with index labels and highlighted pointers."""
    mob = VGroup(**kwargs)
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
    mob.add(cells)
    if use_typst:
        hdr = Typst(f'bold("{title}")', font_size=34, color=WHITE).next_to(cells, UP, buff=0.22)
    else:
        hdr = Text(title, font_size=21, color=WHITE, weight="BOLD").next_to(cells, UP, buff=0.22)
    mob.add(hdr)
    return mob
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
    { name: "GraphMobject", category: "AlgoCut", positional: [], defaults: { layout: '"spring"' }, desc: "NetworkX graph with path highlighting", is_vmobject: true },
    { name: "ArrayVisualizer", category: "AlgoCut", positional: ["[5, 2, 8, 1, 9, 3]"], defaults: { highlight: "[1, 3]" }, desc: "Indexed array cells for sorting/search", is_vmobject: true },
  ],
  exampleScene: `from datacut import *\nimport networkx as nx\nfrom algocut import GraphMobject, ArrayVisualizer\n\nclass AlgoDemo(Scene):\n    def construct(self):\n        G = nx.petersen_graph()\n        path = nx.shortest_path(G, 0, 7)\n        g = GraphMobject(G, highlight_path=path, title="Shortest Path")\n        self.play(FadeIn(g), run_time=0.7)\n        self.wait(1.0)\n        arr = ArrayVisualizer([5, 2, 8, 1, 9, 3], highlight=[1, 3], title="Min Swap")\n        self.play(FadeOut(g), run_time=0.4)\n        self.play(FadeIn(arr), run_time=0.7)\n        self.wait(1.2)\n`,
  async setup(api) {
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
import heapq
import json
import math
import os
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


def WorldChoroplethMap(
    gdf=None,
    value_col: str | None = "gdp_md",
    highlight_countries=None,
    routes=None,
    cities=None,
    title: str = "World Map · Natural Earth (GeoPandas)",
    width: float = 11.4,
    height: float = 5.6,
    **kwargs,
):
    """Real 176-country Natural Earth world map rendered from a geopandas.GeoDataFrame."""
    mob = VGroup(**kwargs)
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
    if value_col and value_col in gdf.columns:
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
    return mob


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


def EarthGlobe3D(
    radius: float = 2.35,
    texture: str = "day_night",
    routes=None,
    title: str = "3D Earth Globe",
    **kwargs,
):
    """3D Planet Earth textured with NASA Day/Night equirectangular textures + 3D great-circle routes."""
    sphere = Sphere(radius=radius, resolution=(44, 44))
    if texture == "night":
        globe = TexturedSurface(sphere, EARTH_NIGHT_TEX)
    elif texture == "day":
        globe = TexturedSurface(sphere, EARTH_DAY_TEX)
    else:
        globe = TexturedSurface(sphere, EARTH_DAY_TEX, EARTH_NIGHT_TEX)

    arcs = VGroup()
    default_routes = routes if routes is not None else [
        ((-70.65, -33.44), (-3.7, 40.4)),   # Santiago -> Madrid
        ((-74.0, 40.7), (139.7, 35.7)),     # NYC -> Tokyo
        ((-3.7, 40.4), (139.7, 35.7)),      # Madrid -> Tokyo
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

    grp = Group(globe, arcs, **kwargs)
    grp.apply_depth_test()
    grp.globe = globe
    grp.arcs = arcs
    return grp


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


def StreetRoutingPlot(
    G: nx.Graph | None = None,
    algorithm: str = "astar",
    show_explored: bool = True,
    title: str | None = None,
    width: float = 9.2,
    height: float = 5.4,
    **kwargs,
):
    """Real A* or Dijkstra street routing on OpenStreetMap streets (Santiago, Chile by default),
    batched into single VMobjects per wave for lag-free 60fps browser animation."""
    mob = VGroup(**kwargs)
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

    # Pick opposite corners (SW -> NE) of the real street grid for a clear long route
    nodes_list = list(G.nodes())
    start = min(nodes_list, key=lambda n: (G.nodes[n]["x"] - minx) ** 2 + (G.nodes[n]["y"] - miny) ** 2)
    end = min(nodes_list, key=lambda n: (G.nodes[n]["x"] - maxx) ** 2 + (G.nodes[n]["y"] - maxy) ** 2)

    path, explored, dist_m = run_street_search(G, start, end, algorithm=algorithm)
    mob.path = path
    mob.explored_count = len(explored)
    mob.distance_m = dist_m

    # Base street network batched into just 2 VMobjects (main roads + residential)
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

    # Explored search frontier batched into 24 single VMobjects for lag-free 60fps animation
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

    # Optimal shortest path
    if len(path) >= 2:
        route = VMobject(stroke_color="#F472B6", stroke_width=4.8)
        route.set_points_as_corners([to_pt(n) for n in path])
        mob.route = route
        mob.add(route)
    else:
        mob.route = VGroup()

    return mob


def CityStreetMap(G: nx.Graph | None = None, title: str = "Santiago, Chile · OpenStreetMap", **kwargs):
    """Renders a real OpenStreetMap city street network without routing overlay."""
    return StreetRoutingPlot(G=G, algorithm="astar", show_explored=False, title=title, **kwargs)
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
    { name: "WorldChoroplethMap", category: "GeoCut", positional: [], defaults: { title: '"World Map (Natural Earth)"' }, desc: "Real 176-country Natural Earth map via GeoPandas", is_vmobject: true },
    { name: "EarthGlobe3D", category: "GeoCut", positional: [], defaults: { radius: "2.35", texture: '"day_night"' }, desc: "3D Earth sphere with NASA day/night textures & 3D arcs", is_vmobject: false },
    { name: "StreetRoutingPlot", category: "GeoCut", positional: [], defaults: { algorithm: '"astar"', show_explored: "True" }, desc: "Real OSM city streets with A* / Dijkstra routing", is_vmobject: true },
    { name: "CityStreetMap", category: "GeoCut", positional: [], defaults: {}, desc: "Real OpenStreetMap street network (Santiago, Chile)", is_vmobject: true },
  ],
  exampleScene: `from datacut import *\nfrom geocut import WorldChoroplethMap, StreetRoutingPlot, EarthGlobe3D\n\nclass GeoDemo(Scene):\n    def construct(self):\n        # 1. Real 176-country Natural Earth World Map (GeoPandas)\n        world = WorldChoroplethMap(\n            highlight_countries=["Chile", "Spain", "Japan", "United States of America"],\n            title="Natural Earth 110m · GeoPandas",\n        )\n        self.play(FadeIn(world), run_time=0.65)\n        self.wait(0.8)\n\n        # 2. Animated Dijkstra search wave on real Santiago, Chile OSM streets\n        dijk = StreetRoutingPlot(algorithm="dijkstra", show_explored=True)\n        self.play(FadeOut(world), run_time=0.35)\n        self.play(FadeIn(dijk.base_group), run_time=0.4)\n        self.play(LaggedStart(*(FadeIn(w, run_time=0.2) for w in dijk.explored_waves), lag_ratio=0.14), run_time=2.0)\n        self.play(ShowCreation(dijk.route), run_time=0.85)\n        self.wait(0.6)\n\n        # 3. Animated A* search wave (directed heuristic) on the same OSM streets\n        astar = StreetRoutingPlot(algorithm="astar", show_explored=True)\n        self.play(FadeOut(dijk.base_group), FadeOut(dijk.explored_waves), FadeOut(dijk.route), run_time=0.35)\n        self.play(FadeIn(astar.base_group), run_time=0.4)\n        self.play(LaggedStart(*(FadeIn(w, run_time=0.2) for w in astar.explored_waves), lag_ratio=0.14), run_time=1.5)\n        self.play(ShowCreation(astar.route), run_time=0.85)\n        self.wait(0.6)\n\n        # 4. 3D Textured Planet Earth Globe + 3D Flight Arcs (with depth testing)\n        globe = EarthGlobe3D(radius=2.35, texture="day_night")\n        globe.apply_depth_test()\n        self.play(FadeOut(astar.base_group), FadeOut(astar.explored_waves), FadeOut(astar.route), run_time=0.35)\n        self.frame.reorient(25, 70, 0)\n        self.play(FadeIn(globe), run_time=0.7)\n        self.play(Rotate(globe, angle=PI / 2, axis=OUT, about_point=ORIGIN), run_time=1.8)\n        self.wait(0.5)\n`,
  async setup(api) {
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
const SIGNALCUT_PY = `"""SignalCut — Official DSP, FFT Spectrum & Fourier Mobjects for DataCut."""
from __future__ import annotations
import numpy as np
from scipy.fft import rfft, rfftfreq
from datacut import Axes, Rectangle, Text, Typst, UP, VGroup, VMobject, WHITE


def SpectrumBarsPlot(freq1: float = 3.0, freq2: float = 8.0, n_bars: int = 24, width: float = 6.2, height: float = 3.6, use_typst: bool = False, **kwargs):
    """Computes real SciPy FFT magnitude spectrum and renders frequency bars."""
    mob = VGroup(**kwargs)
    sr = 128
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = np.sin(2 * np.pi * freq1 * t) + 0.6 * np.sin(2 * np.pi * freq2 * t)
    mag = np.abs(rfft(sig))[:n_bars]
    mag = mag / max(1e-6, float(np.max(mag)))
    axes = Axes(x_range=(0, n_bars, 4), y_range=(0, 1.15, 0.25), width=width, height=height, axis_config={"stroke_color": "#7C86B0"})
    bars = VGroup()
    for i, v in enumerate(mag):
        p0 = axes.c2p(i, 0.0)
        p1 = axes.c2p(i + 0.8, float(v))
        bw = max(0.03, abs(p1[0] - p0[0]))
        bh = max(0.02, abs(p1[1] - p0[1]))
        r = Rectangle(width=bw, height=bh, fill_color="#5EEAD4" if v < 0.5 else "#F472B6", fill_opacity=0.82, stroke_width=0)
        r.move_to([(p0[0] + p1[0]) / 2, p0[1] + bh / 2, 0])
        bars.add(r)
    if use_typst:
        lbl = Typst(f'bold("FFT Spectrum") quad (f_1 = {freq1:g} " Hz", space f_2 = {freq2:g} " Hz")', font_size=34, color=WHITE).next_to(axes, UP, buff=0.2)
    else:
        lbl = Text(f"FFT Spectrum ({freq1:.0f} Hz + {freq2:.0f} Hz)", font_size=20, color=WHITE, weight="BOLD").next_to(axes, UP, buff=0.18)
    mob.add(axes, bars, lbl)
    return mob
`;

export const signalCutPlugin = {
  id: "signalcut",
  name: "SignalCut",
  version: "0.4.0",
  official: true,
  icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="2 12 6 12 9 4 13 20 16 10 18 12 22 12"/></svg>`,
  category: "Signal & DSP",
  description: "Digital Signal Processing & FFT visualizations powered by SciPy (scipy.fft / scipy.signal) with interactive Signal Studio panel.",
  pythonPackages: ["scipy"],
  pythonModule: { name: "signalcut", code: SIGNALCUT_PY },
  mobjects: [
    { name: "SpectrumBarsPlot", category: "SignalCut", positional: [], defaults: { freq1: "3.0", freq2: "8.0", n_bars: "24" }, desc: "SciPy FFT magnitude spectrum bars", is_vmobject: true },
  ],
  exampleScene: `from datacut import *\nfrom signalcut import SpectrumBarsPlot\n\nclass SignalDemo(Scene):\n    def construct(self):\n        spec = SpectrumBarsPlot(freq1=3, freq2=9, n_bars=24)\n        self.play(FadeIn(spec))\n        self.wait(1.5)\n`,
  async setup(api) {
    const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M2 8h2l1.5-4.5L8 12.5l2.5-7L12 8h2"/></svg>`;
    api.registerSidebarPanel({
      id: "signal-studio",
      title: "Signal & DSP",
      icon,
      description: "Design composite sine signals and insert real SciPy FFT spectrum visualizations.",
      mount(body) {
        const f1 = el("input", { class: "adc-input", type: "number", value: "3", "aria-label": "Frequency 1 Hz" });
        const f2 = el("input", { class: "adc-input", type: "number", value: "9", "aria-label": "Frequency 2 Hz" });
        const { chk: typstChk, wrap: typstWrap } = makeTypstToggle("sig-use-typst");
        const ins = el("button", { class: "adc-btn primary full", type: "button", text: "+ Insert SpectrumBarsPlot" });
        ins.addEventListener("click", () => {
          api.insertCode(`from signalcut import SpectrumBarsPlot\nspec = SpectrumBarsPlot(freq1=${Number(f1.value) || 3}, freq2=${Number(f2.value) || 9}${typstChk.checked ? ", use_typst=True" : ""})\nself.play(FadeIn(spec))`);
          api.showToast("Inserted SpectrumBarsPlot.", 2000);
        });
        body.append(
          el("div", { class: "adc-grid-2" },
            el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "Frequency f1 (Hz)" }), f1),
            el("div", { class: "adc-field" }, el("label", { class: "adc-field-label", text: "Frequency f2 (Hz)" }), f2),
          ),
          typstWrap,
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
