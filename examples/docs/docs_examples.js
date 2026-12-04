// Dedicated file-system projects for every documentation example.
// Every example has a unique reserved ID ("example:...") so it can be added
// as a project in the editor without duplication (prompting before overwrite).
// All Python code is 100% pure native ManimGL.

const SAMPLE_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAnUlEQVR42u3UsQmAMABE0dNkGGdy/zVMLKwUFWvz0qQQgjw+Ny1r7yVbSrbUtNNd0lIv9/H97dvTG+/v3r/x5d3r/f3falpq5gx9AAAYHqAoAAAAG6AAAAAAGEEFAABgAxQAAAAAI6gAAABsgAIAAABgBBUAAIANUAAAAACMoAIAALABCgAAAIARVAAAADZAAQAAADCCCgAAwAb84exaOENB0SUspwAAAABJRU5ErkJggg==";

const SAMPLE_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
  <circle cx="100" cy="100" r="82" fill="#3b82f6" fill-opacity="0.25" stroke="#60a5fa" stroke-width="8"/>
  <polygon points="100,32 162,146 38,146" fill="#f59e0b" fill-opacity="0.85" stroke="#fde68a" stroke-width="5"/>
  <circle cx="100" cy="112" r="20" fill="#10b981"/>
</svg>
`;

const SAMPLE_OBJ = `# Z-up square pyramid with crisp outward flat face normals
v -1.0 -1.0 0.0
v  1.0 -1.0 0.0
v  1.0  1.0 0.0
v -1.0  1.0 0.0
v  0.0  0.0 1.6
vn  0.0  0.0 -1.0
vn  0.0 -0.8480 0.5299
vn  0.8480 0.0  0.5299
vn  0.0  0.8480 0.5299
vn -0.8480 0.0  0.5299
f 1//1 4//1 3//1
f 1//1 3//1 2//1
f 1//2 2//2 5//2
f 2//3 3//3 5//3
f 3//4 4//4 5//4
f 4//5 1//5 5//5
`;

export const DOCS_EXAMPLES = {
  "example:intro-hola-manim": {
    id: "example:intro-hola-manim",
    title: "Ejemplo: Hola ManimGL",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class HolaManim(Scene):
    def construct(self):
        titulo = Typst("f(x) = integral_0^x e^(-t^2) dif t")
        titulo.scale(1.2).to_edge(UP)

        circulo = Circle(radius=1.5, color=BLUE)
        circulo.set_fill(BLUE, opacity=0.35)

        self.play(Write(titulo), ShowCreation(circulo), name="Entrada")
        self.play(circulo.animate.scale(1.25).set_color(TEAL), name="Escala")
        self.wait(1)
`,
      },
    ],
  },

  "example:intro-imports-calificados": {
    id: "example:intro-imports-calificados",
    title: "Ejemplo: Imports calificados",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `import manimlib as ml

class EscenaCalificada(ml.Scene):
    def construct(self):
        formula = ml.Typst("a^2 + b^2 = c^2").scale(1.4)
        subtitulo = ml.Text("Usando import manimlib as ml", font_size=28)
        subtitulo.next_to(formula, ml.DOWN, buff=0.5)

        self.play(ml.Write(formula))
        self.play(ml.FadeIn(subtitulo, shift=ml.UP * 0.2))
        self.wait(1)
`,
      },
    ],
  },

  "example:multifile-modulos": {
    id: "example:multifile-modulos",
    title: "Ejemplo: Proyecto multi-archivo",
    activeFile: "main.py",
    files: [
      { path: "utils", kind: "dir" },
      {
        path: "utils/tarjetas.py",
        content: `from manimlib import *

def crear_tarjeta(titulo: str, formula: str, color=BLUE) -> VGroup:
    fondo = RoundedRectangle(width=4.6, height=2.2, corner_radius=0.2)
    fondo.set_fill(color, opacity=0.18)
    fondo.set_stroke(color, width=2.5)

    etiqueta = Text(titulo, font_size=28, color=WHITE)
    etiqueta.next_to(fondo.get_top(), DOWN, buff=0.25)

    ecuacion = Typst(formula).scale(1.1)
    ecuacion.next_to(etiqueta, DOWN, buff=0.35)

    return VGroup(fondo, etiqueta, ecuacion)
`,
      },
      {
        path: "main.py",
        content: `from manimlib import *
from utils.tarjetas import crear_tarjeta

class ProyectoModular(Scene):
    def construct(self):
        t1 = crear_tarjeta("Euler", "e^(i pi) + 1 = 0", BLUE)
        t2 = crear_tarjeta("Gauss", "integral_(-oo)^oo e^(-x^2) dif x = sqrt(pi)", TEAL)

        grupo = VGroup(t1, t2).arrange(RIGHT, buff=0.7)
        self.play(LaggedStartMap(FadeIn, grupo, shift=UP * 0.3, lag_ratio=0.3))
        self.wait(1)
`,
      },
    ],
  },

  "example:scenes-multiples": {
    id: "example:scenes-multiples",
    title: "Ejemplo: Múltiples escenas",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class EscenaCirculo(Scene):
    def construct(self):
        c = Circle(radius=1.8, color=BLUE).set_fill(BLUE, 0.3)
        self.play(ShowCreation(c), name="Círculo")
        self.wait(1)

class EscenaEstrella(Scene):
    def construct(self):
        angulos = np.linspace(0, TAU, 11)[:-1]
        radios = [2.0 if i % 2 == 0 else 0.85 for i in range(10)]
        puntos = [r * np.array([np.cos(a), np.sin(a), 0]) for a, r in zip(angulos, radios)]
        estrella = Polygon(*puntos, color=YELLOW).set_fill(YELLOW, 0.35)
        self.play(ShowCreation(estrella), name="Estrella")
        self.play(Rotate(estrella, PI / 2), run_time=1.5)
        self.wait(1)
`,
      },
    ],
  },

  "example:mobjects-layout-geometria": {
    id: "example:mobjects-layout-geometria",
    title: "Ejemplo: Geometría y Layout",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class GeometriaYLayout(Scene):
    def construct(self):
        figuras = VGroup(
            Circle(radius=0.6),
            Square(side_length=1.1),
            RegularPolygon(n=6, radius=0.65),
            RoundedRectangle(width=1.3, height=0.9, corner_radius=0.2),
        )
        figuras.set_color_by_gradient(BLUE, TEAL, GREEN, YELLOW)
        for f in figuras:
            f.set_fill(f.get_color(), opacity=0.35)
        figuras.arrange(RIGHT, buff=0.6)

        llave = Brace(figuras, DOWN, buff=0.35)
        texto_llave = llave.get_text("VGroup organizado con arrange()")
        marco = SurroundingRectangle(figuras, color=WHITE, buff=0.25)

        self.play(LaggedStartMap(GrowFromCenter, figuras, lag_ratio=0.18))
        self.play(GrowFromCenter(llave), Write(texto_llave), ShowCreation(marco))
        self.wait(1)
`,
      },
    ],
  },

  "example:mobjects-boolean-ops": {
    id: "example:mobjects-boolean-ops",
    title: "Ejemplo: Operaciones Booleanas",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class OperacionesBooleanas(Scene):
    def construct(self):
        a = Circle(radius=1.1, color=BLUE).shift(LEFT * 0.6)
        b = Circle(radius=1.1, color=RED).shift(RIGHT * 0.6)

        union = Union(a, b, color=GREEN, fill_opacity=0.45).scale(0.6).to_corner(UL, buff=0.9)
        inter = Intersection(a, b, color=YELLOW, fill_opacity=0.6).scale(0.6).to_corner(UR, buff=0.9)
        diff = Difference(a, b, color=PURPLE, fill_opacity=0.5).scale(0.6).to_corner(DL, buff=0.9)
        excl = Exclusion(a, b, color=ORANGE, fill_opacity=0.5).scale(0.6).to_corner(DR, buff=0.9)

        etiquetas = VGroup(
            Text("Union", font_size=24).next_to(union, DOWN),
            Text("Intersection", font_size=24).next_to(inter, DOWN),
            Text("Difference", font_size=24).next_to(diff, UP),
            Text("Exclusion", font_size=24).next_to(excl, UP),
        )

        self.play(
            ShowCreation(VGroup(union, inter, diff, excl)),
            FadeIn(etiquetas),
            run_time=2,
        )
        self.wait(1)
`,
      },
    ],
  },

  "example:text-typst-latex": {
    id: "example:text-typst-latex",
    title: "Ejemplo: Text, MarkupText y Typst",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class TipografiaModerna(Scene):
    def construct(self):
        titulo = Text(
            "ManimGL soporta Text, MarkupText y Typst",
            font_size=34,
            t2c={"Text": BLUE, "MarkupText": GREEN, "Typst": YELLOW},
        ).to_edge(UP)

        markup = MarkupText(
            "Texto con <b>negrita</b>, <i>cursiva</i> y <span color='#38bdf8'>color personalizado</span>",
            font_size=28,
        ).next_to(titulo, DOWN, buff=0.5)

        eq1 = Typst("sum_(k=1)^n k = (n(n + 1)) / 2").scale(1.25)
        eq2 = Typst("sum_(k=1)^n k^2 = (n(n + 1)(2n + 1)) / 6").scale(1.25)
        eq1.shift(DOWN * 0.4)
        eq2.shift(DOWN * 0.4)

        self.play(Write(titulo))
        self.play(FadeIn(markup, shift=UP * 0.2))
        self.play(Write(eq1))
        self.wait(0.8)
        self.play(TransformMatchingShapes(eq1, eq2), run_time=1.4)
        self.wait(1)
`,
      },
    ],
  },

  "example:matrices-y-numeros": {
    id: "example:matrices-y-numeros",
    title: "Ejemplo: Matrices y Números",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class MatricesYNumeros(Scene):
    def construct(self):
        mat = IntegerMatrix([[1, 2, 0], [0, 3, -1], [4, 1, 2]])
        mat.to_edge(LEFT, buff=1.2)

        etiqueta = Text("Determinante:", font_size=30).next_to(mat, RIGHT, buff=0.9)
        valor = DecimalNumber(0.0, num_decimal_places=2, color=YELLOW)
        valor.next_to(etiqueta, RIGHT, buff=0.3)

        self.play(Write(mat), FadeIn(etiqueta), FadeIn(valor))
        self.play(ChangeDecimalToValue(valor, 14.0), run_time=1.8)
        self.wait(1)
`,
      },
    ],
  },

  "example:coords-axes-graficos": {
    id: "example:coords-axes-graficos",
    title: "Ejemplo: Axes, Gráficos y Riemann",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class GraficoConArea(Scene):
    def construct(self):
        axes = Axes(
            x_range=(-3, 3, 1),
            y_range=(-1.5, 2.5, 0.5),
            width=10,
            height=5.5,
        )
        axes.add_coordinate_labels()

        f = lambda x: 0.3 * x**2 + 0.6 * np.sin(2 * x) + 0.5
        curva = axes.get_graph(f, color=YELLOW)
        rects = axes.get_riemann_rectangles(
            curva, x_range=[-2, 2], dx=0.25, stroke_width=1, fill_opacity=0.55
        )
        formula = Typst("f(x) = 0.3 x^2 + 0.6 sin(2x) + 0.5").to_corner(UR)

        self.play(ShowCreation(axes), Write(formula))
        self.play(ShowCreation(curva), run_time=1.5)
        self.play(ShowCreation(rects), run_time=1.5)
        self.wait(1)
`,
      },
    ],
  },

  "example:coords-vector-field": {
    id: "example:coords-vector-field",
    title: "Ejemplo: VectorField y StreamLines",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class CampoVectorial(Scene):
    def construct(self):
        plane = NumberPlane()

        def func(coords):
            coords = np.asarray(coords)
            x, y = coords[..., 0], coords[..., 1]
            return np.stack([np.sin(y), np.cos(x)], axis=-1)

        campo = VectorField(func, plane, density=1.0)
        lineas = AnimatedStreamLines(
            StreamLines(func, plane, density=0.8, n_repeats=1, solution_time=2.5)
        )

        self.add(plane, campo, lineas)
        self.wait(4)
`,
      },
    ],
  },

  "example:animations-composicion": {
    id: "example:animations-composicion",
    title: "Ejemplo: Animaciones y Rate Functions",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class ComposicionAnimaciones(Scene):
    def construct(self):
        bolas = VGroup(*[Dot(radius=0.22) for _ in range(5)])
        bolas.set_color_by_gradient(BLUE, PURPLE, PINK)
        bolas.arrange(DOWN, buff=0.6).to_edge(LEFT, buff=1.5)

        curvas = [
            ("linear", linear),
            ("smooth", smooth),
            ("rush_into", rush_into),
            ("rush_from", rush_from),
            ("there_and_back", there_and_back),
        ]
        etiquetas = VGroup(*[
            Text(nombre, font_size=22).next_to(b, LEFT, buff=0.35)
            for b, (nombre, _) in zip(bolas, curvas)
        ])

        self.add(bolas, etiquetas)
        self.play(*[
            b.animate.shift(RIGHT * 8).set_anim_args(rate_func=rf, run_time=2.5)
            for b, (_, rf) in zip(bolas, curvas)
        ])
        self.wait(1)
`,
      },
    ],
  },

  "example:updaters-reactivos": {
    id: "example:updaters-reactivos",
    title: "Ejemplo: Updaters, ValueTracker y TracedPath",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class EpicicloReactivo(Scene):
    def construct(self):
        theta = ValueTracker(0.0)
        c1 = Circle(radius=2.0, color=BLUE_E)

        brazo1 = always_redraw(lambda: Line(
            ORIGIN,
            2.0 * np.array([np.cos(theta.get_value()), np.sin(theta.get_value()), 0]),
            color=BLUE,
        ))
        brazo2 = always_redraw(lambda: Line(
            brazo1.get_end(),
            brazo1.get_end() + 0.8 * np.array([
                np.cos(3 * theta.get_value()),
                np.sin(3 * theta.get_value()),
                0,
            ]),
            color=YELLOW,
        ))
        punta = always_redraw(lambda: Dot(brazo2.get_end(), color=RED))
        trazo = TracedPath(punta.get_center, stroke_color=YELLOW, stroke_width=3)

        self.add(c1, brazo1, brazo2, punta, trazo)
        self.play(theta.animate.set_value(TAU), run_time=4, rate_func=linear)
        self.wait(1)
`,
      },
    ],
  },

  "example:media-image-svg": {
    id: "example:media-image-svg",
    title: "Ejemplo: ImageMobject y SVGMobject",
    activeFile: "main.py",
    files: [
      { path: "assets", kind: "dir" },
      { path: "assets/logo.svg", content: SAMPLE_SVG },
      { path: "assets/gradient.png", base64: SAMPLE_PNG_B64 },
      {
        path: "main.py",
        content: `from manimlib import *

class ImagenYSVG(Scene):
    def construct(self):
        svg = SVGMobject("assets/logo.svg").set_height(3.0).shift(LEFT * 2.5)
        img = ImageMobject("assets/gradient.png").set_height(3.0).shift(RIGHT * 2.5)

        t_svg = Text("SVGMobject", font_size=26).next_to(svg, DOWN, buff=0.35)
        t_img = Text("ImageMobject", font_size=26).next_to(img, DOWN, buff=0.35)

        self.play(ShowCreation(svg), FadeIn(img, scale=0.8), Write(t_svg), Write(t_img))
        self.play(svg.animate.rotate(PI / 6), img.animate.scale(1.15))
        self.wait(1)
`,
      },
    ],
  },

  "example:media-video-from-scene": {
    id: "example:media-video-from-scene",
    title: "Ejemplo: VideoMobject.from_scene",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class EscenaInterna(Scene):
    def construct(self):
        sq = Square(color=TEAL).set_fill(TEAL, 0.45)
        self.play(ShowCreation(sq))
        self.play(Rotate(sq, PI), sq.animate.set_color(YELLOW), run_time=2)

class EscenaContenedora(Scene):
    def construct(self):
        titulo = Text("Escena embebida como VideoMobject", font_size=34).to_edge(UP)
        pantalla = VideoMobject.from_scene(EscenaInterna).set_height(4.2)
        marco = SurroundingRectangle(pantalla, color=BLUE_C, buff=0.08)

        self.play(Write(titulo), FadeIn(pantalla), ShowCreation(marco))
        self.wait(3)
`,
      },
    ],
  },

  "example:vfx-presets": {
    id: "example:vfx-presets",
    title: "Ejemplo: VFX y Post-procesado GPU",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class EfectosVFX(Scene):
    def construct(self):
        ecuacion = Typst("i planck (partial psi) / (partial t) = hat(H) psi")
        ecuacion.scale(1.7).set_color(BLUE_B)
        ecuacion.set_glow(radius=32, intensity=1.6, color=BLUE)

        aro = Circle(radius=2.6, color=PURPLE_B, stroke_width=6)
        aro.set_drop_shadow(offset=(8, -8), radius=14, opacity=0.7)

        self.camera.set_vignette(radius=0.55, intensity=0.55)
        self.camera.set_grain(intensity=0.04)

        self.play(ShowCreation(aro), Write(ecuacion), run_time=2)
        self.play(aro.animate.scale(1.15).set_color(TEAL))
        self.wait(1)
`,
      },
    ],
  },

  "example:vfx-mask-y-custom": {
    id: "example:vfx-mask-y-custom",
    title: "Ejemplo: Máscaras y CustomVFX (WGSL)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class MascaraYCustomVFX(Scene):
    def construct(self):
        fondo = NumberPlane()
        lente = Circle(radius=1.8, color=YELLOW).set_fill(WHITE, 1.0)
        fondo.set_mask(lente, mode="intersect")

        borde = Circle(radius=1.8, color=YELLOW, stroke_width=4)
        borde.add_updater(lambda m: m.move_to(lente))

        self.add(fondo, borde)
        self.play(lente.animate.shift(RIGHT * 2.5), run_time=1.8)
        self.play(lente.animate.shift(LEFT * 5.0), run_time=2.2)
        self.play(lente.animate.move_to(ORIGIN), run_time=1.2)
        self.wait(0.5)
`,
      },
    ],
  },

  "example:3d-mesh-pbr-obj": {
    id: "example:3d-mesh-pbr-obj",
    title: "Ejemplo: Modelo 3D (.obj) y PBR",
    activeFile: "main.py",
    files: [
      { path: "assets", kind: "dir" },
      { path: "assets/pyramid.obj", content: SAMPLE_OBJ },
      {
        path: "main.py",
        content: `from manimlib import *

class Modelo3DPBR(Scene):
    def construct(self):
        axes = ThreeDAxes()
        ambiente = AmbientLight(intensity=0.25)
        luz_principal = PointLight(position=[4, -3, 5], intensity=3.5, color=WHITE)
        luz_relleno = PointLight(position=[-4, 4, 3], intensity=1.6, color=BLUE_B)

        piramide = load_model("assets/pyramid.obj")
        material_oro = PBRMaterial(color=GOLD, metallic=0.65, roughness=0.28)
        for malla in piramide.submobjects:
            malla.set_material(material_oro)
        piramide.scale(1.4)

        self.add(axes, ambiente, luz_principal, luz_relleno, piramide)
        self.play(self.frame.animate.reorient(35, 65, 0), run_time=1.8)
        self.play(self.frame.animate.increment_theta(TAU / 2), run_time=3)
        self.wait(1)
`,
      },
    ],
  },

  "example:3d-superficies": {
    id: "example:3d-superficies",
    title: "Ejemplo: Superficies 3D Paramétricas",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class Superficie3D(Scene):
    def construct(self):
        axes = ThreeDAxes()
        onda = ParametricSurface(
            lambda u, v: np.array([u, v, 0.55 * np.sin(u) * np.cos(v)]),
            u_range=(-PI, PI),
            v_range=(-PI, PI),
            color=BLUE_C,
        )
        malla = SurfaceMesh(onda, resolution=(21, 21), stroke_width=1, stroke_color=WHITE)

        self.frame.reorient(40, 62, 0)
        self.add(axes)
        self.play(ShowCreation(onda), ShowCreation(malla), run_time=2)
        self.play(self.frame.animate.increment_theta(PI / 2), run_time=2.5)
        self.wait(1)
`,
      },
    ],
  },

  "example:cinematography-camera": {
    id: "example:cinematography-camera",
    title: "Ejemplo: Cinematografía (Haze y CameraFrame)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class CinematografiaDemo(Scene):
    def construct(self):
        pilares = Group()
        for i in range(-3, 4):
            for j in range(-2, 3):
                cubo = Cube(side_length=0.5, color=BLUE_C)
                cubo.move_to([i * 1.4, j * 1.4, 0])
                pilares.add(cubo)

        objetivo = Sphere(radius=0.35, color=YELLOW).move_to([-3, -2, 1.0])
        hud = Text("follow + KeyframePath + look_at + CameraPath", font_size=24, color=YELLOW)
        hud.to_corner(UL).fix_in_frame()

        self.add(pilares, objetivo, hud)
        self.frame.reorient(25, 68, 0)
        self.frame.follow(objetivo, lag=0.25)

        self.play(KeyframePath(objetivo, [
            (0.0, (-3, -2, 1.0)),
            (1.5, (0, 2, 1.4)),
            (3.0, (3, -1, 1.0)),
        ]))
        self.frame.stop_following()

        self.play(self.frame.animate.look_at(ORIGIN), run_time=1.0)
        self.play(CameraPath(self.frame, [
            (0.0, self.frame.get_center(), (25, 68, 0), 8.0),
            (1.5, (0, 0, 0), (-35, 58, 0), 6.5),
            (3.0, (0, 0, 0), (15, 65, 0), 8.0),
        ]))
        self.wait(0.8)
`,
      },
    ],
  },

  "example:audio-sfx": {
    id: "example:audio-sfx",
    title: "Ejemplo: Audio procedural (SFX)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class AudioProcedural(Scene):
    def construct(self):
        # Registra efectos procedurales reutilizables con Sound + register_sfx
        pop = Sound.tone((300, 680), duration=0.14, waveform="sine", volume=-10).envelope(
            attack=0.008, release=0.09
        )
        whoosh = Sound.noise(duration=0.55, color="pink", volume=-14).bandpass(
            300, 1800
        ).fade_in(0.12).fade_out(0.3)
        register_sfx("pop", pop)
        register_sfx("whoosh", whoosh)

        circulo = Circle(radius=1.3, color=TEAL).set_fill(TEAL, 0.35)
        nota = Text("Audio procedural con Sound + register_sfx", font_size=30).to_edge(UP)

        self.play(Write(nota))
        self.add_sfx("pop")
        self.play(GrowFromCenter(circulo))
        self.add_sfx("whoosh")
        self.play(circulo.animate.shift(RIGHT * 2).set_color(YELLOW), run_time=0.6)
        self.wait(1)
`,
      },
    ],
  },

  "example:interactividad-mouse-scroll": {
    id: "example:interactividad-mouse-scroll",
    title: "Ejemplo: Interactividad (Mouse, Scroll y Teclado)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class EscenaInteractiva(Scene):
    def construct(self):
        self.disco = Circle(radius=1.0, color=BLUE).set_fill(BLUE, 0.4)
        self.ayuda = Text(
            "Haz clic para mover · Rueda para escalar · Tecla C para cambiar color",
            font_size=22,
        ).to_edge(UP).fix_in_frame()
        self.colores = [BLUE, TEAL, YELLOW, ORANGE, PINK]
        self.color_idx = 0
        self.add(self.disco, self.ayuda)

    def on_mouse_press(self, point, button, mods):
        self.disco.move_to(point)

    def on_mouse_scroll(self, point, offset, x_pixel_offset, y_pixel_offset):
        factor = 1.08 if y_pixel_offset < 0 else 0.92
        self.disco.scale(factor)

    def on_key_press(self, symbol, mods):
        if symbol == ord("c"):
            self.color_idx = (self.color_idx + 1) % len(self.colores)
            c = self.colores[self.color_idx]
            self.disco.set_color(c).set_fill(c, 0.4)
`,
      },
    ],
  },

  "example:timeline-capitulos": {
    id: "example:timeline-capitulos",
    title: "Ejemplo: Timeline y Capítulos con Nombre",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class TimelineCapitulos(Scene):
    def construct(self):
        titulo = Text("Pulsa 'p' para navegar el timeline", font_size=30).to_edge(UP)
        forma = Square(side_length=2, color=BLUE).set_fill(BLUE, 0.35)

        self.play(Write(titulo), name="Título")
        self.play(ShowCreation(forma), name="Crear cuadrado")
        self.play(forma.animate.become(Circle(radius=1.3, color=GREEN).set_fill(GREEN, 0.35)), name="A círculo")
        self.play(forma.animate.scale(1.4).set_color(YELLOW), name="Resaltar")
        self.wait(1, name="Pausa final")
`,
      },
    ],
  },

  "example:scene-task-background": {
    id: "example:scene-task-background",
    title: "Ejemplo: SceneTask (play_background y schedule)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class TareasEnSegundoPlano(Scene):
    def construct(self):
        engranaje = RegularPolygon(8, radius=1.3, color=BLUE_C).set_fill(BLUE_C, 0.25)
        engranaje.to_edge(LEFT, buff=1.3)
        estrella = RegularPolygon(5, radius=0.55, color=YELLOW).set_fill(YELLOW, 0.7)
        estrella.move_to(RIGHT * 2.5 + DOWN * 0.6)
        titulo = Text("SceneTask: play_background + schedule", font_size=30).to_edge(UP)

        self.add(engranaje)

        # BackgroundAnimation (SceneTask): rota en paralelo durante 5 segundos
        giro = self.play_background(Rotate(engranaje, TAU * 2, run_time=5.0))

        # ScheduledCall (SceneTask): agrega la estrella exactamente a t = 1.2s
        t_evento = self.get_time() + 1.2
        self.schedule(t_evento, lambda: self.add(estrella))
        # Dispara un destello en segundo plano en ese mismo instante
        self.play_background(Flash(estrella, color=YELLOW, flash_radius=0.9), at=t_evento)

        # Mientras tanto, el flujo principal sigue normalmente
        self.play(Write(titulo), run_time=1.8)
        self.play(estrella.animate.scale(1.35).set_color(ORANGE), run_time=1.0)

        # Espera hasta que la tarea de fondo termine
        giro.wait()
        self.wait(0.5)
`,
      },
    ],
  },

  "example:scene-task-custom": {
    id: "example:scene-task-custom",
    title: "Ejemplo: Subclase personalizada de SceneTask",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from manimlib import *

class PulsoProgramado(SceneTask):
    """Tarea personalizada que pulsa un mobject a intervalos fijos del reloj."""

    def __init__(self, scene, mobject, start, duration, period=0.75):
        super().__init__(scene, start)
        self.mobject = mobject
        self.duration = float(duration)
        self.period = float(period)
        self.base_height = mobject.get_height()

    @property
    def end(self) -> float:
        return self.start + self.duration

    def advance(self, time: float) -> None:
        elapsed = time - self.start
        if elapsed >= self.duration:
            self.mobject.set_height(self.base_height)
            self.done = True
            return
        factor = 1.0 + 0.22 * abs(np.sin(PI * elapsed / self.period))
        self.mobject.set_height(self.base_height * factor)


class TareaPersonalizada(Scene):
    def construct(self):
        orbe = Circle(radius=1.1, color=TEAL).set_fill(TEAL, 0.35)
        etiqueta = Text("Subclase propia de SceneTask", font_size=30).to_edge(UP)
        nota = Text("Avanza con scene.time sin bloquear construct()", font_size=22, color=GREY_B)
        nota.next_to(etiqueta, DOWN, buff=0.25)

        self.add(orbe)
        pulso = PulsoProgramado(self, orbe, start=self.get_time(), duration=4.5, period=0.7)
        self.tasks.append(pulso)

        self.play(Write(etiqueta), run_time=1.2)
        self.play(FadeIn(nota, shift=UP * 0.15), run_time=0.8)
        self.play(orbe.animate.set_color(PURPLE), run_time=1.2)
        pulso.wait()
        self.wait(0.5)
`,
      },
    ],
  },
};
