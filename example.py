"""
Demos de lo nuevo de esta versión de manimgl, una escena por función:

    manimgl example.py GlowGlitchAndAberration -w

Efectos visuales (VFX)
    GlowGlitchAndAberration   brillo, glitch y aberración cromática sobre mobjects
    TrajectoryMotionBlur      desenfoque de movimiento que sigue la trayectoria
    Masks                     máscaras que intersecan y restan
    LiquidGlassDemo           vidrio que refracta lo que tiene detrás
    DropShadows               sombras proyectadas
    WholeFrameEffects         viñeta, grano y zoom blur sobre todo el cuadro, animados

Audio
    MixingSounds              fades, ducking bajo la voz, cambios de volumen, loop y stop
    SoundsInMemory            Sound: audio que nunca fue archivo, procesado y mezclado
    ProcessingAWord           solo una palabra de la narración "en una catedral"

Transcripción (faster-whisper)
    SyncedToTheNarration      animaciones que empiezan justo cuando se dice una palabra
    SubtitlesInTheVideo       subtítulos con la palabra actual resaltada, en Text y Typst

Tareas en segundo plano
    BackgroundAnimations      animaciones que siguen mientras la escena avanza
    CallsAtAWord              llamadas y SFX en el instante exacto de una palabra

3D en tiempo real (modificadores, como en Blender)
    SolidText                 Write en 3D de un texto extruido, con relieve de ruido por ambos lados
    DisplacementMaps          mapa de desplazamiento por un lado o por ambos, de función o imagen
    LivingSurfaces            ruido que se mueve, ondas, y torcer y doblar animados

Materiales, luces y modelos
    BrickWallIntegral         muro de ladrillos texturizado con relieve, focos, y una integral que brilla
    LoadingModels             un .glb (como los que exporta Blender) cargado con sus materiales
    ShadowsAndReflections     sombras de focos y del sol, y metal que refleja el entorno

Línea de tiempo (en la ventana: manimgl example.py NamedChapters, sin -w)
    NamedChapters             capítulos con nombre, ligados a su línea de código, y todas las teclas
    RecordingTheWindow        grabar lo que haces con el mouse y convertirlo en código

Cámara cinematográfica
    LookAtAndFollow           la cámara apunta a algo sin moverse, y lo sigue con inercia
    CameraPaths               recorridos suaves por fotogramas clave, de la cámara y de un objeto
    RackFocus                 profundidad de campo con cambio de foco entre objetos

Video
    ChaptersForEditing        capítulos en el video, clips por capítulo, tramos y render incremental
    TransparentLowerThird     un rótulo con fondo transparente, para poner sobre otro video
    PerformanceOverlay        una escena pesada para ver adónde se va el tiempo (Shift + P)

Las escenas de audio usan overview1.wav, una narración: "En este video ya nos meteremos un
poco a la matemática más densa, vamos a ver lo que es una sigma álgebra". La primera vez se
transcribe con whisper y queda en caché. Para el navegador, escribe la transcripción junto al
audio con

    python -m manimlib.transcribe overview1.wav --language es

e impórtala junto con él.
"""
from manimlib import *


NARRATION = "overview1.wav"


# Efectos visuales

class GlowGlitchAndAberration(Scene):
    def construct(self):
        circle = Circle(radius=1.6, stroke_color=TEAL_A, stroke_width=6).to_edge(LEFT, buff=1)
        circle.add_vfx(Glow(threshold=0.05, intensity=1.6, radius=40.0))

        square = Square(side_length=2.6, stroke_color=PURE_RED, stroke_width=5)
        square.add_vfx(Glitch(intensity=0.7, speed=8.0))

        word = Text("ABERRACIÓN", font_size=56).to_edge(RIGHT, buff=0.6)
        word.add_vfx(ChromaticAberration(offset=0.015))

        labels = VGroup(
            Text("Glow", font_size=28).next_to(circle, DOWN),
            Text("Glitch", font_size=28).next_to(square, DOWN),
            Text("ChromaticAberration", font_size=28).next_to(word, DOWN, buff=0.9),
        )
        self.play(ShowCreation(circle), ShowCreation(square), Write(word), run_time=2)
        self.play(FadeIn(labels, lag_ratio=0.2))
        self.wait(2)


class TrajectoryMotionBlur(Scene):
    def construct(self):
        ball = Circle(radius=0.4, fill_color=YELLOW, fill_opacity=1, stroke_color=WHITE, stroke_width=3)
        ball.move_to(5 * LEFT + 2 * DOWN)
        # Sin dirección dada, la estela sigue la velocidad de cada cuadro
        ball.add_vfx(MotionBlur(strength=0.5, max_blur=0.18))
        self.add(Text("MotionBlur", font_size=36).to_edge(UP), ball)

        self.play(ball.animate.shift(10 * RIGHT), run_time=1.2, rate_func=rush_into)
        self.play(ball.animate.shift(8 * LEFT + 4 * UP), run_time=1.0)
        self.play(Rotate(ball, TAU, about_point=ORIGIN), run_time=2, rate_func=linear)
        # Quieta, la estela desaparece
        self.wait()


class Masks(Scene):
    def construct(self):
        grid = NumberPlane(background_line_style={"stroke_color": TEAL, "stroke_width": 2})
        grid.add_vfx(Glow(radius=25.0, intensity=1.6))
        # Una máscara deja ver lo que ella cubre al dibujarse: sin relleno, solo su borde
        window = Circle(radius=2.6).set_fill(WHITE, opacity=1)
        hole = Square(side_length=1.2).set_fill(WHITE, opacity=1).move_to(1.5 * LEFT)
        grid.add_mask(window, mode="intersect")
        grid.add_mask(hole, mode="subtract")
        self.add(grid)

        # Las máscaras siguen a sus mobjects
        self.play(hole.animate.shift(3 * RIGHT), run_time=2.5)
        self.play(window.animate.scale(1.3), hole.animate.rotate(PI / 4), run_time=1.5)
        self.wait()


class LiquidGlassDemo(Scene):
    drag_to_pan = False

    def construct(self):
        plane = NumberPlane(background_line_style={"stroke_color": TEAL, "stroke_width": 2})
        title = Text("Liquid Glass", font_size=140).set_color_by_gradient(BLUE_B, PINK)
        dots = VGroup(*(
            Circle(radius=0.55).set_fill(color, opacity=0.9).set_stroke(width=0)
            for color in (RED, YELLOW, GREEN, TEAL)
        )).arrange(RIGHT, buff=1.4).to_edge(DOWN, buff=0.8)

        # El vidrio necesita algo visible, aunque sea un trazo tenue, y refracta solo lo
        # dibujado antes que él
        glass = MotionMobject(RoundedRectangle(width=3.2, height=2.2, corner_radius=0.6))
        glass.mobject.set_fill(WHITE, opacity=0).set_stroke(WHITE, width=1.5, opacity=0.35)
        # Sombra en la orilla interior y brillo al medio, ajustables (0 los quita)
        glass.mobject.set_liquid_glass(
            power=3.0, blur_radius=0.0, noise=0.0,
            inner_shadow_opacity=0.15, inner_shadow_width=0.1, inner_shadow_color=BLACK,
            highlight=0.08, highlight_size=0.95,
            zoom=1.1,     # aumenta lo que hay detrás, y sigue nítido
        )
        glass.mobject.move_to(4.5 * LEFT)

        self.add(plane, title, dots, glass)
        self.play(glass.animate.move_to(4.5 * RIGHT), run_time=4)
        self.play(glass.animate.scale(1.5).move_to(ORIGIN), run_time=2)
        self.wait()


class DropShadows(Scene):
    def construct(self):
        self.add(FullScreenRectangle(fill_color="#1e1e2e", fill_opacity=1))
        formula = Typst(r"nabla times bold(E) = -(partial bold(B)) / (partial t)", font_size=72)
        formula.set_drop_shadow(offset=(8.0, -8.0), radius=16.0, opacity=0.85, color=BLACK)

        square = Square(side_length=2.5, fill_color=TEAL, fill_opacity=1, stroke_width=0).shift(3 * LEFT)
        square.set_drop_shadow(offset=(10.0, -10.0), radius=24.0, opacity=0.9, color="#051015")
        formula.next_to(square, RIGHT, buff=0.8)

        self.play(FadeIn(square), Write(formula))
        self.play(square.animate.shift(UP).rotate(PI / 6), run_time=1.5)
        self.wait()


class WholeFrameEffects(Scene):
    def construct(self):
        dots = VGroup(*(
            Dot(radius=0.12, color=random_bright_color()).move_to(
                np.array([np.cos(a), np.sin(a), 0]) * (1 + 2.5 * k / 40)
            )
            for k, a in enumerate(np.linspace(0, 6 * TAU, 40))
        ))
        title = Text("Efectos sobre todo el cuadro", font_size=40).to_edge(UP)
        self.play(FadeIn(dots, lag_ratio=0.05), Write(title))

        self.set_vignette(radius=0.55, softness=0.5, intensity=0.8)
        self.set_grain(intensity=0.06)
        self.wait()

        # Los parámetros de un efecto se animan como cualquier otra cosa
        zoom = ZoomBlur(strength=0.0)
        self.add_vfx(zoom)
        self.play(VFXAnimation(zoom, lambda a: {"strength": 1.2 * there_and_back(a)}), run_time=2)
        self.remove_vfx(zoom)
        self.clear_vfx()
        self.wait()


# Audio

class MixingSounds(Scene):
    def construct(self):
        # "funny.wav" hace de música de fondo: entra en fade, en loop, y baja sola bajo la voz
        music = self.add_sound("funny.wav", gain=-8, fade_in=1.5, loop=True, duck=-14)
        title = Text("Mezcla", font_size=60)
        self.play(Write(title))
        self.wait(1.5)

        voice = self.add_sound(NARRATION, voice=True)
        self.play(title.animate.to_edge(UP), run_time=1)
        self.wait(voice.duration)

        # Cambios de volumen en el tiempo, y un final en fade
        music.set_gain(0, duration=1.0)
        self.play(title.animate.scale(1.4), run_time=2)
        music.stop(fade_out=2.5)
        self.play(FadeOut(title), run_time=2.5)


class SoundsInMemory(Scene):
    def construct(self):
        # Un Sound es audio en numpy: se lee, se corta, se procesa y se mezcla sin guardar nada
        voice = Sound.from_file(NARRATION)
        telephone = voice.slice(0.0, 2.3).bandpass(400, 3200).saturate(drive=6).normalize(-3)
        hall = voice.slice(2.4, 3.9).reverb(room=0.8, wet=0.45)
        backwards = voice.slice(4.0, 6.4).reverse().lowpass(2500)
        fah = Sound.from_file("fah.mp3")
        mix = telephone.then(hall, gap=0.3).then(backwards, gap=0.3).overlay(fah, at=2.4, gain=-6)

        labels = VGroup(
            Text("bandpass + saturate", font_size=36),
            Text("reverb", font_size=36),
            Text("reverse + lowpass", font_size=36),
        ).arrange(DOWN, buff=0.8)
        self.add_sound(mix)
        times = (telephone.duration + 0.3, hall.duration + 0.3, backwards.duration)
        for label, duration in zip(labels, times):
            self.play(FadeIn(label, shift=0.3 * RIGHT), run_time=0.4)
            self.wait(duration - 0.4)

        # Y todo el audio del video pasa por un "master" antes de escribirse
        self.set_master_audio(lambda bus: bus.normalize_loudness(-16).limit(-1))
        self.wait()


class ProcessingAWord(Scene):
    def construct(self):
        self.set_transcription(language="es")
        voice = self.add_sound(NARRATION, voice=True)
        # Solo "densa" suena como en una catedral, y su cola de reverb sigue sobre lo demás
        voice.process_words("densa", lambda s: s.reverb(room=0.95, damping=0.3, wet=0.6).gain(3))

        words = Text("la matemática más densa", font_size=56)
        self.play(Write(words), run_time=1.5)
        self.wait_for_word("densa")
        densa = words["densa"]
        self.play(densa.animate.set_color(YELLOW).scale(1.3), run_time=0.4)
        self.wait_until(voice.scene_end)
        self.wait()


# Transcripción

class SyncedToTheNarration(Scene):
    def construct(self):
        self.set_transcription(language="es")
        voice = self.add_sound(NARRATION, voice=True)

        title = Text("Matemática densa", font_size=64)
        self.wait_for_word("matemática")
        self.play(Write(title), run_time=0.8)

        self.wait_for_word("sigma álgebra")
        definition = Typst(r"cal(F) subset.eq cal(P)(Omega)", font_size=72)
        self.play(title.animate.to_edge(UP), FadeIn(definition, scale=0.8), run_time=0.6)

        # SoundClip.at da el instante de una frase en el reloj de la escena
        print("'vamos a ver' empieza en", voice.at("vamos a ver"), "s")
        self.wait_until(voice.scene_end)
        # Y un .srt junto al video, con todo lo que dijo cada voz
        self.enable_subtitles(max_chars=42)
        self.wait()


class SubtitlesInTheVideo(Scene):
    def construct(self):
        self.set_transcription(language="es")
        self.add_sound(NARRATION, voice=True)
        self.add_subtitles(highlight_color=YELLOW, background_opacity=0.5)
        # Con Typst, y arriba: self.add_subtitles(text=TypstText, edge=UP)

        circle = Circle(radius=1.5, color=BLUE)
        self.play(ShowCreation(circle), run_time=2)
        self.wait_for_word("sigma")
        self.play(circle.animate.set_fill(BLUE, opacity=0.5), run_time=0.5)
        self.wait(1.5)


# Tareas en segundo plano

class BackgroundAnimations(Scene):
    def construct(self):
        dial = Circle(radius=1.5, color=BLUE_E).to_edge(LEFT, buff=1)
        hand = Line(dial.get_center(), dial.get_center() + 1.3 * UP, stroke_width=8, color=BLUE)
        # La aguja da dos vueltas en 8 segundos mientras el resto de la escena sigue
        spinning = self.play_background(
            Rotate(hand, -2 * TAU, about_point=dial.get_center(), run_time=8, rate_func=linear)
        )
        self.add(dial)

        title = Text("play_background", font_size=48).to_edge(UP)
        self.play(Write(title))
        squares = VGroup(*(Square(side_length=1.2) for _ in range(3)))
        squares.arrange(DOWN, buff=0.6).to_edge(RIGHT, buff=2)
        self.play(ShowCreation(squares))

        # Una que empieza dentro de un segundo
        self.play_background(squares[0].animate.set_fill(RED, opacity=0.8), run_time=2, at=self.time + 1)
        self.play(title.animate.set_color(YELLOW), run_time=2)

        # Dos largas: una se cancela donde va, la otra salta a su final
        grow = self.play_background(squares[1].animate.scale(1.5).set_fill(GREEN, opacity=0.8), run_time=4, rate_func=linear)
        turn = self.play_background(squares[2].animate.rotate(PI / 2).set_fill(TEAL, opacity=0.8), run_time=4)
        self.wait(1.5)
        grow.cancel()
        turn.finish()

        # Y se espera a que la aguja termine
        spinning.wait()
        self.wait()


class CallsAtAWord(Scene):
    def construct(self):
        self.set_transcription(language="es")
        voice = self.add_sound(NARRATION, voice=True)

        words = VGroup(*(Text(w, font_size=44) for w in ["matemática", "densa", "sigma álgebra"]))
        words.arrange(DOWN, buff=0.7)
        self.play(FadeIn(Text("schedule", font_size=40).to_edge(UP)))

        # Cada palabra entra en el instante exacto en que se dice, mientras abajo se anima
        # otra cosa; los sonidos también, al sample. Con tu biblioteca de efectos en sfx/,
        # lo mismo es self.add_sfx("click", at=...)
        for word, said in zip(words, ["matemática", "densa", "sigma álgebra"]):
            self.schedule(voice.at(said), lambda word=word: self.add(word))
            self.add_sound("fah.mp3", at=voice.at(said), gain=-10)
            self.play_background(Flash(word.get_left() + 0.3 * LEFT, color=YELLOW), at=voice.at(said))

        dot = Dot(color=TEAL).to_edge(DOWN).shift(5 * LEFT)
        self.play(dot.animate.shift(10 * RIGHT), run_time=voice.duration, rate_func=linear)
        self.wait()


# 3D en tiempo real

class SolidText(ThreeDScene):
    def construct(self):
        self.frame.reorient(0, 60, 0)
        # Un mobject plano se vuelve sólido: Extrude le da grosor y Displace un relieve, aquí de
        # ruido por los dos lados
        text = Text("manim", font_size=100).set_color_by_gradient(BLUE, TEAL)
        solid = Mesh3D(text, Extrude(0.6), Displace(Noise(scale=12), strength=0.0, side="both"))
        extrude, displace = solid.modifiers
        # Cualquier animación del mobject original se ve en 3D: Write traza el contorno como
        # una pared y luego rellena
        self.play(solid.animate_source(Write), run_time=3)
        self.play(AnimateModifier(solid, displace, strength=0.08), run_time=1.5)
        self.play(Rotate(solid, 30 * DEGREES, axis=UP), self.frame.animate.reorient(-20, 65, 0), run_time=2)
        self.wait()


class DisplacementMaps(ThreeDScene):
    def construct(self):
        self.frame.reorient(0, 60, 0)
        bump = lambda u, v: np.exp(-((u - 0.5) ** 2 + (v - 0.5) ** 2) * 20)

        def sheet(color):
            return Square(2.6).set_fill(color, 1).set_stroke(width=0)

        # Por un solo lado, por ambos, y desde una imagen (aquí un tablero hecho a mano; sirve
        # cualquier PNG en escala de grises: blanco sube, negro baja, gris medio queda)
        one_side = Mesh3D(sheet(BLUE), Displace(bump, strength=0.9, side="front"))
        both_sides = Mesh3D(sheet(GREEN), Displace(bump, strength=0.9, side="both"))
        y, x = np.mgrid[0:256, 0:256] * 6 // 256
        board = ((x + y) % 2).astype(float)
        plate = Mesh3D(sheet(GREY_B), Extrude(0.3), Displace(board, strength=0.3))
        row = Group(one_side, both_sides, plate).arrange(RIGHT, buff=0.8)
        # En el suelo, debajo de cada uno
        labels = VGroup(*(
            Text(t, font_size=36).next_to(mesh, DOWN, buff=0.8)
            for t, mesh in zip(['side="front"', 'side="both"', "imagen"], row)
        ))
        self.play(LaggedStart(*(FadeIn(m) for m in row), lag_ratio=0.3), FadeIn(labels))
        self.play(self.frame.animate.reorient(-20, 70, 0), run_time=3)
        self.wait()


class LivingSurfaces(ThreeDScene):
    def construct(self):
        self.frame.reorient(0, 60, 0)
        # Ruido que fluye con el tiempo sobre una esfera, sin costuras
        ball = Mesh3D(
            Sphere(radius=1.1, resolution=(101, 51)).set_color(TEAL),
            Displace(Noise(scale=4, speed=1.2), strength=0.25),
        ).shift(4.2 * LEFT)
        # Una función de u, v y t: ondas que se propagan
        waves = Mesh3D(
            Square(3).set_fill(BLUE_D, 1).set_stroke(width=0),
            Displace(lambda u, v, t: np.sin(14 * np.hypot(u - 0.5, v - 0.5) - 4 * t) / 2, strength=0.2),
        )
        # Torcer y doblar, animados
        ribbon = Mesh3D(Rectangle(3, 0.6).set_fill(RED, 1).set_stroke(width=0), Extrude(0.08), Twist(0), Bend(0))
        ribbon.shift(4.2 * RIGHT)
        _, twist, bend = ribbon.modifiers
        self.add(ball, waves, ribbon)
        self.wait(2)
        self.play(AnimateModifier(ribbon, twist, angle=PI), run_time=2)
        self.play(AnimateModifier(ribbon, bend, angle=PI / 2), run_time=2)
        self.wait(2)


# Materiales, luces y modelos

def brick_textures(size=1024, rows=24, cols=10, seed=3):
    """A brick wall's color and height, tiling: bricks of slightly different reds, mortar between"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(float)
    bh = size / rows
    bw = size / cols
    row = (y // bh).astype(int)
    shifted = x + (row % 2) * bw / 2
    col = (shifted // bw).astype(int) % cols
    fy = (y % bh) / bh
    fx = (shifted % bw) / bw
    mortar_w = 0.07
    edge = np.minimum.reduce([fy, 1 - fy, fx * bw / bh, (1 - fx) * bw / bh])
    brick = np.clip((edge - mortar_w * 0.5) / (mortar_w * 0.5), 0, 1)
    tint = rng.uniform(0.75, 1.15, (rows, cols))[row % rows, col]
    grain = rng.normal(0, 0.06, (size, size))
    base = np.array([0.42, 0.16, 0.10])
    mortar_c = np.array([0.32, 0.30, 0.28])
    color = brick[..., None] * base * (tint[..., None] + grain[..., None]) + (1 - brick[..., None]) * mortar_c * (1 + grain[..., None])
    height = brick * (0.85 + 0.15 * rng.random((size, size)))
    return (np.clip(color, 0, 1) * 255).astype(np.uint8), (height * 255).astype(np.uint8)


def road_texture(size=512):
    y, x = np.mgrid[0:size, 0:size].astype(float) / size
    rng = np.random.default_rng(1)
    color = np.full((size, size, 3), 0.11) + rng.normal(0, 0.02, (size, size, 1))
    stripe = (np.abs(x - 0.5) < 0.008) & ((y * 6) % 1 < 0.5)
    edges = (np.abs(x - 0.12) < 0.006) | (np.abs(x - 0.88) < 0.006)
    color[stripe] = [0.85, 0.65, 0.2]
    color[edges] = 0.8
    return (np.clip(color, 0, 1) * 255).astype(np.uint8)


class BrickWallIntegral(ThreeDScene):
    """Inspired by https://www.youtube.com/watch?v=RZNbpMGUZps
    All credits to calculusphile for this idea"""
    default_camera_config = {"fps": 60}

    def construct(self):
        # Texturas hechas aquí mismo para no depender de archivos; con fotos reales basta
        # PBRMaterial(texture="ladrillos.jpg", bump="ladrillos_alto.png", ...)
        self.camera.background_rgba = [0, 0, 0, 1]
        self.frame.reorient(0, 84, 0).move_to([0, 0, 1.2])

        color, height = brick_textures()
        wall = Mesh3D(
            Rectangle(18, 9).set_fill(WHITE, 1).set_stroke(width=0),
            material=PBRMaterial(texture=color, bump=height, bump_strength=4, roughness=0.92, uv_scale=(4, 2.2)),
        )
        wall.rotate(PI / 2, axis=RIGHT).move_to([0, 4, 3.5])

        floor = Mesh3D(
            Rectangle(18, 12).set_fill(WHITE, 1).set_stroke(width=0),
            material=PBRMaterial(texture=road_texture(), roughness=0.64),
        )
        floor.move_to([0, -2, -1])

        formula = Typst(r"$integral_0^1 (x^2 - 1)/(ln x) dif x = ?$", font_size=110).set_fill(opacity=0).set_stroke(width=4)
        integral = Mesh3D(
            formula, Extrude(0.18),
            material=PBRMaterial(color=WHITE, emissive="#fff4e8", emissive_strength=0.95, roughness=0.35),
        )
        integral.rotate(PI / 2, axis=RIGHT).move_to([0, 3.79, 2.9])
        integral.add_vfx(Glow(radius=16.0, intensity=1.1))

        pole_mat = PBRMaterial(color="#8c96a6", roughness=0.14, metallic=0.96)
        lamp_mat = PBRMaterial(color=WHITE, emissive="#ffe8c2", emissive_strength=2.2, roughness=0.3)
        poles = Group()
        for side in (-1, 1):
            pole = Mesh3D(
                Cylinder(radius=0.11, height=6.5, resolution=(28, 2)),
                smooth_angle=PI,
                material=pole_mat,
            )
            pole.move_to([side * 7.0, 2.2, 2.25])
            arm = Mesh3D(
                Cylinder(radius=0.05, height=0.8, axis=RIGHT, resolution=(16, 2)),
                smooth_angle=PI,
                material=pole_mat,
            )
            arm.move_to([side * 6.6, 2.2, 5.45])
            lamp = Mesh3D(Cube(side_length=1), cast_shadows=False, material=lamp_mat)
            lamp.stretch(0.95, 0).stretch(0.36, 1).stretch(0.09, 2).move_to([side * 6.2, 2.2, 5.42])
            poles.add(pole, arm, lamp)

        title = Text("LIKE THOSE IMPOSSIBLE INTEGRALS...", font="Georgia", weight=BOLD, font_size=40)
        title.to_edge(UP, buff=0.35).fix_in_frame()
        title_shadow = title.copy().set_fill(BLACK, 0.85).set_stroke(BLACK, width=6, opacity=0.55)
        title_shadow.shift([0.04, -0.045, 0]).fix_in_frame()

        self.add(wall, floor, poles, integral, title_shadow, title)
        self.add(AmbientLight(intensity=0.025))
        for side in (-1, 1):
            self.add(SpotLight(
                [side * 6.2, 1.4, 5.32], target=[side * 2.5, 3.8, 1.8], color="#ffa25c",
                intensity=7.2, angle=56 * DEGREES, softness=0.58, radius=9.5,
            ))
            self.add(PointLight([side * 6.2, 1.9, 5.22], color="#ffc288", intensity=2.2, radius=4.2))
        self.frame.save_state()
        self.frame.shift(3 * DOWN)
        self.play(Restore(self.frame, run_time=3), integral.animate_source(lambda x: ShowCreation(x, lag_ratio=0.5, run_time=3)))
        self.wait()


class LoadingModels(ThreeDScene):
    def construct(self):
        import tempfile
        import trimesh
        from PIL import Image

        # Un .glb hecho al vuelo con trimesh, como lo exportaría Blender: una caja con textura
        # y una esfera metálica, cada una con su material
        y, x = np.mgrid[0:128, 0:128]
        checker = Image.fromarray((((x // 16 + y // 16) % 2)[..., None] * [210, 180, 60] + 25).astype(np.uint8))
        box = trimesh.creation.box(extents=(1.2, 1.2, 1.2))
        box.visual = trimesh.visual.TextureVisuals(
            uv=box.vertices[:, [0, 1]] / 1.2 + 0.5,
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=checker, roughnessFactor=0.5),
        )
        ball = trimesh.creation.icosphere(subdivisions=4, radius=0.7)
        ball.apply_translation([2.2, 0, 0])
        ball.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[220, 60, 50, 255], metallicFactor=1.0, roughnessFactor=0.25,
        ))
        path = tempfile.mktemp(suffix=".glb")
        trimesh.Scene({"Caja": box, "Bola": ball}).export(path)

        self.camera.background_rgba = [0.02, 0.02, 0.03, 1]
        self.frame.reorient(20, 65, 0)
        model = load_model(path, height=2).center()
        self.add(model)
        self.add(AmbientLight(intensity=0.12))
        key = PointLight([3, -3, 3], intensity=4, radius=5)
        rim = SpotLight([-3, -1, 4], target=ORIGIN, color="#88aaff", intensity=3, angle=30 * DEGREES)
        self.add(key, rim)
        # Las luces se animan como cualquier mobject, y las partes del modelo por su nombre
        self.play(key.animate.move_to([-3, -3, 3]), Rotate(model.meshes["Caja"], PI / 2, axis=OUT), run_time=3)
        self.play(model.animate.rotate(PI / 3, axis=OUT), run_time=2)
        self.wait()


class ShadowsAndReflections(ThreeDScene):
    def construct(self):
        self.camera.background_rgba = [0.03, 0.03, 0.05, 1]
        self.frame.reorient(25, 62, 0)
        floor = Mesh3D(Square(12).set_fill(GREY_B, 1).set_stroke(width=0), material=PBRMaterial(roughness=0.8))
        floor.shift(IN)
        ball = Mesh3D(Sphere(radius=0.9, resolution=(101, 51)), material=PBRMaterial(color="#dddddd", roughness=0.15, metallic=1.0))
        ball.shift(2 * LEFT)
        box = Mesh3D(Cube(side_length=1.2), material=PBRMaterial(color=RED_D, roughness=0.5)).shift(1.5 * RIGHT + 0.4 * IN)
        word = Mesh3D(Text("sombra", font_size=90), Extrude(0.3), material=PBRMaterial(color=TEAL, roughness=0.4))
        word.rotate(PI / 2, axis=RIGHT).move_to(2.5 * UP)
        self.add(floor, ball, box, word)
        # Un entorno que el metal refleja (más borroso cuanto más rugoso), y que ilumina un poco todo
        self.set_environment(gradient_environment(zenith="#5577aa", horizon="#ddccbb", ground="#332a22", sun=WHITE), intensity=0.6)
        self.add(AmbientLight(intensity=0.03))
        # Los focos y el sol proyectan sombras de todo Mesh3D sobre todo Mesh3D
        spot = SpotLight([-3, -4, 6], target=[0, 0, -1], color="#ffd9a0", intensity=6, angle=35 * DEGREES, radius=8)
        self.add(spot, DirectionalLight(direction=[1, 1, -1.5], color="#a0c0ff", intensity=0.8))
        self.play(spot.animate.move_to([3, -4, 6]), run_time=3)
        self.play(ball.animate.shift(2 * OUT), rate_func=there_and_back, run_time=2)
        self.wait()


# Línea de tiempo

class NamedChapters(Scene):
    """
    Corre en una ventana (sin -w) y prueba la línea de tiempo:

        p                 al pasado en el cuadro de ahora, con la barra; otra vez, de vuelta a ahora
        ,  .              un cuadro atrás / adelante
        Ctrl + ← →        inicio del capítulo anterior / siguiente
        Home  End         primer capítulo / ahora
        Espacio           reproducir el pasado, con sonido
        [  ]              marcar inicio y fin de un tramo; Shift + E lo escribe a video en segundo plano
        Shift + Supr      borrar el futuro: lo que ves pasa a ser ahora, y el código sigue desde ahí
        Shift + P         adónde se va el tiempo de cada cuadro

    Pasando el mouse por la barra se ve el nombre de cada capítulo y su línea. Y si guardas este
    archivo con la ventana abierta, la escena se vuelve a hacer sola, en el mismo instante.
    """

    def construct(self):
        title = Text("Capítulos", font_size=60).to_edge(UP)
        # Un play o wait se llama como sus animaciones, o como se le diga
        self.play(Write(title), name="Título")
        circle = Circle(radius=1.5, color=BLUE)
        square = Square(side_length=2.5, color=YELLOW)
        self.play(ShowCreation(circle, name="Dibujar el círculo"))
        self.play(ReplacementTransform(circle, square), name="Círculo a cuadrado")
        self.wait(1, name="Una pausa")
        for color in [RED, GREEN, TEAL]:
            # Una línea dentro de un for es un capítulo por cada vuelta: Ctrl + Shift + Enter
            # en el editor web, o go_to_line, pasa de una a la siguiente
            self.play(square.animate.rotate(PI / 4).set_color(color), run_time=0.7)
        self.play(FadeOut(VGroup(title, square)), name="Cierre")


class RecordingTheWindow(InteractiveScene):
    """
    Corre en una ventana (sin -w). Shift + R empieza a grabar: gira la cámara (arrastrando, o
    con d o f apretada) y mueve las piezas (s para elegir, g para agarrar). Shift + R otra vez
    termina y lo guarda junto a este archivo; a partir de ahí se reproduce cada vez, en la
    ventana, al navegar el pasado y en el video con -w.

        Shift + M         reproducir la grabación en la ventana o no (el video siempre la tiene)
        Shift + O         convertirla en código, copiado al portapapeles, como el de CameraPaths

    Para grabar hace falta que el reloj de la escena avance: dentro de un wait, como aquí, o al
    final de la escena, donde avanza mientras la ventana esté abierta.
    """

    def construct(self):
        self.frame.reorient(-20, 60, 0)
        pieces = VGroup(*(
            Square(side_length=0.8).set_fill(color, 0.8).move_to([2 * i - 3, 0, 0])
            for i, color in enumerate([RED, YELLOW, GREEN, BLUE])
        ))
        self.add(NumberPlane(), pieces)
        self.wait(60, name="Para grabar")


# Cámara cinematográfica

class LookAtAndFollow(ThreeDScene):
    def construct(self):
        self.frame.reorient(-30, 65, 0)
        self.add(NumberPlane(x_range=(-8, 8), y_range=(-8, 8)))
        towers = Group(*(
            Prism(0.6, 0.6, h).set_color(c).move_to([x, y, h / 2])
            for x, y, h, c in [(-4, 3, 2, BLUE), (4, 3, 3, RED), (0, -4, 1.5, GREEN)]
        ))
        self.add(towers)
        # look_at gira la cámara para mirar algo sin moverla de donde está
        for tower in towers:
            self.play(self.frame.animate.look_at(tower), run_time=1.2)
        self.play(self.frame.animate.reorient(-30, 65, 0).move_to(ORIGIN), run_time=1.5)

        # follow la mantiene sobre algo que se mueve, con algo de retraso: lag es en segundos
        car = Dot(radius=0.2, color=YELLOW).move_to([-5, 0, 0])
        self.add(car)
        self.frame.follow(car, lag=0.5)
        path = ParametricCurve(lambda t: [5 * np.cos(t), 1.5 * np.sin(2 * t), 0], t_range=(PI, 3 * PI, 0.05))
        self.play(MoveAlongPath(car, path), run_time=6, rate_func=linear)
        self.frame.stop_following()
        self.wait()


class CameraPaths(ThreeDScene):
    def construct(self):
        cubes = Group(*(
            Cube(side_length=0.7).set_color(interpolate_color(BLUE, RED, (x + y + 6) / 12)).move_to([x, y, 0])
            for x in range(-3, 4, 2) for y in range(-3, 4, 2)
        ))
        self.add(cubes)
        ball = Sphere(radius=0.3).set_color(YELLOW).move_to([-4, -4, 1])
        self.add(ball)
        # La cámara por fotogramas clave: segundos, centro, (θ, φ, γ) en grados y alto del
        # cuadro. Pasa justo por cada uno, sin pasarse entre ellos y sin frenar en ellos
        self.play(
            CameraPath(self.frame, [
                (0.0, (0, 0, 0), (0, 0, 0), 8),
                (2.0, (1, 0, 0), (-30, 60, 0), 7),
                (4.0, (0, 1, 0.5), (-120, 70, 0), 6),
                (6.0, (0, 0, 0), (-200, 50, 0), 9),
            ]),
            # Y cualquier objeto por los suyos: segundos y punto
            KeyframePath(ball, [(0, (-4, -4, 1)), (2, (4, -4, 2)), (4, (4, 4, 1)), (6, (-4, 4, 2))]),
        )
        # Así queda lo que se graba en la ventana después de Shift + O: un recorrido programado
        # para el instante en que se grabó, que puede ir en cualquier parte del construct anterior
        self.schedule(self.time + 0.5, lambda: self.play_background(CameraPath(self.frame, [
            (0, (0, 0, 0), (-200, 50, 0), 9),
            (1.5, (0, 0, 0), (-260, 70, 0), 7),
        ])))
        self.wait(2.5)


class RackFocus(ThreeDScene):
    def construct(self):
        self.frame.reorient(-10, 75, 0)
        near = Sphere(radius=0.6).set_color(RED).move_to([-2.5, -3, 0.6])
        middle = Cube(side_length=1).set_color(GREEN).move_to([0, 0, 0.5])
        far = Sphere(radius=0.8).set_color(BLUE).move_to([2.5, 5, 0.8])
        self.add(NumberPlane(x_range=(-6, 6), y_range=(-6, 10)), near, middle, far)
        # El foco sigue a un punto invisible: moverlo de un objeto a otro es un cambio de foco.
        # aperture: qué tan rápido se desenfoca lo que no está en el plano de foco
        focus = Point(near.get_center())
        self.add(focus)
        self.camera.add_vfx(DepthOfField(focus=focus, aperture=2.0, max_radius=16))
        # Lo fijo al cuadro queda nítido: no tiene profundidad
        label = Text("Profundidad de campo", font_size=36).to_corner(UL).fix_in_frame()
        self.add(label)
        self.wait()
        for target in (middle, far, near):
            self.play(focus.animate.move_to(target.get_center()), run_time=1.5)
            self.wait(0.5)


# Video

class ChaptersForEditing(Scene):
    """
    Cada play y wait es un capítulo, con el nombre que se le dé. Con

        manimgl example.py ChaptersForEditing -w --chapters

    el video los trae marcados (los reproductores los muestran), y cada uno sale además como clip
    propio en ChaptersForEditing_chapters/. Otras formas de escribirla:

        --time_range 2,5             solo de 2 s a 5 s, con el sonido como estaba
        --quality youtube            crf 16, se reproduce antes de bajar entero
        --quality master             ProRes 422 HQ, para editar en Resolve o Premiere
        --quality preview            rápida y liviana, para revisar
        --encoder cpu                x264 en vez de la tarjeta gráfica (NVENC, AMF o Quick Sync)
        --incremental                vuelve a dibujar solo los capítulos que cambiaron

    Con --incremental, cambia por ejemplo el color del segundo capítulo y escríbela otra vez: el
    primero se toma del video anterior, y el resultado es el mismo que escribirla entera.
    """

    def construct(self):
        self.add_sound(Sound.tone(220, 7).gain(-18))
        title = Text("Capítulo uno", font_size=56)
        self.play(Write(title), name="Uno: el título")
        self.wait(0.5)
        circle = Circle(radius=1.5, color=TEAL).set_fill(TEAL, 0.4)
        self.play(ReplacementTransform(title, circle), name="Dos: el círculo")
        self.play(circle.animate.scale(0.5).to_edge(LEFT), name="Tres: a un lado")
        self.play(Flash(circle), name="Cuatro: un destello")
        self.wait(1, name="Cinco: final")


class TransparentLowerThird(Scene):
    """
    Un rótulo para poner sobre otro video:

        manimgl example.py TransparentLowerThird -w --quality alpha

    sale como ProRes 4444 con el fondo transparente (lo mismo que -t), con el alfa recto que
    esperan Premiere, Resolve y Final Cut, sea cual sea el fondo que la escena tenga.
    """

    def construct(self):
        bar = Rectangle(7, 1.1).set_fill(BLUE_E, 0.85).set_stroke(width=0)
        accent = Rectangle(0.15, 1.1).set_fill(YELLOW, 1).set_stroke(width=0)
        name = Text("Nombre Apellido", font_size=40, weight=BOLD)
        role = Text("matemática y animación", font_size=32).set_fill(GREY_A)
        texts = VGroup(name, role).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        accent.next_to(bar, LEFT, buff=0)
        texts.move_to(bar).align_to(bar, LEFT).shift(0.4 * RIGHT)
        card = VGroup(bar, accent, texts).to_corner(DL, buff=0.8)
        self.play(GrowFromEdge(bar, LEFT), FadeIn(accent, shift=RIGHT), run_time=0.8)
        self.play(FadeIn(texts, shift=0.3 * UP, lag_ratio=0.2))
        self.wait(2)
        self.play(FadeOut(card, shift=0.3 * DOWN))


class PerformanceOverlay(ThreeDScene):
    """
    Muchos objetos con updaters, para ver con Shift + P (en la ventana) adónde se va el tiempo
    de cada cuadro: la escena (animaciones y updaters), el dibujo, presentarlo, el video y la
    pausa que mantiene los fps. Escribiéndola con -w, el resumen sale al final, con lo que la
    frenó y el codificador que se usó.
    """

    def construct(self):
        self.frame.reorient(-20, 60, 0)
        dots = Group(*(
            Sphere(radius=0.08, resolution=(9, 5)).set_color(interpolate_color(BLUE, YELLOW, k / 300))
            for k in range(300)
        ))
        for k, dot in enumerate(dots):
            radius = 1 + 3 * (k / 300)
            speed = 0.5 + (k % 7) / 5
            dot.add_updater(lambda m, dt, r=radius, s=speed, k=k: m.move_to([
                r * np.cos(s * self.time + k), r * np.sin(s * self.time + k), np.sin(self.time + k / 10),
            ]))
        self.add(dots)
        self.play(self.frame.animate.reorient(40, 70, 0), run_time=4)
        self.wait(2)

