// Massively expanded, manually authored Quickstart tour & ManimGL + Editor documentation.
// Every code example is backed by a dedicated multi-file project in DOCS_EXAMPLES
// with a unique reserved ID ("example:...") and an "Agregar como proyecto" button.
// All code examples are 100% pure native ManimGL.

export { DOCS_EXAMPLES } from "./docs_examples.js";

export const QUICKSTART_STEPS = [
  {
    id: "welcome",
    title: "Bienvenido al Editor de ManimGL",
    target: null,
    body: `
      <p>Este entorno te permite escribir y ejecutar animaciones de <strong>ManimGL</strong> directamente en el navegador con aceleración <strong>WebGPU</strong>, sin instalar nada.</p>
      <p>Escribe <strong>código ManimGL nativo puro</strong>: el editor lo transforma automáticamente para el navegador al ejecutarlo.</p>
      <p>Este recorrido rápido te mostrará cada parte del editor. Puedes <strong>omitirlo en cualquier paso</strong> y volver a abrirlo cuando quieras con el botón <strong>Quickstart</strong>.</p>
    `,
  },
  {
    id: "activity-bar",
    title: "Barra lateral de herramientas",
    target: "#activity-bar",
    body: `
      <p>Desde la barra izquierda cambias entre las vistas del espacio de trabajo:</p>
      <ul>
        <li><strong>Files:</strong> árbol completo de archivos y carpetas del proyecto.</li>
        <li><strong>Projects:</strong> crea, renombra o cambia entre múltiples proyectos independientes.</li>
        <li><strong>Fonts:</strong> catálogo integrado de fuentes tipográficas.</li>
        <li><strong>Packages:</strong> instala paquetes de PyPI con <code>micropip</code>.</li>
      </ul>
      <p>Haz clic nuevamente en el ícono activo para colapsar el panel, o arrastra el borde derecho para redimensionarlo.</p>
    `,
  },
  {
    id: "files",
    title: "Explorador de Archivos (Files)",
    target: "#assets-panel",
    body: `
      <p>Cada proyecto posee su propio sistema de archivos accesible directamente desde Python (<code>import</code>, imágenes, videos, audios, fuentes, modelos 3D).</p>
      <ul>
        <li><strong>Carpeta activa:</strong> haz clic en una carpeta (o un archivo dentro de ella) para crear/subir ahí; haz clic en el espacio vacío inferior para volver a la raíz <code>/</code>.</li>
        <li><strong>Drag &amp; Drop:</strong> arrastra archivos desde tu equipo o mueve archivos/carpetas internamente. Si ya existe un archivo, se te pedirá confirmación para reemplazarlo.</li>
        <li><strong>Atajos:</strong> <code>F2</code> para renombrar, <code>Suprimir</code>/<code>Backspace</code> para eliminar, y <strong>clic derecho</strong> para abrir el menú contextual.</li>
        <li><strong>Previsualización:</strong> abre imágenes, fuentes (con texto de prueba en vivo), videos, audios, PDFs y SVGs directamente en el editor. Las fuentes subidas se registran automáticamente.</li>
      </ul>
    `,
  },
  {
    id: "projects",
    title: "Proyectos persistentes",
    target: "#project-pill-btn",
    body: `
      <p>Haz clic en el nombre del proyecto en la barra superior para cambiar de proyecto o crear uno nuevo.</p>
      <p>Todos tus archivos, carpetas y dependencias se guardan automáticamente en el navegador (IndexedDB), aislados por proyecto.</p>
    `,
  },
  {
    id: "editor",
    title: "Editor inteligente con Monaco",
    target: "#editor-wrap",
    body: `
      <p>Al abrir cualquier archivo <code>.py</code> cuentas con asistencia completa de Python:</p>
      <ul>
        <li><strong>Autocompletado total:</strong> soporta <code>from ... import *</code> de cualquier librería o módulo local.</li>
        <li><strong>Typing manual y automático:</strong> completa atributos y métodos tanto si anotas tipos (<code>x: StringMobject</code>) como si se infieren (<code>x = mi_funcion()</code>).</li>
        <li><strong>Hover y Signature Help:</strong> pasa el cursor sobre cualquier símbolo para ver su firma y docstring, y ve resaltado el parámetro actual al escribir llamadas.</li>
        <li>Usa <strong>Lint</strong> y <strong>Format</strong> en la barra superior para revisar y formatear tu código con Black.</li>
      </ul>
    `,
  },
  {
    id: "run",
    title: "Ejecutar y seleccionar escenas",
    target: ".tb-center",
    body: `
      <p>Controla la ejecución desde el grupo central:</p>
      <ul>
        <li><strong>Run:</strong> ejecuta la escena conservando el punto actual del timeline cuando re-ejecutas la misma escena.</li>
        <li><strong>Restart:</strong> reinicia la escena desde el segundo 0.</li>
        <li><strong>Stop:</strong> detiene la reproducción actual.</li>
        <li><strong>Selector de escena:</strong> si tu archivo define varias clases que heredan de <code>Scene</code>, aparecerá automáticamente un menú desplegable para elegir cuál renderizar.</li>
      </ul>
    `,
  },
  {
    id: "preview",
    title: "Canvas interactivo y línea de tiempo",
    target: "#preview-wrap",
    body: `
      <p>La vista previa WebGPU es completamente interactiva:</p>
      <ul>
        <li>Usa el <strong>mouse y la rueda de scroll</strong> sobre el canvas para hacer zoom, arrastrar o disparar eventos interactivos de tu escena.</li>
        <li>Navega el pasado de tu escena con <code>p</code> (abrir/cerrar timeline), <code>,</code> / <code>.</code> (frame a frame), <code>Ctrl+←</code> / <code>Ctrl+→</code> (capítulos) y <code>Espacio</code>.</li>
        <li>Pulsa <strong>Full Screen</strong> para expandir el canvas a pantalla completa.</li>
      </ul>
    `,
  },
  {
    id: "web-code",
    title: "Transformación automática a Web",
    target: "#preview-drawer",
    body: `
      <p>Tu código ManimGL nativo se traduce automáticamente antes de ejecutarse en el navegador.</p>
      <p>No necesitas modificar tu código Python ni aprender ninguna API especial para web. Si alguna vez deseas inspeccionar el resultado, puedes desplegar el panel inferior <strong>Generated Web Code</strong>.</p>
    `,
  },
  {
    id: "finish",
    title: "¡Listo para crear!",
    target: null,
    isFinal: true,
    body: `
      <p>Ya conoces todas las herramientas del editor.</p>
      <p>Te invitamos a explorar la <strong>Documentación completa</strong> para profundizar en cada característica del editor, aprender ManimGL con ejemplos interactivos que puedes <strong>agregar como proyecto con un clic</strong>, ver las novedades frente a <code>3b1b/manim</code> y consultar la <strong>API Reference</strong>.</p>
    `,
  },
];

export const DOCS_SECTIONS = [
  {
    id: "intro",
    title: "Introducción",
    html: `
      <h1>ManimGL Web Editor</h1>
      <p>Este entorno ejecuta <strong>ManimGL</strong> en tiempo real directamente en el navegador usando <strong>WebGPU</strong> y <strong>Pyodide</strong>, manteniendo compatibilidad total con el código Python nativo de escritorio.</p>

      <div class="doc-callout">
        <strong>Código 100% nativo, transformación automática:</strong>
        Siempre escribe código ManimGL puro y síncrono (<code>Typst(...)</code>, <code>Text(...)</code>, <code>Tex(...)</code>, <code>self.play(...)</code>, <code>self.wait(...)</code>, etc.). El editor analiza el AST de tu código y lo convierte automáticamente a código compatible con el navegador antes de ejecutarlo. Todo ejemplo que ves aquí es código nativo puro y puedes abrirlo como proyecto con un clic.
      </div>

      <h2>Tu primera escena</h2>
      <p>Cada animación se define creando una subclase de <code>Scene</code> e implementando <code>construct(self)</code>. Usa <code>name="..."</code> en <code>self.play()</code> para nombrar capítulos en la línea de tiempo:</p>
      <div class="doc-example" data-example-id="example:intro-hola-manim"></div>

      <h2>Imports con <code>*</code> o calificados</h2>
      <p>Puedes usar <code>from manimlib import *</code> o importar el módulo con alias (<code>import manimlib as ml</code>, <code>import manimlib</code>). Tanto el autocompletado como la transformación automática soportan todas las formas de importación:</p>
      <div class="doc-example" data-example-id="example:intro-imports-calificados"></div>

      <h2>Proyectos multi-archivo</h2>
      <p>Como cada proyecto tiene su propio sistema de archivos completo, puedes organizar utilidades en subcarpetas e importarlas normalmente desde <code>main.py</code>:</p>
      <div class="doc-example" data-example-id="example:multifile-modulos"></div>
    `,
  },
  {
    id: "local-install",
    title: "Instalación Local",
    html: `
      <h1>Instalación Local (Escritorio / OS)</h1>
      <p>Para ejecutar esta misma versión de ManimGL (<a href="https://github.com/MathItYT/manimgl" target="_blank" rel="noopener noreferrer">MathItYT/manimgl</a>) directamente en tu sistema operativo —con máximo rendimiento nativo, codificación de video por GPU, grabación de audio y hot reload— instálala con <strong>pip</strong> o <strong>uv</strong>.</p>

      <h2>Opción 1: Con <code>pip</code></h2>
      <pre><code class="lang-bash">pip install git+https://github.com/MathItYT/manimgl.git</code></pre>

      <h2>Opción 2: Con <code>uv</code> en un proyecto (<code>pyproject.toml</code>)</h2>
      <p>Si trabajas dentro de un proyecto gestionado por <code>uv</code> (puedes iniciarlo con <code>uv init</code>):</p>
      <pre><code class="lang-bash">uv add git+https://github.com/MathItYT/manimgl.git</code></pre>
      <p>Ejecuta tus escenas usando el entorno del proyecto:</p>
      <pre><code class="lang-bash">uv run manimgl main.py HolaManim</code></pre>

      <h2>Opción 3: Con <code>uv</code> sin proyecto</h2>
      <p>Si prefieres instalar directamente en el entorno virtual activo sin <code>pyproject.toml</code>:</p>
      <pre><code class="lang-bash">uv pip install git+https://github.com/MathItYT/manimgl.git</code></pre>

      <h2>Comandos y banderas CLI más usados</h2>
      <table>
        <thead><tr><th>Comando</th><th>Efecto</th></tr></thead>
        <tbody>
          <tr><td><code>manimgl escena.py MiEscena</code></td><td>Abre la ventana interactiva WebGPU</td></tr>
          <tr><td><code>manimgl escena.py MiEscena -w</code></td><td>Renderiza y exporta a archivo de video (requiere FFmpeg)</td></tr>
          <tr><td><code>manimgl escena.py MiEscena -w --quality youtube</code></td><td>Perfiles de calidad: <code>preview</code>, <code>youtube</code>, <code>master</code>, <code>alpha</code>, <code>lossless</code></td></tr>
          <tr><td><code>manimgl escena.py MiEscena -w --encoder gpu</code></td><td>Usa el codificador de video por hardware de la GPU (<code>auto</code>, <code>gpu</code>, <code>cpu</code>)</td></tr>
          <tr><td><code>manimgl escena.py MiEscena -w --incremental</code></td><td>Renderizado incremental: reutiliza segmentos sin cambios</td></tr>
          <tr><td><code>manimgl escena.py MiEscena --autoreload</code></td><td>Recarga automáticamente la escena al guardar cambios</td></tr>
          <tr><td><code>manimgl escena.py MiEscena --presenter_mode</code></td><td>Modo presentación interactivo diapositiva por diapositiva</td></tr>
          <tr><td><code>manimgl escena.py MiEscena -t -w</code></td><td>Exporta video con fondo transparente (canal alpha)</td></tr>
          <tr><td><code>manimgl escena.py MiEscena -r 1920x1080 --fps 60</code></td><td>Configura resolución y tasa de cuadros personalizada</td></tr>
        </tbody>
      </table>
    `,
  },
  {
    id: "editor-guide",
    title: "Guía del Editor",
    html: `
      <h1>Guía Completa del Editor Web</h1>
      <p>El editor está diseñado como un IDE completo directamente en tu navegador, persistiendo todo localmente en IndexedDB.</p>

      <h2>1. Explorador de Archivos (<code>Files</code>)</h2>
      <ul>
        <li><strong>Sistema de archivos dedicado por proyecto:</strong> cada proyecto tiene su árbol independiente de carpetas y archivos, montado en el directorio de trabajo de Python para que <code>import</code>, <code>ImageMobject</code>, <code>SVGMobject</code>, <code>load_model</code> y <code>open()</code> funcionen con rutas relativas limpias.</li>
        <li><strong>Carpeta activa:</strong>
          <ul>
            <li>Clic en una carpeta → esa carpeta queda activa.</li>
            <li>Clic en un archivo → su carpeta contenedora queda activa.</li>
            <li>Clic en el espacio vacío inferior del explorador (o en la barra <code>Carpeta activa: /...</code>) → vuelve a la raíz del proyecto (<code>/</code>).</li>
          </ul>
        </li>
        <li><strong>Crear, mover, renombrar y eliminar:</strong> usa los botones de la cabecera, el <strong>menú contextual con clic derecho</strong>, <strong>Drag &amp; Drop</strong> (tanto externo desde tu PC con aviso de reemplazo si el archivo ya existe, como interno para mover archivos/carpetas entre carpetas), <code>F2</code> para renombrar en línea y <code>Suprimir</code>/<code>Backspace</code> para eliminar.</li>
        <li><strong>Previsualización integrada:</strong> haz clic sobre imágenes (PNG, JPG, WebP, GIF, SVG con cambio entre vista previa y código XML), fuentes (con caja de texto en vivo y botón para insertar <code>font="..."</code>), videos, audios y PDFs.</li>
        <li><strong>Registro automático de fuentes:</strong> al subir <code>.ttf</code>, <code>.otf</code>, <code>.woff</code> o <code>.woff2</code>, la fuente se registra sola en Pango/Typst y se muestra una notificación con su nombre de familia. <strong>Importante:</strong> solo se admiten <strong>fuentes estáticas</strong> (archivos separados para Regular, Bold, Italic, etc.); <strong>no se pueden cargar fuentes variables</strong> (<code>VariableFont</code> / ejes como <code>[wght]</code>, <code>[opsz,wght]</code>).</li>
      </ul>

      <h2>2. Asistencia Inteligente en Monaco</h2>
      <ul>
        <li><strong>Autocompletado dinámico de <code>import *</code>:</strong> funciona con cualquier librería (ManimGL, stdlib, paquetes instalados con <code>micropip</code> y tus propios archivos <code>.py</code>).</li>
        <li><strong>Completado por typing manual y automático:</strong> si escribes <code>x: StringMobject</code> o <code>x = crear_formula()</code>, al escribir <code>x.</code> obtendrás todos los métodos y propiedades del tipo real (incluyendo encadenamiento fluido como <code>Typst("x").set_color(RED).</code> y <code>.animate.</code>).</li>
        <li><strong>Hover y Signature Help:</strong> pasa el cursor sobre cualquier símbolo para ver su firma y docstring, y observa resaltado el parámetro activo al escribir argumentos.</li>
        <li><strong>Lint y Format:</strong> revisa errores con <code>pyflakes</code> y formatea tu código con <code>Black</code>.</li>
      </ul>

      <h2>3. Múltiples Escenas en un Archivo</h2>
      <p>Cuando un archivo <code>.py</code> define más de una clase que hereda de <code>Scene</code>, aparece un selector desplegable junto a <strong>Run</strong> (ignorando escenas propias de la librería como <code>ThreeDScene</code>). Prueba agregando este ejemplo:</p>
      <div class="doc-example" data-example-id="example:scenes-multiples"></div>

      <h2>4. Atajos de Teclado</h2>
      <table>
        <thead><tr><th>Atajo</th><th>Contexto</th><th>Acción</th></tr></thead>
        <tbody>
          <tr><td><code>F2</code></td><td>Panel Files</td><td>Renombrar archivo o carpeta seleccionada</td></tr>
          <tr><td><code>Del</code> / <code>Backspace</code></td><td>Panel Files</td><td>Eliminar archivo o carpeta seleccionada</td></tr>
          <tr><td><code>p</code></td><td>Canvas</td><td>Entrar o salir del modo Timeline (pasado)</td></tr>
          <tr><td><code>,</code> / <code>.</code></td><td>Canvas</td><td>Retroceder o avanzar 1 frame</td></tr>
          <tr><td><code>Ctrl+←</code> / <code>Ctrl+→</code></td><td>Canvas</td><td>Saltar al capítulo anterior o siguiente</td></tr>
          <tr><td><code>Home</code> / <code>End</code></td><td>Canvas</td><td>Ir al inicio o volver al presente</td></tr>
          <tr><td><code>Espacio</code></td><td>Canvas (pasado)</td><td>Reproducir / pausar desde el pasado</td></tr>
          <tr><td><code>[</code> / <code>]</code> y <code>Shift+E</code></td><td>Canvas</td><td>Marcar tramo y exportar</td></tr>
          <tr><td><code>Shift+Delete</code></td><td>Canvas (pasado)</td><td>Borrar el futuro desde el frame actual</td></tr>
          <tr><td><code>Shift+P</code></td><td>Canvas</td><td>Mostrar / ocultar overlay de rendimiento (FPS)</td></tr>
          <tr><td><code>Shift+R</code> / <code>M</code> / <code>O</code></td><td>Canvas</td><td>Grabar interacción / reproducir / generar código</td></tr>
        </tbody>
      </table>
    `,
  },
  {
    id: "mobjects-geometry",
    title: "Mobjects y Geometría",
    html: `
      <h1>Mobjects, Geometría y Layout</h1>
      <p>Todo elemento visible hereda de <code>Mobject</code>. Las figuras vectoriales basadas en curvas de Bézier heredan de <code>VMobject</code>, y se agrupan con <code>VGroup</code> (para vectoriales) o <code>Group</code> (para mezclar cualquier tipo de mobject).</p>

      <h2>Posicionamiento y Alineación</h2>
      <ul>
        <li><code>move_to(punto)</code>: centra el objeto en una coordenada (<code>ORIGIN</code>, <code>UP * 2</code>, o el centro de otro mobject).</li>
        <li><code>next_to(otro, dirección, buff=0.25)</code>: coloca el objeto junto a otro respetando un margen.</li>
        <li><code>shift(vector)</code>: desplaza relativamente.</li>
        <li><code>to_edge(UP/DOWN/LEFT/RIGHT, buff=0.5)</code> y <code>to_corner(UL/UR/DL/DR)</code>: pega el objeto al borde o esquina de la pantalla.</li>
        <li><code>align_to(otro, dirección)</code>: alinea un borde exacto con otro objeto.</li>
        <li><code>arrange(RIGHT/DOWN, buff=...)</code> y <code>arrange_in_grid(n_rows, n_cols, buff=...)</code>: organiza hijos de un <code>VGroup</code>.</li>
      </ul>

      <h2>Estilos Vectoriales</h2>
      <ul>
        <li><code>set_color(color)</code> y <code>set_color_by_gradient(*colores)</code></li>
        <li><code>set_fill(color, opacity=...)</code> y <code>set_stroke(color, width=..., opacity=...)</code></li>
        <li><code>set_backstroke(color=BLACK, width=4)</code>: contorno posterior para legibilidad sobre fondos complejos.</li>
        <li><code>save_state()</code> / <code>restore()</code>: guarda y restaura posición, escala y estilo.</li>
      </ul>

      <h2>Ejemplo: Geometría, <code>VGroup</code>, <code>Brace</code> y <code>SurroundingRectangle</code></h2>
      <div class="doc-example" data-example-id="example:mobjects-layout-geometria"></div>

      <h2>Operaciones Booleanas sobre Formas 2D</h2>
      <p>Combina cualquier par de <code>VMobject</code> cerrados usando <code>Union</code>, <code>Intersection</code>, <code>Difference</code> y <code>Exclusion</code>:</p>
      <div class="doc-example" data-example-id="example:mobjects-boolean-ops"></div>
    `,
  },
  {
    id: "text-typst-latex",
    title: "Texto, Typst y LaTeX",
    html: `
      <h1>Texto, Typst, LaTeX y Matrices</h1>

      <h2><code>Text</code> y <code>MarkupText</code> (Pango)</h2>
      <ul>
        <li><code>Text("Hola", font="Inter", font_size=48, t2c={"Hola": YELLOW}, t2w={"Hola": BOLD})</code>: soporta fuentes estáticas del catálogo o fuentes <code>.ttf/.otf/.woff2</code> subidas en <strong>Files</strong>.</li>
        <li><code>MarkupText</code>: permite etiquetas Pango como <code>&lt;b&gt;</code>, <code>&lt;i&gt;</code>, <code>&lt;u&gt;</code> y <code>&lt;span color='...'&gt;</code>.</li>
      </ul>
      <div class="doc-callout">
        <strong>Fuentes variables no soportadas:</strong> en el editor web <strong>no se pueden cargar fuentes variables</strong> (archivos con tabla <code>fvar</code>, típicamente nombrados como <code>Nombre[wght].ttf</code> o <code>*-VariableFont_*.ttf</code>), ya que Pango/FreeType en WebAssembly se bloquea al interpolar pesos o estilos variables (como <code>&lt;b&gt;</code> o <code>weight=BOLD</code>). Utiliza siempre <strong>fuentes estáticas</strong> (archivos separados para Regular, Bold, Italic y BoldItalic), como las incluidas en el catálogo de <strong>Fonts</strong>.
      </div>

      <h2><code>Typst</code> y <code>TypstText</code></h2>
      <p><strong>Typst</strong> compila matemáticas y texto con sintaxis moderna y velocidad instantánea, sin requerir instalación de TeX Live:</p>
      <ul>
        <li><code>Typst("integral_0^oo e^(-x) dif x = 1")</code>: modo matemático directo.</li>
        <li><code>TypstText("El área es $pi r^2$")</code>: modo documento/texto con matemáticas entre <code>$...$</code>.</li>
        <li>Usa <code>TransformMatchingShapes(eq1, eq2)</code> o <code>isolate=[...]</code> para animar transiciones algebraicas limpias.</li>
      </ul>
      <div class="doc-example" data-example-id="example:text-typst-latex"></div>

      <h2>Matrices y Números Dinámicos</h2>
      <p><code>Matrix</code>, <code>IntegerMatrix</code> y <code>DecimalMatrix</code> construyen matrices alineadas, mientras que <code>DecimalNumber</code> e <code>Integer</code> pueden animarse con <code>ChangeDecimalToValue</code> o actualizarse con updaters:</p>
      <div class="doc-example" data-example-id="example:matrices-y-numeros"></div>
    `,
  },
  {
    id: "coords-plots",
    title: "Gráficos y Campos",
    html: `
      <h1>Coordenadas, Gráficos y Campos Vectoriales</h1>

      <h2><code>Axes</code>, <code>NumberLine</code> y <code>NumberPlane</code></h2>
      <ul>
        <li><code>axes.c2p(x, y)</code> (<code>coords_to_point</code>) y <code>axes.p2c(punto)</code> convierten entre coordenadas matemáticas y espacio de pantalla.</li>
        <li><code>axes.get_graph(func, x_range=..., color=...)</code> grafica funciones suaves adaptativas.</li>
        <li><code>axes.get_area_under_graph(...)</code> y <code>axes.get_riemann_rectangles(...)</code> visualizan integrales.</li>
        <li><code>axes.add_coordinate_labels()</code> añade etiquetas numéricas a los ejes.</li>
      </ul>
      <div class="doc-example" data-example-id="example:coords-axes-graficos"></div>

      <h2><code>VectorField</code> y <code>AnimatedStreamLines</code></h2>
      <p>Visualiza ecuaciones diferenciales y campos vectoriales con flechas coloreadas por magnitud y líneas de flujo animadas:</p>
      <div class="doc-example" data-example-id="example:coords-vector-field"></div>
    `,
  },
  {
    id: "animations-updaters",
    title: "Animaciones y Updaters",
    html: `
      <h1>Animaciones, Rate Functions y Updaters</h1>

      <h2>Principales Animaciones</h2>
      <ul>
        <li><strong>Creación / Salida:</strong> <code>ShowCreation</code>, <code>Write</code>, <code>DrawBorderThenFill</code>, <code>FadeIn</code>, <code>FadeOut</code>, <code>GrowFromCenter</code>, <code>GrowArrow</code>, <code>SpinInFromNothing</code>.</li>
        <li><strong>Transformación:</strong> <code>Transform</code>, <code>ReplacementTransform</code>, <code>TransformFromCopy</code>, <code>TransformMatchingShapes</code>, <code>TransformMatchingTex</code>, <code>MoveToTarget</code>.</li>
        <li><strong>Énfasis:</strong> <code>Indicate</code>, <code>Flash</code>, <code>CircleIndicate</code>, <code>FocusOn</code>, <code>Wiggle</code>, <code>Circumscribe</code>, <code>ApplyWave</code>, <code>ShowPassingFlash</code>.</li>
        <li><strong>Composición:</strong> <code>AnimationGroup</code>, <code>LaggedStart</code>, <code>LaggedStartMap</code>, <code>Succession</code>.</li>
        <li><strong>Sintaxis <code>.animate</code>:</strong> encadena cualquier transformación (<code>mob.animate.shift(RIGHT).scale(1.5).set_color(RED)</code>) y configura argumentos por animación con <code>.set_anim_args(rate_func=..., run_time=...)</code>.</li>
      </ul>
      <div class="doc-example" data-example-id="example:animations-composicion"></div>

      <h2>Updaters, <code>ValueTracker</code> y <code>TracedPath</code></h2>
      <p>Los updaters recalcularán propiedades cada frame: usa <code>add_updater(fn)</code>, <code>always(mob.metodo, ...)</code>, <code>always_redraw(lambda: ...)</code> y <code>TracedPath(punto_fn)</code> para construir simulaciones matemáticas vivas:</p>
      <div class="doc-example" data-example-id="example:updaters-reactivos"></div>
    `,
  },
  {
    id: "media-images-video",
    title: "Imágenes, SVG y Video",
    html: `
      <h1>Imágenes, SVG, Video y Sprites</h1>

      <h2><code>ImageMobject</code> y <code>SVGMobject</code></h2>
      <p>Carga imágenes raster (<code>.png</code>, <code>.jpg</code>, <code>.webp</code>) con <code>ImageMobject("ruta")</code> y gráficos vectoriales editables con <code>SVGMobject("ruta.svg")</code>. Este ejemplo incluye sus propios archivos <code>assets/logo.svg</code> y <code>assets/gradient.png</code> dentro del proyecto:</p>
      <div class="doc-example" data-example-id="example:media-image-svg"></div>

      <h2><code>VideoMobject</code> y Escenas Anidadas (<code>from_scene</code>)</h2>
      <p><code>VideoMobject("clip.mp4")</code> reproduce videos directamente en la escena con control de velocidad y audio. Además, <code>VideoMobject.from_scene(OtraEscena)</code> te permite incrustar una escena ManimGL completa (incluso interactiva) como un objeto dentro de otra escena:</p>
      <div class="doc-example" data-example-id="example:media-video-from-scene"></div>
    `,
  },
  {
    id: "vfx-postprocess",
    title: "VFX y Post-procesado",
    html: `
      <h1>VFX y Post-procesado en GPU</h1>
      <p>El pipeline de post-procesado ejecuta pases de shader directamente en WebGPU por mobject, por grupo o sobre toda la cámara/frame, con ordenamiento automático por DAG 2D para agrupar efectos sin alterar la oclusión visual.</p>

      <h2>Efectos integrados (<code>vfx_presets</code>)</h2>
      <ul>
        <li><code>set_glow(radius=30, intensity=1.5, threshold=0.0, color=None)</code>: resplandor / bloom.</li>
        <li><code>set_gaussian_blur(radius=12, downscale=1.0)</code>: desenfoque gaussiano separable.</li>
        <li><code>set_drop_shadow(offset=(6, -6), radius=12, opacity=0.75, color=None)</code>: sombra paralela.</li>
        <li><code>set_vignette(radius=0.5, softness=0.45, intensity=0.7)</code>: viñeteado cinematográfico.</li>
        <li><code>set_grain(intensity=0.08, speed=24.0, colored=False)</code>: grano de película animado.</li>
        <li><code>set_glitch(intensity=0.6, speed=8.0, slice_height=16.0)</code>: distorsión glitch.</li>
        <li><code>set_chromatic_aberration(offset=0.02)</code>: aberración cromática RGB.</li>
        <li><code>set_liquid_glass(...)</code>: refracción estilo cristal líquido.</li>
        <li><code>set_mask(mask, invert=False, mode="intersect"|"subtract")</code>: enmascarado GPU dinámico.</li>
        <li><code>CustomVFX(wgsl_body, ...)</code>: escribe tu propio efecto WGSL personalizado.</li>
      </ul>

      <h2>Ejemplo: Glow, Drop Shadow, Vignette y Grain</h2>
      <div class="doc-example" data-example-id="example:vfx-presets"></div>

      <h2>Ejemplo: Máscaras GPU dinámicas</h2>
      <div class="doc-example" data-example-id="example:vfx-mask-y-custom"></div>
    `,
  },
  {
    id: "3d-pbr-cinematography",
    title: "3D, PBR y Cinematografía",
    html: `
      <h1>3D PBR, Luces, Modelos y Cinematografía</h1>

      <h2>Modelos 3D (<code>.glb</code>, <code>.gltf</code>, <code>.obj</code>, <code>.ply</code>, <code>.stl</code>) y <code>Mesh3D</code></h2>
      <p>Usa <code>load_model("ruta.glb")</code> o <code>load_model("ruta.obj")</code> para cargar mallas 3D con materiales físicamente basados (<code>PBRMaterial</code>: <code>color</code>, <code>metallic</code>, <code>roughness</code>, <code>emissive</code>, <code>texture</code>, <code>bump</code>, <code>normal_map</code>), iluminación dinámica (<code>PointLight</code>, <code>DirectionalLight</code>, <code>SpotLight</code>, <code>AmbientLight</code>), sombras proyectadas (<code>cast_shadows=True</code>, <code>set_shadow_map_size</code>) y mapas de entorno (<code>set_environment</code>).</p>
      <p>Este ejemplo incluye un modelo real <code>assets/pyramid.obj</code> en su árbol de archivos:</p>
      <div class="doc-example" data-example-id="example:3d-mesh-pbr-obj"></div>

      <h2>Superficies Paramétricas 3D</h2>
      <p>Construye superficies analíticas con <code>ParametricSurface</code>, <code>Sphere</code>, <code>Cube</code>, <code>Cylinder</code>, <code>Cone</code>, <code>Torus</code> y mallas wireframe con <code>SurfaceMesh</code>:</p>
      <div class="doc-example" data-example-id="example:3d-superficies"></div>

      <h2>Cámara 3D y Cinematografía</h2>
      <p>ManimGL incluye un sistema completo de cámara cinematográfica (<code>manimlib.camera.cinematography</code>) integrado directamente en <code>self.frame</code> y en la tubería de post-proceso:</p>
      <ul>
        <li><strong>Orientación y HUD:</strong> <code>self.frame.reorient(theta, phi, gamma)</code> (en grados), <code>increment_theta</code>, <code>increment_phi</code>, <code>increment_gamma</code>, y <code>mob.fix_in_frame()</code> para fijar texto o overlays en pantalla.</li>
        <li><strong>Apuntar (<code>look_at</code>):</strong> <code>self.frame.look_at(target, up=OUT)</code> o animado con <code>self.play(self.frame.animate.look_at(objetivo))</code>. Gira la cámara desde su posición actual para apuntar a un punto 3D o a un <code>Mobject</code>, manteniendo <code>up</code> vertical.</li>
        <li><strong>Seguimiento suave (<code>follow</code> / <code>stop_following</code>):</strong> <code>self.frame.follow(mobject, lag=0.3, offset=(0, 0, 0))</code> mantiene el centro de la cámara siguiendo al objeto con un retardo suave e independiente de los FPS (<code>lag=0</code> sigue instantáneamente; valores mayores dan un seguimiento más suelto). Detenlo en cualquier momento con <code>self.frame.stop_following()</code>.</li>
        <li><strong>Trayectorias por keyframes (<code>CameraPath</code> y <code>KeyframePath</code>):</strong>
          <ul>
            <li><code>CameraPath(self.frame, [(t, centro, (theta, phi, gamma), height), ...], run_time=None)</code> lleva la cámara suavemente por una lista de keyframes usando splines de Hermite (sin sobreimpulso ni frenazos) y SLERP para rotaciones. Orientación o altura pueden ser <code>None</code> para mantener su valor actual.</li>
            <li><code>KeyframePath(mobject, [(t, punto), ...], run_time=None)</code> mueve cualquier <code>Mobject</code> con la misma interpolación suave.</li>
          </ul>
        </li>
        <li><strong>Óptica y atmósfera (Post-Proceso):</strong>
          <ul>
            <li><code>self.camera.add_vfx(DepthOfField(focus=objeto_o_distancia, aperture=1.2, max_radius=14.0))</code>: profundidad de campo basada en el <em>depth buffer</em> (si <code>focus</code> es un <code>Mobject</code>, el enfoque lo sigue automáticamente).</li>
            <li><code>self.camera.add_vfx(Haze(color="#c9d6e3", density=0.0012, falloff=120.0, reach=6000.0))</code>: neblina atmosférica con caída por distancia y altura.</li>
            <li><code>self.camera.add_vfx(RotationalBlur(source, shutter=0.5))</code>: desenfoque de movimiento rotacional.</li>
          </ul>
        </li>
      </ul>
      <div class="doc-example" data-example-id="example:cinematography-camera"></div>
    `,
  },
  {
    id: "audio-interactivity-timeline",
    title: "Audio, Interactividad y Timeline",
    html: `
      <h1>Audio, Interactividad y Timeline Navegable</h1>

      <h2>Audio, <code>Sound</code>, <code>SoundClip</code>, SFX y Whisper</h2>
      <ul>
        <li><code>self.add_sound(sound_o_ruta, time_offset=0, gain=0)</code> reproduce y mezcla audio tanto en vivo como al exportar.</li>
        <li><code>Sound</code> permite sintetizar y procesar audio procedural en memoria: <code>Sound.tone(freq, duration)</code> (acepta barridos de frecuencia como <code>(300, 680)</code>), <code>Sound.noise(duration, color="pink")</code>, <code>envelope</code>, <code>fade_in</code>/<code>fade_out</code>, <code>bandpass</code>/<code>lowpass</code>/<code>highpass</code>, <code>reverb</code>, <code>echo</code>, <code>pan</code>, <code>mix</code> y <code>then</code>.</li>
        <li><strong>Biblioteca de SFX:</strong> registra efectos por nombre con <code>register_sfx("pop", sonido)</code> o carpetas enteras con <code>add_sfx_directory("sfx")</code>, y dispáralos con <code>self.add_sfx("pop", time_offset=0, gain=0)</code>.</li>
        <li><code>SoundClip</code> representa clips en la línea de tiempo con soporte para transcripción y sincronización por palabra (<code>wait_for_word</code>).</li>
        <li><code>Transcript</code> + <code>wait_for_word("palabra")</code> (con <code>faster-whisper</code>) y <code>Subtitles</code> sincronizan animaciones y subtítulos palabra por palabra con tu narración.</li>
      </ul>
      <div class="doc-example" data-example-id="example:audio-sfx"></div>

      <h2>Interactividad (Mouse, Scroll y Teclado)</h2>
      <p>Sobrescribe <code>on_mouse_press</code>, <code>on_mouse_drag</code>, <code>on_mouse_release</code>, <code>on_mouse_motion</code>, <code>on_mouse_scroll</code>, <code>on_key_press</code> y <code>on_key_release</code> en tu <code>Scene</code>, o usa los controles interactivos (<code>Button</code>, <code>Checkbox</code>, <code>LinearNumberSlider</code>, <code>ColorSliders</code>, <code>Textbox</code>, <code>ControlPanel</code>):</p>
      <div class="doc-example" data-example-id="example:interactividad-mouse-scroll"></div>

      <h2>Timeline Navegable y Capítulos</h2>
      <p>Cada <code>self.play(..., name="...")</code> y <code>self.wait(..., name="...")</code> registra un capítulo en la línea de tiempo interactiva vinculada a su línea de código. Pulsa <code>p</code> sobre el canvas para explorar el pasado, saltar entre capítulos con <code>Ctrl+←/→</code>, marcar tramos con <code>[</code>/<code>]</code> o grabar interacciones con <code>Shift+R</code>:</p>
      <div class="doc-example" data-example-id="example:timeline-capitulos"></div>

      <h2><code>SceneTask</code>: Animaciones en Segundo Plano y Eventos Programados</h2>
      <p><code>SceneTask</code> (<code>manimlib.scene.scene_task</code>) es el mecanismo de concurrencia determinista sobre el reloj de la escena (<code>scene.time</code>). Todas las tareas activas viven en <code>self.tasks</code> y avanzan automáticamente en cada fotograma de <code>play()</code>, <code>wait()</code> y durante pausas interactivas.</p>
      <h3>¿Dónde se usa <code>SceneTask</code> en ManimGL?</h3>
      <ul>
        <li><strong><code>self.play_background(*anims, run_time=..., rate_func=..., at=...)</code> → <code>BackgroundAnimation(SceneTask)</code>:</strong> reproduce animaciones en paralelo sin bloquear <code>construct()</code>. Devuelve la tarea con control directo:
          <ul>
            <li><code>tarea.wait()</code>: espera en <code>construct()</code> hasta que la animación de fondo termine (<code>tarea.end</code>).</li>
            <li><code>tarea.finish()</code>: salta inmediatamente al estado final de la animación y la limpia de la escena.</li>
            <li><code>tarea.cancel()</code>: la detiene exactamente donde está (conservando lo que ya animó).</li>
          </ul>
        </li>
        <li><strong><code>self.schedule(tiempo, funcion)</code> → <code>ScheduledCall(SceneTask)</code>:</strong> ejecuta <code>funcion()</code> exactamente en el instante <code>tiempo</code> del reloj (por ejemplo <code>voice.at("palabra")</code> de una narración transcrita con Whisper, o <code>self.get_time() + 1.5</code>). Mientras corre el callback, <code>scene.time</code> marca ese instante exacto (ideal para disparar <code>add_sfx</code>, <code>add</code>, <code>remove</code> o <code>play_background</code> sincronizados al sample). <em>Nota:</em> no llames <code>self.play()</code> ni <code>self.wait()</code> dentro del callback; usa <code>self.play_background()</code>.</li>
        <li><strong>Grabación interactiva (<code>RecordingTrack(SceneTask)</code>):</strong> en <code>manimlib.scene.recording</code>, las pistas de cámara y mobjects grabadas desde la ventana se reproducen como <code>SceneTask</code> sincronizadas con el reloj.</li>
        <li><strong>Timeline navegable (<code>manimlib.scene.timeline</code>):</strong> el timeline guarda y restaura las firmas y estados de <code>self.tasks</code> para que al retroceder o saltar de capítulo las tareas activas vuelvan exactamente a su estado correspondiente.</li>
        <li><strong>Subclases personalizadas:</strong> hereda de <code>SceneTask</code>, define <code>@property def end</code> y <code>advance(self, time)</code>, y regístrala con <code>self.tasks.append(mi_tarea)</code>.</li>
      </ul>
      <div class="doc-example" data-example-id="example:scene-task-background"></div>
      <div class="doc-example" data-example-id="example:scene-task-custom"></div>
    `,
  },
  {
    id: "whats-new",
    title: "Novedades vs 3b1b/manim",
    html: `
      <h1>Novedades frente a <code>3b1b/manim</code></h1>
      <p>Tanto <a href="https://github.com/3b1b/manim" target="_blank" rel="noopener noreferrer">3b1b/manim</a> como este fork (<a href="https://github.com/MathItYT/manimgl" target="_blank" rel="noopener noreferrer">MathItYT/manimgl</a>) comparten el motor moderno sobre <strong>WebGPU (<code>wgpu</code> + WGSL)</strong>, <code>VideoMobject</code> y exportación SVG. Sobre esa base verificada, <code>MathItYT/manimgl</code> agrega:</p>

      <table>
        <thead>
          <tr><th>Área</th><th><code>3b1b/manim</code> (upstream)</th><th><code>MathItYT/manimgl</code> (este editor)</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>WebGPU + Rust + Navegador</strong></td><td>WebGPU (<code>wgpu</code> + WGSL) en escritorio</td><td>Mismo motor WebGPU + ejecución completa en <strong>navegador (Pyodide/WebGPU)</strong> y módulo nativo en <strong>Rust</strong> (<code>manimlib_native</code>)</td></tr>
          <tr><td><strong>VFX y Post-procesado GPU</strong></td><td>No incluye pipeline VFX</td><td>Pipeline GPU completo (<code>post_process.py</code>, <code>vfx_presets.py</code>): Glow, Gaussian Blur, Drop Shadow, Vignette, Grain, Glitch, Chromatic Aberration, Liquid Glass, Máscaras, <code>CustomVFX</code> y ordenamiento DAG 2D</td></tr>
          <tr><td><strong>Tipografía</strong></td><td>LaTeX + Pango</td><td>Añade <strong>Typst nativo</strong> (<code>Typst</code>, <code>TypstText</code>), parser SVG rápido y caché de paths (<code>path_cache.py</code>, <code>svg_parse.py</code>)</td></tr>
          <tr><td><strong>3D PBR, Luces y Modelos</strong></td><td><code>Surface</code> y sombreado básico</td><td><code>Mesh3D</code>, <strong>PBRMaterial</strong>, carga directa de <code>.glb/.gltf/.obj/.ply/.stl</code> (<code>load_model</code>), luces, <strong>shadow maps</strong> y mapas de entorno</td></tr>
          <tr><td><strong>Cinematografía</strong></td><td>Control manual de <code>CameraFrame</code></td><td><code>look_at</code>, <code>follow</code>/<code>stop_following</code>, <code>CameraPath</code>, <code>KeyframePath</code>, <code>DepthOfField</code>, <code>Haze</code> y <code>RotationalBlur</code></td></tr>
          <tr><td><strong>Audio, SFX y Whisper</strong></td><td><code>add_sound</code> básico en exportación</td><td><code>Sound</code> (síntesis y DSP), <code>SoundClip</code>, biblioteca <code>register_sfx</code>/<code>add_sfx</code>, mezcla y reproducción en vivo, transcripción con <code>faster-whisper</code> (<code>Transcript</code>, <code>wait_for_word</code>) y <code>Subtitles</code></td></tr>
          <tr><td><strong>Timeline y Producción</strong></td><td>Reproducción lineal</td><td><strong>Timeline navegable</strong> (<code>p</code>, capítulos, exportar tramo, borrar futuro), grabación interactiva (<code>Shift+R/M/O</code>), <code>SceneTask</code>, overlay de rendimiento (<code>Shift+P</code>), <code>PresentationScene</code>, picking 2D/3D, render incremental, perfiles de calidad y codificación GPU</td></tr>
        </tbody>
      </table>
    `,
  },
];
