"""
Un Lamborghini Temerario por una calle de ciudad, con cielo, edificios, árboles y faroles, sus
ruedas rodando exactamente lo que avanza. Con el modelo al lado de este archivo:

    manimgl lamborghini.py StreetDrive          ventana
    manimgl lamborghini.py StreetDrive -w       a video
"""
import os
import time

from PIL import Image

from manimlib import *
from manimlib.mobject.mesh3d import STROKE_WIDTH_CONVERSION

CAR_FILE = "2025_lamborghini_temerario.glb"


# El auto

def merged_by_material(meshes: list[Mesh3D], **mesh_kwargs) -> list[Mesh3D]:
    """
    Las piezas de un mismo material juntas en una sola Mesh3D: el modelo trae más de mil, y
    dibujar treinta es mucho más rápido que dibujar mil
    """
    groups: dict[int, list[Mesh3D]] = {}
    for mesh in meshes:
        groups.setdefault(id(mesh.material), []).append(mesh)
    merged = []
    for group in groups.values():
        points, faces, uv, rgba = [], [], [], []
        offset = 0
        for mesh in group:
            source = mesh.source
            p = source.get_points()
            points.append(p)
            faces.append(source.faces + offset)
            uv.append(source.uv)
            rgba.append(source.data["rgba"])
            offset += len(p)
        source = TriangleMesh(
            np.concatenate(points), np.concatenate(faces),
            uv=np.concatenate(uv), colors=np.concatenate(rgba),
        )
        merged.append(Mesh3D(source, material=group[0].material, **mesh_kwargs))
    return merged


class Car(Group):
    """
    El modelo como carrocería y cuatro ruedas, cada rueda con su eje. drive_to(d) lo deja `d`
    metros más adelante de donde empezó, las ruedas giradas lo que eso las hace rodar.
    """

    def __init__(self, path: str = CAR_FILE, forward=DOWN, lights: bool = True, **kwargs):
        model = load_model(path)
        nodes = model.gltf.doc["nodes"]
        parent = {c: i for i, node in enumerate(nodes) for c in node.get("children", [])}
        wheel_root = next(
            i for i, node in enumerate(nodes)
            if (node.get("name") or "").startswith("Combined3DWheel")
        )

        def in_wheels(i):
            while i != wheel_root:
                if i not in parent:
                    return False
                i = parent[i]
            return True

        # Cada pieza de las ruedas, a la rueda de su esquina; lo demás, frenos incluidos,
        # a la carrocería, que no gira
        body, corners = [], {}
        for mesh, node, _, _ in model._posable:
            if in_wheels(node):
                x, y, _ = mesh.get_center()
                corners.setdefault((x > 0, y > 0), []).append(mesh)
            else:
                body.append(mesh)

        self.forward = normalize(np.asarray(forward, dtype=float))
        # Rodar hacia adelante es girar en torno a este eje
        self.roll_axis = normalize(np.cross(OUT, self.forward))
        self.distance = 0.0
        names = {id(mesh.material): name for name, mesh in model.meshes.items()}
        parts = merged_by_material(body)
        for part in parts:
            part.name = names.get(id(part.material), "")
        if lights:
            parts = lights_on(parts, self.forward)
        self.body = Group(*parts)
        # Lo que hace la silueta del auto: su sombra es la misma con solo esto
        outline = ("Paint", "PANIT", "Base", "Window", "Carbon2")
        for mesh in self.body:
            # Lo que brilla del auto no ilumina la calle a su alrededor: sería una mancha bajo él
            mesh.emits_light = False
            # El auto no se refleja en sí mismo, ni hace sombra con lo que hay dentro de él
            mesh.reflected = False
            if not any(word in getattr(mesh, "name", "") for word in outline):
                mesh.casts_shadows = False
            # Lo de adentro se ve por las ventanas solo de cerca
            if any(word in getattr(mesh, "name", "") for word in ("Interior", "SeatBelt", "Engine")):
                mesh.draw_range = (0.0, 30.0)
        self.wheels = []
        for meshes in corners.values():
            wheel = Group(*merged_by_material(meshes, smooth_angle=50 * DEGREES))
            low, high = wheel.get_bounding_box()[[0, 2]]
            self.wheels.append([wheel, (low + high) / 2, (high[2] - low[2]) / 2])
        # Un punto que va con el auto, para que la cámara lo siga sin medir el auto entero, y
        # cada eje donde está respecto de él: así el auto se puede mover como cualquier otro
        # Lo más que se ve girar una rueda de un cuadro al siguiente, ver drive_to: media
        # separación entre los rayos de sus llantas, que son diez
        self.max_spin = np.radians(16)
        self.anchor = Point(self.body.get_center())
        for entry in self.wheels:
            entry[1] = entry[1] - self.anchor.get_center()
        # Dónde están el eje de adelante y el de atrás, a lo largo del auto desde el ancla: un
        # auto dobla con los dos sobre su camino y las ruedas de adelante giradas, ver pose
        along = [float(np.dot(axle, self.forward)) for _, axle, _ in self.wheels]
        self.front_axle, self.rear_axle = max(along), min(along)
        self.is_front = [a > (self.front_axle + self.rear_axle) / 2 for a in along]
        self.steer = 0.0
        super().__init__(self.body, *(w for w, _, _ in self.wheels), self.anchor, **kwargs)

    def drive_to(self, distance: float) -> Car:
        """
        Lo deja `distance` metros más adelante de donde partió, en línea recta o por su ruta,
        see set_route. Sus puntos no se tocan: más de un millón de vértices movidos y enviados
        de nuevo a la tarjeta gráfica cada cuadro no caben en 60 fps. Se mueve con
        Mesh3D.set_transform, una matriz que aplica la tarjeta
        """
        if distance == self.distance and getattr(self, "_move", None) is not None:
            return self
        step = 0.0 if self.distance is None else distance - self.distance
        self.distance = distance
        self._step = step
        # Lo que se ve rodar a las ruedas: lo que avanzó, salvo que un cuadro las hiciera girar
        # más de media separación entre rayos, que el ojo leería como girar hacia atrás, el
        # efecto de las ruedas de carreta en el cine
        limit = self.max_spin * min(r for _, _, r in self.wheels)
        self.rolled = getattr(self, "rolled", 0.0) + float(np.clip(step, -limit, limit))
        # Dónde está el ancla en los puntos del auto, que no se mueven: calculado una vez y
        # guardado, que deshacer cada cuadro la transformación del anterior acumula errores
        # de redondeo, y las ruedas terminarían girando en torno a otro punto, saliéndose
        rest = getattr(self, "_rest", None)
        if rest is None:
            previous = getattr(self, "_move", None)
            previous = np.eye(4) if previous is None else previous
            rest = self._rest = np.linalg.solve(previous, [*self.anchor.get_center(), 1.0])[:3]
        move = self.pose(distance, rest)
        self._move = move
        self.anchor.move_to(move[:3, :3] @ rest + move[:3, 3])
        if not getattr(self, "_skip_mesh_transforms", False):
            self._apply_transforms(move, rest)
        return self

    def _apply_transforms(self, move: np.ndarray, rest: np.ndarray) -> None:
        for mesh in self.body.get_family():
            if isinstance(mesh, Mesh3D):
                mesh.set_transform(move)
        rolled = getattr(self, "rolled", 0.0)
        steer = getattr(self, "steer", 0.0)
        for (wheel, axle, radius), front in zip(self.wheels, self.is_front):
            # Girada en torno a su eje lo que rodó, las de adelante hacia donde dobla, y
            # llevada con el auto
            center = rest + axle
            turn = np.eye(4)
            turn[:3, :3] = rotation_matrix(rolled / radius, self.roll_axis)
            if front and steer != 0.0:
                turn[:3, :3] = rotation_matrix(steer, OUT) @ turn[:3, :3]
            turn[:3, 3] = center - turn[:3, :3] @ center
            for mesh in wheel.get_family():
                if isinstance(mesh, Mesh3D):
                    mesh.set_transform(move @ turn)

    def spinning(self) -> list:
        """
        Cada rueda como la toma RotationalBlur: su centro, dos radios en ángulo recto en el
        plano en que gira, y cuánto giró de verdad desde el cuadro anterior, que es lo que
        se difumina, aunque se la vea girar menos, ver drive_to
        """
        move = getattr(self, "_move", None)
        rest = getattr(self, "_rest", None)
        if move is None or rest is None:
            return []
        rotation = move[:3, :3]
        forward = rotation @ self.forward
        # Las de adelante giran en un plano girado lo que doblan, ver _apply_transforms
        steered = rotation @ rotation_matrix(getattr(self, "steer", 0.0), OUT) @ self.forward
        up = rotation @ OUT
        result = []
        for (wheel, axle, radius), front in zip(self.wheels, self.is_front):
            center = rotation @ (rest + axle) + move[:3, 3]
            along = steered if front else forward
            result.append((center, along * radius, up * radius, getattr(self, "_step", 0.0) / radius))
        return result

    def shift(self, *vectors) -> Car:
        super().shift(*vectors)
        if getattr(self, "_rest", None) is not None and getattr(self, "_move", None) is None:
            self._rest = self._rest + sum(np.asarray(v, dtype=float) for v in vectors)
        return self

    def set_route(self, route: Route) -> Car:
        """Que avance por `route` en vez de en línea recta: su distancia, la que lleva por ella"""
        self.route = route
        self.distance = None
        self._rest = None
        return self

    def pose(self, distance: float, rest: np.ndarray) -> np.ndarray:
        """
        Lo que lleva al auto de donde están sus puntos a donde va tras `distance` metros: el
        punto del suelo bajo su ancla al de la ruta, su frente a la dirección de la ruta, y su
        techo a lo que la pendiente deja de arriba
        """
        move = np.eye(4)
        route = getattr(self, "route", None)
        if route is None:
            move[:3, 3] = distance * self.forward
            return move
        # Los dos ejes sobre el camino y el auto mirando del de atrás al de adelante: en una
        # curva la cola va por dentro, como en un auto de verdad, y no se abre hacia afuera
        # como si derrapara, que es lo que hace girarlo en torno a su centro
        rear = route.point(distance + self.rear_axle)
        front = route.point(distance + self.front_axle)
        tangent = normalize(front - rear)
        point = rear - self.rear_axle * tangent
        # Las ruedas de adelante, giradas lo que la curva pide: atan(entre ejes / radio)
        wheelbase = self.front_axle - self.rear_axle
        self.steer = math.atan(wheelbase * route.curvature(distance + self.front_axle))
        right = normalize(np.cross(tangent, OUT))
        up = np.cross(right, tangent)
        here = np.array([tangent, right, up]).T
        right0 = normalize(np.cross(self.forward, OUT))
        there = np.array([self.forward, right0, OUT]).T
        move[:3, :3] = here @ there.T
        ground = np.array([rest[0], rest[1], 0.0])
        move[:3, 3] = point - move[:3, :3] @ ground
        return move


class Route(object):
    """
    Un camino de puntos en metros: dónde se está tras recorrer una distancia por él y hacia
    dónde se mira, suavizado para que el auto no gire de golpe en cada vértice
    """

    def __init__(self, points, smoothing: float = 6.0):
        points = np.asarray(points, dtype=float)
        # Cada medio metro, para que las vueltas se suavicen parejas
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(steps)])
        fine = np.arange(0, s[-1], 0.5)
        dense = np.stack([np.interp(fine, s, points[:, k]) for k in range(3)], axis=1)
        width = max(int(smoothing / 0.5), 1)
        kernel = np.ones(2 * width + 1) / (2 * width + 1)
        padded = np.concatenate([np.repeat(dense[:1], width, 0), dense, np.repeat(dense[-1:], width, 0)])
        smooth = np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(3)], axis=1)
        steps = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(steps)])
        self.points = smooth
        self.length = float(self.s[-1])

    def at(self, distance: float) -> tuple[np.ndarray, np.ndarray]:
        d = float(np.clip(distance, 0, self.length))
        point = np.array([np.interp(d, self.s, self.points[:, k]) for k in range(3)])
        a = np.array([np.interp(max(d - 1.5, 0), self.s, self.points[:, k]) for k in range(3)])
        b = np.array([np.interp(min(d + 1.5, self.length), self.s, self.points[:, k]) for k in range(3)])
        return point, normalize(b - a)

    def point(self, distance: float) -> np.ndarray:
        """Dónde se está tras `distance` metros, en línea recta más allá de sus puntas"""
        if distance < 0:
            p, t = self.at(0)
            return p + distance * t
        if distance > self.length:
            p, t = self.at(self.length)
            return p + (distance - self.length) * t
        return np.array([np.interp(distance, self.s, self.points[:, k]) for k in range(3)])

    def curvature(self, distance: float) -> float:
        """Cuánto dobla el camino ahí, 1 / radio: positivo a la izquierda, negativo a la derecha"""
        _, t0 = self.at(distance - 1.5)
        _, t1 = self.at(distance + 1.5)
        turn = math.atan2(float(np.cross(t0, t1)[2]), float(np.dot(t0, t1)))
        return turn / 3.0


def lights_on(meshes: list[Mesh3D], forward, front=WHITE, rear="#ff1a10", strength: float = 3.0, rear_strength: float = 1.4) -> list[Mesh3D]:
    """
    Los faros y las luces traseras encendidos. El modelo los trae como una sola pieza que brilla
    pero no se ve, para el motor en que se hizo; aquí se separa en la parte de adelante y la de
    atrás, cada una de su color, y se hace visible
    """
    result = []
    center = Group(*meshes).get_center()
    for mesh in meshes:
        if mesh.material.emissive_strength <= 0:
            result.append(mesh)
            continue
        source = mesh.source
        points, faces = source.get_points(), source.faces
        ahead = (points[faces].mean(axis=1) - center) @ forward > 0
        # Calcada sobre la carcasa del faro, que la taparía: un milímetro hacia afuera
        corners = points[faces]
        face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals = np.zeros_like(points)
        for k in range(3):
            np.add.at(normals, faces[:, k], face_normals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        outward = np.sign(((points - center) * normals).sum(axis=1, keepdims=True))
        points = points + 0.0015 * outward * normals
        for keep, color, glow in ((ahead, front, strength), (~ahead, rear, rear_strength)):
            if keep.any():
                result.append(Mesh3D(
                    TriangleMesh(points, faces[keep], uv=source.uv),
                    material=PBRMaterial(color=color, emissive=color, emissive_strength=glow, roughness=0.3),
                    cast_shadows=False,
                ))
    return result


# La calle

def _material_key(material: PBRMaterial) -> tuple:
    """Lo que hace que dos materiales se vean igual, sin contar cuántas veces se repiten sus
    imágenes, que pasa a las coordenadas de cada pieza"""
    return tuple(
        id(value) if isinstance(value, (np.ndarray, Image.Image)) else (value if not isinstance(value, list) else tuple(value))
        for key, value in sorted(vars(material).items())
        if key not in ("uv_scale", "uv_offset")
    )


def merged_static(mobject: Mobject) -> Group:
    """
    Todas las Mesh3D quietas de `mobject` juntas, una por material: cientos de árboles,
    faroles y edificios dibujados como unas veinte mallas, que es lo que cuesta cada cuadro.
    Las veces que se repite la imagen de cada pieza se pasan a sus coordenadas, así piezas con
    la misma imagen repetida distinto comparten material
    """
    groups: dict[tuple, list[Mesh3D]] = {}
    for mesh in mobject.get_family():
        if isinstance(mesh, Mesh3D) and len(mesh.data) > 6:
            key = (_material_key(mesh.material), mesh.casts_shadows, getattr(mesh, "emits_light", True))
            groups.setdefault(key, []).append(mesh)
    result = Group()
    for meshes in groups.values():
        points, uv, rgba, normals = [], [], [], []
        for mesh in meshes:
            data = mesh.data[:-6]
            points.append(data["point"])
            normals.append(data["normal_tip"] - data["point"])
            scale_offset = mesh.uniforms["uv_transform"].ravel()
            uv.append(data["uv"] * scale_offset[:2] + scale_offset[2:4])
            colors = data["rgba"].copy()
            if mesh.material.color is not None:
                # Su material le daba el color y no los de sus puntos, que una malla de
                # triángulos sí mezcla con él: los de una esfera son azules
                colors[:, :3] = 1.0
            rgba.append(colors)
        points, uv, rgba, normals = (np.concatenate(a).astype(np.float64) for a in (points, uv, rgba, normals))
        # Cada triángulo vuelto hacia donde la pieza tenía su normal, que es hacia donde se
        # iluminaba: el orden de sus esquinas no siempre lo dice
        corners = points.reshape(-1, 3, 3)
        facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        backwards = np.einsum("ij,ij->i", facing, normals.reshape(-1, 3, 3).sum(axis=1)) < 0
        order = np.arange(len(points)).reshape(-1, 3)
        order[backwards] = order[backwards][:, ::-1]
        order = order.ravel()
        points, uv, rgba = points[order], uv[order], rgba[order]
        # Los triángulos sueltos de cada pieza, unidos donde comparten punto y coordenadas, para
        # que lo curvo se siga iluminando curvo
        rows = np.round(np.concatenate([points, uv], axis=1), 5)
        unique, inverse = np.unique(rows, axis=0, return_inverse=True)
        first = np.zeros(len(unique), dtype=np.int64)
        first[inverse.ravel()[::-1]] = np.arange(len(rows))[::-1]
        source = TriangleMesh(unique[:, :3], inverse.reshape(-1, 3), uv=unique[:, 3:], colors=rgba[first])
        material = meshes[0].material.copy()
        material.uv_scale, material.uv_offset = (1.0, 1.0), (0.0, 0.0)
        merged = Mesh3D(source, material=material, cast_shadows=meshes[0].casts_shadows)
        merged.emits_light = getattr(meshes[0], "emits_light", True)
        result.add(merged)
    return result

def asphalt_texture(size=1024, seed=0):
    """Una pista de 9 m de ancho y 9 m de largo, que se repite: bordes blancos, línea central
    discontinua (3 m de línea, 6 de espacio)"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(float) / size
    grain = rng.normal(0, 1, (size, size))
    # Granos más grandes también, el asfalto no es ruido de un píxel
    coarse = np.kron(rng.normal(0, 1, (size // 8, size // 8)), np.ones((8, 8)))
    tone = 0.16 + 0.025 * grain + 0.015 * coarse
    color = np.stack([tone, tone, tone * 1.04], axis=-1)
    half = 0.12 / 9
    center = (np.abs(x - 0.5) < half) & (y < 1 / 3)
    edges = (np.abs(x - 0.06) < half) | (np.abs(x - 0.94) < half)
    paint = center | edges
    color[paint] = 0.82 + 0.05 * grain[paint, None]
    return (np.clip(color, 0, 1) * 255).astype(np.uint8)


def pavement_texture(size=512, seed=1):
    """Baldosas de vereda de 1 m, de tonos levemente distintos, con sus juntas"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(float) / size
    tiles = 2
    fx, fy = (x * tiles) % 1, (y * tiles) % 1
    joint = np.minimum.reduce([fx, 1 - fx, fy, 1 - fy]) < 0.015
    shade = rng.uniform(0.9, 1.05, (tiles, tiles))[(y * tiles).astype(int), (x * tiles).astype(int)]
    tone = 0.55 * shade + 0.03 * rng.normal(0, 1, (size, size))
    tone[joint] = 0.32
    return (np.clip(np.stack([tone, tone * 0.98, tone * 0.94], axis=-1), 0, 1) * 255).astype(np.uint8)


def facade_texture(wall, glass="#2a3a4c", size=512, seed=2):
    """Un piso y una ventana de una fachada, para repetir: muro, marco y vidrio que refleja
    un cielo más claro arriba"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(float) / size
    wall = np.asarray(color_to_rgb(wall))
    color = wall[None, None, :] * (0.95 + 0.05 * rng.normal(0, 1, (size, size, 1)))
    window = (np.abs(x - 0.5) < 0.32) & (y > 0.22) & (y < 0.86)
    frame = (np.abs(x - 0.5) < 0.345) & (y > 0.19) & (y < 0.89) & ~window
    sky = np.asarray(color_to_rgb(glass))
    reflection = sky[None, None, :] * (1.5 - y[..., None]) + 0.06
    color[window] = reflection[window]
    mullion = window & (np.abs(x - 0.5) < 0.008)
    color[mullion] = 0.15
    color[frame] = 0.18
    return (np.clip(color, 0, 1) * 255).astype(np.uint8)


def sky_texture(width=2048, height=1024, seed=4, sun_direction=(0.55, 0.35, 0.32),
                zenith=(0.18, 0.36, 0.72), horizon=(0.78, 0.84, 0.90)):
    """
    El cielo de todo alrededor, equirectangular como lo pide Scene.set_environment: azul
    arriba, claro hacia el horizonte, nubes, el sol, y suelo abajo
    """
    rng = np.random.default_rng(seed)
    v = (np.arange(height) + 0.5) / height
    u = (np.arange(width) + 0.5) / width
    theta = v * PI
    phi = (u - 0.5) * TAU
    z = np.cos(theta)[:, None] * np.ones((1, width))
    x = np.sin(theta)[:, None] * np.cos(phi)[None, :]
    y = np.sin(theta)[:, None] * np.sin(phi)[None, :]
    zenith = np.asarray(zenith, dtype=float)
    horizon = np.asarray(horizon, dtype=float)
    ground = np.array([0.24, 0.23, 0.21])
    up = np.clip(z, 0, 1)[..., None] ** 0.45
    image = np.where(z[..., None] >= 0, horizon * (1 - up) + zenith * up, ground)

    # Nubes: ruido de varias escalas, que se repite alrededor
    def octave(cells):
        grid = rng.random((cells // 2 + 1, cells + 1))
        grid[:, -1] = grid[:, 0]
        gy = np.linspace(0, cells // 2, height)
        gx = np.linspace(0, cells, width)
        iy, ix = np.floor(gy).astype(int).clip(0, cells // 2 - 1), np.floor(gx).astype(int).clip(0, cells - 1)
        ty, tx = (gy - iy)[:, None], (gx - ix)[None, :]
        ty, tx = ty * ty * (3 - 2 * ty), tx * tx * (3 - 2 * tx)
        a = grid[iy][:, ix] * (1 - tx) + grid[iy][:, ix + 1] * tx
        b = grid[iy + 1][:, ix] * (1 - tx) + grid[iy + 1][:, ix + 1] * tx
        return a * (1 - ty) + b * ty

    noise = sum(octave(c) / k for c, k in ((8, 1.0), (16, 2.0), (48, 4.0), (128, 8.0))) / 1.875
    band = np.clip((z - 0.03) / 0.2, 0, 1) * np.clip((0.75 - z) / 0.3, 0, 1)
    cloud = np.clip((noise - 0.5) * 3.2, 0, 1) * band
    image = image * (1 - cloud[..., None] * 0.85) + np.array([0.97, 0.96, 0.94]) * cloud[..., None] * 0.85
    d = np.asarray(sun_direction, dtype=float)
    d /= np.linalg.norm(d)
    facing = np.clip(x * d[0] + y * d[1] + z * d[2], 0, 1)
    image = image + np.array([1.0, 0.92, 0.75]) * (facing ** 1200 * 4 + facing ** 12 * 0.25)[..., None]
    return Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))


def flat(width, height, material, **kwargs):
    return Mesh3D(Rectangle(width, height).set_fill(WHITE, 1).set_stroke(width=0), material=material, **kwargs)


def street(start=-340.0, end=50.0, road_width=9.0, walk_width=3.5, seed=5):
    """La calle a lo largo del eje y, de `start` a `end`: pista, veredas, edificios, árboles y
    faroles. Nada de esto proyecta sombra: la del sol se reserva para el auto, que la tiene
    nítida así"""
    rng = np.random.default_rng(seed)
    length = end - start
    middle = (start + end) / 2
    shadowless = dict(cast_shadows=False)
    parts = Group()

    road = flat(road_width, length, PBRMaterial(
        texture=asphalt_texture(), roughness=0.82, uv_scale=(1, length / 9),
    ), **shadowless).move_to([0, middle, 0])
    parts.add(road)

    walk_material = PBRMaterial(texture=pavement_texture(), roughness=0.9, uv_scale=(walk_width, length))
    curb_material = PBRMaterial(color="#a4a29c", roughness=0.85)
    for side in (-1, 1):
        x = side * (road_width / 2 + walk_width / 2)
        parts.add(flat(walk_width, length, walk_material, **shadowless).move_to([x, middle, 0.15]))
        curb = flat(length, 0.15, curb_material, **shadowless)
        curb.rotate(PI / 2, axis=RIGHT).rotate(PI / 2, axis=OUT).move_to([side * road_width / 2, middle, 0.075])
        parts.add(curb)

    # El suelo más allá, hasta el horizonte
    parts.add(flat(1200, 1200, PBRMaterial(color="#56604a", roughness=1.0), **shadowless).move_to([0, middle, -0.02]))

    walls = ["#d8cfc0", "#b9a48c", "#c9c6c0", "#8f7f72", "#e2ddd2", "#a7b0b5"]
    facades = [facade_texture(w, seed=i) for i, w in enumerate(walls)]
    setback = road_width / 2 + walk_width + 1.5
    for side in (-1, 1):
        y = start
        while y < end:
            bay = rng.choice([4.0, 4.5, 5.0])
            bays = int(rng.integers(2, 5))
            floors = int(rng.integers(2, 9))
            width, height = bay * bays, 3.4 * floors
            k = int(rng.integers(len(walls)))
            front = flat(width, height, PBRMaterial(
                texture=facades[k], roughness=0.55, uv_scale=(bays, floors),
            ), **shadowless)
            front.rotate(PI / 2, axis=RIGHT).rotate(-side * PI / 2, axis=OUT)
            front.move_to([side * setback, y + width / 2, height / 2])
            depth = 12.0
            block = Mesh3D(Cube(side_length=1), material=PBRMaterial(color=walls[k], roughness=0.9), **shadowless)
            block.stretch(depth, 0).stretch(width, 1).stretch(height, 2)
            block.move_to([side * (setback + depth / 2 + 0.02), y + width / 2, height / 2])
            roof = Mesh3D(Cube(side_length=1), material=PBRMaterial(color="#5a5652", roughness=0.8), **shadowless)
            roof.stretch(depth + 0.3, 0).stretch(width + 0.3, 1).stretch(0.4, 2)
            roof.move_to([side * (setback + depth / 2), y + width / 2, height + 0.2])
            parts.add(block, front, roof)
            y += width + float(rng.choice([0.0, 0.0, 3.0, 6.0]))

    bark = PBRMaterial(color="#5b4636", roughness=0.95)
    leaves = [PBRMaterial(color=c, roughness=0.9) for c in ("#4f7a3a", "#5d8a3f", "#46703a")]
    steel = PBRMaterial(color="#3c4146", roughness=0.35, metallic=0.9)
    lamp = PBRMaterial(color="#fff6e0", emissive="#fff1d0", emissive_strength=0.6, roughness=0.3)
    for side in (-1, 1):
        x_tree = side * (road_width / 2 + walk_width - 0.9)
        x_pole = side * (road_width / 2 + 0.45)
        for y in np.arange(start + 4, end, 14.0):
            y = y + float(rng.uniform(-1.5, 1.5))
            trunk = Mesh3D(Cylinder(radius=0.14, height=2.8, resolution=(12, 2)), smooth_angle=PI, material=bark, **shadowless)
            parts.add(trunk.move_to([x_tree, y, 1.55]))
            for _ in range(3):
                r = float(rng.uniform(1.0, 1.5))
                crown = Mesh3D(Sphere(radius=r, resolution=(32, 16)), smooth_angle=PI,
                               material=leaves[int(rng.integers(3))], **shadowless)
                crown.move_to([x_tree + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.6, 0.6), 3.4 + rng.uniform(0, 1.0)])
                parts.add(crown)
        for y in np.arange(start + 10, end, 28.0):
            pole = Mesh3D(Cylinder(radius=0.08, height=7.0, resolution=(16, 2)), smooth_angle=PI, material=steel, **shadowless)
            arm = Mesh3D(Cylinder(radius=0.05, height=1.6, axis=RIGHT, resolution=(12, 2)), smooth_angle=PI, material=steel, **shadowless)
            head = Mesh3D(Cube(side_length=1), material=lamp, **shadowless)
            head.stretch(0.7, 0).stretch(0.3, 1).stretch(0.12, 2)
            head.emits_light = False
            parts.add(
                pole.move_to([x_pole, y, 3.65]),
                arm.move_to([x_pole - side * 0.75, y, 7.1]),
                head.move_to([x_pole - side * 1.45, y, 7.05]),
            )
    return merged_static(parts)


def sky_dome(image, radius=700.0, center=ORIGIN, brightness=1.0):
    """El cielo como una esfera enorme que solo brilla con la imagen, sin que la luz la toque"""
    dome = Mesh3D(
        Sphere(radius=radius, resolution=(64, 32)),
        material=PBRMaterial(color=BLACK, roughness=1.0, emissive=WHITE, emissive_strength=brightness, emissive_map=image),
        smooth_angle=PI, cast_shadows=False,
    )
    dome.emits_light = False
    return dome.move_to(center)


# La línea de tiempo hacia atrás

def blend_mobject(mob: Mobject, a: Mobject, b: Mobject, alpha: float) -> None:
    """
    `mob` entre sus copias `a` y `b` de dos cuadros seguidos. Solo si las tres tienen la misma
    forma, punto por punto; si no (algo que apareció o cambió de estructura), se queda como `a`
    """
    fam, fam_a, fam_b = mob.get_family(), a.get_family(), b.get_family()
    if not (len(fam) == len(fam_a) == len(fam_b)):
        return
    for sm, sa, sb in zip(fam, fam_a, fam_b):
        if not (
            type(sa) is type(sm) and type(sb) is type(sm)
            and len(sm.data) == len(sa.data) == len(sb.data)
            and sa.data.dtype == sb.data.dtype
            and sa.uniforms.keys() == sb.uniforms.keys()
        ):
            return
    def same(xa, xb, tag: str) -> bool:
        # Las copias de un instante comparten lo que no cambió con las del anterior, ver
        # SceneState._copy_sharing_data, o al menos vienen de la misma versión. Así la ciudad,
        # millones de vértices que no se mueven, no se recorre en cada cuadro
        if xa is xb:
            return True
        ta, tb = getattr(sa, tag, None), getattr(sb, tag, None)
        return ta is not None and ta == tb

    for sm, sa, sb in zip(fam, fam_a, fam_b):
        # `mob` ya está como `a`, ver rewind: solo se mezcla lo que cambió de `a` a `b`
        if not same(sa.data, sb.data, "_state_data_ver"):
            alt = {key: keep_larger for key in sm.structural_data_keys} or None
            sm.data.interpolate(sa.data, sb.data, alpha, alt)
            if not sm.skip_box_interpolation:
                sm.bounding_box[:] = interpolate(sa.bounding_box, sb.bounding_box, alpha)
        if not same(sa.uniforms, sb.uniforms, "_state_unif_ver"):
            sm.uniforms.interpolate(sa.uniforms, sb.uniforms, alpha)


def rewind(
    scene: Scene,
    target_time: float,
    mobjects_to_update: list[Mobject] | None = None,
    run_time: float = 2.0,
    rate_func=smooth,
    keep_there: bool = True,
    show_bar: bool = False,
) -> None:
    """
    Anima `scene` hacia `target_time` usando los snapshots de `scene.timeline` (para que guarde
    el pasado también con `-w`, pon `self.timeline.force_enabled = True` al inicio de `construct`).
    Si `keep_there` es True, ese instante pasa a ser el nuevo presente para los `self.play` que sigan.
    Los de `mobjects_to_update` corren sus updaters en cada cuadro del rewind, con el dt del cuadro
    (siempre positivo, aunque el tiempo de la escena vaya hacia atrás), sobre la escena tal como
    está en ese instante: una línea que traza por dónde pasa la rueda, por ejemplo. El timeline
    no los toca, ni los vuelve a como eran en el pasado.
    """
    tl = scene.timeline
    if not tl.snapshots:
        log.warning("rewind: no hay snapshots en timeline (activa self.timeline.force_enabled = True)")
        return
    t_start = tl.time if tl.browsing else tl.duration
    to_update = list(mobjects_to_update or [])
    update_ids = set(map(id, to_update))

    # Lo agregado mientras se estaba en el pasado, un punto pintado en la calle por ejemplo,
    # que ningún snapshot conoce: mostrar un instante pone en la escena lo que había entonces,
    # y lo dejaría fuera. Se queda tal como está, adonde sea que se vaya en el tiempo
    known = set()
    for snap in tl.snapshots:
        known.update(map(id, snap.state.mobjects_to_copies))
    if getattr(tl, "live_state", None) is not None:
        known.update(map(id, tl.live_state.mobjects_to_copies))
    extras = [m for m in scene.mobjects if id(m) not in known or id(m) in update_ids]

    def without_updated() -> None:
        # Fuera de la escena mientras el timeline recorre instantes, que si no correría sus
        # updaters (la línea trazaría todo el recorrido) o los pondría como eran entonces
        if update_ids:
            scene.mobjects = [m for m in scene.mobjects if id(m) not in update_ids]

    def keep_extras() -> None:
        present = set(map(id, scene.mobjects))
        missing = [m for m in extras if id(m) not in present]
        if missing:
            scene.mobjects = list(scene.mobjects) + missing

    scene.pre_play()
    scene.file_writer.begin_chapter([])

    cars = [m for m in scene.mobjects if isinstance(m, Car)]
    prev_dist = {id(c): c.distance for c in cars}

    orig_draw = tl._draw
    tl._draw = lambda: None
    tl.playing = True
    try:
        raw_times = (
            [run_time] if scene.skip_animations
            else (np.arange(0, run_time, 1 / scene.camera.fps) + 1 / scene.camera.fps)
        )
        t_min = tl.snapshots[0].time
        t_max = tl.duration
        # Cada cuadro del rewind cae casi siempre entre dos cuadros grabados: se mezclan los dos.
        # Tomando solo el anterior, el auto avanzaría 0, 1 o 2 cuadros grabados por cuadro según
        # la velocidad del rewind, a tirones y con cuadros repetidos donde va más lento que 1×
        def loc_time(loc) -> float:
            return float(tl.snapshots[loc[0]].frame_time(loc[1]))

        locs = []
        blends = []
        for el in raw_times:
            t = float(np.clip(interpolate(t_start, target_time, rate_func(el / run_time)), t_min, t_max))
            loc = tl._locate(t)
            nxt = tl._neighbour(*loc, 1)
            alpha = 0.0
            if nxt is not None:
                ta, tb = loc_time(loc), loc_time(nxt)
                alpha = float(np.clip((t - ta) / (tb - ta), 0.0, 1.0)) if tb > ta else 0.0
            locs.append(loc)
            blends.append((nxt, alpha) if alpha > 1e-6 else (None, 0.0))
        # Recorrer los instantes una sola vez hacia adelante evita re-simular desde el snapshot en cada cuadro.
        # Solo se guardan los mobjects que realmente cambian (cámara, trackers y distancia/giro del auto),
        # dejando intacta la ciudad estática para no recorrer cientos de mallas por cuadro.
        s0_copies = tl.snapshots[0].state.mobjects_to_copies
        sl_copies = tl._last_state().mobjects_to_copies
        state_cls = type(tl.snapshots[0].state)
        cars_set = set(map(id, cars))
        animated_ids = set()

        def collect_animated(anim):
            mob = getattr(anim, "mobject", None)
            if mob is not None:
                for sm in mob.get_family():
                    animated_ids.add(id(sm))
            for sub in getattr(anim, "animations", []):
                collect_animated(sub)

        for snap in tl.snapshots:
            if snap.play is not None:
                for a in snap.play.animations:
                    collect_animated(a)

        has_events = any(snap.kind == "event" for snap in tl.snapshots)
        static_ids = {
            id(m) for m in scene.mobjects
            if (
                id(m) not in cars_set
                and not any(id(sm) in animated_ids or sm.has_updaters() for sm in m.get_family())
                and m in s0_copies
                and (not has_events or s0_copies.get(m) is sl_copies.get(m))
                and state_cls.unchanged(m, sl_copies.get(m, s0_copies[m]))
            )
        }

        frames_by_loc = {}
        prev_dyn = {}
        if not tl.browsing:
            tl._enter()
        cached_before = set(tl._cache.keys())
        orig_get_state = scene.get_state
        stride = max(1, int(round(tl._fps() * 0.25)))
        needed_by_chunk: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for loc in sorted(set(locs) | {nxt for nxt, _ in blends if nxt is not None}):
            chunk_key = (loc[0], loc[1] // stride)
            needed_by_chunk.setdefault(chunk_key, []).append(loc)

        def ensure_loc(target_loc: tuple[int, int]) -> None:
            if target_loc in frames_by_loc:
                return
            chunk_key = (target_loc[0], target_loc[1] // stride)
            batch = needed_by_chunk.pop(chunk_key, [target_loc])
            scene.get_state = lambda *a, **kw: tl.snapshots[0].state
            for car in cars:
                car._skip_mesh_transforms = True
            without_updated()
            try:
                for loc in batch:
                    if loc in frames_by_loc:
                        continue
                    tl._show(*loc)
                    without_updated()
                    mobs = list(scene.mobjects)
                    dyn = []
                    for m in mobs:
                        mid = id(m)
                        if mid in static_ids or mid in cars_set:
                            continue
                        prev_mc = prev_dyn.get(mid)
                        if prev_mc is not None and state_cls.unchanged(m, prev_mc):
                            mc = prev_mc
                        else:
                            mc = (state_cls._copy_sharing_data(m, prev_mc) if prev_mc is not None else None) or m.copy()
                            state_cls._tag_copy(m, mc)
                            prev_dyn[mid] = mc
                        dyn.append((m, mc))
                    car_vals = [(c, c.distance, getattr(c, "rolled", 0.0)) for c in cars]
                    frames_by_loc[loc] = (scene.time, scene.num_plays, mobs, dyn, car_vals)
            finally:
                scene.get_state = orig_get_state
                for k_cache in list(tl._cache.keys()):
                    if k_cache not in cached_before:
                        del tl._cache[k_cache]
                for car in cars:
                    car._skip_mesh_transforms = False

        wall_start = time.time()
        prog = scene.get_time_progression(run_time, desc=f"{scene.num_plays} Rewind")
        last_elapsed = 0.0
        for idx, (elapsed, loc) in enumerate(zip(prog, locs)):
            if idx == len(locs) - 1 and keep_there:
                without_updated()
                tl._show(*loc)
            else:
                ensure_loc(loc)
                nxt, alpha = blends[idx]
                if nxt is not None:
                    ensure_loc(nxt)
                t_val, n_plays, mobs, dyn, car_vals = frames_by_loc[loc]
                scene.time = t_val
                scene.num_plays = n_plays
                scene.mobjects = list(mobs)
                for m, m_copy in dyn:
                    state_cls.restore_mobject(m, m_copy)
                for c, d_val, r_val in car_vals:
                    c.distance = d_val
                    c.rolled = r_val
                if nxt is not None:
                    t_b, _, _, dyn_b, car_vals_b = frames_by_loc[nxt]
                    copies_b = {id(m): mc for m, mc in dyn_b}
                    for m, m_copy in dyn:
                        b_copy = copies_b.get(id(m))
                        # La misma copia en los dos: no cambió entre ellos (la ciudad, casi toda)
                        if b_copy is not None and b_copy is not m_copy:
                            blend_mobject(m, m_copy, b_copy, alpha)
                    scene.time = interpolate(t_val, t_b, alpha)
                    for (c, d_a, r_a), (_, d_b, r_b) in zip(car_vals, car_vals_b):
                        if d_a is not None and d_b is not None:
                            c.distance = interpolate(d_a, d_b, alpha)
                        c.rolled = interpolate(r_a, r_b, alpha)
            keep_extras()
            for car in cars:
                if car.distance is not None and getattr(car, "_rest", None) is not None:
                    car._move = car.pose(car.distance, car._rest)
                    # El ancla también, que es lo que sigue la cámara: si no, se queda donde la
                    # dejó el último instante recorrido arriba, y el próximo play o rewind que
                    # avance desde aquí arrastra la cámara hacia allá
                    car.anchor.move_to(car._move[:3, :3] @ car._rest + car._move[:3, 3])
                    car._apply_transforms(car._move, car._rest)
                    prev = prev_dist.get(id(car))
                    car._step = 0.0 if prev is None else car.distance - prev
                    prev_dist[id(car)] = car.distance
            # Después de poner el auto, que lo que se actualiza suele leer dónde está
            dt = max(float(elapsed) - last_elapsed, 0.0)
            last_elapsed = float(elapsed)
            for mob in to_update:
                mob.update(dt, frame_rate=scene.camera.fps)
            if show_bar:
                tl._show_overlay()
            tl._notify()
            scene.virtual_animation_start_time = scene.time
            scene.real_animation_start_time = time.time()
            scene.draw_frame(force_draw=True)
            scene.emit_frame()
            if scene.window and not scene.skip_animations:
                wait = elapsed - (time.time() - wall_start)
                if wait > 0.002:
                    with scene.performance.measure("pause"):
                        time.sleep(wait)
        if locs and not keep_there:
            # Puesto de verdad en ese instante, no solo con las copias de arriba: las animaciones
            # (el Succession de la cámara, por ejemplo) quedaron en el último instante recorrido,
            # y un rewind que avance desde aquí seguiría desde ese, con la cámara en otra etapa
            without_updated()
            tl._show(*locs[-1])
            keep_extras()
    finally:
        tl.playing = False
        tl._draw = orig_draw
        if not show_bar:
            tl._hide_overlay()

    for car in cars:
        car._step = 0.0

    if keep_there and tl.browsing:
        writing = scene.file_writer.write_to_movie
        scene.file_writer.write_to_movie = False
        try:
            tl.erase_future()
        finally:
            scene.file_writer.write_to_movie = writing
    keep_extras()

    scene.post_play()


def erase_future(scene: Scene) -> None:
    """
    El instante del pasado en que está `scene`, ver rewind, pasa a ser el presente: lo que
    venía después se olvida y los `self.play` que sigan parten de aquí. Lo agregado mientras
    se estaba en el pasado, que ningún snapshot conoce, se queda en la escena.
    """
    tl = scene.timeline
    if not tl.browsing:
        return
    mobjects = list(scene.mobjects)
    # El video que se escribe ya tiene ese futuro, y erase_future no lo toca si lo sabe: aquí
    # sí se quiere, el video sigue desde lo que se ve
    writing = scene.file_writer.write_to_movie
    scene.file_writer.write_to_movie = False
    try:
        tl.erase_future()
    finally:
        scene.file_writer.write_to_movie = writing
    present = set(map(id, scene.mobjects))
    missing = [m for m in mobjects if id(m) not in present]
    if missing:
        scene.mobjects = list(scene.mobjects) + missing


def pause(scene: Scene, run_time: float = 1.0, update: bool = False) -> None:
    """
    Mantiene la escena durante `run_time` segundos sin salir del pasado de `timeline` (para no
    borrar lo que se haya agregado ahí). Con `update=False` congela todo salvo eventos de ventana.
    """
    if run_time <= 0:
        return
    scene.pre_play()
    scene.file_writer.begin_chapter([])

    if not update:
        for m in scene.mobjects:
            if isinstance(m, Car):
                m._step = 0.0

    wall_start = time.time()
    last_t = 0.0
    prog = scene.get_time_progression(run_time, desc=f"{scene.num_plays} Pause")
    for idx, elapsed in enumerate(prog):
        scene.check_hot_reload()
        if scene.should_end_playing:
            scene.should_end_playing = False
            break
        dt = elapsed - last_t
        last_t = elapsed
        if update:
            if not scene.timeline.browsing:
                scene.increment_time(dt)
                scene.update_mobjects(dt)
                scene.timeline.note_frame(dt)
            else:
                scene.update_mobjects(dt)
            need_draw = True
        else:
            if scene.window is not None:
                scene.window.poll_events()
                if scene.is_window_closing():
                    raise EndScene()
            need_draw = idx == 0 or (scene.window is not None and scene.window.has_undrawn_event())

        if need_draw:
            scene.virtual_animation_start_time = scene.time
            scene.real_animation_start_time = time.time()
            scene.draw_frame(force_draw=True)
        scene.emit_frame()
        if scene.window and not scene.skip_animations:
            wait = elapsed - (time.time() - wall_start)
            if wait > 0.002:
                with scene.performance.measure("pause"):
                    time.sleep(wait)

    scene.post_play()


def ease_out_back(t: float, s: float = 1.70158) -> float:
    """Función de easing que rebota un poco al final, para que la cámara se acerque al auto
    suavemente y luego se quede ahí"""
    t -= 1
    return t * t * ((s + 1) * t + s) + 1


def play_without_advancing(
    scene: Scene,
    *args,
    mobjects_to_update: list[Mobject] | None = None,
    run_time: float | None = None,
    rate_func=None,
    lag_ratio: float | None = None,
    update: bool = False,
) -> None:
    """
    Como `scene.play`, pero no avanza el tiempo de la escena ni de `timeline`. Con `update=False`
    congela todo salvo eventos de ventana y actualiza solo los mobjects de `mobjects_to_update`.
    """
    from manimlib.animation.animation import prepare_animation

    if args and (args[0] is None or isinstance(args[0], (list, tuple, set))):
        first, proto_animations = args[0], args[1:]
        if mobjects_to_update is None:
            mobjects_to_update = list(first) if first is not None else None
    else:
        proto_animations = args

    if not proto_animations:
        return

    animations = [prepare_animation(a) for a in proto_animations]
    for anim in animations:
        anim.update_rate_info(run_time, rate_func, lag_ratio)

    upd_set = {id(m) for m in (mobjects_to_update or ())}
    if not update:
        for m in scene.mobjects:
            if isinstance(m, Car) and id(m) not in upd_set:
                m._step = 0.0

    scene.pre_play()
    scene.file_writer.begin_chapter(animations)
    scene.begin_animations(animations)

    wall_start = time.time()
    last_t = 0.0
    prog = scene.get_animation_time_progression(animations)
    for elapsed in prog:
        scene.check_hot_reload()
        if scene.should_end_playing:
            scene.should_end_playing = False
            break
        dt = elapsed - last_t
        last_t = elapsed
        for animation in animations:
            animation.update_reference_mobjects(dt, frame_rate=scene.camera.fps)
            alpha = float(np.clip(elapsed / animation.run_time, 0.0, 1.0)) if animation.run_time > 0 else 1.0
            animation.interpolate(alpha)
        if update:
            scene.update_mobjects(dt)
        elif mobjects_to_update:
            for mob in mobjects_to_update:
                mob.update(dt, frame_rate=scene.camera.fps)
        if scene.window is not None:
            scene.window.poll_events()
            if scene.is_window_closing():
                raise EndScene()
        scene.virtual_animation_start_time = scene.time
        scene.real_animation_start_time = time.time()
        scene.draw_frame(force_draw=True)
        scene.emit_frame()
        if scene.window and not scene.skip_animations:
            wait = elapsed - (time.time() - wall_start)
            if wait > 0.002:
                with scene.performance.measure("pause"):
                    time.sleep(wait)

    for animation in animations:
        animation.finish()
        animation.clean_up_from_scene(scene)
    if update:
        scene.update_mobjects(0)
    elif mobjects_to_update:
        for mob in mobjects_to_update:
            mob.update(0, frame_rate=scene.camera.fps)

    scene.post_play()


# La escena

class StreetDrive(ThreeDScene):
    """
    El auto detenido, la cámara a su alrededor; arranca, la cámara lo sigue de lado con las
    ruedas rodando; frena, y la cámara termina detrás.
    """
    samples = 4
    default_camera_config = {"fps": 60}

    def construct(self):
        sun = np.array([0.55, 0.35, 0.32])
        sky = sky_texture(sun_direction=sun)
        self.set_environment(sky, intensity=0.9)
        self.add(sky_dome(sky, center=[0, -140, 0]), street())
        self.add(DirectionalLight(direction=-sun, color="#fff1dc", intensity=2.6))
        self.add(AmbientLight(intensity=0.06))

        # En su carril: mirando hacia -y, el de la derecha es el de -x
        car = Car().shift(2.25 * LEFT)
        self.add(car)
        self.camera.add_vfx(RotationalBlur(car))

        # La cámara sigue al auto con follow, un poco rezagada, así que al acelerar el auto se le
        # adelanta y al frenar ella lo alcanza. Desde dónde lo mira, con ángulos y distancia que
        # se animan: un updater aparte, porque frame.animate suspendería el de follow
        theta = ValueTracker(-35)
        phi = ValueTracker(76)
        height = ValueTracker(5.2)
        lift = 0.45 * OUT

        def aim(frame):
            frame.set_euler_angles(theta.get_value(), phi.get_value(), 0, units=DEG)
            frame.set_height(height.get_value())
        self.frame.add_updater(aim)
        self.frame.move_to(car.anchor.get_center() + lift)
        self.frame.follow(car.anchor, lag=0.1, offset=lift)

        distance = ValueTracker(0)
        car.add_updater(lambda c: c.drive_to(distance.get_value()))
        self.add(theta, phi, height, distance)

        self.play(theta.animate.set_value(35), run_time=4, rate_func=smooth)
        self.play(
            distance.animate.set_value(70),
            theta.animate.set_value(95),
            phi.animate.set_value(82),
            height.animate.set_value(6.5),
            run_time=8, rate_func=rush_into,
        )
        self.play(
            distance.animate.set_value(110),
            theta.animate.set_value(160),
            phi.animate.set_value(74),
            height.animate.set_value(5.5),
            run_time=5, rate_func=rush_from,
        )
        self.wait()


# En una ciudad procedural

class CiudadProcedural(ThreeDScene):
    """
    El auto por una ciudad hecha aquí mismo, ver ciudad.py: cuadras de edificios de muchos
    estilos, calles con árboles, plazas, sombras del sol de la tarde y el aire a lo lejos.

        manimgl lamborghini.py CiudadProcedural -w
    """
    samples = 4
    default_camera_config = {"fps": 60}
    default_file_writer_config = {"crf": 24}
    blocks = 5
    seed = 7
    sky_color = "#b2e4ff"

    def construct(self):
        self.timeline.force_enabled = True
        car, route = self.build_world()
        self.add_sound("Suspicious Stench - Crucifix.mp3", gain=-15)
        self.add_sound("narracion.wav")

        # La cámara sigue al auto; sus ángulos, relativos a hacia dónde va
        # Por el lado de la calle, que por el otro están los árboles de la vereda
        theta = ValueTracker(50)
        phi = ValueTracker(78)
        height = ValueTracker(6.0)
        lift = 0.5 * OUT

        def aim(frame):
            _, tangent = route.at(car.distance)
            heading = np.degrees(np.arctan2(tangent[1], tangent[0])) + 90
            frame.set_euler_angles(theta.get_value() + heading, phi.get_value(), 0, units=DEG)
            frame.set_height(height.get_value())
        self.frame.add_updater(aim)
        self.frame.move_to(car.anchor.get_center() + lift)
        self.frame.follow(car.anchor, lag=0.1, offset=lift)

        distance = ValueTracker(0)
        car.add_updater(lambda c: c.drive_to(distance.get_value()))
        self.add(theta, phi, height, distance)

        def camera(run_time, th, ph, h):
            return AnimationGroup(
                theta.animate.set_value(th), phi.animate.set_value(ph), height.animate.set_value(h),
                run_time=run_time, rate_func=smooth,
            )

        self.play(
            # Hasta unos 80 km/h, que es una ciudad
            distance.animate.set_value(route.length - 15).set_anim_args(run_time=40, rate_func=smooth),
            Succession(
                camera(9, 75, 80, 6.5),
                camera(12, 95, 84, 7.5),
                camera(10, 170, 78, 8.0),
                # Detrás y subiendo sobre la calle, mirando la ciudad
                camera(9, 180, 58, 60.0),
            ),
        )
        rewind(self, 12, run_time=5, keep_there=False)
        import ciudad
        def compute_dot_position():
            center, forward_r, up_r, _ = car.spinning()[0]
            outward = normalize(np.cross(up_r, forward_r))
            low, high = car.wheels[0][0][0]._local_box
            contact = center - up_r + ((high[0] - low[0]) / 2 + 0.03) * outward
            return [contact[0], contact[1], 0.014]
        # Pintado sobre el pavimento (misma rugosidad, relieve de asfalto, sombra del auto y reflejo en el neumático)
        asph = ciudad.Textures().get("asfalto", ciudad.asphalt)
        paint_mat = PBRMaterial(
            color=YELLOW, roughness=0.55,
            normal_map=asph["normal"], normal_strength=0.6, uv_scale=(0.03, 0.03),
        )
        dot_vmob = Dot(ORIGIN, radius=0.11).set_fill(WHITE, 1).set_stroke(width=0)
        dot = Mesh3D(
            dot_vmob,
            material=paint_mat, cast_shadows=False,
        ).move_to(compute_dot_position())
        dot.emits_light = False
        pause(self)
        play_without_advancing(self, dot.animate_source(lambda m: GrowFromCenter(m, rate_func=ease_out_back)), run_time=1)
        pause(self)
        line_vmob = VMobject()
        line_vmob.start_new_path(dot.get_center())
        # Un vértice por cuadro deja tramos diminutos donde el auto va lento, y cualquier temblor
        # de la rueda hacia el costado los tuerce: la franja de la línea sigue esa dirección y se
        # angosta o se ensancha. Se fija un vértice solo cada `min_step` de recorrido; el último
        # sigue a la rueda hasta que se aleja lo suficiente
        min_step = 0.1
        def updater(l: VMobject):
            p = np.array(compute_dot_position(), dtype=float)
            anchors = l.get_points()[0::2]
            committed = anchors[:-1] if len(anchors) > 1 else anchors
            if np.linalg.norm(anchors[-1] - committed[-1]) >= min_step:
                committed = anchors
            l.set_points_as_corners([*committed, p])
        line_vmob.add_updater(updater)
        line = Mesh3D(
            line_vmob,
            material=paint_mat, cast_shadows=False,
        )
        line.emits_light = False
        dot2_vmob = Dot(compute_dot_position(), radius=0.11).set_fill(WHITE, 1).set_stroke(width=0)
        dot2_vmob.add_updater(lambda m: m.move_to(compute_dot_position()))
        dot2 = Mesh3D(
            dot2_vmob,
            material=paint_mat, cast_shadows=False,
        )
        dot2.emits_light = False
        self.add(line, dot2)
        rewind(self, 12.5, mobjects_to_update=[line, dot2], run_time=0.5, keep_there=False)
        # Mesh3D se queda con una copia de su source: dot_vmob, dot2_vmob y line_vmob no se
        # mueven ni se actualizan, así que se mide en los meshes (dot2 y line siguieron a la rueda)
        p0 = dot.get_center() * [1, 1, 0]
        p1 = dot2.get_center() * [1, 1, 0]
        length = line.source.get_arc_length()
        middle = (p0 + p1) / 2
        # A lo largo del tramo, hacia la derecha de la pantalla, para que Δs se lea al derecho;
        # y del lado de la cámara, que en el suelo visto desde arriba es girar eso 90° a la derecha
        along = normalize(p1 - p0)
        screen_right = self.frame.get_orientation().apply(RIGHT)
        if np.dot(along, screen_right) < 0:
            along = -along
        toward_camera = np.array([along[1], -along[0], 0.0])
        angle = math.atan2(along[1], along[0])
        paint_z = dot.get_z()
        # Una llave de Typst que se estira, no un "}" escalado, que con 7 metros de largo
        # quedaría de 3 de ancho. La punta hacia abajo (DOWN) queda, girada, hacia la cámara
        # La llave como un solo trazo, que ShowCreation dibuja de una punta a la otra parejo,
        # cuadro a cuadro. La de Typst son once piezas rellenas encimadas, y Write las va
        # mostrando de a una: el dibujo avanzaba a saltos, punteado mientras tanto
        brace_thickness = 0.3   # de la línea a la punta, en metros
        brace_line = 0.06       # el grosor de la pintura
        half, h = length / 2, brace_thickness
        r = min(0.45, length / 8)  # lo que ocupan a lo largo las curvas de las puntas y del pico
        def p(x, y):
            return np.array([x, y, 0.0])

        # ShowCreation le da el mismo tiempo a cada curva, larga o corta: las rectas, partidas
        # en tramos del largo de una de las curvas, para que el trazo avance a velocidad pareja
        curve_length = 0.8 * (r + h / 2)

        def straight_to(x0, x1, y):
            n = max(1, int(np.ceil(abs(x1 - x0) / curve_length)))
            for x in np.linspace(x0, x1, n + 1)[1:]:
                brace_vmob.add_line_to(p(x, y))

        brace_vmob = VMobject()
        brace_vmob.start_new_path(p(-half, 0))
        brace_vmob.add_cubic_bezier_curve_to(p(-half, -0.275 * h), p(-half + 0.45 * r, -h / 2), p(-half + r, -h / 2))
        straight_to(-half + r, -r, -h / 2)
        brace_vmob.add_cubic_bezier_curve_to(p(-0.45 * r, -h / 2), p(0, -0.775 * h), p(0, -h))
        brace_vmob.add_cubic_bezier_curve_to(p(0, -0.775 * h), p(0.45 * r, -h / 2), p(r, -h / 2))
        straight_to(r, half - r, -h / 2)
        brace_vmob.add_cubic_bezier_curve_to(p(half - 0.45 * r, -h / 2), p(half, -0.275 * h), p(half, 0))
        brace_vmob.set_fill(opacity=0)
        brace_vmob.set_stroke(WHITE, width=brace_line / STROKE_WIDTH_CONVERSION, opacity=1)
        brace_vmob.rotate(angle)
        brace_buff = 0.25
        brace_vmob.move_to(middle + (brace_buff + brace_thickness / 2) * toward_camera)
        brace_vmob.set_z(paint_z)
        white_paint_mat = PBRMaterial(
            color=WHITE, roughness=0.55,
            normal_map=asph["normal"], normal_strength=0.6, uv_scale=(0.03, 0.03),
        )
        brace = Mesh3D(
            brace_vmob,
            material=white_paint_mat, cast_shadows=False,
        )
        brace.emits_light = False
        delta_s_vmob = Typst("Delta s")
        delta_s_vmob.set_height(dot_vmob.get_height() * 3)
        # Su alto antes de girarlo, que girado el bbox ya no lo es
        text_height = delta_s_vmob.get_height()
        delta_s_vmob.rotate(angle)
        delta_s_vmob.move_to(
            middle + (brace_buff + brace_thickness + 0.2 + text_height / 2) * toward_camera
        )
        delta_s_vmob.set_z(paint_z)
        delta_s = Mesh3D(
            delta_s_vmob,
            material=white_paint_mat, cast_shadows=False,
        )
        delta_s.emits_light = False
        play_without_advancing(self, brace.animate_source(lambda m: ShowCreation(m, run_time=2)))
        # De a una letra, Δ y luego s. Con FadeIn(m, lag_ratio=...) el retardo se reparte también
        # con el Typst que las contiene, que no tiene puntos: medio segundo sin que pase nada
        play_without_advancing(
            self,
            delta_s.animate_source(lambda m: LaggedStart(*(FadeIn(part) for part in m), lag_ratio=0.4, run_time=2)),
            run_time=2,
        )
        pause(self)

        # Desde aquí, el presente: lo que pasaba después de este instante se olvida
        erase_future(self)
        # La línea y el segundo punto ya no siguen a la rueda: el auto se queda donde está
        for mesh in (line, dot2):
            mesh.source.clear_updaters()
        self.add(*(m for m in (dot, line, dot2, brace, delta_s) if m not in self.mobjects))

        # La cámara, de donde está a mirar desde arriba el auto y lo dibujado, con el tramo
        # horizontal: lo que estaba a la derecha de la pantalla lo sigue estando, y lo que
        # estaba hacia la cámara queda abajo, la llave bajo la línea y Δs al derecho
        _, tangent = route.at(car.distance)
        heading = np.degrees(np.arctan2(tangent[1], tangent[0])) + 90
        car_dir = normalize(tangent * [1, 1, 0])
        car_side = np.array([-car_dir[1], car_dir[0], 0.0])
        anchor = car.anchor.get_center() * [1, 1, 0]
        points = [
            dot.get_center(), dot2.get_center(),
            *brace.source.get_bounding_box(), *delta_s.source.get_bounding_box(),
            # El auto, unos 4.7 por 2 metros en torno a su ancla
            *(anchor + a * 2.35 * car_dir + b * 1.0 * car_side for a in (-1, 1) for b in (-1, 1)),
        ]
        xs = [np.dot(pt, along) for pt in points]
        ys = [np.dot(pt, toward_camera) for pt in points]
        top_center = (
            (min(xs) + max(xs)) / 2 * along + (min(ys) + max(ys)) / 2 * toward_camera
        ) * [1, 1, 0]
        # Más alto que lo justo: todo en un poco más de la mitad del cuadro
        margin = 1.8
        aspect = self.frame.get_width() / self.frame.get_height()
        top_height = margin * max(max(ys) - min(ys), (max(xs) - min(xs)) / aspect)

        look_from = self.frame.get_center().copy()
        to_top = ValueTracker(0)

        def top_view(frame):
            frame.set_euler_angles(theta.get_value() + heading, phi.get_value(), 0, units=DEG)
            frame.set_height(height.get_value())
            frame.move_to(interpolate(look_from, top_center, to_top.get_value()))
        # Sin el seguimiento al auto (que está quieto) ni el apuntar de antes: uno solo que va
        # llevando el centro de donde estaba al centro de todo lo que se quiere ver
        self.frame.clear_updaters()
        self.frame.add_updater(top_view)
        self.add(to_top)
        # Girando, además, hasta que el tramo quede horizontal: mirando hacia abajo, la derecha
        # de la pantalla es RIGHT girado theta, así que theta termina en el ángulo del tramo.
        # Por el lado más corto desde donde está
        theta_now = theta.get_value()
        theta_top = np.degrees(angle) - heading
        theta_top = theta_now + (theta_top - theta_now + 180) % 360 - 180
        self.play(
            theta.animate.set_value(theta_top),
            phi.animate.set_value(0),
            height.animate.set_value(top_height),
            to_top.animate.set_value(1),
            run_time=3, rate_func=smooth,
        )

        # Lo pintado en la calle, como dibujos vectoriales: los mismos trazos en el mismo
        # lugar, VMobjects y no meshes. Con prueba de profundidad, para que el auto los tape
        dot_v = Dot(dot.get_center(), radius=0.11).set_fill(YELLOW, 1).set_stroke(width=0)
        dot2_v = dot2.source.copy().clear_updaters().set_fill(YELLOW, 1).set_stroke(width=0)
        line_v = line.source.copy().clear_updaters().set_fill(opacity=0).set_stroke(YELLOW, opacity=1)
        brace_v = brace.source.copy().clear_updaters().set_stroke(WHITE, opacity=1)
        delta_s_v = delta_s.source.copy().clear_updaters().set_fill(WHITE, 1)
        vectors = VGroup(line_v, dot_v, dot2_v, brace_v, delta_s_v)
        vectors.apply_depth_test()
        # Apenas sobre la pintura, que se queda entera debajo mientras aparecen y se quita al
        # final, ya tapada. Desvaneciendo una mientras aparecen los otros, a medio camino las
        # dos están a medias y el dibujo casi se pierde
        vectors.shift(0.01 * OUT)

        # La ciudad se va y el fondo pasa del cielo a #0f0f0f; el aire, que teñiría de celeste
        # al auto y a los dibujos, se va con ella. El auto se queda
        sky_rgba = np.array(self.camera.background_rgba, dtype=float)
        dark_rgba = np.array(color_to_rgba("#0f0f0f"), dtype=float)
        haze = next((e for e in self.camera.get_vfx_list() if getattr(e, "name", "") == "Haze"), None)
        haze_density = haze.density if haze is not None else 0.0

        # Las sombras de la ciudad sobre el auto también se van con ella, de a poco: si no, la
        # ciudad sigue haciendo sombra mientras se desvanece y al quitarla el auto se ilumina
        # de golpe. Sin nada debajo, el auto queda sin sombras
        suns = [m for m in self.mobjects if isinstance(m, DirectionalLight)]
        # Y lo que el auto refleja de la escena: la pintura en la calle brilla en sus puertas,
        # y al quitarla, ya tapada por los dibujos, ese brillo se iría de golpe. Le queda
        # reflejar el cielo que lo rodea, que no cambia
        car_meshes = [m for m in car.get_family() if isinstance(m, Mesh3D)]
        # La ciudad se desvanece por la opacidad de sus materiales, un número por mesh, y no
        # con FadeOut, que mezclaría cada cuadro sus millones de vértices y los volvería a
        # mandar a la tarjeta gráfica: 5 cuadros por segundo en vez de los de siempre
        city_meshes = [m for m in self.city.get_family() if isinstance(m, Mesh3D)]

        def to_dark(_, alpha):
            for mesh in city_meshes:
                mesh.fade(1 - alpha, recurse=False)
            for mesh in car_meshes:
                mesh.set_screen_reflections(1 - alpha, recurse=False)
            self.camera.background_rgba[:] = list(interpolate(sky_rgba, dark_rgba, alpha))
            if haze is not None:
                haze.density = haze_density * (1 - alpha)
            for sun in suns:
                sun.set_shadow_strength(1 - alpha)

        self.play(
            FadeIn(vectors),
            UpdateFromAlphaFunc(ValueTracker(0), to_dark),
            run_time=2,
        )
        self.remove(self.city, dot, line, dot2, brace, delta_s)
        if haze is not None:
            self.camera.remove_vfx("Haze")
        self.camera.background_rgba[:] = list(dark_rgba)
        self.wait()

    def build_world(self):
        """La ciudad, el cielo, el sol, el aire y el auto al comienzo de su camino"""
        import sys
        # ciudad.py está junto a este archivo, que manimgl no pone en sys.path
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ciudad
        self.set_shadow_map_size(4096)
        city = ciudad.City(blocks=self.blocks, seed=self.seed)
        for mesh in city:
            if isinstance(mesh, Mesh3D):
                mesh.static_shadow = True
        self.city = city
        # Sol de media tarde, alto, para que entre a las calles; lo que queda en sombra lo
        # ilumina el cielo, azulado
        sun = normalize(np.array([-0.42, -0.5, 0.75]))
        # El cielo, de este color exacto: el fondo del cuadro, que se pinta tal cual, y no una
        # esfera, que pasaría por la luz y el tono de la imagen. El entorno que se refleja y
        # que ilumina es del mismo azul
        self.camera.background_rgba = list(color_to_rgba(self.sky_color))
        sky = sky_texture(sun_direction=sun, zenith=color_to_rgb(self.sky_color), horizon=color_to_rgb(self.sky_color))
        self.set_environment(sky, intensity=1.5)
        # El cielo lejos, más allá de todo lo que el aire empaña
        self.add(city)
        self.add(DirectionalLight(direction=-sun, color="#fff0d8", intensity=3.4))
        self.add(AmbientLight(color="#d2deee", intensity=0.34))
        self.camera.add_vfx(Haze(color=self.sky_color, density=0.0045, falloff=120, reach=30000))
        # Por la calle del medio hacia el este, doblando a la izquierda en el cuarto cruce
        x0, y0, x1, y1 = city.extent
        middle = len(city.streets_y) // 2
        points = city.lane_route(middle, True, x0 + 25, city.streets_x[3], turn=(3, y1 - 30))
        route = Route(points, smoothing=4.0)
        car = Car().set_route(route)
        car.drive_to(0)
        self.add(car)
        # Las ruedas, difuminadas a lo largo de lo que giran mientras el obturador está abierto
        self.camera.add_vfx(RotationalBlur(car))
        return car, route
