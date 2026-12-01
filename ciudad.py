"""
Una ciudad procedural: cuadras de edificios de muchos estilos y alturas, calles con sus
marcas, veredas con árboles y faroles, y una plaza cada tantas cuadras, todo con materiales
físicos (color, relieve y rugosidad) hechos aquí mismo, sin archivos.

    city = City(seed=7)
    self.add(city)
    city.route(...)                      # un camino por sus calles, para un auto

Las texturas se generan una vez y se guardan en ~/.cache/manimgl/ciudad; las mallas se juntan
por material, para que la ciudad entera se dibuje en unas pocas decenas de pasadas.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from manimlib import *

# Cambiar esto rehace todas las texturas guardadas
TEXTURE_VERSION = 6
CACHE = Path.home() / ".cache" / "manimgl" / "ciudad"


# Ruido y texturas

def fractal_noise(size: int, beta: float = 2.0, seed: int = 0, low: int = 1) -> np.ndarray:
    """
    Ruido fractal que se repite en sus bordes, entre 0 y 1: ruido blanco filtrado en
    frecuencia, cada escala con la potencia de 1/f^beta. `low` quita las ondas más largas
    """
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(size, size))
    fy = np.fft.fftfreq(size)[:, None] * size
    fx = np.fft.fftfreq(size)[None, :] * size
    k = np.sqrt(fx * fx + fy * fy)
    k[0, 0] = 1.0
    spectrum = np.fft.fft2(white) / k ** (beta / 2)
    spectrum[k < low] = 0
    n = np.real(np.fft.ifft2(spectrum))
    n -= n.min()
    return n / max(n.max(), 1e-9)


def cells(size: int, count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Celdas de Voronoi que se repiten en sus bordes: la distancia al punto más cercano y al
    segundo, normalizadas, y cuál es el más cercano"""
    rng = np.random.default_rng(seed)
    points = rng.random((count, 2)) * size
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    best = np.full((size, size), np.inf, dtype=np.float32)
    second = np.full((size, size), np.inf, dtype=np.float32)
    owner = np.zeros((size, size), dtype=np.int32)
    for i, (px, py) in enumerate(points):
        dx = np.abs(x - px)
        dy = np.abs(y - py)
        dx = np.minimum(dx, size - dx)
        dy = np.minimum(dy, size - dy)
        d = np.sqrt(dx * dx + dy * dy)
        closer = d < best
        second = np.where(closer, best, np.minimum(second, d))
        owner = np.where(closer, i, owner)
        best = np.where(closer, d, best)
    scale = size / math.sqrt(count)
    return best / scale, second / scale, owner


def _u8(a: np.ndarray) -> np.ndarray:
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def _mr(rough: np.ndarray, metal: np.ndarray | float = 0.0) -> np.ndarray:
    """Un mapa de rugosidad y metal como lo lee PBRMaterial: verde rugoso, azul metal"""
    rough = np.asarray(rough, dtype=np.float32)
    metal = np.broadcast_to(np.asarray(metal, dtype=np.float32), rough.shape)
    return _u8(np.stack([np.zeros_like(rough), rough, metal], axis=-1))


class Textures(object):
    """
    Cada textura de la ciudad como archivos PNG: su color, su relieve como mapa de normales y
    su rugosidad y metal, hechos la primera vez y leídos de disco después
    """

    def __init__(self):
        CACHE.mkdir(parents=True, exist_ok=True)

    def get(self, name: str, maker, *args) -> dict[str, str]:
        key = hashlib.sha1(repr((name, args, TEXTURE_VERSION)).encode()).hexdigest()[:10]
        paths = {kind: CACHE / f"{name}_{key}_{kind}.png" for kind in ("color", "normal", "mr")}
        if not all(p.is_file() for p in paths.values()):
            color, height, mr, strength = maker(*args)
            Image.fromarray(color).save(paths["color"])
            Image.fromarray(normal_map(height, strength)).save(paths["normal"])
            Image.fromarray(mr).save(paths["mr"])
        return {kind: str(p) for kind, p in paths.items()}

    def atlas(self, name: str, entries: list[tuple], cols: int, rows: int) -> dict[str, str]:
        """
        Varias texturas en una, `cols` por `rows` casillas, cada entrada (nombre, función,
        argumentos) en la suya, de izquierda a derecha y de arriba abajo: una sola Mesh3D puede
        dibujar entonces lo que necesitaría varias, hojas de doce especies por ejemplo
        """
        key = hashlib.sha1(repr((name, entries, cols, rows, TEXTURE_VERSION)).encode()).hexdigest()[:10]
        paths = {kind: CACHE / f"{name}_{key}_{kind}.png" for kind in ("color", "normal", "mr")}
        if not all(p.is_file() for p in paths.values()):
            sources = [self.get(*entry) for entry in entries]
            for kind in ("color", "normal", "mr"):
                images = [Image.open(src[kind]) for src in sources]
                w, h = images[0].size
                mode = "RGBA" if any(im.mode == "RGBA" for im in images) else "RGB"
                sheet = Image.new(mode, (w * cols, h * rows), (0, 0, 0, 0) if mode == "RGBA" else (0, 0, 0))
                for i, im in enumerate(images):
                    sheet.paste(im.convert(mode).resize((w, h)), ((i % cols) * w, (i // cols) * h))
                sheet.save(paths[kind])
        return {kind: str(p) for kind, p in paths.items()}

    def atlas_material(self, name: str, entries, cols: int, rows: int, normal_strength: float = 1.0, **kwargs) -> PBRMaterial:
        files = self.atlas(name, entries, cols, rows)
        return PBRMaterial(
            texture=files["color"], normal_map=files["normal"], metallic_roughness_map=files["mr"],
            normal_strength=normal_strength, roughness=1.0, metallic=1.0, **kwargs,
        )

    def material(self, name: str, maker, *args, normal_strength: float = 1.0, **kwargs) -> PBRMaterial:
        files = self.get(name, maker, *args)
        return PBRMaterial(
            texture=files["color"], normal_map=files["normal"], metallic_roughness_map=files["mr"],
            normal_strength=normal_strength, roughness=1.0, metallic=1.0, **kwargs,
        )


def normal_map(height: np.ndarray, strength: float) -> np.ndarray:
    """Un mapa de normales de un mapa de alturas que se repite, blanco alto"""
    h = np.asarray(height, dtype=np.float32)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * strength
    dy = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * strength
    n = np.stack([-dx, -dy, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return _u8(n * 0.5 + 0.5)


# Suelos

def asphalt(size=1024, seed=1):
    """Asfalto de unos 8 m: grava, parches más nuevos, grietas, manchas de aceite"""
    rng = np.random.default_rng(seed)
    grain = rng.random((size, size)).astype(np.float32)
    fine = fractal_noise(size, 1.2, seed)
    broad = fractal_noise(size, 3.0, seed + 1)
    patches = fractal_noise(size, 3.4, seed + 2) > 0.62
    # Asfalto gastado: refleja cerca de un 10% de la luz, que en estos valores es unos 0.33
    tone = 0.33 + 0.07 * (fine - 0.5) + 0.08 * (broad - 0.5) + 0.08 * (grain > 0.985) - 0.05 * (grain < 0.03)
    tone = np.where(patches, tone * 0.78, tone)
    # Grietas: los bordes de celdas grandes, finos y no todos
    d1, d2, _ = cells(size, 14, seed + 3)
    crack = (np.abs(d2 - d1) < 0.025) & (fractal_noise(size, 2.5, seed + 4) > 0.55)
    tone = np.where(crack, tone * 0.45, tone)
    oil = fractal_noise(size, 3.5, seed + 5)
    oil = np.clip((oil - 0.72) * 4, 0, 1)
    tone = tone * (1 - 0.35 * oil)
    color = np.stack([tone, tone * 0.99, tone * 1.02], axis=-1)
    height = 0.6 * fine + 0.5 * (grain > 0.9) - 0.8 * crack
    rough = np.clip(0.86 + 0.08 * (fine - 0.5) - 0.35 * oil - 0.08 * patches, 0.3, 1)
    return _u8(color), height, _mr(rough), 2.0


def paint(size=256, seed=2):
    """Pintura de calle gastada: blanca, con huecos donde se fue, recortada por su alfa"""
    wear = fractal_noise(size, 1.6, seed)
    alpha = (wear > 0.28).astype(np.float32)
    tone = 0.86 + 0.06 * (wear - 0.5)
    color = np.stack([tone, tone, tone * 0.97, alpha], axis=-1)
    return _u8(color), wear * 0.4, _mr(np.full((size, size), 0.55)), 1.0


def concrete_slabs(size=512, seed=3, tint=(0.62, 0.61, 0.58), slab=2):
    """Vereda de losas de hormigón, `slab` por lado, cada una de un tono, con sus juntas"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    fx, fy = (x * slab) % 1, (y * slab) % 1
    joint = np.minimum.reduce([fx, 1 - fx, fy, 1 - fy]) < 0.012
    which = (np.floor(y * slab) * slab + np.floor(x * slab)).astype(int)
    shade = rng.uniform(0.9, 1.06, slab * slab)[which % (slab * slab)]
    n1 = fractal_noise(size, 1.5, seed)
    n2 = fractal_noise(size, 3.0, seed + 1)
    tone = shade * (0.92 + 0.12 * (n1 - 0.5)) * (0.94 + 0.12 * n2)
    color = np.asarray(tint)[None, None, :] * tone[..., None]
    color[joint] *= 0.55
    height = 0.3 * n1 - 1.0 * joint
    rough = np.clip(0.8 + 0.1 * (n1 - 0.5), 0, 1)
    return _u8(color), height, _mr(rough), 2.0


def granite(size=256, seed=4):
    """Granito de solera: gris moteado"""
    rng = np.random.default_rng(seed)
    speck = rng.random((size, size))
    n = fractal_noise(size, 1.8, seed)
    tone = 0.55 + 0.12 * (n - 0.5) - 0.25 * (speck > 0.93) + 0.15 * (speck < 0.05)
    color = np.stack([tone, tone * 0.98, tone * 0.96], axis=-1)
    return _u8(color), n * 0.5, _mr(0.6 + 0.2 * n), 1.0


def grass(size=1024, seed=5):
    """Pasto de plaza: verdes de varios tonos, matas más claras y algo de tierra"""
    rng = np.random.default_rng(seed)
    blades = rng.random((size, size))
    blades = np.array(Image.fromarray(_u8(blades)).filter(ImageFilter.GaussianBlur(0.6))) / 255.0
    n1 = fractal_noise(size, 2.2, seed)
    n2 = fractal_noise(size, 3.2, seed + 1)
    dirt = np.clip((fractal_noise(size, 3.0, seed + 2) - 0.74) * 5, 0, 1)
    g = np.stack([0.20 + 0.10 * n1, 0.36 + 0.14 * n2, 0.12 + 0.05 * n1], axis=-1)
    g *= (0.75 + 0.5 * blades)[..., None]
    soil = np.array([0.33, 0.27, 0.19])
    color = g * (1 - dirt[..., None]) + soil * dirt[..., None]
    return _u8(color), blades * 0.8 + n2 * 0.4, _mr(np.full((size, size), 0.92)), 2.5


def pavers(size=1024, seed=6, colors=((0.55, 0.42, 0.33), (0.48, 0.36, 0.29), (0.6, 0.5, 0.4))):
    """Adoquines en espiga de plaza, de tres tonos"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    n = 8
    u, v = x * n * 2, y * n * 2
    # Espiga: ladrillos de 2x1 alternando orientación en diagonal
    bx, by = np.floor(u), np.floor(v)
    phase = ((bx + by) % 4).astype(int)
    horizontal = phase < 2
    lu = np.where(horizontal, (u + (phase % 2)) % 2 / 2, u % 1)
    lv = np.where(horizontal, v % 1, (v + (phase % 2)) % 2 / 2)
    edge = np.minimum.reduce([lu, 1 - lu, lv, 1 - lv])
    brick_id = (np.floor((u + horizontal * (phase % 2)) / np.where(horizontal, 2, 1)) * 131 + np.floor((v + (~horizontal) * (phase % 2)) / np.where(horizontal, 1, 2)) * 71).astype(int)
    palette = np.asarray(colors)[rng.integers(0, len(colors), 4096)]
    base = palette[brick_id % 4096] * rng.uniform(0.85, 1.1, 4096)[brick_id % 4096][..., None]
    grime = fractal_noise(size, 2.0, seed)
    color = base * (0.85 + 0.3 * grime[..., None])
    mortar = edge < 0.06
    color[mortar] = (0.35, 0.33, 0.3)
    height = np.clip(edge * 8, 0, 1) * 0.8 + 0.2 * grime
    return _u8(color), height, _mr(0.75 + 0.15 * grime), 2.0


def gravel(size=512, seed=7):
    rng = np.random.default_rng(seed)
    d1, d2, owner = cells(size, 700, seed)
    stone = np.clip(1 - d1 * 1.6, 0, 1)
    hue = rng.uniform(0.75, 1.1, 700)[owner]
    tone = (0.5 + 0.2 * stone) * hue
    color = np.stack([tone * 0.95, tone * 0.9, tone * 0.8], axis=-1)
    return _u8(color), stone, _mr(np.full((size, size), 0.9)), 3.0


def water(size=512, seed=8):
    """Agua de fuente: oscura y lisa, con ondas en su relieve"""
    n = fractal_noise(size, 2.6, seed)
    color = np.stack([0.06 + 0 * n, 0.12 + 0.03 * n, 0.14 + 0.03 * n], axis=-1)
    return _u8(color), n, _mr(np.full((size, size), 0.04), 0.0), 1.5


# Cortezas

def bark(kind: str, size=512, seed=9):
    """Corteza: surcada (roble), blanca con marcas (abedul), en placas (plátano, pino),
    anillada (palmera)"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    n = fractal_noise(size, 2.0, seed)
    if kind == "surcos":
        stretched = np.array(Image.fromarray(_u8(fractal_noise(size, 1.4, seed + 1))).resize((size // 8, size)).resize((size, size)), dtype=np.float32) / 255
        ridges = np.abs(np.sin((x * 18 + 1.5 * stretched) * np.pi))
        tone = 0.22 + 0.16 * ridges + 0.06 * n
        color = np.stack([tone, tone * 0.86, tone * 0.72], axis=-1)
        height = ridges + 0.3 * n
    elif kind == "abedul":
        marks = np.array(Image.fromarray(_u8(fractal_noise(size, 1.8, seed + 1))).resize((size, size // 10)).resize((size, size)), dtype=np.float32) / 255
        dark = marks > 0.72
        tone = 0.86 - 0.08 * n
        color = np.stack([tone, tone * 0.98, tone * 0.94], axis=-1)
        color[dark] = (0.12, 0.11, 0.1)
        height = 0.4 * n - 0.6 * dark
    elif kind == "placas":
        d1, d2, owner = cells(size, 60, seed + 2)
        shade = rng.uniform(0.0, 1.0, 60)[owner]
        palette = np.array([[0.62, 0.58, 0.45], [0.46, 0.44, 0.33], [0.72, 0.7, 0.58], [0.38, 0.34, 0.26]])
        color = palette[(shade * 3.99).astype(int)] * (0.9 + 0.2 * n)[..., None]
        height = np.clip((d2 - d1) * 4, 0, 1) * 0.6 + 0.3 * n
    elif kind == "pino":
        d1, d2, owner = cells(size, 90, seed + 3)
        plate = np.clip((d2 - d1) * 5, 0, 1)
        tone = 0.3 + 0.18 * plate
        color = np.stack([tone * 1.25, tone * 0.85, tone * 0.62], axis=-1) * (0.85 + 0.3 * n)[..., None]
        height = plate + 0.3 * n
    else:  # palmera
        rings = np.abs(np.sin(y * 28 * np.pi)) ** 0.5
        tone = 0.36 + 0.14 * rings + 0.08 * n
        color = np.stack([tone * 1.05, tone * 0.92, tone * 0.72], axis=-1)
        height = rings + 0.3 * n
    return _u8(color), height, _mr(np.full((size, size), 0.85)), 3.0


# Hojas: racimos dibujados en una textura con alfa, que recorta cada tarjeta a su forma

LEAF_KINDS = {
    # forma, colores (RGB 0-255), hojas por racimo, tamaño relativo
    "roble": ("lobulada", [(52, 82, 34), (64, 96, 40), (44, 70, 30)], 140, 0.09),
    "platano": ("palmeada", [(78, 112, 46), (92, 126, 52), (66, 98, 40)], 70, 0.15),
    "abedul": ("ovalada", [(108, 142, 58), (124, 156, 66), (94, 128, 50)], 220, 0.055),
    "arce_rojo": ("palmeada", [(168, 46, 28), (196, 78, 30), (140, 32, 24), (210, 120, 40)], 90, 0.12),
    "cerezo": ("flor", [(240, 182, 200), (250, 206, 218), (226, 160, 184)], 260, 0.04),
    "tilo": ("corazon", [(70, 110, 40), (84, 122, 46), (60, 96, 36)], 110, 0.1),
    "jacaranda": ("flor", [(140, 110, 200), (160, 128, 214), (120, 96, 180)], 260, 0.04),
    "sauce": ("lanceolada", [(122, 150, 62), (136, 164, 72), (108, 136, 54)], 260, 0.07),
    "pino": ("agujas", [(40, 70, 36), (50, 82, 42), (34, 60, 32)], 70, 0.18),
    "abeto": ("agujas", [(30, 58, 36), (36, 68, 42), (26, 50, 32)], 90, 0.13),
    "cipres": ("escamas", [(36, 62, 34), (44, 72, 40), (30, 52, 30)], 90, 0.12),
    "olmo": ("ovalada", [(60, 96, 38), (72, 108, 42), (52, 86, 34)], 170, 0.07),
}


def _leaf_polygon(shape: str, size: float, rng) -> list[tuple[float, float]]:
    """Una hoja de largo `size`, apuntando hacia +y desde su base en el origen"""
    t = np.linspace(0, np.pi, 14)
    if shape == "lanceolada":
        w = 0.14
        prof = np.sin(t) ** 1.2 * w
    elif shape == "corazon":
        w = 0.5
        prof = (np.sin(t) ** 0.8) * w * (1 - 0.3 * (t / np.pi))
    elif shape == "palmeada":
        # Cinco lóbulos en abanico
        pts = []
        for k in range(-2, 3):
            a = k * 0.55
            for r, da in ((0.35, -0.16), (1.0 - 0.18 * abs(k), 0.0), (0.35, 0.16)):
                pts.append((size * r * math.sin(a + da), size * r * math.cos(a + da)))
        return [(0.0, 0.0)] + pts
    elif shape == "lobulada":
        w = 0.32
        prof = np.sin(t) * w * (0.75 + 0.25 * np.cos(t * 5) ** 2)
    else:  # ovalada
        w = 0.3
        prof = np.sin(t) ** 0.9 * w
    ys = (1 - np.cos(t)) / 2
    left = [(-p * size, yy * size) for p, yy in zip(prof, ys)]
    right = [(p * size, yy * size) for p, yy in zip(prof[::-1], ys[::-1])]
    return left + right


def leaves(kind: str, size=512, seed=10):
    """Un racimo de hojas, flores o agujas en una textura de alfa recortable, con sus ramitas"""
    shape, palette, count, rel = LEAF_KINDS[kind]
    rng = np.random.default_rng(seed)
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    c = size / 2
    # Ramitas desde la base de la tarjeta hacia arriba, que las hojas cuelgan de algo
    twigs = []
    for _ in range(5):
        a = rng.uniform(-0.9, 0.9)
        length = rng.uniform(0.25, 0.45) * size
        x0, y0 = c + rng.uniform(-0.08, 0.08) * size, size * 0.95
        x1, y1 = x0 + math.sin(a) * length, y0 - math.cos(a) * length
        twigs.append((x0, y0, x1, y1))
        draw.line((x0, y0, x1, y1), fill=(70, 56, 40, 255), width=max(2, size // 160))
    for i in range(count):
        # Más hojas hacia el centro, el racimo redondeado
        r = (rng.random() ** 0.6) * 0.44 * size
        a = rng.uniform(0, 2 * np.pi)
        x, y = c + r * math.cos(a), c + r * math.sin(a) * 0.95
        col = np.array(palette[rng.integers(len(palette))], dtype=float)
        # Las de abajo y adentro, más oscuras: el racimo se sombrea a sí mismo
        shade = 0.72 + 0.34 * rng.random() + 0.12 * (c - y) / c - 0.1 * (1 - r / (0.44 * size))
        col = np.clip(col * shade, 0, 255).astype(int)
        leaf_len = rel * size * rng.uniform(0.75, 1.25)
        if shape == "agujas":
            n_needles = 9
            base_a = rng.uniform(0, 2 * np.pi)
            for k in range(n_needles):
                aa = base_a + (k - n_needles / 2) * 0.16
                draw.line((x, y, x + math.cos(aa) * leaf_len, y + math.sin(aa) * leaf_len),
                          fill=(*col, 255), width=max(1, size // 300))
            continue
        if shape == "escamas":
            for k in range(6):
                aa = rng.uniform(0, 2 * np.pi)
                xx, yy = x + math.cos(aa) * leaf_len * 0.3, y + math.sin(aa) * leaf_len * 0.3
                draw.ellipse((xx - leaf_len * 0.22, yy - leaf_len * 0.5, xx + leaf_len * 0.22, yy + leaf_len * 0.5), fill=(*col, 255))
            continue
        if shape == "flor":
            for k in range(5):
                aa = k * 2 * np.pi / 5 + rng.uniform(0, 1)
                px, py = x + math.cos(aa) * leaf_len * 0.35, y + math.sin(aa) * leaf_len * 0.35
                rr = leaf_len * 0.32
                draw.ellipse((px - rr, py - rr, px + rr, py + rr), fill=(*col, 255))
            rr = leaf_len * 0.12
            draw.ellipse((x - rr, y - rr, x + rr, y + rr), fill=(230, 200, 90, 255))
            continue
        poly = _leaf_polygon(shape, leaf_len, rng)
        ang = rng.uniform(0, 2 * np.pi)
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(x + px * ca - py * sa, y + px * sa + py * ca) for px, py in poly]
        draw.polygon(pts, fill=(*col, 255))
        # Nervadura central, apenas más clara
        tip = (x - leaf_len * sa, y + leaf_len * ca)
        vein = tuple(int(min(255, v * 1.15)) for v in col)
        draw.line((x, y, *tip), fill=(*vein, 255), width=1)
    rgba = _bleed(np.array(image))
    height = np.array(Image.fromarray(rgba[..., 3]).filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255
    # Mate: la copa se ilumina como un volumen, con normales hacia afuera, y las hojas de sus
    # bordes quedan casi de canto a la cámara. Más brillantes, ahí reflejaban el cielo casi
    # entero, racimos celestes sin sentido en el contorno y por los huecos de la copa
    rough = np.full((size, size), 0.9, dtype=np.float32)
    return rgba, height * 0.6, _mr(rough), 2.0


def _bleed(rgba: np.ndarray) -> np.ndarray:
    """El color de las hojas llevado al vacío que las rodea, con alfa 0: las copas más chicas
    de la imagen mezclan sus bordes con él, y no con negro"""
    alpha = rgba[..., 3:4].astype(np.float32) / 255
    color = rgba[..., :3].astype(np.float32) * alpha
    weight = alpha.copy()
    for radius in (2, 6, 16, 40):
        c = np.array(Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(radius)), dtype=np.float32)
        w = np.array(Image.fromarray((weight[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(radius)), dtype=np.float32)[..., None] / 255
        fill = (weight < 0.5) & (w > 0.01)
        spread = c / np.maximum(w, 1e-3)
        color = np.where(fill, spread * 1.0, color)
        weight = np.where(fill, 1.0, weight)
    out = rgba.copy()
    empty = rgba[..., 3] == 0
    out[..., :3][empty] = np.clip(color[empty], 0, 255).astype(np.uint8)
    return out


def frond(size=512, seed=11):
    """Una hoja de palmera: un raquis y sus folíolos colgando a los lados, a lo largo de la
    textura de abajo hacia arriba"""
    rng = np.random.default_rng(seed)
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    c = size / 2
    draw.line((c, size, c, 0), fill=(110, 100, 58, 255), width=max(3, size // 90))
    for i in range(70):
        t = i / 70
        y = size * (1 - t)
        length = size * 0.46 * math.sin(math.pi * (0.15 + 0.85 * t)) * rng.uniform(0.85, 1.05)
        for side in (-1, 1):
            a = side * rng.uniform(1.0, 1.35)
            x1 = c + math.sin(a) * length
            y1 = y + math.cos(a) * length * 0.35
            col = tuple(int(v * rng.uniform(0.8, 1.1)) for v in (70, 112, 44))
            w = max(2, int(size * 0.012))
            draw.polygon([(c, y - w), (x1, y1), (c, y + w)], fill=(*col, 255))
    rgba = _bleed(np.array(image))
    height = rgba[..., 3].astype(np.float32) / 255
    # Mate, como las de los demás árboles, ver leaves
    return rgba, height * 0.5, _mr(np.full((size, size), 0.9)), 1.5


# Fachadas: un trozo de varias ventanas por varios pisos, que se repite por el edificio

# estilo: (ancho de un vano y alto de un piso en metros, vanos y pisos por trozo)
FACADES = {
    "vidrio": (3.0, 3.8, 4, 4),
    "ladrillo": (3.2, 3.1, 4, 4),
    "hormigon": (3.6, 3.6, 4, 4),
    "piedra": (3.8, 4.2, 4, 3),
    "estuco": (3.0, 3.1, 4, 4),
    "paneles": (3.0, 3.4, 4, 4),
    "local": (6.0, 4.6, 3, 1),
}


def _interiors(rng, count):
    """Lo que se ve por cada ventana: oscuro, cortinas, persianas o luz encendida"""
    kinds = rng.choice(["oscuro", "cortina", "persiana", "luz", "oscuro"], count)
    curtain = [(0.75, 0.7, 0.6), (0.85, 0.84, 0.8), (0.55, 0.5, 0.48), (0.6, 0.62, 0.66)]
    return [(k, np.array(curtain[rng.integers(len(curtain))])) for k in kinds]


def _glass(h, w, interior, rng, sky=(0.42, 0.52, 0.62), reflect=0.55):
    """Un vidrio de h por w píxeles: el cielo reflejado más claro arriba, y detrás el interior"""
    yy = np.linspace(0, 1, h)[:, None] * np.ones((1, w))
    xx = np.linspace(0, 1, w)[None, :] * np.ones((h, 1))
    kind, col = interior
    if kind == "oscuro":
        inside = np.full((h, w, 3), 0.04) + 0.02 * rng.random()
    elif kind == "cortina":
        folds = 0.85 + 0.15 * np.sin(xx * rng.uniform(18, 30))
        inside = col[None, None, :] * folds[..., None] * 0.7
    elif kind == "persiana":
        slats = 0.75 + 0.25 * (np.sin(yy * h * 0.9) > 0)
        inside = np.array([0.7, 0.68, 0.62])[None, None, :] * slats[..., None] * 0.6
    else:
        inside = np.array([0.95, 0.78, 0.5])[None, None, :] * (0.55 + 0.3 * (1 - yy))[..., None]
    sky = np.asarray(sky)[None, None, :] * (1.25 - 0.6 * yy)[..., None]
    return inside * (1 - reflect) + sky * reflect


def _window(color, height, mr, x0, y0, w, h, frame, interior, rng, frame_color, sill=True,
            divisions=(1, 2), glass_mr=(0.08, 0.0), recess=0.6):
    """Pinta una ventana en el trozo: marco, vidrio con su interior, divisiones y alféizar"""
    H, W = height.shape
    x0, y0, w, h = int(x0), int(y0), int(w), int(h)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x0 + w, W), min(y0 + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    color[y0:y1, x0:x1] = frame_color
    height[y0:y1, x0:x1] = 0.55
    mr[y0:y1, x0:x1] = _mr(np.full((y1 - y0, x1 - x0), 0.5))
    gx0, gy0, gx1, gy1 = x0 + frame, y0 + frame, x1 - frame, y1 - frame
    if gx1 <= gx0 or gy1 <= gy0:
        return
    color[gy0:gy1, gx0:gx1] = _glass(gy1 - gy0, gx1 - gx0, interior, rng)
    height[gy0:gy1, gx0:gx1] = 0.55 - recess
    mr[gy0:gy1, gx0:gx1] = _mr(np.full((gy1 - gy0, gx1 - gx0), glass_mr[0]), glass_mr[1])
    rows, cols = divisions
    t = max(1, frame // 2)
    for k in range(1, cols):
        x = gx0 + (gx1 - gx0) * k // cols
        color[gy0:gy1, x - t:x + t] = frame_color
        height[gy0:gy1, x - t:x + t] = 0.5
    for k in range(1, rows):
        y = gy0 + (gy1 - gy0) * k // rows
        color[y - t:y + t, gx0:gx1] = frame_color
        height[y - t:y + t, gx0:gx1] = 0.5
    if sill:
        s = max(3, frame)
        color[y1:min(y1 + s, H), max(x0 - s, 0):min(x1 + s, W)] = (0.72, 0.7, 0.66)
        height[y1:min(y1 + s, H), max(x0 - s, 0):min(x1 + s, W)] = 0.8


def _wall(kind, H, W, rng, seed):
    """El muro detrás de las ventanas: ladrillo, estuco, piedra, hormigón o paneles"""
    n1 = fractal_noise(max(H, W), 1.6, seed)[:H, :W]
    n2 = fractal_noise(max(H, W), 3.2, seed + 1)[:H, :W]
    y, x = np.mgrid[0:H, 0:W]
    if kind == "ladrillo":
        bh, bw = 14, 40
        row = y // bh
        shifted = x + (row % 2) * bw // 2
        brick = ((y % bh) > 2) & ((shifted % bw) > 3)
        tone = rng.uniform(0.82, 1.12, (H // bh + 2, W // bw + 3))[row, shifted // bw]
        base = np.array([0.52, 0.24, 0.16])
        color = base * (tone * (0.9 + 0.2 * n1))[..., None]
        color[~brick] = np.array([0.6, 0.58, 0.54]) * (0.9 + 0.2 * n1[~brick])[..., None]
        height = brick * 0.5 + 0.2 * n1
        rough = np.full((H, W), 0.88)
    elif kind == "estuco":
        color = np.ones((H, W, 3)) * (0.93 + 0.07 * n1)[..., None] - (0.12 * (n2 > 0.7) * n2)[..., None]
        height = 0.3 * n1
        rough = np.full((H, W), 0.9)
    elif kind == "piedra":
        course = 46
        groove = (y % course) < 3
        block = rng.uniform(0.9, 1.05, (H // course + 2, W // 90 + 2))[y // course, (x + (y // course % 2) * 45) // 90]
        color = np.array([0.8, 0.74, 0.62]) * (block * (0.92 + 0.12 * n1))[..., None]
        color[groove] *= 0.7
        height = 0.5 - 0.4 * groove + 0.15 * n1
        rough = np.full((H, W), 0.82)
    elif kind == "hormigon":
        panel = ((x % 180) < 2) | ((y % 120) < 2)
        holes = ((x % 60) == 30) & ((y % 60) == 30)
        color = np.ones((H, W, 3)) * (0.66 + 0.1 * n1 - 0.08 * n2)[..., None]
        color[panel] *= 0.6
        color[holes] *= 0.5
        height = 0.4 - 0.3 * panel + 0.2 * n1
        rough = np.full((H, W), 0.85)
    else:  # paneles
        panel = ((x % 128) < 3) | ((y % 96) < 3)
        tint = rng.uniform(0.9, 1.08, (H // 96 + 2, W // 128 + 2))[y // 96, x // 128]
        color = np.ones((H, W, 3)) * (0.78 * tint + 0.04 * n1)[..., None]
        color[panel] *= 0.45
        height = 0.5 - 0.4 * panel
        rough = np.full((H, W), 0.45)
    return color, height, rough


def facade(style: str, size=1024, seed=12):
    """Un trozo de fachada del estilo dado, de FACADES, con sus ventanas y lo que se ve por
    ellas. Los muros son claros: cada edificio los tiñe con su propio color"""
    rng = np.random.default_rng(seed)
    bay_w, floor_h, bays, floors = FACADES[style]
    W = size
    H = int(round(size * (floors * floor_h) / (bays * bay_w)))
    H = max(64, min(H, 2048))
    pb, pf = W / bays, H / floors
    wall_kind = {"vidrio": "paneles", "local": "piedra"}.get(style, style)
    color, height, rough = _wall(wall_kind, H, W, rng, seed)
    mr = _mr(rough)
    interiors = _interiors(rng, bays * floors)
    k = 0
    for f in range(floors):
        for b in range(bays):
            x, y = b * pb, f * pf
            inside = interiors[k]
            k += 1
            if style == "vidrio":
                # Muro cortina: casi todo vidrio, montantes delgados, una franja opaca por piso
                band = (slice(int(y), int(y + pf * 0.16)), slice(int(x), int(x + pb)))
                _window(color, height, mr, x, y + pf * 0.16, pb, pf * 0.84, int(pb * 0.03), inside, rng,
                        (0.2, 0.22, 0.24), sill=False, divisions=(1, 1), glass_mr=(0.05, 0.7), recess=0.15)
                color[band] = (0.16, 0.18, 0.2)
                mr[band] = _mr(np.full(color[band].shape[:2], 0.2), 0.6)
            elif style == "hormigon":
                # Ventanas corridas: una franja de vidrio a lo largo del piso
                _window(color, height, mr, x - 1, y + pf * 0.34, pb + 2, pf * 0.46, int(pb * 0.025), inside, rng,
                        (0.12, 0.12, 0.13), sill=False, divisions=(1, 2), glass_mr=(0.07, 0.3))
            elif style == "local":
                # Local comercial: vidriera alta, letrero arriba de un color por local
                sign = [(0.7, 0.1, 0.1), (0.1, 0.25, 0.5), (0.15, 0.4, 0.2), (0.12, 0.12, 0.12), (0.85, 0.6, 0.1)][rng.integers(5)]
                color[int(y + pf * 0.04):int(y + pf * 0.2), int(x):int(x + pb)] = sign
                lit = ("luz", np.zeros(3)) if rng.random() < 0.6 else inside
                _window(color, height, mr, x + pb * 0.06, y + pf * 0.24, pb * 0.88, pf * 0.76, int(pb * 0.02), lit, rng,
                        (0.15, 0.15, 0.16), sill=False, divisions=(1, 3 if b % 3 else 2), glass_mr=(0.06, 0.25))
            elif style == "piedra":
                _window(color, height, mr, x + pb * 0.28, y + pf * 0.22, pb * 0.44, pf * 0.62, int(pb * 0.04), inside, rng,
                        (0.9, 0.88, 0.82), divisions=(3, 2))
                # Cornisa por piso
                color[int(y + pf * 0.96):int(y + pf), :] *= 0.8
                height[int(y + pf * 0.96):int(y + pf), :] = 0.9
            elif style == "estuco":
                _window(color, height, mr, x + pb * 0.3, y + pf * 0.25, pb * 0.4, pf * 0.55, int(pb * 0.03), inside, rng,
                        (0.95, 0.95, 0.93), divisions=(2, 2))
                # Postigos abiertos a los lados
                shutter = (0.2, 0.36, 0.24) if seed % 2 else (0.42, 0.28, 0.16)
                for sx in (x + pb * 0.14, x + pb * 0.71):
                    color[int(y + pf * 0.25):int(y + pf * 0.8), int(sx):int(sx + pb * 0.15)] = shutter
                    height[int(y + pf * 0.25):int(y + pf * 0.8), int(sx):int(sx + pb * 0.15)] = 0.7
            elif style == "paneles":
                w = pb * rng.uniform(0.35, 0.8)
                ox = rng.uniform(0.05, max(0.06, 0.95 - w / pb)) * pb
                _window(color, height, mr, x + ox, y + pf * 0.2, w, pf * 0.6, int(pb * 0.02), inside, rng,
                        (0.15, 0.15, 0.16), sill=False, divisions=(1, 1 if w < pb * 0.5 else 2), glass_mr=(0.06, 0.4))
            else:  # ladrillo
                _window(color, height, mr, x + pb * 0.27, y + pf * 0.24, pb * 0.46, pf * 0.58, int(pb * 0.035), inside, rng,
                        (0.92, 0.92, 0.9), divisions=(2, 2))
                # Dintel de piedra
                color[int(y + pf * 0.19):int(y + pf * 0.24), int(x + pb * 0.25):int(x + pb * 0.75)] = (0.74, 0.7, 0.62)
    if style != "vidrio":
        # Suciedad: chorreaduras verticales
        streaks = np.array(Image.fromarray(_u8(fractal_noise(max(H, W), 1.5, seed + 7)[:H, :W])).resize((max(W // 16, 1), H)).resize((W, H)), dtype=np.float32) / 255
        color = color * (0.85 + 0.15 * streaks)[..., None]
    return _u8(color), height, mr, 2.0


def roof(size=512, seed=13):
    """Techo plano: membrana o grava, con manchas"""
    n = fractal_noise(size, 2.0, seed)
    grain = np.random.default_rng(seed).random((size, size))
    tone = 0.36 + 0.1 * n + 0.06 * (grain > 0.8)
    color = np.stack([tone, tone * 0.98, tone * 0.95], axis=-1)
    return _u8(color), n + 0.4 * grain, _mr(np.full((size, size), 0.92)), 2.0


# Mallas: todo lo de un mismo material junto, en una sola Mesh3D

class MeshBuilder(object):
    """
    Junta triángulos por material: puntos, caras, coordenadas de imagen, colores y, si se
    dan, normales propias (las de las copas, que se iluminan como un volumen y no como
    tarjetas sueltas)
    """

    def __init__(self):
        self.parts: dict[str, list] = {}

    def add(self, key: str, points, faces, uv, color=(1.0, 1.0, 1.0), normals=None):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        rgba = np.ones((len(points), 4))
        rgba[:, :3] = np.asarray(color, dtype=np.float64).reshape(-1, 3) if np.ndim(color) > 1 else color
        # Más de 1 se tomaría por colores de 0 a 255, ver TriangleMesh
        rgba = np.clip(rgba, 0.0, 1.0)
        self.parts.setdefault(key, []).append((points, faces, uv, rgba, normals))

    def build(self, materials: dict[str, tuple[PBRMaterial, dict]], atlases: dict | None = None,
              zones: dict[str, float] | None = None) -> Group:
        """
        Una Mesh3D por material. `atlases` lleva claves a otra, la de un atlas, con una función
        que pasa sus coordenadas de imagen a las del atlas; `zones` divide las piezas de una
        clave en cuadrados de ese lado en metros, cada uno una Mesh3D aparte, para que la
        cámara deje de dibujar los que no ve
        """
        grouped: dict[str, list] = {}
        for key, parts in self.parts.items():
            target, remap = (atlases or {}).get(key, (key, None))
            for points, faces, uv, rgba, normals in parts:
                if remap is not None:
                    uv = remap(uv)
                size = (zones or {}).get(target)
                zone = target if size is None else f"{target}@{int(points[0, 0] // size)},{int(points[0, 1] // size)}"
                grouped.setdefault(zone, []).append((points, faces, uv, rgba, normals))
        meshes = Group()
        for zone, parts in grouped.items():
            key = zone.split("@")[0]
            material, options = materials[key]
            offset = 0
            P, F, U, C, N = [], [], [], [], []
            for points, faces, uv, rgba, normals in parts:
                P.append(points)
                F.append(faces + offset)
                U.append(uv)
                C.append(rgba)
                N.append(normals if normals is not None else None)
                offset += len(points)
            points, faces = np.concatenate(P), np.concatenate(F)
            # La ciudad refleja su entorno, no la pantalla: el trazado de reflejos por cada
            # pixel de cada ventana es lo más caro que hay
            material = material.copy()
            material.screen_reflections = False
            mesh = Mesh3D(
                TriangleMesh(points, faces, uv=np.concatenate(U), colors=np.concatenate(C)),
                material=material, smooth_angle=options.get("smooth_angle", 30 * DEGREES),
                cast_shadows=options.get("shadows", True),
            )
            if all(n is not None for n in N):
                normals = np.concatenate(N)[faces.ravel()]
                data = mesh.data
                tips = data["point"][:-6] + normals.astype(np.float32)
                data["normal_tip"][:-6] = tips
                data.version += 1
            mesh.emits_light = False
            mesh.reflected = options.get("reflected", False)
            # Nada de la ciudad se mueve: su sombra se dibuja una vez
            mesh.static_shadow = True
            mesh.name = zone
            meshes.add(mesh)
        return meshes


def _frame(direction):
    """Dos direcciones perpendiculares a `direction` y entre sí"""
    d = direction / np.linalg.norm(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    a = np.cross(d, helper)
    a /= np.linalg.norm(a)
    return a, np.cross(d, a)


def tube(points, radii, sides=7, u_scale=1.0, v_scale=1.0):
    """Un tubo por los puntos dados, de los radios dados en cada uno: un tronco o una rama"""
    points = np.asarray(points, dtype=float)
    n = len(points)
    verts, uvs = [], []
    length = 0.0
    a_prev = None
    for i in range(n):
        d = points[min(i + 1, n - 1)] - points[max(i - 1, 0)]
        a, b = _frame(d)
        if a_prev is not None and np.dot(a, a_prev) < 0:
            a, b = -a, -b
        a_prev = a
        if i:
            length += np.linalg.norm(points[i] - points[i - 1])
        for k in range(sides + 1):
            t = 2 * np.pi * k / sides
            verts.append(points[i] + radii[i] * (np.cos(t) * a + np.sin(t) * b))
            uvs.append((k / sides * u_scale, length * v_scale))
    faces = []
    for i in range(n - 1):
        for k in range(sides):
            p = i * (sides + 1) + k
            q = p + sides + 1
            faces += [(p, q, p + 1), (p + 1, q, q + 1)]
    return np.array(verts), np.array(faces), np.array(uvs)


def card(center, normal, up, width, height):
    """Una tarjeta rectangular: un racimo de hojas, una hoja de palmera"""
    n = normal / np.linalg.norm(normal)
    side = np.cross(up, n)
    if np.linalg.norm(side) < 1e-6:
        side = np.cross([1.0, 0, 0], n)
    side /= np.linalg.norm(side)
    upward = np.cross(n, side)
    c = np.asarray(center, dtype=float)
    pts = [c - side * width / 2 - upward * height / 2, c + side * width / 2 - upward * height / 2,
           c + side * width / 2 + upward * height / 2, c - side * width / 2 + upward * height / 2]
    return np.array(pts), np.array([(0, 1, 2), (0, 2, 3)]), np.array([(0, 0), (1, 0), (1, 1), (0, 1)])


def box(center, size, uv_tile=(1.0, 1.0)):
    """Una caja con coordenadas de imagen en metros divididos por `uv_tile`, cada cara la suya"""
    c = np.asarray(center, dtype=float)
    s = np.asarray(size, dtype=float) / 2
    P, F, U = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            u_axis, v_axis = [(1, 2), (0, 2), (0, 1)][axis]
            corners = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = c.copy()
                p[axis] += sign * s[axis]
                p[u_axis] += a * s[u_axis]
                p[v_axis] += b * s[v_axis]
                corners.append(p)
            base = len(P)
            P += corners
            for p in corners:
                U.append((p[u_axis] / uv_tile[0], p[v_axis] / uv_tile[1]))
            F += [(base, base + 1, base + 2), (base, base + 2, base + 3)] if sign > 0 else [(base, base + 2, base + 1), (base, base + 3, base + 2)]
    return np.array(P), np.array(F), np.array(U)


# Árboles

# kind: forma; bark, leaves: texturas; height, crown: alto y ancho en metros (rango); card: lado
# de cada racimo de hojas; trunk: qué fracción del alto es tronco desnudo
SPECIES = {
    "roble": dict(kind="copa", bark="surcos", leaves="roble", height=(8, 13), crown=(8, 12), card=1.6, trunk=0.32, branches=6, spread=0.95, density=1.0),
    "platano": dict(kind="copa", bark="placas", leaves="platano", height=(11, 17), crown=(7, 11), card=1.8, trunk=0.38, branches=5, spread=0.75, density=0.95),
    "abedul": dict(kind="copa", bark="abedul", leaves="abedul", height=(8, 13), crown=(3.5, 5.5), card=1.1, trunk=0.35, branches=7, spread=0.45, density=0.8),
    "arce_rojo": dict(kind="copa", bark="surcos", leaves="arce_rojo", height=(6, 10), crown=(5, 8), card=1.4, trunk=0.3, branches=6, spread=0.8, density=1.0),
    "cerezo": dict(kind="copa", bark="placas", leaves="cerezo", height=(4, 6.5), crown=(5, 7), card=1.2, trunk=0.28, branches=5, spread=1.1, density=1.15),
    "tilo": dict(kind="copa", bark="surcos", leaves="tilo", height=(9, 14), crown=(6, 9), card=1.6, trunk=0.25, branches=6, spread=0.6, density=1.2),
    "jacaranda": dict(kind="copa", bark="placas", leaves="jacaranda", height=(7, 11), crown=(7, 10), card=1.4, trunk=0.35, branches=5, spread=1.0, density=0.9),
    "olmo": dict(kind="copa", bark="surcos", leaves="olmo", height=(10, 15), crown=(7, 10), card=1.5, trunk=0.35, branches=6, spread=0.85, density=1.0),
    "pino": dict(kind="paraguas", bark="pino", leaves="pino", height=(11, 16), crown=(7, 11), card=1.9, trunk=0.62, branches=6, spread=1.2, density=1.0),
    "abeto": dict(kind="cono", bark="pino", leaves="abeto", height=(9, 15), crown=(3.5, 5.5), card=1.3, trunk=0.08, branches=6, spread=0, density=1.0),
    "cipres": dict(kind="columna", bark="surcos", leaves="cipres", height=(8, 13), crown=(1.6, 2.4), card=1.2, trunk=0.05, branches=0, spread=0, density=1.0),
    "sauce": dict(kind="lloron", bark="surcos", leaves="sauce", height=(7, 10), crown=(8, 11), card=1.4, trunk=0.3, branches=6, spread=0.9, density=1.0),
    "palmera": dict(kind="palmera", bark="palmera", leaves="frond", height=(7, 12), crown=(6, 8), card=1.0, trunk=0.95, branches=0, spread=0, density=1.0),
}


def _curve(start, direction, length, bend, rng, steps=4, droop=0.0):
    """Una rama: de `start` en `direction`, torciéndose un poco y cayendo por su peso"""
    pts = [np.asarray(start, dtype=float)]
    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    step = length / steps
    for _ in range(steps):
        d = d + rng.normal(0, bend, 3) + np.array([0, 0, -droop])
        d /= np.linalg.norm(d)
        pts.append(pts[-1] + d * step)
    return np.array(pts)


def tree(builder: MeshBuilder, species: str, base, rng, scale: float = 1.0, lite: bool = False):
    """
    Un árbol de la especie dada, de SPECIES, con su base en `base`. `lite`: uno liviano para
    verlo de lejos, con un tercio de los racimos, más grandes, y sin ramas menores
    """
    s = dict(SPECIES[species])
    # Menos racimos y algo más grandes que lo que dice la especie, y aún menos de lejos
    s["density"] = s["density"] * (0.3 if lite else 0.75)
    s["card"] = s["card"] * (1.4 if lite else 1.12)
    base = np.asarray(base, dtype=float)
    height = rng.uniform(*s["height"]) * scale
    crown_w = rng.uniform(*s["crown"]) * scale
    bark_key, leaf_key = f"corteza_{s['bark']}", f"hojas_{s['leaves']}"
    trunk_r = 0.035 * height + 0.05
    tint = np.clip(np.array([1.0, 1.0, 1.0]) * rng.uniform(0.86, 1.1) + rng.normal(0, 0.04, 3), 0.6, 1.2)
    leaf_points, leaf_faces, leaf_uv, leaf_normals = [], [], [], []

    def add_leaf(center, crown_center, size, up=(0, 0, 1), stretch=1.0):
        outward = center - crown_center
        outward = outward / (np.linalg.norm(outward) + 1e-6)
        normal = outward + rng.normal(0, 0.7, 3)
        p, f, uv = card(center, normal, np.asarray(up, dtype=float), size, size * stretch)
        k = sum(len(x) for x in leaf_points)
        leaf_points.append(p)
        leaf_faces.append(f + k)
        leaf_uv.append(uv)
        # La copa se ilumina como un volumen: normales hacia afuera, con algo de cada tarjeta
        n = outward + 0.35 * normal / np.linalg.norm(normal) + np.array([0, 0, 0.25])
        leaf_normals.append(np.tile(n / np.linalg.norm(n), (4, 1)))

    kind = s["kind"]
    if kind == "palmera":
        lean = rng.normal(0, 0.12, 2)
        top = base + np.array([lean[0] * height, lean[1] * height, height])
        mid = (base + top) / 2 + np.array([*(-lean * height * 0.15), 0])
        trunk = np.array([base + (1 - t) ** 2 * 0 + 2 * (1 - t) * t * (mid - base) + t * t * (top - base) for t in np.linspace(0, 1, 9)])
        radii = np.linspace(trunk_r * 1.3, trunk_r * 0.85, len(trunk))
        p, f, uv = tube(trunk, radii, sides=9, u_scale=1, v_scale=1 / 1.5)
        builder.add(bark_key, p, f, uv, color=tint)
        # Hojas: tiras arqueadas que caen desde la cima
        for k in range(int(rng.integers(15, 21))):
            az = 2 * np.pi * k / 18 + rng.normal(0, 0.2)
            lift = rng.uniform(-0.2, 0.9)
            length = crown_w / 2 * rng.uniform(0.8, 1.1)
            width = 1.4 * scale
            segs = 6
            spine = []
            for i in range(segs + 1):
                t = i / segs
                horizontal = np.array([np.cos(az), np.sin(az), 0.0]) * length * t
                vertical = np.array([0, 0, (lift * t - 1.2 * t * t) * length * 0.5])
                spine.append(top + horizontal + vertical)
            spine = np.array(spine)
            side = np.array([-np.sin(az), np.cos(az), 0.0])
            P, U = [], []
            for i, q in enumerate(spine):
                droop = np.array([0, 0, -0.25 * width * (i / segs)])
                P += [q - side * width / 2 + droop, q + side * width / 2 + droop]
                U += [(0, i / segs), (1, i / segs)]
            F = []
            for i in range(segs):
                a = 2 * i
                F += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
            n = np.tile(np.array([0, 0, 1.0]), (len(P), 1))
            builder.add("hojas_frond", np.array(P), np.array(F), np.array(U), color=tint, normals=n)
        return

    trunk_h = height * s["trunk"]
    trunk = _curve(base, [rng.normal(0, 0.05), rng.normal(0, 0.05), 1], max(trunk_h, height * 0.92 if kind in ("cono", "columna") else trunk_h), 0.04, rng, steps=5)
    radii = np.linspace(trunk_r * 1.25, trunk_r * (0.25 if kind in ("cono", "columna") else 0.7), len(trunk))
    p, f, uv = tube(trunk, radii, sides=7, u_scale=1, v_scale=1 / 1.5)
    builder.add(bark_key, p, f, uv, color=tint)

    if kind == "cono":
        # Abeto: verticilos de ramas que cuelgan, más cortas hacia arriba
        z0, z1 = base[2] + height * 0.12, base[2] + height
        crown_center = base + np.array([0, 0, height * 0.45])
        for z in np.arange(z0, z1, 0.45 * scale):
            t = (z - z0) / (z1 - z0)
            length = crown_w / 2 * (1 - t) ** 0.9 + 0.3
            for k in range(int(rng.integers(6, 9))):
                az = rng.uniform(0, 2 * np.pi)
                start = np.array([trunk[0][0], trunk[0][1], z]) + (trunk[-1] - trunk[0]) * 0 + np.array([0, 0, 0])
                d = np.array([np.cos(az), np.sin(az), -0.25])
                branch = _curve(start, d, length, 0.05, rng, steps=2, droop=0.05)
                if not lite:
                    pb, fb, ub = tube(branch, np.linspace(0.04 * scale, 0.01, len(branch)), sides=3)
                    builder.add(bark_key, pb, fb, ub, color=tint)
                for q in np.linspace(branch[0], branch[-1], 4)[1:]:
                    for _ in range(1 if lite else 2):
                        add_leaf(q + rng.normal(0, 0.2, 3), crown_center, s["card"] * scale * rng.uniform(0.8, 1.2))
        _flush_leaves(builder, leaf_key, leaf_points, leaf_faces, leaf_uv, leaf_normals, tint)
        return

    if kind == "columna":
        # Ciprés: una columna densa de follaje alrededor del tronco
        crown_center = base + np.array([0, 0, height * 0.5])
        count = int(height * 55 * s["density"])
        for _ in range(count):
            t = rng.random() ** 0.9
            z = base[2] + height * (0.06 + 0.94 * t)
            r = crown_w / 2 * (np.sin(np.pi * min(t * 1.15, 1)) ** 0.6) * rng.uniform(0.4, 1.0)
            az = rng.uniform(0, 2 * np.pi)
            center = np.array([base[0] + r * np.cos(az), base[1] + r * np.sin(az), z])
            add_leaf(center, np.array([base[0], base[1], z]), s["card"] * scale * rng.uniform(0.7, 1.1), stretch=1.4)
        _flush_leaves(builder, leaf_key, leaf_points, leaf_faces, leaf_uv, leaf_normals, tint)
        return

    # Copas: ramas principales desde lo alto del tronco, cada una con ramas menores, y racimos
    # de hojas en sus puntas y a lo largo de su mitad exterior
    top = trunk[-1]
    crown_h = height - trunk_h
    crown_center = top + np.array([0, 0, crown_h * (0.35 if kind != "paraguas" else 0.25)])
    tips = []
    n_main = s["branches"] + int(rng.integers(-1, 2))
    for k in range(max(n_main, 3)):
        az = 2 * np.pi * k / n_main + rng.normal(0, 0.3)
        rise = {"paraguas": 0.9, "lloron": 1.2}.get(kind, 1.0 / max(s["spread"], 0.3))
        d = np.array([np.cos(az), np.sin(az), rise])
        length = np.hypot(crown_w / 2, crown_h * 0.6) * rng.uniform(0.7, 0.95)
        start = trunk[-1 - int(rng.integers(0, 2))]
        main = _curve(start, d, length, 0.12, rng, steps=4)
        pm, fm, um = tube(main, np.linspace(trunk_r * 0.6, trunk_r * 0.12, len(main)), sides=5, v_scale=1 / 1.5)
        builder.add(bark_key, pm, fm, um, color=tint)
        tips.append(main[-1])
        for j in range(int(rng.integers(2, 4))):
            at = main[int(rng.integers(1, len(main) - 1))]
            sd = d / np.linalg.norm(d) + rng.normal(0, 0.6, 3)
            sd[2] = abs(sd[2]) * (0.5 if kind != "lloron" else 0.2) + 0.1
            sub = _curve(at, sd, length * rng.uniform(0.35, 0.55), 0.15, rng, steps=2)
            if not lite:
                ps, fs, us = tube(sub, np.linspace(trunk_r * 0.22, trunk_r * 0.06, len(sub)), sides=3)
                builder.add(bark_key, ps, fs, us, color=tint)
            tips.append(sub[-1])
    tips = np.array(tips)

    if kind == "lloron":
        # Sauce: cortinas de hojas que cuelgan desde la copa hasta cerca del suelo
        for _ in range(int(70 * s["density"])):
            tip = tips[int(rng.integers(len(tips)))] + rng.normal(0, 1.0, 3)
            hang = rng.uniform(2.5, 4.5) * scale
            center = tip - np.array([0, 0, hang / 2])
            outward = center - np.array([crown_center[0], crown_center[1], center[2]])
            outward /= np.linalg.norm(outward) + 1e-6
            p, f, uv = card(center, outward + rng.normal(0, 0.4, 3), np.array([0, 0, 1.0]), 1.0 * scale, hang)
            k = sum(len(x) for x in leaf_points)
            leaf_points.append(p)
            leaf_faces.append(f + k)
            leaf_uv.append(uv)
            leaf_normals.append(np.tile(normalize(outward + np.array([0, 0, 0.3])), (4, 1)))
        for tip in tips:
            for _ in range(3):
                add_leaf(tip + rng.normal(0, 0.8, 3), crown_center, s["card"] * scale)
        _flush_leaves(builder, leaf_key, leaf_points, leaf_faces, leaf_uv, leaf_normals, tint)
        return

    # Racimos: alrededor de cada punta y llenando la copa por dentro de su elipsoide
    radius = np.array([crown_w / 2, crown_w / 2, crown_h * (0.55 if kind != "paraguas" else 0.3)])
    count = int((crown_w * crown_w * 5.0 + crown_h * 14) * s["density"])
    for i in range(count):
        if i % 3 == 0:
            center = tips[int(rng.integers(len(tips)))] + rng.normal(0, 0.6, 3) * scale
        else:
            v = rng.normal(0, 1, 3)
            v /= np.linalg.norm(v)
            center = crown_center + v * radius * rng.uniform(0.55, 1.0)
            if kind == "paraguas":
                center[2] = max(center[2], crown_center[2] - radius[2] * 0.3)
        add_leaf(center, crown_center, s["card"] * scale * rng.uniform(0.75, 1.15))
    _flush_leaves(builder, leaf_key, leaf_points, leaf_faces, leaf_uv, leaf_normals, tint)


def _flush_leaves(builder, key, points, faces, uv, normals, tint):
    if not points:
        return
    leaf_tint = np.clip(tint * np.array([1.0, 1.02, 1.0]), 0.5, 1.3)
    builder.add(key, np.concatenate(points), np.concatenate(faces), np.concatenate(uv), color=leaf_tint,
                normals=np.concatenate(normals))


def tree_materials(textures: Textures) -> dict[str, tuple[PBRMaterial, dict]]:
    """Los materiales de cortezas y hojas de todas las especies"""
    materials = {}
    for kind in ("surcos", "abedul", "placas", "pino", "palmera"):
        materials[f"corteza_{kind}"] = (
            textures.material(f"corteza_{kind}", bark, kind, normal_strength=1.4),
            dict(smooth_angle=np.pi, shadows=True),
        )
    for kind in LEAF_KINDS:
        materials[f"hojas_{kind}"] = (
            textures.material(f"hojas_{kind}", leaves, kind, alpha_cutoff=0.5),
            dict(smooth_angle=np.pi, shadows=True),
        )
    materials["hojas_frond"] = (
        textures.material("hojas_frond", frond, alpha_cutoff=0.5),
        dict(smooth_angle=np.pi, shadows=True),
    )
    return materials


# La ciudad

# Las hojas de todas las especies en un atlas de 4 por 4, y las cortezas en una tira
LEAF_ATLAS = list(LEAF_KINDS) + ["frond"]
BARK_ATLAS = ["surcos", "abedul", "placas", "pino", "palmera"]
# Lo más pesado de la ciudad, en cuadrados de este lado, para dibujar solo lo que se ve
# Vacío: cada Mesh3D más cuesta más en Python de lo que ahorra en la tarjeta gráfica sin
# dibujar lo que no se ve, con esta cantidad de triángulos; se puede llenar para ciudades más
# grandes, como {"hojas": 140.0, "corteza": 140.0}
ZONES = {}
# Desde qué distancia de la cámara se verían árboles livianos en vez de los enteros; infinito
# los deja enteros siempre, por lo mismo
TREE_DETAIL_DISTANCE = np.inf

ROAD = 12.0          # calzada de solera a solera: dos pistas y estacionamiento a cada lado
WALK = 4.5           # vereda
CURB = 0.15          # alto de la solera

STREET_SPECIES = ["platano", "tilo", "olmo", "abedul", "arce_rojo", "jacaranda", "roble", "palmera", "cerezo"]
PLAZA_SPECIES = list(SPECIES)
WALL_TINTS = {
    "ladrillo": [(1.0, 1.0, 1.0), (0.85, 0.8, 0.78), (1.08, 0.95, 0.88), (0.75, 0.68, 0.66)],
    "estuco": [(1.0, 0.93, 0.8), (0.95, 0.82, 0.72), (0.82, 0.9, 0.86), (1.0, 0.97, 0.9), (0.9, 0.86, 0.95), (1.0, 0.86, 0.7)],
    "piedra": [(1.0, 1.0, 1.0), (0.92, 0.9, 0.86), (1.05, 1.0, 0.92)],
    "hormigon": [(1.0, 1.0, 1.0), (0.9, 0.88, 0.84), (1.05, 1.02, 0.96)],
    "paneles": [(1.0, 1.0, 1.0), (0.7, 0.72, 0.75), (0.95, 0.9, 0.84), (0.5, 0.52, 0.55)],
    "vidrio": [(0.85, 0.95, 1.0), (0.8, 1.0, 0.92), (1.0, 0.92, 0.8), (0.9, 0.92, 0.95)],
}


def _walls(builder, key, x0, y0, x1, y1, z0, z1, style, tint, v0=None, faces=(True, True, True, True)):
    """Las cuatro paredes de un prisma rectangular, con coordenadas de fachada: cada vano y
    cada piso donde la textura los tiene, contando desde la esquina de cada pared"""
    bay_w, floor_h, bays, floors = FACADES[style]
    tile_u, tile_v = bay_w * bays, floor_h * floors
    v0 = z0 if v0 is None else v0
    walls = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    for (a, b), keep in zip(walls, faces):
        if not keep:
            continue
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        # Que la pared empiece y termine en medio de un muro, no cortando una ventana
        start = ((length / bay_w) % 1) * bay_w / 2
        P = np.array([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]])
        U = np.array([[-start / tile_u, (z0 - v0) / tile_v], [(length - start) / tile_u, (z0 - v0) / tile_v],
                      [(length - start) / tile_u, (z1 - v0) / tile_v], [-start / tile_u, (z1 - v0) / tile_v]])
        builder.add(key, P, [(0, 1, 2), (0, 2, 3)], U, color=tint)


def _cap(builder, key, x0, y0, x1, y1, z, tile=8.0, color=(1, 1, 1)):
    P = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    builder.add(key, P, [(0, 1, 2), (0, 2, 3)], P[:, :2] / tile, color=color)


def _box(builder, key, center, size, tile=(2.0, 2.0), color=(1, 1, 1)):
    p, f, u = box(center, size, uv_tile=tile)
    builder.add(key, p, f, u, color=color)


class TreeLibrary(object):
    """Unas pocas variantes de cada especie, hechas una vez: cada árbol de la ciudad es una de
    ellas girada y algo más grande o más chica, que hacer cientos uno a uno tomaría minutos"""

    def __init__(self, variants: int = 4, seed: int = 0):
        self.variants = {}
        for n, species in enumerate(SPECIES):
            self.variants[species] = []
            for v in range(variants):
                parts = {}
                # El mismo árbol dos veces: entero para verlo de cerca y liviano para de lejos
                # El liviano solo si se va a usar, ver TREE_DETAIL_DISTANCE
                for lite in ((False, True) if np.isfinite(TREE_DETAIL_DISTANCE) else (False,)):
                    b = MeshBuilder()
                    tree(b, species, [0.0, 0.0, 0.0], np.random.default_rng((seed, n, v)), lite=lite)
                    for key, items in b.parts.items():
                        parts[key + ("~lejos" if lite else "")] = items
                self.variants[species].append(parts)

    def place(self, builder: MeshBuilder, species: str, base, rng, scale: float = 1.0):
        parts = self.variants[species][int(rng.integers(len(self.variants[species])))]
        a = rng.uniform(0, 2 * np.pi)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) * scale
        base = np.asarray(base, dtype=float)
        for key, items in parts.items():
            for points, faces, uv, rgba, normals in items:
                builder.parts.setdefault(key, []).append((
                    points @ rot.T + base, faces, uv, rgba,
                    None if normals is None else normals @ rot.T / scale,
                ))


class City(Group):
    """
    Una ciudad de `blocks` por `blocks` cuadras alrededor del origen, x al este, y al norte,
    el suelo de las calles a la altura cero; una plaza cada `plaza_every` cuadras. Ver el
    docstring del módulo
    """

    def __init__(self, blocks: int = 5, seed: int = 7, plaza_every: int = 3, ring: int = 1, **kwargs):
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        self.textures = Textures()
        self.trees = TreeLibrary(seed=seed)
        b = MeshBuilder()
        # Anchos de las cuadras, distintos, y dónde empiezan
        sizes_x = rng.uniform(78, 104, blocks)
        sizes_y = rng.uniform(78, 104, blocks)
        total_x = sizes_x.sum() + ROAD * (blocks + 1)
        total_y = sizes_y.sum() + ROAD * (blocks + 1)
        xs = -total_x / 2 + ROAD + np.concatenate([[0], np.cumsum(sizes_x + ROAD)[:-1]])
        ys = -total_y / 2 + ROAD + np.concatenate([[0], np.cumsum(sizes_y + ROAD)[:-1]])
        self.blocks = []
        for i in range(blocks):
            for j in range(blocks):
                self.blocks.append((xs[i], ys[j], xs[i] + sizes_x[i], ys[j] + sizes_y[j]))
        # Las calles: el eje de cada una, entre cuadras y por fuera
        self.streets_x = [xs[0] - ROAD / 2] + [x + w + ROAD / 2 for x, w in zip(xs, sizes_x)]
        self.streets_y = [ys[0] - ROAD / 2] + [y + h + ROAD / 2 for y, h in zip(ys, sizes_y)]
        self.extent = (xs[0] - ROAD, ys[0] - ROAD, xs[-1] + sizes_x[-1] + ROAD, ys[-1] + sizes_y[-1] + ROAD)

        # Más allá, `ring` vueltas de cuadras sencillas, sin árboles ni nada en sus calles: la
        # ciudad sigue hasta que el aire la borra, y cuesta poco dibujarla
        outer = []
        step_x, step_y = sizes_x.mean() + ROAD, sizes_y.mean() + ROAD
        for i in range(-ring, blocks + ring):
            for j in range(-ring, blocks + ring):
                if 0 <= i < blocks and 0 <= j < blocks:
                    continue
                bx = xs[i] if 0 <= i < blocks else (xs[0] + i * step_x if i < 0 else xs[-1] + sizes_x[-1] + ROAD + (i - blocks) * step_x)
                by = ys[j] if 0 <= j < blocks else (ys[0] + j * step_y if j < 0 else ys[-1] + sizes_y[-1] + ROAD + (j - blocks) * step_y)
                w = sizes_x[i] if 0 <= i < blocks else step_x - ROAD
                h = sizes_y[j] if 0 <= j < blocks else step_y - ROAD
                outer.append((bx, by, bx + w, by + h))
        ox0 = min(o[0] for o in outer) - ROAD if outer else self.extent[0]
        oy0 = min(o[1] for o in outer) - ROAD if outer else self.extent[1]
        ox1 = max(o[2] for o in outer) + ROAD if outer else self.extent[2]
        oy1 = max(o[3] for o in outer) + ROAD if outer else self.extent[3]

        # El suelo: asfalto en toda la ciudad, pasto más allá
        x0, y0, x1, y1 = ox0, oy0, ox1, oy1
        _cap(b, "asfalto", x0 - 20, y0 - 20, x1 + 20, y1 + 20, 0.0, tile=9.0)
        # Hasta donde el aire lo borra todo
        far = 20000
        for (ax0, ay0, ax1, ay1) in [(-far, -far, x0 - 20, far), (x1 + 20, -far, far, far),
                                     (x0 - 20, -far, x1 + 20, y0 - 20), (x0 - 20, y1 + 20, x1 + 20, far)]:
            # De un tono que el aire absorbe sin dejar borde: un pasto verde allá lejos sería
            # una franja de menos de un pixel, que parpadea cuando la cámara se mueve
            _cap(b, "lejania", ax0, ay0, ax1, ay1, 0.0, tile=50.0)

        self._markings(b)
        for i in range(blocks):
            for j in range(blocks):
                block = (xs[i], ys[j], xs[i] + sizes_x[i], ys[j] + sizes_y[j])
                center = np.array([(block[0] + block[2]) / 2, (block[1] + block[3]) / 2])
                downtown = math.exp(-np.linalg.norm(center) / 170)
                self._sidewalk(b, block)
                if i % plaza_every == 1 and j % plaza_every == 1:
                    self._plaza(b, block)
                elif downtown > 0.55 and rng.random() < 0.5:
                    self._towers(b, block, downtown)
                else:
                    self._perimeter(b, block, downtown)
        for block in outer:
            self._sidewalk(b, block)
            self._perimeter(b, block, 0.15, simple=True)
        self._street_life(b)
        meshes = b.build(self.materials(), atlases=self.atlas_keys(), zones=ZONES)
        for mesh in meshes:
            if not np.isfinite(TREE_DETAIL_DISTANCE):
                continue
            kind = mesh.name.split("@")[0]
            if kind in ("hojas_lejos", "corteza_lejos"):
                mesh.draw_range = (TREE_DETAIL_DISTANCE, np.inf)
            elif kind in ("hojas", "corteza"):
                mesh.draw_range = (0.0, TREE_DETAIL_DISTANCE)
        super().__init__(*meshes, **kwargs)

    # Materiales

    def atlas_keys(self) -> dict:
        """Cada clave de hojas y de corteza a la de su atlas, con su casilla en él"""
        keys = {}
        for i, kind in enumerate(LEAF_ATLAS):
            col, row = i % 4, i // 4

            def remap(uv, col=col, row=row):
                # Las filas del atlas van de arriba abajo; la v de las coordenadas, hacia arriba
                return np.stack([(col + uv[:, 0]) / 4, (3 - row + uv[:, 1]) / 4], axis=1)
            keys[f"hojas_{kind}"] = ("hojas", remap)
            keys[f"hojas_{kind}~lejos"] = ("hojas_lejos", remap)
        for i, kind in enumerate(BARK_ATLAS):
            def remap(uv, i=i):
                # Una tira: cada corteza a lo ancho de su casilla, repitiéndose a lo alto
                return np.stack([(i + np.clip(uv[:, 0], 0.002, 0.998)) / len(BARK_ATLAS), uv[:, 1]], axis=1)
            keys[f"corteza_{kind}"] = ("corteza", remap)
            keys[f"corteza_{kind}~lejos"] = ("corteza_lejos", remap)
        return keys

    def materials(self):
        t = self.textures
        m = {}
        m["hojas"] = (
            t.atlas_material("atlas_hojas", [(f"hojas_{k}", leaves, k) if k != "frond" else ("hojas_frond", frond) for k in LEAF_ATLAS], 4, 4, alpha_cutoff=0.5),
            dict(smooth_angle=np.pi, shadows=True),
        )
        m["corteza"] = (
            t.atlas_material("atlas_corteza", [(f"corteza_{k}", bark, k) for k in BARK_ATLAS], len(BARK_ATLAS), 1, normal_strength=1.4),
            dict(smooth_angle=np.pi, shadows=True),
        )
        # Los árboles de lejos: lo mismo, sin sombra propia, que la hacen los de cerca
        m["hojas_lejos"] = (m["hojas"][0], dict(smooth_angle=np.pi, shadows=False))
        m["corteza_lejos"] = (m["corteza"][0], dict(smooth_angle=np.pi, shadows=False))
        m.update({
            "asfalto": (t.material("asfalto", asphalt, normal_strength=0.6), dict(shadows=False, reflected=True)),
            "pintura": (t.material("pintura", paint, alpha_cutoff=0.5), dict(shadows=False)),
            "vereda": (t.material("vereda", concrete_slabs, normal_strength=0.8), dict(shadows=False, reflected=True)),
            "solera": (t.material("solera", granite), dict(shadows=False)),
            "pasto": (t.material("pasto", grass, normal_strength=0.8), dict(shadows=False)),
            "adoquin": (t.material("adoquin", pavers, normal_strength=0.8), dict(shadows=False, reflected=True)),
            "maicillo": (t.material("maicillo", gravel), dict(shadows=False)),
            "agua": (t.material("agua", water, normal_strength=0.4), dict(shadows=False, reflected=True)),
            "techo": (t.material("techo", roof), dict(shadows=True)),
            "metal": (PBRMaterial(color="#2c3035", roughness=0.4, metallic=0.85), dict(shadows=True, smooth_angle=np.pi)),
            "metal_claro": (PBRMaterial(color="#9aa0a6", roughness=0.35, metallic=0.9), dict(shadows=True, smooth_angle=np.pi)),
            "madera": (PBRMaterial(color="#7a5a3c", roughness=0.7), dict(shadows=True)),
            "hormigon_liso": (PBRMaterial(color="#b8b4ac", roughness=0.85), dict(shadows=True)),
            "toldo": (PBRMaterial(roughness=0.8), dict(shadows=True)),
            "luz": (PBRMaterial(color="#fff4dc", emissive="#fff1d0", emissive_strength=0.9, roughness=0.3), dict(shadows=False)),
            "semaforo": (PBRMaterial(color="#1a1a1a", roughness=0.5), dict(shadows=True)),
            "luz_roja": (PBRMaterial(color="#ff2010", emissive="#ff2010", emissive_strength=2.0), dict(shadows=False)),
            "luz_verde": (PBRMaterial(color="#20ff60", emissive="#20ff60", emissive_strength=2.0), dict(shadows=False)),
            "seto": (t.material("seto", leaves, "olmo", alpha_cutoff=0.5), dict(shadows=True, smooth_angle=np.pi)),
            "tierra": (PBRMaterial(color="#3b2e22", roughness=1.0), dict(shadows=False)),
            "lejania": (PBRMaterial(color="#7d8486", roughness=1.0), dict(shadows=False)),
        })
        for style in FACADES:
            m[f"fachada_{style}"] = (t.material(f"fachada_{style}", facade, style, normal_strength=1.2), dict(shadows=True, reflected=True))
        return m

    # Calles

    def _markings(self, b):
        """Línea central discontinua en cada calle, bordes de pista, pasos de cebra y líneas de
        detención en cada esquina"""
        x0, y0, x1, y1 = self.extent
        dash, gap, w = 3.0, 6.0, 0.15
        for horizontal, coords, (lo, hi) in ((True, self.streets_y, (x0, x1)), (False, self.streets_x, (y0, y1))):
            crossings = self.streets_x if horizontal else self.streets_y
            for c in coords:
                s = lo + 4
                while s < hi - 4:
                    # Nada dentro de los cruces
                    if not any(abs(s - k) < ROAD / 2 + WALK + 3 for k in crossings):
                        a, bb = s, s + dash
                        self._stripe(b, horizontal, c, a, bb, w)
                    s += dash + gap
                for k in crossings:
                    for sign in (-1, 1):
                        # Paso de cebra antes del cruce y línea de detención
                        edge = k + sign * (ROAD / 2 + 0.6)
                        for t in np.arange(-ROAD / 2 + 0.8, ROAD / 2 - 0.4, 1.1):
                            self._stripe(b, horizontal, c + t + 0.25, edge, edge + sign * 3.2, 0.5, along=True)
                        stop = edge + sign * 4.2
                        self._stripe(b, horizontal, c - sign * ROAD / 4 * (1 if horizontal else -1), stop, stop + sign * 0.4, ROAD / 2 - 0.6, along=True)

    def _stripe(self, b, horizontal, across, a, bb, width, along=False):
        """Una franja pintada sobre la calzada: a lo largo de una calle de `a` a `bb`, centrada
        en `across` y de ancho `width`"""
        lo, hi = min(a, bb), max(a, bb)
        if horizontal:
            P = np.array([[lo, across - width / 2, 0.012], [hi, across - width / 2, 0.012],
                          [hi, across + width / 2, 0.012], [lo, across + width / 2, 0.012]])
        else:
            P = np.array([[across - width / 2, lo, 0.012], [across + width / 2, lo, 0.012],
                          [across + width / 2, hi, 0.012], [across - width / 2, hi, 0.012]])
        rng = self.rng
        o = rng.random(2)
        U = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * np.array([max(hi - lo, width) / 3, 1]) + o
        b.add("pintura", P, [(0, 1, 2), (0, 2, 3)], U)

    def _sidewalk(self, b, block):
        """La vereda alrededor de la cuadra: su losa, la solera y, adentro, el suelo de la cuadra"""
        x0, y0, x1, y1 = block
        _cap(b, "vereda", x0, y0, x1, y1, CURB, tile=3.0)
        for (a, c) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
            P = np.array([[*a, 0.0], [*c, 0.0], [*c, CURB], [*a, CURB]])
            length = math.hypot(c[0] - a[0], c[1] - a[1])
            b.add("solera", P, [(0, 1, 2), (0, 2, 3)], [(0, 0), (length / 1.0, 0), (length / 1.0, CURB), (0, CURB)])

    def _street_life(self, b):
        """Árboles de una especie por calle, faroles y semáforos en las esquinas"""
        rng = self.rng
        x0, y0, x1, y1 = self.extent
        for horizontal, coords, crossings, (lo, hi) in ((True, self.streets_y, self.streets_x, (x0, x1)),
                                                         (False, self.streets_x, self.streets_y, (y0, y1))):
            for c in coords:
                species = STREET_SPECIES[int(rng.integers(len(STREET_SPECIES)))]
                spacing = rng.uniform(11, 15)
                for side in (-1, 1):
                    offset = c + side * (ROAD / 2 + 1.3)
                    s = lo + 6
                    k = 0
                    while s < hi - 6:
                        if not any(abs(s - q) < ROAD / 2 + 8 for q in crossings):
                            p = (s, offset) if horizontal else (offset, s)
                            if k % 1 == 0 and rng.random() < 0.92:
                                self.trees.place(b, species, [p[0], p[1], CURB], rng, scale=rng.uniform(0.75, 1.0))
                                _cap(b, "tierra", p[0] - 0.7, p[1] - 0.7, p[0] + 0.7, p[1] + 0.7, CURB + 0.005)
                            if k % 3 == 1:
                                lamp = (s + spacing / 2, c + side * (ROAD / 2 + 0.5)) if horizontal else (c + side * (ROAD / 2 + 0.5), s + spacing / 2)
                                self._lamp(b, lamp, -side, horizontal)
                        s += spacing
                        k += 1
        # Semáforos en dos esquinas de cada cruce
        for x in self.streets_x:
            for y in self.streets_y:
                for sx, sy in ((1, 1), (-1, -1)):
                    self._traffic_light(b, (x + sx * (ROAD / 2 + 0.6), y + sy * (ROAD / 2 + 0.6)), rng)

    def _lamp(self, b, p, toward, horizontal):
        h = 7.5
        p = np.array([p[0], p[1], CURB])
        pole, f, u = tube([p, p + [0, 0, h]], [0.09, 0.06], sides=8)
        b.add("metal", pole, f, u)
        reach = np.array([0, toward * 1.4, 0]) if horizontal else np.array([toward * 1.4, 0, 0])
        arm, f, u = tube([p + [0, 0, h], p + [0, 0, h + 0.25] + reach], [0.05, 0.04], sides=6)
        b.add("metal", arm, f, u)
        head = p + [0, 0, h + 0.15] + reach * 1.05
        _box(b, "metal", head + [0, 0, 0.05], (0.7, 0.7, 0.12) if True else None)
        _box(b, "luz", head - [0, 0, 0.03], (0.55, 0.55, 0.04))

    def _traffic_light(self, b, p, rng):
        p = np.array([p[0], p[1], CURB])
        pole, f, u = tube([p, p + [0, 0, 3.4]], [0.07, 0.06], sides=8)
        b.add("metal", pole, f, u)
        _box(b, "semaforo", p + [0, 0, 3.9], (0.32, 0.3, 0.95))
        lit = "luz_roja" if rng.random() < 0.5 else "luz_verde"
        z = 4.18 if lit == "luz_roja" else 3.62
        for dx, dy in ((0.17, 0), (-0.17, 0), (0, 0.16), (0, -0.16)):
            _box(b, lit, p + [dx * 1.0, dy * 1.0, z], (0.02 + abs(dy) * 1.2, 0.02 + abs(dx) * 1.2, 0.18) if False else (0.2 if dy else 0.02, 0.2 if dx else 0.02, 0.2))

    # Edificios

    def _perimeter(self, b, block, downtown, simple=False):
        """Una cuadra de edificios pegados unos a otros a lo largo de sus cuatro lados, con un
        patio al medio"""
        rng = self.rng
        x0, y0, x1, y1 = block
        x0, y0, x1, y1 = x0 + WALK, y0 + WALK, x1 - WALK, y1 - WALK
        depth = rng.uniform(15, 22)
        # Lados: norte y sur de punta a punta; este y oeste entre ellos
        sides = [
            ("S", (x0, y0, x1, y0 + depth)), ("N", (x0, y1 - depth, x1, y1)),
            ("W", (x0, y0 + depth, x0 + depth, y1 - depth)), ("E", (x1 - depth, y0 + depth, x1, y1 - depth)),
        ]
        _cap(b, "pasto", x0 + depth, y0 + depth, x1 - depth, y1 - depth, CURB + 0.01, tile=6)
        for face, (ax0, ay0, ax1, ay1) in sides:
            along_x = face in ("S", "N")
            lo, hi = (ax0, ax1) if along_x else (ay0, ay1)
            s = lo
            while hi - s > 4:
                style = rng.choice(["ladrillo", "estuco", "piedra", "hormigon", "paneles", "estuco", "ladrillo"] + (["vidrio", "paneles"] if downtown > 0.4 else []))
                bay_w = FACADES[style][0]
                width = bay_w * int(rng.integers(3, 8))
                if hi - (s + width) < 7:
                    width = hi - s
                lot = (s, ay0, s + width, ay1) if along_x else (ax0, s, ax1, s + width)
                floors = int(np.clip(rng.normal(3 + 14 * downtown, 2 + 4 * downtown), 2, 30))
                self._building(b, lot, face, style, floors, rng, simple=simple)
                s += width

    def _towers(self, b, block, downtown):
        """Una o dos torres de vidrio sobre una base, con una explanada alrededor"""
        rng = self.rng
        x0, y0, x1, y1 = block
        x0, y0, x1, y1 = x0 + WALK, y0 + WALK, x1 - WALK, y1 - WALK
        _cap(b, "adoquin", x0, y0, x1, y1, CURB + 0.01, tile=10)
        count = 1 if rng.random() < 0.5 else 2
        w = (x1 - x0) / count
        for k in range(count):
            cx = x0 + w * (k + 0.5) + rng.uniform(-4, 4)
            cy = (y0 + y1) / 2 + rng.uniform(-6, 6)
            sx, sy = rng.uniform(22, min(34, w - 10)), rng.uniform(24, 36)
            floors = int(rng.uniform(18, 45) * (0.6 + 0.5 * downtown))
            style = rng.choice(["vidrio", "vidrio", "paneles", "hormigon"])
            lot = (cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2)
            self._building(b, lot, "S", style, floors, rng, podium=True)
            # Árboles en la explanada
            for _ in range(int(rng.integers(3, 8))):
                p = (rng.uniform(x0 + 3, x1 - 3), rng.choice([rng.uniform(y0 + 3, lot[1] - 3), rng.uniform(lot[3] + 3, y1 - 3)]))
                if lot[1] - 3 > y0 + 3 and lot[3] + 3 < y1 - 3:
                    self.trees.place(b, rng.choice(PLAZA_SPECIES), [p[0], p[1], CURB], rng, scale=rng.uniform(0.7, 1.0))

    def _building(self, b, lot, face, style, floors, rng, podium=False, simple=False):
        x0, y0, x1, y1 = lot
        bay_w, floor_h, _, _ = FACADES[style]
        key = f"fachada_{style}"
        tint = np.array(WALL_TINTS[style][int(rng.integers(len(WALL_TINTS[style])))]) * rng.uniform(0.92, 1.05)
        tint = np.clip(tint, 0, 1)
        ground_h = 4.6
        z = CURB
        shop = style != "vidrio" and (rng.random() < 0.75 or podium)
        if shop:
            # Planta baja de locales hacia la calle; el resto de la planta baja, del estilo
            faces_shop = {"S": (True, False, False, False), "E": (False, True, False, False),
                          "N": (False, False, True, False), "W": (False, False, False, True)}[face]
            _walls(b, "fachada_local", x0, y0, x1, y1, z, z + ground_h, "local", (1, 1, 1), faces=faces_shop)
            _walls(b, key, x0, y0, x1, y1, z, z + ground_h, style, tint, v0=z - 0.6, faces=tuple(not f for f in faces_shop))
            # Toldos sobre algunos locales
            if rng.random() < 0.5 and not simple:
                color = [(0.55, 0.1, 0.1), (0.1, 0.3, 0.2), (0.15, 0.2, 0.4), (0.7, 0.6, 0.45)][int(rng.integers(4))]
                ext = 1.6
                if face == "S":
                    _box(b, "toldo", ((x0 + x1) / 2, y0 - ext / 2, z + ground_h - 0.9), (x1 - x0 - 1, ext, 0.12), color=color)
                elif face == "N":
                    _box(b, "toldo", ((x0 + x1) / 2, y1 + ext / 2, z + ground_h - 0.9), (x1 - x0 - 1, ext, 0.12), color=color)
                elif face == "W":
                    _box(b, "toldo", (x0 - ext / 2, (y0 + y1) / 2, z + ground_h - 0.9), (ext, y1 - y0 - 1, 0.12), color=color)
                else:
                    _box(b, "toldo", (x1 + ext / 2, (y0 + y1) / 2, z + ground_h - 0.9), (ext, y1 - y0 - 1, 0.12), color=color)
            z += ground_h
            floors = max(floors - 1, 1)
        top = z + floors * floor_h
        setback = floors > 12 and rng.random() < 0.6
        body_top = top if not setback else z + int(floors * rng.uniform(0.6, 0.8)) * floor_h
        _walls(b, key, x0, y0, x1, y1, z, body_top, style, tint, v0=z)
        self._roof(b, x0, y0, x1, y1, body_top, tint, style, rng, small=setback or simple)
        if setback:
            inset = min((x1 - x0), (y1 - y0)) * rng.uniform(0.12, 0.22)
            _walls(b, key, x0 + inset, y0 + inset, x1 - inset, y1 - inset, body_top, top, style, tint, v0=z)
            self._roof(b, x0 + inset, y0 + inset, x1 - inset, y1 - inset, top, tint, style, rng)
        # Balcones en los residenciales: losas con baranda en algunos vanos
        if style in ("ladrillo", "estuco") and rng.random() < 0.55 and not simple:
            self._balconies(b, lot, face, style, z, body_top, rng)

    def _roof(self, b, x0, y0, x1, y1, z, tint, style, rng, small=False):
        """Techo plano con su antepecho y, encima, equipos: aire acondicionado, estanques"""
        _cap(b, "techo", x0, y0, x1, y1, z, tile=6)
        trim = "hormigon_liso" if style != "vidrio" else "metal"
        for (cx, cy, sx, sy) in (((x0 + x1) / 2, y0 + 0.15, x1 - x0, 0.3), ((x0 + x1) / 2, y1 - 0.15, x1 - x0, 0.3),
                                 (x0 + 0.15, (y0 + y1) / 2, 0.3, y1 - y0), (x1 - 0.15, (y0 + y1) / 2, 0.3, y1 - y0)):
            _box(b, trim, (cx, cy, z + 0.5), (sx + 0.1, sy + 0.1, 1.0), color=tint if trim == "hormigon_liso" else (1, 1, 1))
        if small:
            return
        for _ in range(int(rng.integers(0, 4))):
            sx, sy, sz = rng.uniform(1.5, 4), rng.uniform(1.5, 4), rng.uniform(1, 2.5)
            cx = rng.uniform(x0 + sx / 2 + 1, max(x0 + sx / 2 + 1.1, x1 - sx / 2 - 1))
            cy = rng.uniform(y0 + sy / 2 + 1, max(y0 + sy / 2 + 1.1, y1 - sy / 2 - 1))
            _box(b, "metal_claro" if rng.random() < 0.5 else "hormigon_liso", (cx, cy, z + sz / 2), (sx, sy, sz))
        if rng.random() < 0.3:
            c = (rng.uniform(x0 + 3, max(x0 + 3.1, x1 - 3)), rng.uniform(y0 + 3, max(y0 + 3.1, y1 - 3)))
            tank, f, u = tube([[c[0], c[1], z], [c[0], c[1], z + 3]], [1.3, 1.3], sides=12)
            b.add("madera", tank, f, u)
            _cap(b, "techo", c[0] - 1.3, c[1] - 1.3, c[0] + 1.3, c[1] + 1.3, z + 3.0, tile=3)

    def _balconies(self, b, lot, face, style, z0, z1, rng):
        x0, y0, x1, y1 = lot
        bay_w, floor_h, _, _ = FACADES[style]
        length = (x1 - x0) if face in ("S", "N") else (y1 - y0)
        start = ((length / bay_w) % 1) * bay_w / 2
        bays = [k for k in range(int(length // bay_w)) if rng.random() < 0.5]
        for f in range(int((z1 - z0) // floor_h)):
            if f == 0:
                continue
            z = z0 + f * floor_h
            for k in bays:
                s = start + (k + 0.5) * bay_w
                w = bay_w * 0.8
                if face == "S":
                    c, size = (x0 + s, y0 - 0.6, z), (w, 1.2, 0.15)
                    rail_c, rail_s = (x0 + s, y0 - 1.17, z + 0.55), (w, 0.04, 1.0)
                elif face == "N":
                    c, size = (x0 + s, y1 + 0.6, z), (w, 1.2, 0.15)
                    rail_c, rail_s = (x0 + s, y1 + 1.17, z + 0.55), (w, 0.04, 1.0)
                elif face == "W":
                    c, size = (x0 - 0.6, y0 + s, z), (1.2, w, 0.15)
                    rail_c, rail_s = (x0 - 1.17, y0 + s, z + 0.55), (0.04, w, 1.0)
                else:
                    c, size = (x1 + 0.6, y0 + s, z), (1.2, w, 0.15)
                    rail_c, rail_s = (x1 + 1.17, y0 + s, z + 0.55), (0.04, w, 1.0)
                _box(b, "hormigon_liso", c, size)
                _box(b, "metal", rail_c, rail_s)

    # Plazas

    def _plaza(self, b, block):
        """Una plaza: adoquines, prados con su solera, senderos de maicillo en cruz y en
        diagonal, una pila al centro, bancas, faroles y muchos árboles de muchas especies"""
        rng = self.rng
        x0, y0, x1, y1 = block
        x0, y0, x1, y1 = x0 + WALK, y0 + WALK, x1 - WALK, y1 - WALK
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        _cap(b, "adoquin", x0, y0, x1, y1, CURB + 0.005, tile=8)
        path = 4.0
        # Cuatro prados entre los senderos en cruz
        for (ax0, ay0, ax1, ay1) in [(x0 + 3, y0 + 3, cx - path / 2, cy - path / 2), (cx + path / 2, y0 + 3, x1 - 3, cy - path / 2),
                                     (x0 + 3, cy + path / 2, cx - path / 2, y1 - 3), (cx + path / 2, cy + path / 2, x1 - 3, y1 - 3)]:
            _box(b, "solera", ((ax0 + ax1) / 2, (ay0 + ay1) / 2, CURB + 0.1), (ax1 - ax0, ay1 - ay0, 0.2), tile=(1, 1))
            _cap(b, "pasto", ax0 + 0.15, ay0 + 0.15, ax1 - 0.15, ay1 - 0.15, CURB + 0.205, tile=5)
            # Sendero diagonal de maicillo a través del prado
            d = np.array([ax1 - ax0, ay1 - ay0])
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * 1.0
            a, c = np.array([ax0, ay0]), np.array([ax1, ay1])
            P = np.array([[*(a - n), CURB + 0.21], [*(c - n), CURB + 0.21], [*(c + n), CURB + 0.21], [*(a + n), CURB + 0.21]])
            b.add("maicillo", P, [(0, 1, 2), (0, 2, 3)], P[:, :2] / 3)
            # Setos en los bordes de algunos prados
            if rng.random() < 0.6:
                for (hx, hy, hw, hd) in (((ax0 + ax1) / 2, ay0 + 0.6, ax1 - ax0 - 1.2, 0.8), ((ax0 + ax1) / 2, ay1 - 0.6, ax1 - ax0 - 1.2, 0.8)):
                    self._hedge(b, (hx, hy), (hw, hd), CURB + 0.2)
            # Árboles en el prado, de varias especies
            for _ in range(int((ax1 - ax0) * (ay1 - ay0) / 140)):
                p = (rng.uniform(ax0 + 2, ax1 - 2), rng.uniform(ay0 + 2, ay1 - 2))
                if abs(np.cross(np.append(c - a, 0), np.append(np.array(p) - a, 0))[2]) / np.linalg.norm(c - a) < 3:
                    continue
                self.trees.place(b, PLAZA_SPECIES[int(rng.integers(len(PLAZA_SPECIES)))], [p[0], p[1], CURB + 0.2], rng, scale=rng.uniform(0.8, 1.1))
        # Pila al centro
        r = 4.5
        basin, f, u = tube([[cx, cy, CURB], [cx, cy, CURB + 0.7]], [r, r], sides=36, u_scale=12, v_scale=2)
        b.add("solera", basin, f, u)
        inner, f, u = tube([[cx, cy, CURB + 0.7], [cx, cy, CURB + 0.2]], [r - 0.35, r - 0.35], sides=36, u_scale=12, v_scale=2)
        b.add("solera", inner, f, u)
        ring_t = np.linspace(0, 2 * np.pi, 37)
        rim = []
        for t in ring_t:
            rim += [[cx + r * np.cos(t), cy + r * np.sin(t), CURB + 0.7], [cx + (r - 0.35) * np.cos(t), cy + (r - 0.35) * np.sin(t), CURB + 0.7]]
        rim = np.array(rim)
        faces = [(2 * i, 2 * i + 2, 2 * i + 1) for i in range(36)] + [(2 * i + 1, 2 * i + 2, 2 * i + 3) for i in range(36)]
        b.add("solera", rim, faces, rim[:, :2] / 1.0)
        disc = [[cx, cy, CURB + 0.55]] + [[cx + (r - 0.35) * np.cos(t), cy + (r - 0.35) * np.sin(t), CURB + 0.55] for t in ring_t]
        disc = np.array(disc)
        b.add("agua", disc, [(0, i, i + 1) for i in range(1, 37)], disc[:, :2] / 4)
        column, f, u = tube([[cx, cy, CURB + 0.5], [cx, cy, CURB + 2.2]], [0.5, 0.35], sides=16)
        b.add("solera", column, f, u)
        bowl, f, u = tube([[cx, cy, CURB + 2.2], [cx, cy, CURB + 2.5]], [0.5, 1.4], sides=24)
        b.add("solera", bowl, f, u)
        # Bancas y faroles a lo largo de los senderos
        for k in range(8):
            a = k * np.pi / 4 + np.pi / 8
            p = (cx + 8.5 * np.cos(a), cy + 8.5 * np.sin(a))
            self._bench(b, p, a + np.pi / 2)
        for (px, py) in ((cx, y0 + 8), (cx, y1 - 8), (x0 + 8, cy), (x1 - 8, cy), (cx + 10, cy + 10), (cx - 10, cy - 10)):
            self._lamp(b, (px + 2.6, py), 0, True)

    def _hedge(self, b, center, size, z):
        """Un seto: una caja de follaje recortado, tarjetas de hojas sobre una caja verde"""
        rng = self.rng
        w, d = size
        h = rng.uniform(0.8, 1.3)
        _box(b, "seto", (center[0], center[1], z + h / 2), (w, d, h), tile=(1.2, 1.2), color=(0.55, 0.8, 0.5))

    def _bench(self, b, p, angle):
        c, s = np.cos(angle), np.sin(angle)
        for dz, depth, offset in ((0.45, 0.45, 0.0), (0.85, 0.08, -0.22)):
            center = np.array([p[0] - s * offset, p[1] + c * offset, CURB + dz])
            size = np.array([1.8, depth, 0.06 if depth > 0.1 else 0.4])
            pts, f, u = box([0, 0, 0], size)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            b.add("madera", pts @ rot.T + center, f, u)
        for k in (-0.75, 0.75):
            center = np.array([p[0] + c * k, p[1] + s * k, CURB + 0.22])
            pts, f, u = box(center, (0.08, 0.5, 0.44))
            b.add("metal", pts, f, u)

    # Por dónde andar

    def lane_route(self, street: int, horizontal: bool, start: float, end: float, turn: tuple | None = None) -> np.ndarray:
        """
        Puntos por la pista derecha de una calle, del eje `street` de las horizontales (y) o
        de las verticales (x), de `start` a `end`; con `turn` = (cruce, nueva dirección) dobla
        en ese cruce hacia la calle que lo atraviesa, por un arco
        """
        lane = ROAD / 4
        c = (self.streets_y if horizontal else self.streets_x)[street]
        direction = 1 if end > start else -1
        # A la derecha de quien va: hacia -y yendo al este, etc.
        if horizontal:
            offset = np.array([0, -lane * direction])
            p0 = np.array([start, c]) + offset
            p1 = np.array([end, c]) + offset
        else:
            offset = np.array([lane * direction, 0])
            p0 = np.array([c, start]) + offset
            p1 = np.array([c, end]) + offset
        points = [p0, p1]
        if turn is not None:
            crossing, new_end = turn
            k = (self.streets_x if horizontal else self.streets_y)[crossing]
            new_dir = 1 if new_end > (c) else -1
            if horizontal:
                corner_in = np.array([k - direction * 9, c]) + offset
                new_offset = np.array([lane * new_dir, 0])
                corner_out = np.array([k, c + new_dir * 9]) + new_offset
                end_point = np.array([k, new_end]) + new_offset
            else:
                corner_in = np.array([c, k - direction * 9]) + offset
                new_offset = np.array([0, -lane * new_dir])
                corner_out = np.array([c + new_dir * 9, k]) + new_offset
                end_point = np.array([new_end, k]) + new_offset
            corner = corner_in + (corner_out - corner_in) * 0 + np.array([corner_out[0] - corner_in[0], 0]) if horizontal else None
            # Un arco de cuarto de círculo entre la entrada y la salida del cruce
            pivot = np.array([corner_in[0], corner_out[1]]) if horizontal else np.array([corner_out[0], corner_in[1]])
            arc = []
            r_in = corner_in - pivot
            r_out = corner_out - pivot
            a0, a1 = math.atan2(r_in[1], r_in[0]), math.atan2(r_out[1], r_out[0])
            da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            radius = (np.linalg.norm(r_in) + np.linalg.norm(r_out)) / 2
            for t in np.linspace(0, 1, 12):
                a = a0 + da * t
                arc.append(pivot + radius * np.array([math.cos(a), math.sin(a)]))
            points = [p0, corner_in] + arc[1:-1] + [corner_out, end_point]
        return np.array([[x, y, 0.0] for x, y in points])
