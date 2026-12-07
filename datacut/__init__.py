import sys

try:
    from importlib.metadata import version, PackageNotFoundError
except ImportError:  # For Python <3.8 fallback
    from importlib_metadata import version, PackageNotFoundError  # type: ignore

try:
    __version__ = version("datacut")
except PackageNotFoundError:
    __version__ = "unknown"


from datacut.config import manim_config

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datacut.typing import *

from datacut.constants import *

from datacut.window import *

# The browser-only scene runner is intentionally absent on native platforms.
if sys.platform == "emscripten":
    from datacut.window import run_scene_from_class

from datacut.animation.animation import *
from datacut.animation.composition import *
from datacut.animation.creation import *
from datacut.animation.fading import *
from datacut.animation.growing import *
from datacut.animation.indication import *
from datacut.animation.movement import *
from datacut.animation.numbers import *
from datacut.animation.physics import *
from datacut.animation.rotation import *
from datacut.animation.specialized import *
from datacut.animation.code_diff import *
from datacut.animation.transform import *
from datacut.animation.transform_matching_parts import *
from datacut.animation.update import *

from datacut.camera.camera import *
from datacut.camera.cinematography import CameraPath, KeyframePath, DepthOfField, Haze, RotationalBlur, CameraShake

from datacut.mobject.boolean_ops import *
from datacut.mobject.charts import *
from datacut.mobject.changing import *
from datacut.mobject.coordinate_systems import *
from datacut.mobject.fractals import *
from datacut.mobject.frame import *
from datacut.mobject.functions import *
from datacut.mobject.geometry import *
from datacut.mobject.interactive import *
from datacut.mobject.matrix import *
from datacut.mobject.mobject import *
from datacut.mobject.mobject_update_utils import *
from datacut.mobject.number_line import *
from datacut.mobject.numbers import *
from datacut.mobject.probability import *
from datacut.mobject.shape_matchers import *
from datacut.mobject.subtitles import *
from datacut.mobject.svg.brace import *
from datacut.mobject.svg.drawings import *
from datacut.mobject.svg.string_mobject import *
from datacut.mobject.svg.svg_mobject import *
from datacut.mobject.svg.special_tex import *
from datacut.mobject.svg.tex_mobject import *
from datacut.mobject.svg.text_mobject import *
from datacut.mobject.svg.typst_mobject import *
from datacut.mobject.three_dimensions import *
from datacut.mobject.types.dot_cloud import *
from datacut.mobject.types.image_mobject import *
from datacut.mobject.types.point_cloud_mobject import *
from datacut.mobject.types.shader_mobject import *
from datacut.mobject.types.surface import *
from datacut.mobject.types.video_mobject import *
from datacut.mobject.types.vectorized_mobject import *
from datacut.mobject.value_tracker import *
from datacut.mobject.vector_field import *
from datacut.mobject.mesh3d import *
from datacut.mobject.materials import *
from datacut.mobject.lights import *
from datacut.mobject.model import *

from datacut.scene.interactive_scene import *
from datacut.scene.presentation_scene import *
from datacut.scene.scene import *
from datacut.scene.safe_zones import *
from datacut.scene.sound import *
from datacut.scene.sfx import *
from datacut.scene.transcript import *
from datacut.scene.scene_task import *

from datacut.renderer.shader_source import get_colormap_code
from datacut.renderer.uniform_block import *

from datacut.utils.vfx_presets import *
from datacut.utils.browser_fonts import *
from datacut.utils.bezier import *
from datacut.utils.cache import *
from datacut.utils.color import *
from datacut.utils.dict_ops import *
from datacut.utils.debug import *
from datacut.utils.directories import *
from datacut.utils.file_ops import *
from datacut.utils.images import *
from datacut.utils.iterables import *
from datacut.utils.paths import *
from datacut.utils.rate_functions import *
from datacut.utils.simple_functions import *
from datacut.utils.sounds import *
from datacut.utils.space_ops import *
from datacut.utils.svg_export import *
from datacut.utils.tex import *

from datacut.reactive import *
from datacut.css import *
from datacut.layout import *

from datacut.brand import Brand
from datacut.brand_components import BrandTitleCard, BrandIntro, BrandOutro
from datacut.scene.publishing import export_vertical, VerticalExportResult
from datacut.scene.safe_zones import fit_to_safe_zone, vertical_camera_framing


