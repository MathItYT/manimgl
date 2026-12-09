"""
Depth peeling: see-through surfaces blended right whatever order they, or their triangles,
come in.

Blending is not commutative, so what can be seen through has to be blended nearest first or
furthest first, which ordering surfaces or their triangles by distance only approximates: a
cube resting on a floor, two planes crossing, a torus folding over itself, each comes out
wrong in some place whatever single order is picked. Peeling orders fragments, not triangles.
Each pass finds, for every pixel, the nearest see-through fragment behind the one the pass
before found, which is that pixel's next layer, and blends it under what the earlier passes
gathered:

    clear prev to 0
    for each layer:
        peel: every see-through surface, keeping only fragments in front of what is opaque
            there and behind prev; the nearest of them, which the depth test leaves, is this
            layer, its color written as it is and its depth becoming prev
        blend that layer under what is gathered so far
    lay what is gathered over the frame

Two depth buffers take turns being this layer's and the one before's. A fragment writes its
own depth as the shader sees it, so that the next layer compares like with like: the depth the
hardware works out at each sample differs from it by however much the surface slopes across a
fraction of a pixel, which no tolerance can tell apart from a layer just behind. With several
samples, the fragment is shaded once for the pixel and tested against the layer before at each
sample, keeping the samples it lies behind, so that edges are antialiased without shading every
sample.

It costs a pass over the see-through surfaces per layer, and a blend over the screen, which is
what everything below is about keeping down, with no setting to tune:

- Nothing at all is spent on a frame with nothing see-through tested for depth.
- Every pass is cut down by a scissor to where the see-through surfaces fall on screen.
- As many layers are drawn as there are, plus one to spare. How many there are is counted on
  the gpu by an occlusion query around each peel, and read back a frame or two later, without
  waiting on it; the spare layer, when anything is found in it, says more are needed, and the
  next frame draws as many as it may. Whenever what is peeled changes, as when a surface is
  added, the count starts again from as many as it may.
- A layer shades only what is still behind the layers before, fewer fragments each time; one
  beyond the last which holds anything shades nothing, every fragment being thrown away by the
  test against the layer before.

What is peeled, see DepthPeeler.takes: a see-through surface tested for depth, not fixed in the
frame and with no effects of its own. A see-through VMobject is still drawn as before, without
writing depth, so it shows behind every peeled surface; a see-through Mesh3D keeps its own way,
showing only its nearest layer, see MeshDrawing.
"""
from __future__ import annotations

import re
import sys
from collections import deque

import numpy as np
import wgpu

from datacut.renderer.gpu import RenderPass
from datacut.renderer.pipeline import COLOR_FORMAT
from datacut.renderer.shader_source import MOBJECT_GROUP
from datacut.renderer.shader_source import RESOURCE_GROUP
from datacut.renderer.shader_source import read_shader_file

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Sequence
    from datacut.renderer.drawing import Drawing
    from datacut.renderer.gpu import Gpu


PEEL_DEPTH_FORMAT = wgpu.TextureFormat.depth24plus_stencil8
PEEL_GROUP = 3
# The most layers a pixel is peeled to by default; adaptive occlusion queries keep simple
# scenes at 2-5 layers while allowing deep translucent stacks up to 16 layers without clipping
MAX_LAYERS = 16
# How much nearer than the layer before a fragment may sit and still count as that layer
# rather than a new one: ~8 ULPs of 24-bit depth, against the same fragment reading back
# a hair apart from what was written for it
SAME_LAYER = 5.0e-7
# Pixels added around the scissor, for antialiasing reaching past a silhouette
SCISSOR_MARGIN = 2
# Read back no sooner than this many frames after being drawn, see DepthPeeler.read_counts
READBACK_LAG = 2

# Blends a premultiplied color in under what is already there, nearest layer first
UNDER = {
    "color": {
        "src_factor": wgpu.BlendFactor.one_minus_dst_alpha,
        "dst_factor": wgpu.BlendFactor.one,
        "operation": wgpu.BlendOperation.add,
    },
    "alpha": {
        "src_factor": wgpu.BlendFactor.one_minus_dst_alpha,
        "dst_factor": wgpu.BlendFactor.one,
        "operation": wgpu.BlendOperation.add,
    },
}
# Lays a premultiplied color over what is there, as pipeline.BLEND does a straight one
OVER = {
    "color": {
        "src_factor": wgpu.BlendFactor.one,
        "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
        "operation": wgpu.BlendOperation.add,
    },
    "alpha": {
        "src_factor": wgpu.BlendFactor.one,
        "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
        "operation": wgpu.BlendOperation.add,
    },
}


_FS_MAIN = re.compile(
    r"@fragment\s+fn\s+fs_main\s*\(\s*in\s*:\s*VertexOutput\s*,?\s*\)\s*->\s*@location\(0\)\s*vec4f"
)
_VERTEX_OUTPUT = re.compile(r"struct\s+VertexOutput\s*\{[^}]*\}")
_POSITION = re.compile(r"@builtin\(position\)\s+position\s*:\s*vec4f")

_PEEL_ENTRIES = """
// Depth peeling, see renderer.depth_peeling
@group(3) @binding(0) var peel_opaque_depth: {texture};
@group(3) @binding(1) var peel_prev_depth: {texture};

struct PeelOutput {{
    // Premultiplied, for blending under the layers in front of it
    @location(0) color: vec4f,
    // Its depth as the shader sees it, which the next layer compares against
    @builtin(frag_depth) depth: f32,{mask_field}
}}

// A fragment in front of what is opaque and behind the layer before, the nearest of which the
// depth test leaves as this layer
@fragment
fn fs_peel(in: VertexOutput) -> PeelOutput {{
    clip_test(in.clip_distances);
    let pixel = vec2i(in.position.xy);
    let z = in.position.z;
{test}
    let color = peel_shade(in);
    if (color.a <= 0.001) {{
        discard;
    }}
    var out: PeelOutput;
    out.color = vec4f(color.rgb * color.a, color.a);
    out.depth = z;{mask_out}
    return out;
}}
"""

_SINGLE_TEST = """    if (z >= textureLoad(peel_opaque_depth, pixel, 0)
        || z <= textureLoad(peel_prev_depth, pixel, 0) + {same_layer}) {{
        discard;
    }}"""

_MULTI_TEST = """    // The samples it lies behind the layer before at, and in front of what is opaque
    var mask = 0u;
    for (var index = 0; index < {samples}; index++) {{
        if (z < textureLoad(peel_opaque_depth, pixel, index)
            && z > textureLoad(peel_prev_depth, pixel, index) + {same_layer}) {{
            mask |= 1u << u32(index);
        }}
    }}
    if (mask == 0u) {{
        discard;
    }}"""


def peel_shader_code(code: str, samples: int) -> str | None:
    """
    A surface shader made over for depth peeling, or None where it is not one this knows how
    to make over: one whose fragment shader is `fs_main(in: VertexOutput) -> @location(0) vec4f`
    and whose VertexOutput holds its position and clip distances.

    Its fragment shader becomes a plain function, called by the entry point added, fs_peel,
    once a fragment is found to belong to the layer being peeled. With several samples it is
    tested against the layer before at each sample, and keeps only those, see the module's
    docstring.
    """
    struct = _VERTEX_OUTPUT.findall(code)
    if len(struct) != 1 or len(_FS_MAIN.findall(code)) != 1:
        return None
    if "clip_distances" not in struct[0] or not _POSITION.search(struct[0]):
        return None
    code = _FS_MAIN.sub("fn peel_shade(in: VertexOutput) -> vec4f", code)
    multisampled = samples > 1
    same_layer = f"{SAME_LAYER:.3e}"
    test = (_MULTI_TEST if multisampled else _SINGLE_TEST).format(samples=samples, same_layer=same_layer)
    return code + _PEEL_ENTRIES.format(
        texture="texture_depth_multisampled_2d" if multisampled else "texture_depth_2d",
        mask_field="\n    @builtin(sample_mask) mask: u32," if multisampled else "",
        mask_out="\n    out.mask = mask;" if multisampled else "",
        test=test,
    )


class DepthPeeler(object):
    """
    Draws what can be seen through, layer by layer, see the module's docstring. One per
    renderer, keeping what it draws into from frame to frame, and made again only when the
    frame's size or samples change.
    """

    def __init__(self, gpu: Gpu, max_layers: int = MAX_LAYERS):
        self.gpu = gpu
        self.max_layers = int(max_layers)
        self.shape: tuple | None = None
        self.pipelines: dict[tuple, Any] = {}
        self.layouts: dict[tuple, Any] = {}
        self.opaque_views: dict[int, tuple[Any, Any]] = {}
        self.peel_groups: dict[tuple, Any] = {}
        # The peel bundles, one for each depth buffer tested against, and what they bind
        self.bundle_key: tuple | None = None
        self.bundled: list[Any] = []
        # How many layers the last count read back found, None until one has been, see
        # layer_count; what was being peeled then; and the previous screen-space overlap depth
        self.needed: int | None = None
        self.signature: tuple | None = None
        self.prev_overlap: int = 0
        # Buffers holding counts on their way back, with how many layers each frame drew and
        # what it was peeling, oldest first; and those free to take the next
        self.pending: deque = deque()
        self.free: list[Any] = []
        self.query_set: Any = None
        self.resolve_buffer: Any = None
        # What the last frame did, for whoever wants to know, see tests and benchmarks
        self.stats = {"layers": 0, "pixels": 0, "drawings": 0}

    def set_max_layers(self, max_layers: int) -> None:
        """Changes the maximum layer budget and reallocates occlusion query resources if needed."""
        max_layers = max(1, int(max_layers))
        if max_layers == self.max_layers:
            return
        self.max_layers = max_layers
        self.needed = None
        self.query_set = None
        self.resolve_buffer = None
        self.pending.clear()
        self.free.clear()

    # What is peeled

    @staticmethod
    def takes(drawing: Drawing, has_effects: bool, samples: int) -> bool:
        """
        Whether a drawing is peeled rather than drawn the ordinary way: a see-through surface,
        3D mesh, or 2D/3D VMobject tested for depth, not fixed in the frame, with no effects of
        its own, and drawn by shaders peeling can make over
        """
        if not getattr(drawing, "peels", False) or not drawing.depth_test or has_effects:
            return False
        mob = drawing.mobject
        if getattr(mob, "is_opaque", lambda: True)():
            return False
        names = mob.uniforms.array.dtype.names
        if "is_fixed_in_frame" in names and bool(mob.uniforms["is_fixed_in_frame"]):
            return False
        if drawing.records <= 0:
            return False
        if getattr(drawing, "peel_mode", "main") == "vmobject":
            return (
                drawing.material.peel_module(samples, "fill") is not None
                and drawing.material.peel_module(samples, "stroke") is not None
            )
        return drawing.material.peel_module(samples, "main") is not None

    # Drawing

    def render(self, encoder: Any, drawings: Sequence[Drawing], target_view: Any, depth_view: Any) -> bool:
        """
        Peels `drawings` against what is opaque in `depth_view`, the frame's depth, and lays
        them over `target_view`, the frame as drawn so far with one sample to a pixel. Returns
        whether anything was drawn, nothing being where nothing falls on screen
        """
        self.read_counts()
        depth_texture = _texture_of(depth_view)
        width, height = int(depth_texture.size[0]), int(depth_texture.size[1])
        samples = int(depth_texture.sample_count)
        scissor, overlap = self.scissor_and_overlap(drawings, width, height)
        if scissor is None:
            self.stats = {"layers": 0, "pixels": 0, "drawings": len(drawings)}
            return False
        self.make_targets(width, height, samples)
        layers = self.layer_count(tuple(map(id, drawings)), overlap)
        opaque = self.opaque_view(depth_texture)
        prev_groups = [self.peel_group(opaque, self.depth_only_views[1], samples),
                       self.peel_group(opaque, self.depth_only_views[0], samples)]
        bundles = self.bundles(drawings, prev_groups, samples)

        # Layer 0's layer before is nothing at all
        native = encoder.begin_render_pass(color_attachments=[], depth_stencil_attachment={
            "view": self.depth_views[1],
            "depth_clear_value": 0.0,
            "depth_load_op": wgpu.LoadOp.clear,
            "depth_store_op": wgpu.StoreOp.store,
            "stencil_clear_value": 0,
            "stencil_load_op": wgpu.LoadOp.clear,
            "stencil_store_op": wgpu.StoreOp.discard,
        })
        native.end()

        under = self.composite_pipeline(UNDER)
        for layer in range(layers):
            native = encoder.begin_render_pass(
                color_attachments=[{
                    "view": self.layer_view,
                    "resolve_target": self.layer_resolved_view if samples > 1 else None,
                    "load_op": wgpu.LoadOp.clear,
                    # With several samples only what they resolve to is read
                    "store_op": wgpu.StoreOp.discard if samples > 1 else wgpu.StoreOp.store,
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                }],
                depth_stencil_attachment={
                    "view": self.depth_views[layer % 2],
                    "depth_clear_value": 1.0,
                    "depth_load_op": wgpu.LoadOp.clear,
                    "depth_store_op": wgpu.StoreOp.store,
                    "stencil_clear_value": 0,
                    "stencil_load_op": wgpu.LoadOp.clear,
                    "stencil_store_op": wgpu.StoreOp.discard,
                },
            )
            native.set_scissor_rect(*scissor)
            native.execute_bundles([bundles[layer % 2]])
            native.end()

            # Under the layers in front of it; occlusion query here counts only non-empty
            # peeled pixels (peel_composite discards alpha == 0), so VMobject stencil passes
            # never inflate the layer count.
            native = encoder.begin_render_pass(
                color_attachments=[{
                    "view": self.gathered_view,
                    "load_op": wgpu.LoadOp.clear if layer == 0 else wgpu.LoadOp.load,
                    "store_op": wgpu.StoreOp.store,
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                }],
                occlusion_query_set=self.query_set,
            )
            native.set_scissor_rect(*scissor)
            native.set_pipeline(under)
            native.set_bind_group(0, self.layer_group)
            native.begin_occlusion_query(layer)
            native.draw(3)
            native.end_occlusion_query()
            native.end()

        native = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": wgpu.LoadOp.load,
            "store_op": wgpu.StoreOp.store,
        }])
        native.set_scissor_rect(*scissor)
        native.set_pipeline(self.composite_pipeline(OVER))
        native.set_bind_group(0, self.gathered_group)
        native.draw(3)
        native.end()

        self.ask_counts(encoder, layers)
        self.stats = {"layers": layers, "pixels": scissor[2] * scissor[3], "drawings": len(drawings)}
        return True

    def bundles(self, drawings: Sequence[Drawing], prev_groups: list, samples: int) -> list:
        """
        A peel of every drawing, recorded once against each of the two depth buffers it may
        test against, and replayed for every layer rather than drawn again, which with many
        surfaces and layers is most of what peeling costs the cpu. Recorded again only when
        something a draw binds or counts has changed, as when a buffer grows
        """
        frame_group = self.gpu.frame_bind_group
        draws = []
        for drawing in drawings:
            material = drawing.material
            uniforms = material.uniform_buffer.bind_group
            resources = drawing.resource_bind_group()
            if getattr(drawing, "peel_mode", "main") == "vmobject":
                fill_verts = drawing.fill_vertices() if getattr(drawing, "has_fill", False) else 0
                stroke_verts = drawing.stroke_vertices()
                fill_ops = []
                if fill_verts > 0:
                    fill_ops = [
                        (self.peel_pipeline(drawing, samples, "fill", "winding_count"), fill_verts),
                        (self.peel_pipeline(drawing, samples, "fill", "winding_cover"), fill_verts),
                        (self.peel_pipeline(drawing, samples, "fill", "winding_clear"), fill_verts),
                    ]
                stroke_ops = []
                if stroke_verts > 0:
                    stroke_ops = [
                        (self.peel_pipeline(drawing, samples, "stroke", "default"), stroke_verts),
                    ]
                ops = (fill_ops + stroke_ops) if getattr(drawing, "stroke_behind", False) else (stroke_ops + fill_ops)
                for pipeline, vertices in ops:
                    draws.append((
                        pipeline, uniforms, drawing.uniform_offset,
                        resources, drawing.data_offset, vertices,
                    ))
            else:
                draws.append((
                    self.peel_pipeline(drawing, samples, "main", "default"),
                    uniforms, drawing.uniform_offset,
                    resources, drawing.data_offset,
                    material.verts_per_record * drawing.records,
                ))
        key = (samples, frame_group, *prev_groups, *(x for draw in draws for x in draw))
        if self.bundle_key != key:
            self.bundle_key = key
            self.bundled = []
            for prev_group in prev_groups:
                encoder = self.gpu.device.create_render_bundle_encoder(
                    color_formats=[COLOR_FORMAT],
                    depth_stencil_format=PEEL_DEPTH_FORMAT,
                    sample_count=samples,
                )
                render_pass = RenderPass(encoder, frame_group)
                encoder.set_bind_group(PEEL_GROUP, prev_group)
                for pipeline, uniforms, uniform_offset, resources, data_offset, vertices in draws:
                    render_pass.bind(MOBJECT_GROUP, uniforms, (uniform_offset,))
                    render_pass.bind(RESOURCE_GROUP, resources, (data_offset,))
                    render_pass.draw(pipeline, vertices)
                self.bundled.append(encoder.finish())
        return self.bundled

    # Keeping the cost down

    def scissor_and_overlap(
        self, drawings: Sequence[Drawing], width: int, height: int
    ) -> tuple[tuple | None, int]:
        """
        Where on screen the drawings can fall, as a scissor rect, by their bounding boxes
        projected as project_point.wgsl projects, together with the peak number of drawings
        whose projected screen boxes overlap at once (used to bump layer count on the same
        frame when translucent objects suddenly move in front of one another).
        """
        uniforms = self.gpu.frame_uniforms
        # Sent transposed, see Camera.refresh_uniforms
        view = np.asarray(uniforms["view"], dtype=np.float64).reshape(4, 4).T
        rescale = np.asarray(uniforms["frame_rescale_factors"], dtype=np.float64).reshape(3)
        mobjects = []
        for drawing in drawings:
            if drawing.members:
                mobjects.extend(m.mobject for m in drawing.members)
            else:
                mobjects.append(drawing.mobject)
        boxes = np.array([mob.get_bounding_box()[::2] for mob in mobjects])
        # Every corner of every box: for each axis, the low or the high end
        picks = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
        points = boxes[:, picks, np.arange(3)].reshape(-1, 3)
        viewed = (np.c_[points, np.ones(len(points))] @ view.T)[:, :3] * rescale
        w = 1.0 - viewed[:, 2]
        if (w <= 1e-6).any():
            return (0, 0, width, height), len(mobjects)
        ndc = viewed[:, :2] / w[:, None]
        if (ndc[:, 0] < -1).all() or (ndc[:, 0] > 1).all() or (ndc[:, 1] < -1).all() or (ndc[:, 1] > 1).all():
            return None, 0
        x0 = int(np.floor((ndc[:, 0].min() + 1.0) * 0.5 * width)) - SCISSOR_MARGIN
        x1 = int(np.ceil((ndc[:, 0].max() + 1.0) * 0.5 * width)) + SCISSOR_MARGIN
        y0 = int(np.floor((1.0 - ndc[:, 1].max()) * 0.5 * height)) - SCISSOR_MARGIN
        y1 = int(np.ceil((1.0 - ndc[:, 1].min()) * 0.5 * height)) + SCISSOR_MARGIN
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, width), min(y1, height)
        if x1 <= x0 or y1 <= y0:
            return None, 0
        # Per-object screen rects to detect sudden overlap increases on the same frame
        per_obj = ndc.reshape(len(mobjects), 8, 2)
        mins = per_obj.min(axis=1)
        maxs = per_obj.max(axis=1)
        overlap = _max_rect_overlap(mins, maxs)
        return (x0, y0, x1 - x0, y1 - y0), overlap

    def scissor(self, drawings: Sequence[Drawing], width: int, height: int) -> tuple | None:
        return self.scissor_and_overlap(drawings, width, height)[0]

    def layer_count(self, signature: tuple, overlap: int = 1) -> int:
        """
        How many layers to peel this frame: as many as were last counted plus one to spare, or
        bumped immediately on the same frame when screen-space overlap jumps above the previous
        frame (eliminating the 1-frame lag when translucent objects cross in front of each other).
        """
        if signature != self.signature:
            self.signature = signature
            self.needed = None
            self.prev_overlap = overlap
            return self.max_layers
        if self.needed is None:
            self.prev_overlap = overlap
            return self.max_layers
        if overlap > self.prev_overlap:
            delta = overlap - self.prev_overlap
            self.prev_overlap = overlap
            bumped = max(self.needed + 1 + 2 * delta, 2 * overlap + 1)
            self.needed = None
            return max(1, min(self.max_layers, bumped))
        self.prev_overlap = overlap
        return max(1, min(self.max_layers, self.needed + 1))

    def ask_counts(self, encoder: Any, layers: int) -> None:
        """How many samples each depth pass kept, copied where it can be read back, see read_counts"""
        if not self.free and len(self.pending) < READBACK_LAG + 2:
            self.free.append(self.gpu.device.create_buffer(
                size=8 * self.max_layers,
                usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
            ))
        if not self.free:
            # Every buffer is still on its way back: this frame goes uncounted
            return
        buffer = self.free.pop()
        encoder.resolve_query_set(self.query_set, 0, layers, self.resolve_buffer, 0)
        encoder.copy_buffer_to_buffer(self.resolve_buffer, 0, buffer, 0, 8 * layers)
        self.pending.append([buffer, layers, self.signature, False])

    def submitted(self) -> None:
        """
        Called once the frame's commands are submitted. In a browser, which cannot wait on the
        gpu, the counts are asked to come back, see read_counts
        """
        if sys.platform != "emscripten":
            return
        for entry in self.pending:
            if not entry[3]:
                entry[3] = True
                entry[0].map_async(wgpu.MapMode.READ)

    def read_counts(self) -> None:
        """
        Takes in whatever counts have come back. Natively, those drawn READBACK_LAG frames ago
        or more, which the gpu has long finished with, so that waiting on them waits on nothing;
        in a browser, whichever have been mapped since, never waiting at all
        """
        while self.pending:
            buffer, layers, signature, asked = self.pending[0]
            if sys.platform == "emscripten":
                if not asked or str(buffer.map_state) != "mapped":
                    return
            elif len(self.pending) <= READBACK_LAG:
                return
            else:
                buffer.map_sync(wgpu.MapMode.READ)
            counts = np.frombuffer(buffer.read_mapped(0, 8 * layers), dtype=np.uint64).copy()
            buffer.unmap()
            self.pending.popleft()
            self.free.append(buffer)
            if signature == self.signature:
                self.take_counts(counts, layers)

    def take_counts(self, counts: np.ndarray, layers: int) -> None:
        empty = np.flatnonzero(counts == 0)
        if len(empty):
            self.needed = int(empty[0])
        else:
            # Something even in the spare layer: there may be more, so as many as may be
            self.needed = None if layers < self.max_layers else self.max_layers

    # What it draws into, and with

    def make_targets(self, width: int, height: int, samples: int) -> None:
        if self.shape == (width, height, samples) and self.query_set is not None:
            return
        device = self.gpu.device
        if self.shape != (width, height, samples):
            self.shape = (width, height, samples)
            depth_textures = [
                device.create_texture(
                    size=(width, height, 1), format=PEEL_DEPTH_FORMAT, sample_count=samples,
                    usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
                )
                for _ in range(2)
            ]
            self.depth_views = [t.create_view() for t in depth_textures]
            self.depth_only_views = [
                t.create_view(
                    format=wgpu.TextureFormat.depth24plus,
                    aspect=wgpu.TextureAspect.depth_only,
                )
                for t in depth_textures
            ]
            # One layer as peeled, with as many samples as the frame, and with one where it has
            # more, which is what is blended; and every layer so far blended together
            single = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
            layer = device.create_texture(
                size=(width, height, 1), format=COLOR_FORMAT, sample_count=samples,
                usage=single if samples == 1 else wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            self.layer_view = layer.create_view()
            self.layer_resolved_view = self.layer_view if samples == 1 else device.create_texture(
                size=(width, height, 1), format=COLOR_FORMAT, usage=single,
            ).create_view()
            self.gathered_view = device.create_texture(
                size=(width, height, 1), format=COLOR_FORMAT, usage=single,
            ).create_view()
            self.layer_group = device.create_bind_group(
                layout=self.composite_layout(),
                entries=[{"binding": 0, "resource": self.layer_resolved_view}],
            )
            self.gathered_group = device.create_bind_group(
                layout=self.composite_layout(),
                entries=[{"binding": 0, "resource": self.gathered_view}],
            )
            self.opaque_views.clear()
            self.peel_groups = {}
        if self.query_set is None:
            self.query_set = device.create_query_set(type=wgpu.QueryType.occlusion, count=self.max_layers)
            self.resolve_buffer = device.create_buffer(
                size=8 * self.max_layers,
                usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC,
            )

    def opaque_view(self, texture: Any) -> Any:
        """The depth of the frame's depth-stencil texture, as peeling reads it"""
        key = id(texture)
        held = self.opaque_views.get(key)
        if held is None or held[0] is not texture:
            held = (texture, texture.create_view(
                format=wgpu.TextureFormat.depth24plus, aspect=wgpu.TextureAspect.depth_only,
            ))
            self.opaque_views[key] = held
        return held[1]

    def peel_layout(self, samples: int) -> Any:
        key = ("peel", samples)
        if key not in self.layouts:
            texture = {
                "sample_type": wgpu.TextureSampleType.depth,
                "view_dimension": wgpu.TextureViewDimension.d2,
                "multisampled": samples > 1,
            }
            self.layouts[key] = self.gpu.device.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": texture},
                {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": texture},
            ])
        return self.layouts[key]

    def peel_group(self, opaque: Any, prev: Any, samples: int) -> Any:
        key = (id(opaque), id(prev))
        group = self.peel_groups.get(key)
        if group is None:
            group = self.gpu.device.create_bind_group(layout=self.peel_layout(samples), entries=[
                {"binding": 0, "resource": opaque},
                {"binding": 1, "resource": prev},
            ])
            self.peel_groups[key] = group
        return group

    def composite_layout(self) -> Any:
        if "composite" not in self.layouts:
            self.layouts["composite"] = self.gpu.device.create_bind_group_layout(entries=[{
                "binding": 0,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "texture": {
                    "sample_type": wgpu.TextureSampleType.float,
                    "view_dimension": wgpu.TextureViewDimension.d2,
                },
            }])
        return self.layouts["composite"]

    def peel_pipeline(
        self, drawing: Drawing, samples: int, module_name: str = "main", kind: str = "default"
    ) -> Any:
        material = drawing.material
        key = ("peel", material, samples, module_name, kind)
        if key not in self.pipelines:
            gpu = self.gpu
            layout_key = ("peel-layout", material.resource_layout, samples)
            if layout_key not in self.layouts:
                self.layouts[layout_key] = gpu.device.create_pipeline_layout(bind_group_layouts=[
                    gpu.frame_layout, gpu.mobject_layout, material.resource_layout,
                    self.peel_layout(samples),
                ])
            if kind == "winding_count":
                module = material.modules[module_name]
                fragment = {
                    "module": module,
                    "entry_point": "fs_main",
                    "targets": [{"format": COLOR_FORMAT, "write_mask": 0}],
                }
                depth_stencil = {
                    "format": PEEL_DEPTH_FORMAT,
                    "depth_write_enabled": False,
                    "depth_compare": wgpu.CompareFunction.always,
                    "stencil_front": {
                        "compare": wgpu.CompareFunction.always,
                        "fail_op": wgpu.StencilOperation.keep,
                        "depth_fail_op": wgpu.StencilOperation.increment_wrap,
                        "pass_op": wgpu.StencilOperation.increment_wrap,
                    },
                    "stencil_back": {
                        "compare": wgpu.CompareFunction.always,
                        "fail_op": wgpu.StencilOperation.keep,
                        "depth_fail_op": wgpu.StencilOperation.decrement_wrap,
                        "pass_op": wgpu.StencilOperation.decrement_wrap,
                    },
                }
            elif kind == "winding_clear":
                module = material.modules[module_name]
                fragment = {
                    "module": module,
                    "entry_point": "fs_main",
                    "targets": [{"format": COLOR_FORMAT, "write_mask": 0}],
                }
                depth_stencil = {
                    "format": PEEL_DEPTH_FORMAT,
                    "depth_write_enabled": False,
                    "depth_compare": wgpu.CompareFunction.always,
                    "stencil_front": {
                        "compare": wgpu.CompareFunction.not_equal,
                        "fail_op": wgpu.StencilOperation.keep,
                        "depth_fail_op": wgpu.StencilOperation.zero,
                        "pass_op": wgpu.StencilOperation.zero,
                    },
                    "stencil_back": {
                        "compare": wgpu.CompareFunction.not_equal,
                        "fail_op": wgpu.StencilOperation.keep,
                        "depth_fail_op": wgpu.StencilOperation.zero,
                        "pass_op": wgpu.StencilOperation.zero,
                    },
                }
            elif kind == "winding_cover":
                module = material.peel_module(samples, module_name)
                fragment = {
                    "module": module,
                    "entry_point": "fs_peel",
                    "targets": [{"format": COLOR_FORMAT}],
                }
                depth_stencil = {
                    "format": PEEL_DEPTH_FORMAT,
                    "depth_write_enabled": True,
                    "depth_compare": wgpu.CompareFunction.less,
                    "stencil_front": {
                        "compare": wgpu.CompareFunction.not_equal,
                        "fail_op": wgpu.StencilOperation.keep,
                        "depth_fail_op": wgpu.StencilOperation.zero,
                        "pass_op": wgpu.StencilOperation.zero,
                    },
                    "stencil_back": {
                        "compare": wgpu.CompareFunction.not_equal,
                        "fail_op": wgpu.StencilOperation.keep,
                        "depth_fail_op": wgpu.StencilOperation.zero,
                        "pass_op": wgpu.StencilOperation.zero,
                    },
                }
            else:
                module = material.peel_module(samples, module_name)
                fragment = {
                    "module": module,
                    "entry_point": "fs_peel",
                    "targets": [{"format": COLOR_FORMAT}],
                }
                depth_stencil = {
                    "format": PEEL_DEPTH_FORMAT,
                    "depth_write_enabled": True,
                    "depth_compare": wgpu.CompareFunction.less,
                }
            self.pipelines[key] = gpu.device.create_render_pipeline(
                layout=self.layouts[layout_key],
                vertex={"module": module, "entry_point": "vs_main", "buffers": []},
                fragment=fragment,
                primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
                depth_stencil=depth_stencil,
                multisample={"count": samples},
            )
        return self.pipelines[key]

    def composite_pipeline(self, blend: dict) -> Any:
        """A layer blended under what is gathered, UNDER, or what is gathered over the frame, OVER"""
        key = ("composite", id(blend))
        if key not in self.pipelines:
            device = self.gpu.device
            module = self.gpu.module(read_shader_file("peel_composite.wgsl"))
            self.pipelines[key] = device.create_render_pipeline(
                layout=device.create_pipeline_layout(bind_group_layouts=[self.composite_layout()]),
                vertex={"module": module, "entry_point": "vs_main", "buffers": []},
                fragment={
                    "module": module,
                    "entry_point": "fs_main",
                    "targets": [{"format": COLOR_FORMAT, "blend": blend}],
                },
                primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
                multisample={"count": 1},
            )
        return self.pipelines[key]

    def release(self) -> None:
        """Forgets the pipelines, made against materials the renderer is letting go of"""
        self.pipelines.clear()
        self.needed = None
        self.prev_overlap = 0
        self.bundle_key = None
        self.bundled = []
        self.signature = None


def _max_rect_overlap(mins: np.ndarray, maxs: np.ndarray) -> int:
    """Peak number of 2D axis-aligned rectangles overlapping at any single point."""
    n = len(mins)
    if n <= 1:
        return n
    # Sweep unique x start coordinates; for each x, sweep y intervals of active rects
    best = 1
    xs = mins[:, 0]
    for x in xs:
        active = (mins[:, 0] <= x) & (maxs[:, 0] >= x)
        if int(active.sum()) <= best:
            continue
        ys_min = mins[active, 1]
        ys_max = maxs[active, 1]
        for y in ys_min:
            count = int(((ys_min <= y) & (ys_max >= y)).sum())
            if count > best:
                best = count
    return best


def _texture_of(view: Any) -> Any:
    return getattr(view, "texture", None) or getattr(view, "_texture", None)
