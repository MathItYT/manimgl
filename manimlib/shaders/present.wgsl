/*
A finished frame drawn onto whatever a window gave us to present.

One triangle covers the screen rather than two, its corners reaching past the far side of
clip space so that its middle is exactly what the frame fills, which needs no buffer of
vertices and no index list.
*/
@group(0) @binding(0) var frame_texture: texture_2d<f32>;
@group(0) @binding(1) var frame_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) im_coords: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    let corner = corners[index];

    var out: VertexOutput;
    out.position = vec4f(corner, 0.0, 1.0);
    // Clip space has y upwards and a texture has it downwards
    out.im_coords = vec2f(0.5 + 0.5 * corner.x, 0.5 - 0.5 * corner.y);
    return out;
}

// Past this many bilinear taps a side, a pixel covering yet more of the frame is averaged
// more coarsely rather than at greater cost
const MAX_TAPS: f32 = 8.0;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    /*
    Where the frame is larger than what it is shown on, as in a browser, where it is drawn at
    its full resolution and shown in whatever room the page gives it, each pixel shown covers
    many of the frame's. One sample would take a couple of them and skip the rest, so that a
    thin line comes and goes as it moves. Instead the pixel is the mean of everything it
    covers: bilinear taps two texels apart, each the mean of the four about it, spread evenly
    over the pixel's footprint.

    Shown at its own size or larger, a pixel covers at most one texel, and is read as ever.
    */
    let dims = vec2f(textureDimensions(frame_texture));
    // How many of the frame's texels one pixel shown spans, across and down
    let footprint = fwidth(in.im_coords) * dims;
    if (footprint.x <= 1.0001 && footprint.y <= 1.0001) {
        return textureSampleLevel(frame_texture, frame_sampler, in.im_coords, 0.0);
    }
    let taps = clamp(ceil(0.5 * footprint), vec2f(1.0), vec2f(MAX_TAPS));
    let spacing = footprint / taps;
    var total = vec4f(0.0);
    for (var j = 0.0; j < taps.y; j += 1.0) {
        for (var i = 0.0; i < taps.x; i += 1.0) {
            let offset = (vec2f(i, j) + 0.5) * spacing - 0.5 * footprint;
            total += textureSampleLevel(
                frame_texture, frame_sampler, in.im_coords + offset / dims, 0.0,
            );
        }
    }
    return total / (taps.x * taps.y);
}
