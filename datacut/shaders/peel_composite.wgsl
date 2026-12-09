/*
Lays what depth peeling gathered over the frame, see renderer.depth_peeling: every see-through
layer of every pixel, blended nearest first into one premultiplied color, which goes over what
was drawn before it as anything else would. One triangle covering the whole frame, cut down to
where anything see-through is by the pass's scissor.
*/

@group(0) @binding(0) var layers: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let color = textureLoad(layers, vec2i(position.xy), 0);
    if (color.a <= 0.0) {
        discard;
    }
    return color;
}
