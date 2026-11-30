/*
What holds for every mobject of a frame: where the camera is looking from and along, how
much of the scene the frame covers, and where the light is. One block, written once a frame
by the camera rather than bound for each mobject, see Camera.refresh_uniforms and
shaders.FRAME_UNIFORMS, which this mirrors.
*/
struct FrameUniforms {
    view: mat4x4f,
    frame_rescale_factors: vec3f,
    frame_scale: f32,
    camera_position: vec3f,
    pixel_size: f32,
    light_position: vec3f,
    // The scene's lights, see manimlib.mobject.lights. ambient_light.w says whether there is
    // any light at all, light_count.x how many of the arrays' entries are lights
    ambient_light: vec4f,
    light_count: vec4f,
    // xyz where it is and w its kind: 0 point, 1 spot, 2 directional
    lights_position: array<vec4f, 12>,
    // rgb its color times its intensity
    lights_color: array<vec4f, 12>,
    // xyz the way it shines, w the cosine of a spot light's outer cone
    lights_direction: array<vec4f, 12>,
    // x the cosine of a spot light's inner cone, y how far it reaches, z its shadow map or -1,
    // see lights.py
    lights_cone: array<vec4f, 12>,
    // Each shadow map's light's view and projection, four columns to each
    shadow_matrices: array<vec4f, 16>,
    // x the shadow map a shadow pass draws, -1 otherwise; y how many there are;
    // z 1 in the scene reflection pass; w 1 when scene reflections are ready
    shadow_info: vec4f,
    // x whether there are surroundings to reflect, y how bright, z their levels of detail,
    // w how far they are turned about z
    environment: vec4f,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
