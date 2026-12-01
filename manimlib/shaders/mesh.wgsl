/*
A mesh of triangles, three records to each, every vertex carrying which way the surface faces
there and where on its images it is, see manimlib.mobject.mesh3d. The normal is kept as a second
point a unit along it, so that moving, turning and scaling the mesh carry it along with the
points themselves.

Lit for each pixel, from whichever side faces the camera, by the scene's lights with the mesh's
material, see manimlib.mobject.lights and materials: metallic-roughness shading, the specular
part GGX, screen-space reflections of the scene itself, and a normal map tilting the surface by
a cotangent frame worked out from how the position and the image coordinates change across the
screen. A scene with no lights has it lit as every other surface is, by finalize_color.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT finalize_color.wgsl
#INSERT clip_test.wgsl

// TEXTURES

// The scene's shadow maps, surroundings, and offscreen reflection buffer, see renderer.gpu.Gpu
@group(0) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var environment_map: texture_2d<f32>;
@group(0) @binding(4) var environment_sampler: sampler;
@group(0) @binding(5) var reflection_map: texture_2d<f32>;
@group(0) @binding(6) var reflection_depth: texture_depth_2d;

const PI: f32 = 3.14159265;
fn to_linear(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }
fn to_display(c: vec3f) -> vec3f { return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)); }
const POISSON = array<vec2f, 16>(
    vec2f(-0.94201624, -0.39906216), vec2f(0.94558609, -0.76890725),
    vec2f(-0.09418410, -0.92938870), vec2f(0.34495938, 0.29387760),
    vec2f(-0.91588581, 0.45771432), vec2f(-0.81544232, -0.87912464),
    vec2f(-0.38277543, 0.27676845), vec2f(0.97484398, 0.75648379),
    vec2f(0.44323325, -0.97511554), vec2f(0.53742981, -0.47373420),
    vec2f(-0.26496911, -0.41893023), vec2f(0.79197514, 0.19090188),
    vec2f(-0.24188840, 0.99706507), vec2f(-0.81409955, 0.91437590),
    vec2f(0.19984126, 0.78641367), vec2f(0.14383161, -0.14100790),
);

fn shadow_matrix(layer: i32) -> mat4x4f {
    let b = layer * 4;
    return mat4x4f(
        frame.shadow_matrices[b], frame.shadow_matrices[b + 1],
        frame.shadow_matrices[b + 2], frame.shadow_matrices[b + 3],
    );
}

// Where Mesh3D.set_transform puts a point, its tip of a normal too, which carries the normal
// along with it
fn placed(point: vec3f) -> vec3f {
    return (mob.transform * vec4f(point, 1.0)).xyz;
}

// Depth as a shadow casting light sees it, for drawing its shadow map, see Renderer.render_shadows
struct ShadowOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_shadow(@builtin(vertex_index) index: u32) -> ShadowOutput {
    let point = placed(read_vec3(index, DATA_OFFSET_point));
    var out: ShadowOutput;
    out.position = shadow_matrix(i32(frame.shadow_info.x)) * vec4f(point, 1.0);
    let transformed_uv = read_vec2(index, DATA_OFFSET_uv) * mob.uv_transform.xy + mob.uv_transform.zw;
    out.uv = vec2f(transformed_uv.x, 1.0 - transformed_uv.y);
    return out;
}

// A cut out mesh, see PBRMaterial.alpha_cutoff, shades only where it is not cut away: the
// shadow of a leaf is a leaf's
@fragment
fn fs_shadow(in: ShadowOutput) {
    if (mob.emissive.w > 0.0) {
        let alpha = textureSampleLevel(BaseColorMap, image_sampler, in.uv, 0.0).a;
        if (alpha < mob.emissive.w) {
            discard;
        }
    }
}

// How much of a light reaches a point, 0 in its shadow: 16 readings of its shadow map around
// where the point falls on it, offset along the true geometric normal to avoid both acne and
// peter-panning on thin or close-by geometry
fn lit_fraction(layer: i32, point: vec3f, geo_n: vec3f, l: vec3f) -> f32 {
    let cos_theta = clamp(dot(geo_n, l), 0.0, 1.0);
    let normal_bias = mix(0.016, 0.004, cos_theta);
    let p = shadow_matrix(layer) * vec4f(point + geo_n * normal_bias + l * 0.003, 1.0);
    if (p.w <= 0.0) {
        return 1.0;
    }
    let ndc = p.xyz / p.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z > 1.0 || ndc.z < 0.0) {
        return 1.0;
    }
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let ref_depth = ndc.z - 0.00002;
    if (frame.shadow_info.z > 0.5) {
        return textureSampleCompareLevel(shadow_maps, shadow_sampler, uv, layer, ref_depth);
    }
    // Four outer taps first: fully lit or fully shadowed interiors return at once, and only
    // pixels straddling a shadow's soft edge take the remaining eight readings
    let turn = fract(sin(dot(point.xy + point.z, vec2f(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    let c = cos(turn);
    let s = sin(turn);
    let radius = 1.5 / f32(textureDimensions(shadow_maps).x);
    var sum = 0.0;
    for (var k = 0; k < 4; k++) {
        let d = POISSON[k];
        let offset = vec2f(d.x * c - d.y * s, d.x * s + d.y * c) * radius;
        sum += textureSampleCompareLevel(shadow_maps, shadow_sampler, uv + offset, layer, ref_depth);
    }
    if (sum <= 0.001) {
        return 0.0;
    }
    if (sum >= 3.999) {
        return 1.0;
    }
    for (var k = 4; k < 12; k++) {
        let d = POISSON[k];
        let offset = vec2f(d.x * c - d.y * s, d.x * s + d.y * c) * radius;
        sum += textureSampleCompareLevel(shadow_maps, shadow_sampler, uv + offset, layer, ref_depth);
    }
    return sum / 12.0;
}

// The surroundings seen along `d`, from an equirectangular image with z up, blurred as `lod` says
fn environment_at(d: vec3f, lod: f32) -> vec3f {
    let dir = normalize(d);
    let u = atan2(dir.y, dir.x) / (2.0 * PI) + 0.5 + frame.environment.w / (2.0 * PI);
    let v = acos(clamp(dir.z, -1.0, 1.0)) / PI;
    return to_linear(textureSampleLevel(environment_map, environment_sampler, vec2f(u, v), lod).rgb);
}

// Projects a world-space point into the scene's screen UV [0, 1]^2 and linear perspective w
fn project_scene_uv_w(p: vec3f) -> vec3f {
    let v = (frame.view * vec4f(p, 1.0)).xyz * frame.frame_rescale_factors;
    let w = 1.0 - v.z;
    if (w <= 0.04) {
        return vec3f(0.0, 0.0, -1.0);
    }
    let ndc_xy = v.xy / w;
    return vec3f(ndc_xy.x * 0.5 + 0.5, 0.5 - ndc_xy.y * 0.5, w);
}

fn sample_reflection_color(uv: vec2f, roughness: f32, turn: f32) -> vec3f {
    let r = roughness * roughness * 0.022;
    let uv0 = clamp(uv, vec2f(0.003), vec2f(0.997));
    if (r < 0.0015) {
        return max(textureSampleLevel(reflection_map, environment_sampler, uv0, 0.0).rgb, vec3f(0.0));
    }
    let off = vec2f(cos(turn) * 0.5625, sin(turn)) * r;
    let c1 = textureSampleLevel(reflection_map, environment_sampler, clamp(uv + off, vec2f(0.003), vec2f(0.997)), 0.0).rgb;
    let c2 = textureSampleLevel(reflection_map, environment_sampler, clamp(uv - off, vec2f(0.003), vec2f(0.997)), 0.0).rgb;
    return max((c1 + c2) * 0.5, vec3f(0.0));
}

// Screen-space raymarch against the scene's reflection depth buffer, returning linear HDR rgb + hit weight
fn trace_ssr(origin: vec3f, geo_n: vec3f, r_dir: vec3f, roughness: f32, screen_xy: vec2f) -> vec4f {
    let dims = vec2f(textureDimensions(reflection_depth));
    let max_coord = vec2i(dims) - vec2i(1);
    let start_p = origin + geo_n * 0.035;
    let w_per_unit = max(abs(frame.frame_rescale_factors.z), 0.02);
    let jitter = fract(sin(dot(screen_xy, vec2f(12.9898, 78.233))) * 43758.5453);
    let turn = fract(sin(dot(screen_xy, vec2f(39.3468, 11.135))) * 24634.6345) * 6.2831853;
    var step_len = 0.16;
    var prev_t = 0.02;
    var t = 0.06 + step_len * jitter;
    for (var i = 0; i < 13; i++) {
        let p = start_p + r_dir * t;
        let proj = project_scene_uv_w(p);
        if (proj.z <= 0.0) {
            break;
        }
        if (proj.x >= 0.0 && proj.x <= 1.0 && proj.y >= 0.0 && proj.y <= 1.0) {
            let px = clamp(vec2i(proj.xy * dims), vec2i(0), max_coord);
            let z_buf = textureLoad(reflection_depth, px, 0);
            if (z_buf < 0.5498) {
                let w_buf = 0.05 / (0.55 - z_buf);
                let diff = proj.z - w_buf;
                let thickness = max(0.32, step_len * 1.8) * w_per_unit;
                if (diff > 0.0 && diff < thickness) {
                    var lo = prev_t;
                    var hi = t;
                    var hit_uv = proj.xy;
                    for (var b = 0; b < 2; b++) {
                        let mid = 0.5 * (lo + hi);
                        let pm = project_scene_uv_w(start_p + r_dir * mid);
                        if (pm.z > 0.0 && pm.x >= 0.0 && pm.x <= 1.0 && pm.y >= 0.0 && pm.y <= 1.0) {
                            let mpx = clamp(vec2i(pm.xy * dims), vec2i(0), max_coord);
                            let mz = textureLoad(reflection_depth, mpx, 0);
                            if (mz < 0.5498 && pm.z >= 0.05 / (0.55 - mz)) {
                                hi = mid;
                                hit_uv = pm.xy;
                            } else {
                                lo = mid;
                            }
                        } else {
                            lo = mid;
                        }
                    }
                    let edge = smoothstep(0.0, 0.10, hit_uv.x) * smoothstep(1.0, 0.90, hit_uv.x)
                        * smoothstep(0.0, 0.10, hit_uv.y) * smoothstep(1.0, 0.90, hit_uv.y);
                    let dist_fade = 1.0 - smoothstep(6.8, 10.0, hi);
                    let thick_fade = 1.0 - smoothstep(thickness * 0.35, thickness, diff);
                    let weight = clamp(edge * dist_fade * thick_fade, 0.0, 1.0);
                    if (weight > 0.005) {
                        return vec4f(sample_reflection_color(hit_uv, roughness, turn), weight);
                    }
                }
            }
        } else if (t > 1.5) {
            break;
        }
        prev_t = t;
        t += step_len;
        step_len *= 1.24;
    }
    return vec4f(0.0);
}

// Indirect environment sheen synthesized from the scene's own lights when no environment map is set
fn synthetic_environment(r_dir: vec3f, point: vec3f, roughness: f32, count: u32) -> vec3f {
    var bounce = frame.ambient_light.rgb * 1.5;
    var spec_env = vec3f(0.0);
    let shininess = mix(28.0, 3.0, roughness);
    let r_horiz = normalize(vec2f(r_dir.x, r_dir.y) + vec2f(1e-5, 0.0));
    for (var i = 0u; i < count; i++) {
        let place = frame.lights_position[i];
        let aim = frame.lights_direction[i];
        let cone = frame.lights_cone[i];
        let rad = frame.lights_color[i].rgb;
        if (place.w == 2.0) {
            let l = -aim.xyz;
            let l_horiz = normalize(vec2f(l.x, l.y) + vec2f(1e-5, 0.0));
            let azim = pow(max(dot(r_horiz, l_horiz), 0.0), mix(8.0, 1.5, roughness));
            bounce += rad * (0.04 + 0.10 * azim);
            spec_env += rad * 0.25 * pow(max(dot(r_dir, l), 0.0), shininess);
        } else {
            let offset = place.xyz - point;
            let d = length(offset);
            let l = offset / max(d, 1e-6);
            let l_horiz = normalize(vec2f(l.x, l.y) + vec2f(1e-5, 0.0));
            let azim = pow(max(dot(r_horiz, l_horiz), 0.0), mix(10.0, 1.8, roughness));
            let soft_r = max(cone.y * 1.7, 1.5);
            var att = 1.0 / (1.0 + (d / soft_r) * (d / soft_r));
            if (place.w == 1.0) {
                let in_cone = smoothstep(aim.w - 0.4, cone.x, dot(-l, aim.xyz));
                att *= mix(0.32, 1.0, in_cone);
            }
            bounce += rad * att * (0.04 + 0.22 * azim);
            spec_env += rad * att * (0.32 * pow(max(dot(r_dir, l), 0.0), shininess) + 0.14 * azim);
        }
    }
    let horizon = pow(1.0 - abs(r_dir.z), 3.0);
    let sky_grad = mix(0.35, 1.25, horizon) + 0.25 * max(r_dir.z, 0.0);
    return bounce * sky_grad + spec_env;
}

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) point: vec3f,
    @location(2) normal: vec3f,
    @location(3) color: vec4f,
    @location(4) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    let point = placed(read_vec3(index, DATA_OFFSET_point));
    let tip = placed(read_vec3(index, DATA_OFFSET_normal_tip));
    let projection = project_point(point);
    out.position = projection.position;
    out.clip_distances = projection.clip_distances;
    out.point = point;
    out.normal = tip - point;
    out.color = read_vec4(index, DATA_OFFSET_rgba);
    let transformed_uv = read_vec2(index, DATA_OFFSET_uv) * mob.uv_transform.xy + mob.uv_transform.zw;
    out.uv = vec2f(transformed_uv.x, 1.0 - transformed_uv.y);
    return out;
}


// A filmic curve, Stephen Hill's fit to ACES with its color transforms: light brighter than
// white rolls off towards white, as film and cameras have it, rather than each channel
// clipping on its own, which leaves a strongly lit colored surface one flat color
fn tone_map(c: vec3f) -> vec3f {
    let to_aces = mat3x3f(
        vec3f(0.59719, 0.07600, 0.02840),
        vec3f(0.35458, 0.90834, 0.13383),
        vec3f(0.04823, 0.01566, 0.83777),
    );
    let from_aces = mat3x3f(
        vec3f(1.60475, -0.10208, -0.00327),
        vec3f(-0.53108, 1.10813, -0.07276),
        vec3f(-0.07367, -0.00605, 1.07602),
    );
    let v = to_aces * c;
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return clamp(from_aces * (a / b), vec3f(0.0), vec3f(1.0));
}

fn ggx(n_dot_h: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 1e-7);
}

fn smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    return (n_dot_v / (n_dot_v * (1.0 - k) + k)) * (n_dot_l / (n_dot_l * (1.0 - k) + k));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    clip_test(in.clip_distances);

    // Read first, where every pixel of a quad still runs alike, as sampling and derivatives ask
    let base_texel = textureSample(BaseColorMap, image_sampler, in.uv);
    let normal_texel = textureSample(NormalMap, image_sampler, in.uv).xyz * 2.0 - 1.0;
    let mr_texel = textureSample(MetalRoughMap, image_sampler, in.uv);
    let emissive_texel = textureSample(EmissiveMap, image_sampler, in.uv);
    let dp1 = dpdx(in.point);
    let dp2 = dpdy(in.point);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    // How many texels of the color image a pixel spans, for cutting out what is far away as
    // much as what is near, see below
    let texels = vec2f(textureDimensions(BaseColorMap));
    let footprint = max(dot(duv1 * texels, duv1 * texels), dot(duv2 * texels, duv2 * texels));
    let base_alpha_width = fwidth(base_texel.a);

    var geo_n = in.normal;
    if (dot(geo_n, geo_n) < 1e-12) {
        geo_n = vec3f(0.0, 0.0, 1.0);
    }
    geo_n = normalize(geo_n);
    let to_camera = normalize(frame.camera_position - in.point);
    if (dot(geo_n, to_camera) < 0.0) {
        geo_n = -geo_n;
    }
    var n = geo_n;

    // Signed Mikkelsen cotangent frame: +u runs right across the image, -v runs up it
    let dp2perp = cross(dp2, geo_n);
    let dp1perp = cross(geo_n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let det = dot(dp1, dp2perp);
    let size = max(dot(t, t), dot(b, b));
    if (size > 1e-20 && abs(det) > 1e-20) {
        let s = select(-1.0, 1.0, det >= 0.0) * inverseSqrt(size);
        let tilt = vec3f(normal_texel.xy * mob.pbr.z, normal_texel.z);
        let mapped = t * s * tilt.x - b * s * tilt.y + geo_n * tilt.z;
        if (dot(mapped, mapped) > 1e-12) {
            n = normalize(mapped);
        }
    }

    let vert_rgb = mix(vec3f(1.0), in.color.rgb, mob.pbr.w);
    var albedo = vec4f(vert_rgb * mob.base_color.rgb, in.color.a * mob.base_color.a) * base_texel;
    // Cut out by its image's alpha, see PBRMaterial.alpha_cutoff, and solid where it is not
    let cutoff = mob.emissive.w;
    if (cutoff > 0.0) {
        /*
        A smaller copy of the image averages its alpha with the empty space around a leaf, and
        a leaf far away is cut out of that: thinner and thinner until it is gone. Its alpha is
        raised by how much smaller the copy read is, and sharpened to the width of a pixel, so
        that it keeps its size at any distance and its edge is clean, after Ben Golus
        */
        let level = max(0.5 * log2(max(footprint, 1e-8)), 0.0);
        // The image's alpha alone, not the mesh's opacity as well: a mesh fading out would be
        // cut out whole the moment its opacity went under the cutoff, rather than fade
        let raised = base_texel.a * (1.0 + level * 0.3);
        let sharp = (raised - cutoff) / max(base_alpha_width * (1.0 + level * 0.3), 1e-4) + 0.5;
        if (sharp < 0.5) {
            discard;
        }
        albedo.a = in.color.a * mob.base_color.a;
    } else if (albedo.a <= 0.0) {
        discard;
    }
    let emissive = mob.emissive.rgb * emissive_texel.rgb;

    if (frame.ambient_light.w == 0.0 && frame.environment.x == 0.0) {
        // No lights in the scene: as every other surface is lit, glowing where it gives off light
        var lit = finalize_color(albedo, in.point, n);
        return vec4f(min(lit.rgb + emissive, vec3f(1.0)), lit.a);
    }

    let color = to_linear(albedo.rgb);
    let roughness = clamp(mob.pbr.x * mr_texel.g, 0.04, 1.0);
    let metallic = clamp(mob.pbr.y * mr_texel.b, 0.0, 1.0);
    // Real metals (even dark steel or cast iron) reflect at least ~22% at normal incidence
    let f0 = mix(vec3f(0.04), max(color, vec3f(0.22)), metallic);
    let n_dot_v = max(dot(n, to_camera), 1e-4);
    let count = min(u32(frame.light_count.x), 12u);

    let ambient_fresnel = f0 + (max(vec3f(1.0 - roughness), f0) - f0) * pow(1.0 - n_dot_v, 5.0);
    let r_dir = reflect(-to_camera, n);
    var light = frame.ambient_light.rgb * (1.0 - metallic) * color;

    var env_spec = vec3f(0.0);
    if (frame.environment.x > 0.0) {
        let levels = max(frame.environment.z - 1.0, 0.0);
        let mirrored = environment_at(r_dir, roughness * levels);
        let around = environment_at(n, levels);
        light += around * (1.0 - metallic) * color * frame.environment.y;
        env_spec = mirrored * frame.environment.y;
    } else {
        env_spec = synthetic_environment(r_dir, in.point, roughness, count);
    }

    // mob.options.x: how much it mirrors what else is on screen, see Mesh3D.set_screen_reflections
    if (frame.shadow_info.z < 0.5 && frame.shadow_info.w > 0.5 && mob.options.x > 0.0 && (metallic > 0.02 || roughness < 0.78)) {
        let ssr = trace_ssr(in.point, geo_n, r_dir, roughness, in.position.xy);
        if (ssr.a > 0.0) {
            let gloss_factor = 1.0 - smoothstep(0.35, 0.85, roughness) * (1.0 - metallic * 0.65);
            env_spec = mix(env_spec, ssr.rgb, clamp(ssr.a * gloss_factor * mob.options.x, 0.0, 1.0));
        }
    }
    light += env_spec * ambient_fresnel;

    for (var i = 0u; i < count; i++) {
        let place = frame.lights_position[i];
        let aim = frame.lights_direction[i];
        let cone = frame.lights_cone[i];
        var l: vec3f;
        var reach = 1.0;
        if (place.w == 2.0) {
            l = -aim.xyz;
        } else {
            let offset = place.xyz - in.point;
            let d = length(offset);
            l = offset / max(d, 1e-6);
            reach = 1.0 / (1.0 + (d / max(cone.y, 1e-3)) * (d / max(cone.y, 1e-3)));
            if (place.w == 1.0) {
                reach *= smoothstep(aim.w, cone.x, dot(-l, aim.xyz));
            }
        }
        let n_dot_l = dot(n, l);
        if (n_dot_l <= 0.0 || reach <= 0.002) {
            continue;
        }
        // cone.w: how much of the shadow is let through, see Light.shadow_strength
        if (cone.z >= 0.0 && cone.w < 1.0) {
            reach *= mix(lit_fraction(i32(cone.z), in.point, geo_n, l), 1.0, cone.w);
            if (reach <= 0.001) {
                continue;
            }
        }
        let h = normalize(l + to_camera);
        let n_dot_h = max(dot(n, h), 0.0);
        let v_dot_h = max(dot(to_camera, h), 0.0);
        let fresnel = f0 + (1.0 - f0) * pow(1.0 - v_dot_h, 5.0);
        let a = roughness * roughness;
        let specular = ggx(n_dot_h, a) * smith(n_dot_v, n_dot_l, roughness) * fresnel
            / (4.0 * n_dot_v * n_dot_l + 1e-4);
        let diffuse = (1.0 - fresnel) * (1.0 - metallic) * color;
        light += (diffuse + specular * PI) * frame.lights_color[i].rgb * n_dot_l * reach;
    }
    light += to_linear(emissive);
    if (frame.shadow_info.z > 0.5) {
        return vec4f(light, albedo.a);
    }
    return vec4f(to_display(tone_map(light)), albedo.a);
}
