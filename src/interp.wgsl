// Frame generation: draws frames between two captured ones.
//
// Bilateral block motion estimation, as frame-rate converters in TVs do: for each 8x8 block of
// the *middle* frame, find the motion d for which a(p - d/2) best matches b(p + d/2). Working on
// the middle frame's own grid leaves no holes to fill. A luma pyramid finds large motion: a full
// search on the coarsest level, then each finer level refines its parent's vectors. Vectors are
// whole-pixel motions d, so odd motions work at every level; the halves are split unevenly by
// half a pixel during the search and sampled exactly when drawing.

struct Search {
    // 1: full search within `radius`; 0: try parent vectors (and their neighbours), then refine.
    coarsest: u32,
    radius: i32,
    // Parent level is this many times smaller (2), or the same level (1) for the smoothing pass.
    parent_div: i32,
    // Cost per pixel of motion, so ties and flat areas stay still (HUDs, black bars).
    lambda: f32,
}

@group(0) @binding(0) var src_rgb: texture_2d<f32>;
@group(0) @binding(1) var src_lum: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var lum_a: texture_2d<f32>;
@group(0) @binding(4) var lum_b: texture_2d<f32>;
@group(0) @binding(5) var parent: texture_2d<f32>;
@group(0) @binding(6) var<uniform> search_params: Search;
@group(0) @binding(7) var rgb_a: texture_2d<f32>;
@group(0) @binding(8) var rgb_b: texture_2d<f32>;
@group(0) @binding(9) var flow: texture_2d<f32>;
@group(0) @binding(10) var linear: sampler;
@group(0) @binding(11) var<uniform> interp_params: Interp;

struct Interp {
    // Where the generated frame sits between a (0) and b (1).
    t: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

const BLOCK: i32 = 8;

@compute @workgroup_size(8, 8)
fn luma(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(dst)) {
        return;
    }
    let rgb = textureLoad(src_rgb, vec2<i32>(id.xy), 0).rgb;
    textureStore(dst, vec2<i32>(id.xy), vec4<f32>(dot(rgb, vec3<f32>(0.299, 0.587, 0.114))));
}

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(dst)) {
        return;
    }
    let last = vec2<i32>(textureDimensions(src_lum)) - 1;
    let p = vec2<i32>(id.xy) * 2;
    var s = 0.0;
    for (var i = 0; i < 4; i++) {
        s += textureLoad(src_lum, min(p + vec2<i32>(i & 1, i >> 1u), last), 0).r;
    }
    textureStore(dst, vec2<i32>(id.xy), vec4<f32>(s * 0.25));
}

// Mean absolute difference of the block around `c`, a moved back and b forward by half of d.
fn cost(c: vec2<i32>, d: vec2<i32>) -> f32 {
    let last = vec2<i32>(textureDimensions(lum_a)) - 1;
    let back = vec2<i32>(floor(vec2<f32>(d) * 0.5));
    let ahead = d - back;
    var s = 0.0;
    for (var y = -BLOCK / 2; y < BLOCK / 2; y++) {
        for (var x = -BLOCK / 2; x < BLOCK / 2; x++) {
            let o = c + vec2<i32>(x, y);
            let a = textureLoad(lum_a, clamp(o - back, vec2<i32>(0), last), 0).r;
            let b = textureLoad(lum_b, clamp(o + ahead, vec2<i32>(0), last), 0).r;
            s += abs(a - b);
        }
    }
    return s / f32(BLOCK * BLOCK) + search_params.lambda * f32(abs(d.x) + abs(d.y));
}

@compute @workgroup_size(8, 8)
fn search(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(dst)) {
        return;
    }
    let block = vec2<i32>(id.xy);
    let c = block * BLOCK + BLOCK / 2;
    var best = vec2<i32>(0);
    var best_cost = cost(c, best);
    if search_params.coarsest == 1u {
        let r = search_params.radius;
        for (var y = -r; y <= r; y++) {
            for (var x = -r; x <= r; x++) {
                let k = cost(c, vec2<i32>(x, y));
                if k < best_cost {
                    best = vec2<i32>(x, y);
                    best_cost = k;
                }
            }
        }
    } else {
        // Candidates: the parent block's vector and its 8 neighbours', scaled to this level.
        let div = search_params.parent_div;
        let last = vec2<i32>(textureDimensions(parent)) - 1;
        for (var i = 0; i < 9; i++) {
            let at = clamp(block / div + vec2<i32>(i % 3 - 1, i / 3 - 1), vec2<i32>(0), last);
            let h = vec2<i32>(round(textureLoad(parent, at, 0).xy * f32(div)));
            let k = cost(c, h);
            if k < best_cost {
                best = h;
                best_cost = k;
            }
        }
        let center = best;
        for (var i = 0; i < 9; i++) {
            let h = center + vec2<i32>(i % 3 - 1, i / 3 - 1);
            let k = cost(c, h);
            if k < best_cost {
                best = h;
                best_cost = k;
            }
        }
    }
    textureStore(dst, block, vec4<f32>(vec2<f32>(best), best_cost, 0.0));
}

// Fullscreen triangle.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// Samples both frames along motion `d` for time `t`: the blend, and how much the two disagree.
fn warp(p: vec2<f32>, d: vec2<f32>, t: f32) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(rgb_b));
    let a = textureSampleLevel(rgb_a, linear, (p - d * t) / size, 0.0).rgb;
    let b = textureSampleLevel(rgb_b, linear, (p + d * (1.0 - t)) / size, 0.0).rgb;
    return vec4<f32>(mix(a, b, t), dot(abs(a - b), vec3<f32>(1.0 / 3.0)));
}

// Each pixel tries the vectors of its 4 nearest blocks, weighted by distance and by how well
// the two frames agree along each. Where blocks of different motion meet (an object over a
// background), the pixel takes the vector that fits it instead of an average that fits neither.
@fragment
fn interp(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let t = interp_params.t;
    let g = pos.xy / f32(BLOCK) - 0.5;
    let g0 = floor(g);
    let f = g - g0;
    let last = vec2<i32>(textureDimensions(flow)) - 1;
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    var cost = 0.0;
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1u);
        let near = select(1.0 - f, f, o == vec2<i32>(1));
        let w_dist = near.x * near.y;
        let v = textureLoad(flow, clamp(vec2<i32>(g0) + o, vec2<i32>(0), last), 0).xyz;
        let s = warp(pos.xy, v.xy, t);
        let w = w_dist * exp(-40.0 * s.w);
        sum += w * s.rgb;
        total += w;
        cost += w_dist * v.z;
    }
    let warped = sum / max(total, 1e-30);
    // Where nothing matched (scene cuts, things appearing), cross-fade instead of warping.
    let p = vec2<i32>(pos.xy);
    let fade = mix(textureLoad(rgb_a, p, 0).rgb, textureLoad(rgb_b, p, 0).rgb, t);
    return vec4<f32>(mix(warped, fade, smoothstep(0.06, 0.15, cost)), 1.0);
}
