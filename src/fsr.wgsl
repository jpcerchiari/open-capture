// AMD FidelityFX Super Resolution 1.0: EASU (edge-adaptive upscaling) then RCAS (sharpening).
// Ported from ffx_fsr1.h, FP32 path, using loads instead of gathers.
// Copyright (c) 2021 Advanced Micro Devices, Inc. MIT License, see THIRD_PARTY.md.

struct Params {
    out_size: vec2<f32>,
    // RCAS strength: exp2(-stops), 1.0 = strongest.
    sharpness: f32,
    _pad: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;

// Fullscreen triangle.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn tap(p: vec2<i32>) -> vec3<f32> {
    let last = vec2<i32>(textureDimensions(src)) - 1;
    return textureLoad(src, clamp(p, vec2<i32>(0), last), 0).rgb;
}

// Cheapest luma approximation (luma times 2), as FSR uses.
fn luma2(c: vec3<f32>) -> f32 {
    return c.b * 0.5 + (c.r * 0.5 + c.g);
}

// Accumulates edge direction and length for one bilinear corner, weighted by w.
//    a
//  b c d
//    e
fn easu_set(dir: ptr<function, vec2<f32>>, len: ptr<function, f32>, w: f32,
            la: f32, lb: f32, lc: f32, ld: f32, le: f32) {
    let dir_x = ld - lb;
    var len_x = saturate(abs(dir_x) / max(max(abs(ld - lc), abs(lc - lb)), 1.0 / 65536.0));
    len_x *= len_x;
    let dir_y = le - la;
    var len_y = saturate(abs(dir_y) / max(max(abs(le - lc), abs(lc - la)), 1.0 / 65536.0));
    len_y *= len_y;
    *dir += vec2<f32>(dir_x, dir_y) * w;
    *len += (len_x + len_y) * w;
}

// Adds one tap of the direction-stretched, Lanczos-2-like kernel.
fn easu_tap(ac: ptr<function, vec3<f32>>, aw: ptr<function, f32>, off: vec2<f32>,
            dir: vec2<f32>, len: vec2<f32>, lob: f32, clp: f32, c: vec3<f32>) {
    let v = vec2<f32>(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x) * len;
    let d2 = min(dot(v, v), clp);
    var wb = 2.0 / 5.0 * d2 - 1.0;
    var wa = lob * d2 - 1.0;
    wb *= wb;
    wa *= wa;
    wb = 25.0 / 16.0 * wb - (25.0 / 16.0 - 1.0);
    let w = wb * wa;
    *ac += c * w;
    *aw += w;
}

@fragment
fn easu(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let scale = vec2<f32>(textureDimensions(src)) / params.out_size;
    var pp = floor(pos.xy) * scale + (0.5 * scale - 0.5);
    let fp = floor(pp);
    pp -= fp;
    let o = vec2<i32>(fp);
    // 12-tap kernel around the 2x2 f g / j k:
    //    b c
    //  e f g h
    //  i j k l
    //    n o
    let b = tap(o + vec2<i32>(0, -1));
    let c = tap(o + vec2<i32>(1, -1));
    let e = tap(o + vec2<i32>(-1, 0));
    let f = tap(o);
    let g = tap(o + vec2<i32>(1, 0));
    let h = tap(o + vec2<i32>(2, 0));
    let i = tap(o + vec2<i32>(-1, 1));
    let j = tap(o + vec2<i32>(0, 1));
    let k = tap(o + vec2<i32>(1, 1));
    let l = tap(o + vec2<i32>(2, 1));
    let n = tap(o + vec2<i32>(0, 2));
    let oo = tap(o + vec2<i32>(1, 2));
    let bl = luma2(b);
    let cl = luma2(c);
    let el = luma2(e);
    let fl = luma2(f);
    let gl = luma2(g);
    let hl = luma2(h);
    let il = luma2(i);
    let jl = luma2(j);
    let kl = luma2(k);
    let ll = luma2(l);
    let nl = luma2(n);
    let ol = luma2(oo);

    var dir = vec2<f32>(0.0);
    var len = 0.0;
    easu_set(&dir, &len, (1.0 - pp.x) * (1.0 - pp.y), bl, el, fl, gl, jl);
    easu_set(&dir, &len, pp.x * (1.0 - pp.y), cl, fl, gl, hl, kl);
    easu_set(&dir, &len, (1.0 - pp.x) * pp.y, fl, il, jl, kl, nl);
    easu_set(&dir, &len, pp.x * pp.y, gl, jl, kl, ll, ol);

    // Normalize the direction; flat areas get a default one.
    let dir_len2 = dot(dir, dir);
    let flat = dir_len2 < 1.0 / 32768.0;
    dir.x = select(dir.x, 1.0, flat);
    dir *= select(inverseSqrt(dir_len2), 1.0, flat);
    // Edge amount {0..2} to {0..1}, shaped.
    len = len * 0.5;
    len *= len;
    // Stretch the kernel along edges: 1 on axes, up to sqrt(2) on diagonals.
    let stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
    let len2 = vec2<f32>(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    let lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    let clp = 1.0 / lob;

    var ac = vec3<f32>(0.0);
    var aw = 0.0;
    easu_tap(&ac, &aw, vec2<f32>(0.0, -1.0) - pp, dir, len2, lob, clp, b);
    easu_tap(&ac, &aw, vec2<f32>(1.0, -1.0) - pp, dir, len2, lob, clp, c);
    easu_tap(&ac, &aw, vec2<f32>(-1.0, 1.0) - pp, dir, len2, lob, clp, i);
    easu_tap(&ac, &aw, vec2<f32>(0.0, 1.0) - pp, dir, len2, lob, clp, j);
    easu_tap(&ac, &aw, vec2<f32>(0.0, 0.0) - pp, dir, len2, lob, clp, f);
    easu_tap(&ac, &aw, vec2<f32>(-1.0, 0.0) - pp, dir, len2, lob, clp, e);
    easu_tap(&ac, &aw, vec2<f32>(1.0, 1.0) - pp, dir, len2, lob, clp, k);
    easu_tap(&ac, &aw, vec2<f32>(2.0, 1.0) - pp, dir, len2, lob, clp, l);
    easu_tap(&ac, &aw, vec2<f32>(2.0, 0.0) - pp, dir, len2, lob, clp, h);
    easu_tap(&ac, &aw, vec2<f32>(1.0, 0.0) - pp, dir, len2, lob, clp, g);
    easu_tap(&ac, &aw, vec2<f32>(1.0, 2.0) - pp, dir, len2, lob, clp, oo);
    easu_tap(&ac, &aw, vec2<f32>(0.0, 2.0) - pp, dir, len2, lob, clp, n);

    // Deringing: clamp to the 4 nearest texels.
    let mn4 = min(min(f, g), min(j, k));
    let mx4 = max(max(f, g), max(j, k));
    return vec4<f32>(min(mx4, max(mn4, ac / aw)), 1.0);
}

const RCAS_LIMIT: f32 = 0.25 - 1.0 / 16.0;

@fragment
fn rcas(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    //    b
    //  d e f
    //    h
    let p = vec2<i32>(floor(pos.xy));
    let b = tap(p + vec2<i32>(0, -1));
    let d = tap(p + vec2<i32>(-1, 0));
    let e = tap(p);
    let f = tap(p + vec2<i32>(1, 0));
    let h = tap(p + vec2<i32>(0, 1));
    let bl = luma2(b);
    let dl = luma2(d);
    let el = luma2(e);
    let fl = luma2(f);
    let hl = luma2(h);

    // Sharpen noise less (capture cards add some).
    let range = max(max(max(bl, dl), max(el, fl)), hl) - min(min(min(bl, dl), min(el, fl)), hl);
    let nz = 1.0 - 0.5 * saturate(abs(0.25 * (bl + dl + fl + hl) - el) / max(range, 1.0 / 65536.0));

    // The strongest negative lobe that neither clips to black nor to white.
    let mn4 = min(min(b, d), min(f, h));
    let mx4 = max(max(b, d), max(f, h));
    let hit_min = min(mn4, e) / max(4.0 * mx4, vec3<f32>(1.0 / 65536.0));
    let hit_max = (1.0 - max(mx4, e)) / min(4.0 * mn4 - 4.0, vec3<f32>(-1.0 / 65536.0));
    let lobe_rgb = max(-hit_min, hit_max);
    let lobe = max(-RCAS_LIMIT, min(max(max(lobe_rgb.r, lobe_rgb.g), lobe_rgb.b), 0.0))
        * params.sharpness * nz;
    return vec4<f32>((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 1.0);
}
