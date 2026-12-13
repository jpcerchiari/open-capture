// Fast approximate anti-aliasing, after Timothy Lottes' FXAA 3.11 quality path: finds luma
// edges, walks along each to its ends, and blends across it in proportion to where the pixel
// sits on the edge. Runs on the captured picture before FSR upscaling, which would otherwise
// enlarge the stair steps of games rendered without anti-aliasing.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;

// Fullscreen triangle.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// Edges with less contrast than this are left alone, absolute and relative to the brightest.
const EDGE_MIN: f32 = 0.0312;
const EDGE_MAX: f32 = 0.125;
// How much single-pixel detail gets softened, 0 to 1.
const SUBPIXEL: f32 = 0.75;
const STEPS: i32 = 12;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn at(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(src, smp, uv, 0.0);
}

fn l(uv: vec2<f32>) -> f32 {
    return luma(at(uv).rgb);
}

// Distance of the `i`th step along an edge, in pixels: fine near, coarse far.
fn step_size(i: i32) -> f32 {
    switch i {
        case 5: { return 1.5; }
        case 6, 7, 8, 9: { return 2.0; }
        case 10: { return 4.0; }
        case 11: { return 8.0; }
        default: { return 1.0; }
    }
}

@fragment
fn fxaa(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = 1.0 / vec2<f32>(textureDimensions(src));
    let uv = pos.xy * px;
    let center = at(uv);
    let lc = luma(center.rgb);
    let ld = l(uv + vec2<f32>(0.0, -1.0) * px);
    let lu = l(uv + vec2<f32>(0.0, 1.0) * px);
    let ll = l(uv + vec2<f32>(-1.0, 0.0) * px);
    let lr = l(uv + vec2<f32>(1.0, 0.0) * px);
    let hi = max(lc, max(max(ld, lu), max(ll, lr)));
    let lo = min(lc, min(min(ld, lu), min(ll, lr)));
    let range = hi - lo;
    if range < max(EDGE_MIN, hi * EDGE_MAX) {
        return center;
    }

    let ldl = l(uv + vec2<f32>(-1.0, -1.0) * px);
    let lur = l(uv + vec2<f32>(1.0, 1.0) * px);
    let lul = l(uv + vec2<f32>(-1.0, 1.0) * px);
    let ldr = l(uv + vec2<f32>(1.0, -1.0) * px);
    let down_up = ld + lu;
    let left_right = ll + lr;
    let left_corners = ldl + lul;
    let right_corners = ldr + lur;
    let up_corners = lur + lul;
    let down_corners = ldl + ldr;
    let edge_h = abs(-2.0 * ll + left_corners) + abs(-2.0 * lc + down_up) * 2.0
        + abs(-2.0 * lr + right_corners);
    let edge_v = abs(-2.0 * lu + up_corners) + abs(-2.0 * lc + left_right) * 2.0
        + abs(-2.0 * ld + down_corners);
    let horizontal = edge_h >= edge_v;

    // Which side of the edge the pixel borders, and the luma halfway across it.
    let l1 = select(ll, ld, horizontal);
    let l2 = select(lr, lu, horizontal);
    let g1 = l1 - lc;
    let g2 = l2 - lc;
    let steeper_1 = abs(g1) >= abs(g2);
    let gradient = 0.25 * max(abs(g1), abs(g2));
    var across = select(px.x, px.y, horizontal);
    var average = 0.5 * (l2 + lc);
    if steeper_1 {
        across = -across;
        average = 0.5 * (l1 + lc);
    }

    // Walk both ways along the edge until its luma departs from the average.
    var edge_uv = uv;
    if horizontal {
        edge_uv.y += across * 0.5;
    } else {
        edge_uv.x += across * 0.5;
    }
    let along = select(vec2<f32>(0.0, px.y), vec2<f32>(px.x, 0.0), horizontal);
    var uv1 = edge_uv - along;
    var uv2 = edge_uv + along;
    var end1 = l(uv1) - average;
    var end2 = l(uv2) - average;
    var done1 = abs(end1) >= gradient;
    var done2 = abs(end2) >= gradient;
    for (var i = 1; i < STEPS && !(done1 && done2); i++) {
        if !done1 {
            uv1 -= along * step_size(i);
            end1 = l(uv1) - average;
            done1 = abs(end1) >= gradient;
        }
        if !done2 {
            uv2 += along * step_size(i);
            end2 = l(uv2) - average;
            done2 = abs(end2) >= gradient;
        }
    }

    // Blend across the edge more the nearer the pixel is to the edge's end that changes luma
    // the way the pixel's side does.
    let d1 = select(uv.y - uv1.y, uv.x - uv1.x, horizontal);
    let d2 = select(uv2.y - uv.y, uv2.x - uv.x, horizontal);
    let nearer_1 = d1 < d2;
    let offset = 0.5 - min(d1, d2) / (d1 + d2);
    let center_darker = lc < average;
    let fits = (select(end2, end1, nearer_1) < 0.0) != center_darker;
    var blend = select(0.0, offset, fits);

    // Softens lone bright or dark pixels too, which the edge walk misses.
    let average_3x3 = (2.0 * (down_up + left_right) + left_corners + right_corners) / 12.0;
    let s = saturate(abs(average_3x3 - lc) / range);
    let s2 = (-2.0 * s + 3.0) * s * s;
    blend = max(blend, s2 * s2 * SUBPIXEL);

    var out_uv = uv;
    if horizontal {
        out_uv.y += blend * across;
    } else {
        out_uv.x += blend * across;
    }
    return at(out_uv);
}
