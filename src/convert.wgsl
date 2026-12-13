// Converts one captured frame to RGBA, one output pixel per fragment.
// mode 0: tex0 is RGBA. mode 1: NV12, tex0 = Y, tex1 = interleaved UV at half size.
// mode 2: YUYV, tex0 texel = (Y0, U, Y1, V) covering two pixels.

struct Params {
    mode: u32,
    bt709: u32,
    // 1: YCbCr uses the full 0-255 range, as some cards send it; 0: the usual 16-235.
    full_range: u32,
}

@group(0) @binding(0) var tex0: texture_2d<f32>;
@group(0) @binding(1) var tex1: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: Params;

// Fullscreen triangle.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// YCbCr to RGB: BT.709 for HD, BT.601 for SD.
fn yuv_to_rgb(y: f32, u: f32, v: f32) -> vec4<f32> {
    var l = (y - 16.0 / 255.0) * (255.0 / 219.0);
    var cb = (u - 0.5) * (255.0 / 224.0);
    var cr = (v - 0.5) * (255.0 / 224.0);
    if params.full_range == 1u {
        l = y;
        cb = u - 0.5;
        cr = v - 0.5;
    }
    var rgb: vec3<f32>;
    if params.bt709 == 1u {
        rgb = vec3<f32>(l + 1.5748 * cr, l - 0.1873 * cb - 0.4681 * cr, l + 1.8556 * cb);
    } else {
        rgb = vec3<f32>(l + 1.402 * cr, l - 0.344136 * cb - 0.714136 * cr, l + 1.772 * cb);
    }
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    if params.mode == 1u {
        let y = textureLoad(tex0, p, 0).r;
        let uv = textureLoad(tex1, p / 2, 0).rg;
        return yuv_to_rgb(y, uv.x, uv.y);
    }
    if params.mode == 2u {
        let t = textureLoad(tex0, vec2<i32>(p.x / 2, p.y), 0);
        let y = select(t.r, t.b, (p.x & 1) == 1);
        return yuv_to_rgb(y, t.g, t.a);
    }
    return vec4<f32>(textureLoad(tex0, p, 0).rgb, 1.0);
}
