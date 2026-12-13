// Ambient light: a tiny, blurred copy of the picture that the UI stretches over the black bars,
// like YouTube's ambient mode. Blended over the previous result, so colour changes ease in.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;

// The output's size, see `ambient.rs`.
const SIZE: vec2<f32> = vec2<f32>(48.0, 27.0);
// How far each new frame moves the result: low enough that cuts fade instead of flash.
const RESPONSE: f32 = 0.08;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // Averages a footprint two output pixels wide, so neighbours overlap and the result is soft.
    let uv = pos.xy / SIZE;
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < 8; y++) {
        for (var x = 0; x < 8; x++) {
            let o = (vec2<f32>(f32(x), f32(y)) + 0.5) / 4.0 - 1.0;
            sum += textureSampleLevel(src, linear, uv + o / SIZE, 0.0).rgb;
        }
    }
    return vec4<f32>(sum / 64.0, RESPONSE);
}
