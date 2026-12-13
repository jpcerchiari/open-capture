<p align="center"><img src="assets/icon.png" width="128" alt=""></p>

# Open Capture

A small, native viewer for capture cards (and any other video input device), written in Rust.

Plug in your capture card, pick it from the list and play — no OBS scene setup needed.

## Features

- Detects every capture card connected, and notices cards being plugged in or out
- Resolution and frame rate menus built from what the selected card supports:
  frame rates the current resolution can't do are greyed out
- Plays the card's audio through your speakers with low latency, matched to the card automatically, with volume control and a delay to line sound up with the picture
- Remembers the last card and each card's resolution, frame rate, audio and color range choice
- Detects full-range (0-255) video, with a manual override, so blacks and whites look right
- Fullscreen with letterboxing that keeps the aspect ratio
- Sharp upscaling with AMD FSR 1 on the GPU when the video is shown larger than captured (e.g. 720p60 on a 1080p or larger screen), with optional anti-aliasing (FXAA) beforehand to soften the stair-stepped edges of games drawn at low resolution
- Neural upscaling with Anime4K as an alternative to FSR: a network trained on 3D games that also smooths their edges, and one trained on animation
- Optional frame generation on the GPU that doubles or triples the frame rate (e.g. 60 to 120 or 180 fps), like Lossless Scaling, at the cost of up to a frame of delay
- Console-style interface: status and key prompts over the picture that hide, with the mouse pointer, when the mouse stays still, and a full-screen settings menu driven by the keyboard (Esc, arrows, Tab)
- Ambient light: the black bars beside the picture (on 21:9 screens, say) glow softly with its colours
- Screenshots with F12, saved as PNG to Pictures/Open Capture
- Records video and sound to MP4 with F9 (H.264 and AAC through Media Foundation, on the GPU's hardware encoder), saved to Videos/Open Capture; Windows only for now
- Shows captured and displayed frame rates, and tells when a new version is out
- Cross-platform: Windows (Media Foundation), Linux (V4L2) and macOS (AVFoundation)

## Download

Grab the build for your system from the [latest release](https://github.com/jpcerchiari/open-capture/releases/latest):

| System | File |
| --- | --- |
| Windows (x86_64) | `open-capture-windows-x86_64.zip` |
| Linux (x86_64) | `open-capture-linux-x86_64.tar.gz` |
| Linux (ARM64) | `open-capture-linux-arm64.tar.gz` |
| macOS (Apple Silicon) | `open-capture-macos-arm64.zip` |
| macOS (Intel) | `open-capture-macos-x86_64.zip` |

The macOS app is not notarized: the first time, right-click it and choose **Open**.

## Controls

| Action | Input |
| --- | --- |
| Toggle fullscreen | `F11` or double-click the video |
| Leave fullscreen | `Esc` |

## Building

Requires a recent stable [Rust toolchain](https://rustup.rs).

```sh
cargo run --release
```

On Linux you also need `libclang`, the V4L2 and ALSA headers (e.g. `sudo apt install libclang-dev libv4l-dev libasound2-dev`).

## License

[MIT](LICENSE)
