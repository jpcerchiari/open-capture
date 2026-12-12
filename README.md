# Open Capture

A small, native viewer for capture cards (and any other video input device), written in Rust.

Plug in your capture card, pick it from the list and play — no OBS scene setup needed.

## Features

- Lists every video capture device on the system
- Choose resolution, frame rate and pixel format from what the device supports
- Fullscreen with letterboxing that keeps the aspect ratio
- Cross-platform: Windows (Media Foundation), Linux (V4L2) and macOS (AVFoundation)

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

On Linux you also need `libclang` and the V4L2 headers (e.g. `sudo apt install clang libv4l-dev`).

## License

[MIT](LICENSE)
