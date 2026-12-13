# Open Capture

A small, native viewer for capture cards (and any other video input device), written in Rust.

Plug in your capture card, pick it from the list and play — no OBS scene setup needed.

## Features

- Detects every capture card connected, and notices cards being plugged in or out
- Resolution and frame rate menus built from what the selected card supports:
  frame rates the current resolution can't do are greyed out
- Plays the card's audio through your speakers, matched to the card automatically, with volume control
- Remembers the last card and each card's resolution, frame rate and audio choice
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

On Linux you also need `libclang`, the V4L2 and ALSA headers (e.g. `sudo apt install libclang-dev libv4l-dev libasound2-dev`).

## License

[MIT](LICENSE)
