use eframe::egui;
use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use nokhwa::Camera;

use crate::formats;
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};

/// Raw pixels as the device sent them; the GPU converts YUV to RGB.
pub enum Pixels {
    Nv12(Vec<u8>),
    Yuyv(Vec<u8>),
    Rgba(Vec<u8>),
}

pub struct Frame {
    pub size: [u32; 2],
    pub pixels: Pixels,
    /// Every pixel has the same brightness: what cards send when no HDMI signal reaches them.
    pub blank: bool,
}

impl Frame {
    fn from_buffer(buf: &nokhwa::Buffer) -> Result<Self, nokhwa::NokhwaError> {
        let (w, h) = (buf.resolution().width(), buf.resolution().height());
        let (raw, even) = (buf.buffer(), w % 2 == 0 && h % 2 == 0);
        let luma = (w * h) as usize;
        // Lengths are checked so a padded or truncated buffer takes the CPU path instead of
        // being misread by the shader.
        let (pixels, blank) = match buf.source_frame_format() {
            FrameFormat::NV12 if even && raw.len() == luma * 3 / 2 => (
                Pixels::Nv12(raw.to_vec()),
                is_blank(raw[..luma].iter().copied()),
            ),
            FrameFormat::YUYV if even && raw.len() == luma * 2 => (
                Pixels::Yuyv(raw.to_vec()),
                is_blank(raw.iter().step_by(2).copied()),
            ),
            _ => {
                let rgba = buf.decode_image::<RgbAFormat>()?.into_raw();
                let blank = is_blank(rgba.iter().step_by(4).copied());
                (Pixels::Rgba(rgba), blank)
            }
        };
        Ok(Self {
            size: [w, h],
            pixels,
            blank,
        })
    }
}

/// True when sampled channel values barely vary.
fn is_blank(values: impl Iterator<Item = u8>) -> bool {
    let (mut lo, mut hi) = (u8::MAX, u8::MIN);
    for v in values.step_by(97) {
        (lo, hi) = (lo.min(v), hi.max(v));
    }
    hi.saturating_sub(lo) < 4
}

#[derive(Default)]
pub struct State {
    /// Latest frame, taken by the UI.
    pub frame: Option<Frame>,
    pub formats: Vec<CameraFormat>,
    pub active: Option<CameraFormat>,
    pub error: Option<String>,
}

/// A running capture on its own thread. Dropping it stops the stream and releases the device.
pub struct Capture {
    pub state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Capture {
    /// `format: None` lets the device pick its highest resolution.
    pub fn start(index: CameraIndex, format: Option<CameraFormat>, ctx: egui::Context) -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (state, stop) = (state.clone(), stop.clone());
            std::thread::spawn(move || {
                // The camera is created here because backend handles are not `Send`.
                if let Err(e) = run(index, format, &state, &stop, &ctx) {
                    state.lock().unwrap().error = Some(e.to_string());
                }
                ctx.request_repaint();
            })
        };
        Self {
            state,
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(
    index: CameraIndex,
    format: Option<CameraFormat>,
    state: &Mutex<State>,
    stop: &AtomicBool,
    ctx: &egui::Context,
) -> Result<(), nokhwa::NokhwaError> {
    let open = |req| Camera::new(index.clone(), RequestedFormat::new::<RgbAFormat>(req));
    let (mut cam, chosen) = match format.map(|f| open(RequestedFormatType::Exact(f))) {
        Some(Ok(cam)) => (cam, format),
        // Nothing saved, or the device no longer offers it. We choose ourselves because the
        // driver's "highest" pick can be absurd (2560x1600 on MS2130 cards).
        _ => {
            let mut cam = open(RequestedFormatType::None)?;
            let all = cam.compatible_camera_formats().unwrap_or_default();
            let chosen = formats::default_format(&all);
            if let Some(f) = chosen {
                cam.set_camera_requset(RequestedFormat::new::<RgbAFormat>(
                    RequestedFormatType::Exact(f),
                ))?;
            }
            (cam, chosen)
        }
    };

    let mut formats = cam.compatible_camera_formats().unwrap_or_default();
    formats.sort_by_key(|f| Reverse((f.width(), f.height(), f.frame_rate(), f.format())));
    formats.dedup();

    cam.open_stream()?;
    {
        let mut s = state.lock().unwrap();
        s.formats = formats;
        // Media Foundation reads the frame rate back as 1 fps even while streaming at 50,
        // so report the format we asked for.
        s.active = chosen.or(Some(cam.camera_format()));
    }

    while !stop.load(Ordering::Relaxed) {
        let frame = Frame::from_buffer(&cam.frame()?)?;
        state.lock().unwrap().frame = Some(frame);
        ctx.request_repaint();
    }
    cam.stop_stream()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_no_signal_frames() {
        // Y plane of the frames an MS2130 card sends with no HDMI input.
        assert!(is_blank(std::iter::repeat_n(7, 1920 * 1080)));
        let picture = (0..1920 * 1080).map(|i| (i % 251) as u8);
        assert!(!is_blank(picture));
    }
}
