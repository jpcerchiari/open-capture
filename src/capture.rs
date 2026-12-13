use eframe::egui;
use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use nokhwa::Camera;

use crate::formats;
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraFormat, CameraIndex, RequestedFormat, RequestedFormatType};

pub struct Frame {
    pub size: [usize; 2],
    pub rgba: Vec<u8>,
}

#[derive(Default)]
pub struct State {
    /// Latest decoded frame, taken by the UI.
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
        let img = cam.frame()?.decode_image::<RgbAFormat>()?;
        let size = [img.width() as usize, img.height() as usize];
        state.lock().unwrap().frame = Some(Frame {
            size,
            rgba: img.into_raw(),
        });
        ctx.request_repaint();
    }
    cam.stop_stream()
}
