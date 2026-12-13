use eframe::egui;
use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nokhwa::Camera;

use crate::{formats, record};
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};

/// Raw pixels as the device sent them; the GPU converts YUV to RGB.
#[derive(Clone)]
pub enum Pixels {
    Nv12(Vec<u8>),
    Yuyv(Vec<u8>),
    Rgba(Vec<u8>),
}

#[derive(Clone)]
pub struct Frame {
    pub size: [u32; 2],
    pub pixels: Pixels,
    /// Looks like what cards send when no HDMI signal reaches them, see [`looks_like_no_signal`].
    pub no_signal: bool,
    /// Has luma well outside 16-235, so the card sends full-range video, see
    /// [`exceeds_limited_range`].
    pub full_range: bool,
}

impl Frame {
    fn from_buffer(buf: &nokhwa::Buffer) -> Result<Self, nokhwa::NokhwaError> {
        let (w, h) = (buf.resolution().width(), buf.resolution().height());
        let (raw, even) = (buf.buffer(), w % 2 == 0 && h % 2 == 0);
        let luma = (w * h) as usize;
        // Lengths are checked so a padded or truncated buffer takes the CPU path instead of
        // being misread by the shader.
        let (pixels, no_signal, full_range) = match buf.source_frame_format() {
            FrameFormat::NV12 if even && raw.len() == luma * 3 / 2 => {
                let y = || raw[..luma].iter().copied();
                let no_signal = looks_like_no_signal(y());
                let full = !no_signal && exceeds_limited_range(y());
                (Pixels::Nv12(raw.to_vec()), no_signal, full)
            }
            FrameFormat::YUYV if even && raw.len() == luma * 2 => {
                let y = || raw.iter().step_by(2).copied();
                let no_signal = looks_like_no_signal(y());
                let full = !no_signal && exceeds_limited_range(y());
                (Pixels::Yuyv(raw.to_vec()), no_signal, full)
            }
            // Decoded RGB loses the luma levels these checks need (no signal and black both
            // become 0), so none here.
            _ => (
                Pixels::Rgba(buf.decode_image::<RgbAFormat>()?.into_raw()),
                false,
                false,
            ),
        };
        Ok(Self {
            size: [w, h],
            pixels,
            no_signal,
            full_range,
        })
    }
}

/// A flat picture at a level between the two standard blacks: luma 0 (full-range video) and
/// 16 (limited range). A game's black screen sits at one of those; MS2130 cards fill frames
/// with luma 7 when no HDMI signal reaches them.
fn looks_like_no_signal(luma: impl Iterator<Item = u8>) -> bool {
    let (mut lo, mut hi) = (u8::MAX, u8::MIN);
    for v in luma.step_by(97) {
        (lo, hi) = (lo.min(v), hi.max(v));
    }
    hi.saturating_sub(lo) < 4 && lo > 3 && hi < 16
}

/// Limited-range video keeps luma within 16-235 but for slight overshoots. Some cards send
/// full-range video instead (the MS2130 does with consoles set to full RGB), which shown as
/// limited loses its highlights and shadows: a frame with a noticeable share of luma far
/// outside 16-235 reveals it.
fn exceeds_limited_range(luma: impl Iterator<Item = u8>) -> bool {
    let (mut n, mut out) = (0u32, 0u32);
    for v in luma.step_by(97) {
        n += 1;
        out += u32::from(!(10..=240).contains(&v));
    }
    out * 1000 > n * 3
}

#[derive(Default)]
pub struct State {
    /// Latest frame, taken by the UI, and when it came from the card.
    pub frame: Option<(Instant, Frame)>,
    pub formats: Vec<CameraFormat>,
    pub active: Option<CameraFormat>,
    pub error: Option<String>,
    /// Gets a copy of every frame while recording.
    pub record: Option<mpsc::SyncSender<record::Input>>,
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

/// Keeps the picture live. Media Foundation queues up to ~5 frames; once a hiccup fills that
/// queue, reading at the card's own pace never drains it and the picture stays up to 100 ms
/// behind for good. A frame that arrives at once although we weren't busy was waiting in that
/// queue, so it is skipped in favour of the next one.
struct CatchUp {
    interval: Duration,
    /// A third of the frame interval: queued frames return in 2-3 ms, live ones near a full interval.
    instant: Duration,
    /// How long handling the previous frame took.
    busy: Duration,
    skipped: u32,
}

impl CatchUp {
    /// Bounds skipping in case a backend never blocks.
    const MAX_SKIPPED: u32 = 8;

    fn new(fps: u32) -> Self {
        let interval = Duration::from_secs(1) / fps.max(1);
        Self {
            interval,
            instant: interval / 3,
            busy: Duration::ZERO,
            skipped: 0,
        }
    }

    fn is_stale(&mut self, waited: Duration) -> bool {
        // A frame ready at once after a short handling sat in the queue. After handling that took
        // most of an interval (e.g. MJPEG decode) it just arrived; after more than an interval,
        // frames piled up again.
        let queued = self.busy < self.instant || self.busy > self.interval;
        let stale = waited < self.instant && queued && self.skipped < Self::MAX_SKIPPED;
        self.skipped = if stale { self.skipped + 1 } else { 0 };
        if stale {
            self.busy = Duration::ZERO;
        }
        stale
    }

    fn handled(&mut self, took: Duration) {
        self.busy = took;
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
    let mut cam = match format.map(|f| open(RequestedFormatType::Exact(f))) {
        Some(Ok(cam)) => cam,
        // Nothing saved, or the device no longer offers it. We choose ourselves because the
        // driver's "highest" pick can be absurd (2560x1600 on MS2130 cards).
        _ => {
            let mut cam = open(RequestedFormatType::None)?;
            let all = cam.compatible_camera_formats().unwrap_or_default();
            if let Some(f) = formats::default_format(&all) {
                cam.set_camera_requset(RequestedFormat::new::<RgbAFormat>(
                    RequestedFormatType::Exact(f),
                ))?;
            }
            cam
        }
    };

    let mut formats = cam.compatible_camera_formats().unwrap_or_default();
    formats.sort_by_key(|f| Reverse((f.width(), f.height(), f.frame_rate(), f.format())));
    formats.dedup();

    cam.open_stream()?;
    let active = cam.camera_format();
    {
        let mut s = state.lock().unwrap();
        s.formats = formats;
        s.active = Some(active);
    }

    let mut catch_up = CatchUp::new(active.frame_rate());
    while !stop.load(Ordering::Relaxed) {
        let waiting = Instant::now();
        let buf = cam.frame()?;
        if catch_up.is_stale(waiting.elapsed()) {
            continue;
        }
        let handling = Instant::now();
        let frame = Frame::from_buffer(&buf)?;
        let mut s = state.lock().unwrap();
        if let Some(record) = &s.record {
            // A full queue drops the frame rather than stall the capture.
            let _ = record.try_send(record::Input::Video(handling, frame.clone()));
        }
        s.frame = Some((handling, frame));
        drop(s);
        ctx.request_repaint();
        catch_up.handled(handling.elapsed());
    }
    cam.stop_stream()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_queued_frames_until_a_live_one() {
        let ms = Duration::from_millis;
        let mut c = CatchUp::new(50); // live frames wait ~20 ms
        c.handled(ms(1));
        assert!(!c.is_stale(ms(19)), "live frame");
        c.handled(ms(1));
        // After a stall, five queued frames come back in 2-3 ms each.
        for _ in 0..5 {
            assert!(c.is_stale(ms(2)));
        }
        assert!(!c.is_stale(ms(8)), "arrived while waiting: live");
        // Handling that took most of an interval (e.g. MJPEG decode): the next frame just arrived.
        c.handled(ms(15));
        assert!(!c.is_stale(ms(1)));
        // A hiccup longer than an interval while handling: what is ready at once piled up.
        c.handled(ms(200));
        assert!(c.is_stale(ms(1)));
        // Never skips forever.
        assert!(!c.is_stale(ms(19)));
        c.handled(ms(0));
        let skipped = (0..20).take_while(|_| c.is_stale(ms(0))).count();
        assert_eq!(skipped, CatchUp::MAX_SKIPPED as usize);
    }

    #[test]
    fn tells_full_range_frames() {
        let frame = |f: fn(usize) -> u8| (0..1920 * 1080).map(f);
        // Limited range, even with dark and bright areas and a few overshoots.
        assert!(!exceeds_limited_range(frame(|i| 16 + (i % 220) as u8)));
        assert!(!exceeds_limited_range(frame(|i| if i % 1000 == 0 {
            250
        } else {
            120
        })));
        // Full range: highlights at 255 and shadows at 0 on 2% of the picture.
        assert!(exceeds_limited_range(frame(|i| match i % 100 {
            0 => 255,
            1 => 0,
            _ => 128,
        })));
    }

    #[test]
    fn detects_no_signal_frames() {
        // Y plane of the frames an MS2130 card sends with no HDMI input.
        assert!(looks_like_no_signal(std::iter::repeat_n(7, 1920 * 1080)));
        // A game's black screen in limited or full range, with or without a little noise.
        assert!(!looks_like_no_signal(std::iter::repeat_n(16, 1920 * 1080)));
        assert!(!looks_like_no_signal(std::iter::repeat_n(0, 1920 * 1080)));
        assert!(!looks_like_no_signal(
            (0..1920 * 1080).map(|i| (i % 3) as u8)
        ));
        assert!(!looks_like_no_signal(
            (0..1920 * 1080).map(|i| 16 + (i % 3) as u8)
        ));
        let picture = (0..1920 * 1080).map(|i| (i % 251) as u8);
        assert!(!looks_like_no_signal(picture));
    }
}
