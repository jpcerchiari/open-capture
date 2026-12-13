use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc;

use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Key, Rect, Sense};
use nokhwa::utils::{CameraFormat, CameraInfo};
use serde::{Deserialize, Serialize};

use crate::audio::Audio;
use crate::capture::Capture;
use crate::devices::{self, Devices, Watcher};
use crate::formats;
use crate::gpu::{Converter, Upscaler};
use crate::record::{self, Recording};
use crate::snapshot;
use crate::ui;
use crate::update;

/// How long frames must look like no signal before saying so, to ride out brief glitches.
const NO_SIGNAL_AFTER: Duration = Duration::from_millis(1500);
/// Controls and pointer hide when the mouse is left still this long, as video players do.
const HIDE_CONTROLS_AFTER: f32 = 2.5;
const TOAST_FOR: Duration = Duration::from_secs(4);

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
enum AudioChoice {
    /// The input named after the video device, if there is one.
    #[default]
    Auto,
    Off,
    Device(String),
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct DeviceSettings {
    format: Option<CameraFormat>,
    audio: AudioChoice,
    color_range: ColorRange,
}

/// How the card's YCbCr levels map to black and white.
#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
enum ColorRange {
    /// Limited until a frame reveals full range, see [`crate::capture::Frame::full_range`].
    #[default]
    Auto,
    /// 16-235, the HDMI video default.
    Limited,
    /// 0-255.
    Full,
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    /// Key of the last video device used, see [`devices::video_key`].
    device: Option<String>,
    per_device: HashMap<String, DeviceSettings>,
    volume: f32,
    /// Upscale with AMD FSR 1 when the video is shown larger than captured.
    fsr: bool,
    /// Show generated frames between captured ones, see [`crate::interp`].
    frame_gen: bool,
    /// Frame rate multiplier with frame generation: 2 or 3.
    frame_gen_factor: u32,
    /// Holds sound back this long to line it up with the picture, which arrives later.
    audio_delay_ms: f32,
    /// Lights up the black bars with the picture's colours, see [`crate::ambient`].
    ambient: bool,
    /// Anti-aliases the picture before FSR upscales it.
    smooth_edges: bool,
    /// How to upscale, when `fsr` is on.
    upscaler: Upscaler,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            device: None,
            per_device: HashMap::new(),
            volume: 1.0,
            fsr: true,
            frame_gen: false,
            frame_gen_factor: 2,
            audio_delay_ms: 0.0,
            ambient: true,
            smooth_edges: true,
            upscaler: Upscaler::Fsr,
        }
    }
}

/// The menu's name for upscaling off, or with `u`.
fn upscaler_name(u: Option<Upscaler>) -> &'static str {
    match u {
        None => "Off",
        Some(Upscaler::Fsr) => "FSR",
        Some(Upscaler::Anime4k3d) => "Anime4K 3D",
        Some(Upscaler::Anime4k) => "Anime4K",
    }
}

/// Wakes the UI at a precise moment. egui's own timed repaints can be late by a whole OS timer
/// tick (up to 15.6 ms on Windows), more than the 8 ms between a generated and a real frame.
struct Pacer(std::sync::mpsc::Sender<Instant>);

impl Pacer {
    fn start(ctx: egui::Context) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Instant>();
        // Ends when the app, holding the sender, is dropped.
        std::thread::spawn(move || {
            while let Ok(at) = rx.recv() {
                std::thread::sleep(at.saturating_duration_since(Instant::now()));
                ctx.request_repaint();
            }
        });
        Self(tx)
    }

    fn wake_at(&self, at: Instant) {
        let _ = self.0.send(at);
    }
}

pub struct App {
    ctx: egui::Context,
    settings: Settings,
    watcher: Watcher,
    devices: Devices,
    /// Key of the video device being shown.
    current: Option<String>,
    capture: Option<Capture>,
    /// Formats of the current device, kept across restarts so the menus don't flicker.
    formats: Vec<CameraFormat>,
    converter: Converter,
    /// GPU texture with the latest frame, and the frame's size in pixels.
    video: Option<(egui::TextureId, egui::Vec2)>,
    /// On-screen size of the video in physical pixels, as last drawn: what FSR upscales to.
    video_px: Option<[u32; 2]>,
    /// Since when frames have looked like no signal, see [`crate::capture::Frame::no_signal`].
    no_signal_since: Option<Instant>,
    /// A frame of the current capture had full-range levels.
    full_range_seen: bool,
    /// When to show the next frame of a frame generation sequence, and which: step `k` of `n`.
    next_step: Option<(Instant, u32, u32)>,
    pacer: Pacer,
    audio: Option<Audio>,
    audio_name: Option<String>,
    audio_error: Option<String>,
    fullscreen: bool,
    menu: Option<Menu>,
    /// Volume to go back to when unmuting.
    unmuted_volume: f32,
    /// Keeps the overlay up a while after a change made without the mouse, like the volume.
    overlay_until: Option<Instant>,
    /// Where the overlay's controls were drawn last frame: hovering them keeps them shown.
    controls_rects: Vec<Rect>,
    toasts: Vec<Toast>,
    /// A screenshot being written in the background.
    saving: Option<mpsc::Receiver<Result<PathBuf, String>>>,
    capture_rate: RateMeter,
    display_rate: RateMeter,
    recording: Option<Recording>,
    /// A stopped recording whose file is still being finished.
    finishing: Option<(PathBuf, mpsc::Receiver<Result<(), String>>)>,
    update_check: mpsc::Receiver<String>,
    /// Tag of a newer release, once the check found one.
    update: Option<String>,
}

/// A short message over the video, like "Screenshot saved".
struct Toast {
    text: String,
    /// A file it refers to, offered to be shown in the file browser.
    path: Option<PathBuf>,
    error: bool,
    until: Instant,
}

/// Events per second, averaged over about a second.
#[derive(Default)]
struct RateMeter {
    count: u32,
    since: Option<Instant>,
    last: Option<Instant>,
    rate: f32,
}

impl RateMeter {
    fn tick(&mut self) {
        let now = Instant::now();
        self.count += 1;
        self.last = Some(now);
        let since = *self.since.get_or_insert(now);
        let elapsed = now - since;
        if elapsed >= Duration::from_secs(1) {
            self.rate = self.count as f32 / elapsed.as_secs_f32();
            (self.count, self.since) = (0, Some(now));
        }
    }

    /// The rate, or 0 once events stopped coming.
    fn rate(&self) -> f32 {
        match self.last {
            Some(t) if t.elapsed() < Duration::from_millis(1500) => self.rate,
            _ => 0.0,
        }
    }
}

impl App {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        ui::apply_theme(&cc.egui_ctx);
        let settings = cc
            .storage
            .and_then(|s| eframe::get_value(s, eframe::APP_KEY))
            .unwrap_or_default();
        Self {
            ctx: cc.egui_ctx.clone(),
            settings,
            watcher: Watcher::start(cc.egui_ctx.clone()),
            devices: Devices::default(),
            current: None,
            capture: None,
            formats: Vec::new(),
            converter: Converter::for_egui(
                cc.wgpu_render_state
                    .as_ref()
                    .expect("eframe is built with the wgpu renderer"),
            ),
            video: None,
            video_px: None,
            no_signal_since: None,
            next_step: None,
            full_range_seen: false,
            pacer: Pacer::start(cc.egui_ctx.clone()),
            audio: None,
            audio_name: None,
            audio_error: None,
            fullscreen: false,
            menu: None,
            unmuted_volume: 1.0,
            overlay_until: None,
            controls_rects: Vec::new(),
            toasts: Vec::new(),
            saving: None,
            capture_rate: RateMeter::default(),
            display_rate: RateMeter::default(),
            recording: None,
            finishing: None,
            update_check: update::check(cc.egui_ctx.clone()),
            update: None,
        }
    }

    fn toast(&mut self, text: impl Into<String>, path: Option<PathBuf>, error: bool) {
        self.toasts.push(Toast {
            text: text.into(),
            path,
            error,
            until: Instant::now() + TOAST_FOR,
        });
    }

    fn toggle_recording(&mut self, active: Option<CameraFormat>) {
        if self.recording.is_some() {
            return self.stop_recording();
        }
        let (Some((_, size)), Some(cap)) = (self.video, &self.capture) else {
            return self.toast("No video to record yet", None, true);
        };
        let settings = record::Settings {
            size: [size.x as u32, size.y as u32],
            fps: active.map_or(60, |a| a.frame_rate()),
            full_range: self.full_range(),
            audio: self.audio.as_ref().map(|a| record::AudioFormat {
                rate: a.format.rate,
                channels: a.format.channels,
            }),
            audio_delay: Duration::from_secs_f32(self.settings.audio_delay_ms / 1000.0),
        };
        match record::start(settings) {
            Ok(r) => {
                cap.state.lock().unwrap().record = Some(r.input.clone());
                if let Some(a) = &self.audio {
                    a.set_tap(Some(r.input.clone()));
                }
                self.recording = Some(r);
            }
            Err(e) => self.toast(format!("Can't record: {e}"), None, true),
        }
    }

    /// Ends the recording; the file is finished in the background.
    fn stop_recording(&mut self) {
        let Some(r) = self.recording.take() else {
            return;
        };
        if let Some(cap) = &self.capture {
            cap.state.lock().unwrap().record = None;
        }
        if let Some(a) = &self.audio {
            a.set_tap(None);
        }
        self.finishing = Some((r.path, r.done));
    }

    /// Saves the current frame as a PNG, in the background.
    fn screenshot(&mut self) {
        let Some((size, rgba)) = self.converter.snapshot() else {
            return self.toast("No video to capture yet", None, true);
        };
        let (tx, rx) = mpsc::channel();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(snapshot::save_png(size, rgba));
            ctx.request_repaint();
        });
        self.saving = Some(rx);
    }

    fn info(&self, key: &str) -> Option<&CameraInfo> {
        self.devices
            .video
            .iter()
            .find(|d| devices::video_key(d) == key)
    }

    fn device_settings(&mut self) -> &mut DeviceSettings {
        let key = self.current.clone().unwrap_or_default();
        self.settings.per_device.entry(key).or_default()
    }

    /// Reacts to devices being plugged in or out.
    fn on_devices_changed(&mut self, devices: Devices) {
        self.devices = devices;
        if self
            .current
            .as_deref()
            .is_some_and(|k| self.info(k).is_none())
        {
            self.close();
        }
        if self.current.is_none() {
            let saved = self
                .settings
                .device
                .clone()
                .filter(|k| self.info(k).is_some());
            if let Some(key) = saved.or_else(|| self.devices.video.first().map(devices::video_key))
            {
                self.open(key);
            }
        }
        self.sync_audio();
    }

    fn close(&mut self) {
        self.capture = None;
        self.video = None;
        self.no_signal_since = None;
        self.full_range_seen = false;
        self.formats.clear();
        self.current = None;
    }

    fn open(&mut self, key: String) {
        // The new stream may differ in size, which one file can't hold.
        self.stop_recording();
        if self.current.as_ref() != Some(&key) {
            self.formats.clear();
        }
        // Drop the old capture first: it joins its thread and frees the device.
        self.capture = None;
        self.video = None;
        self.no_signal_since = None;
        self.full_range_seen = false;
        let Some(info) = self.info(&key) else { return };
        let index = info.index().clone();
        let format = self.settings.per_device.get(&key).and_then(|d| d.format);
        self.capture = Some(Capture::start(index, format, self.ctx.clone()));
        self.settings.device = Some(key.clone());
        self.current = Some(key);
        self.sync_audio();
    }

    fn set_format(&mut self, format: Option<CameraFormat>) {
        if let (Some(f), Some(key)) = (format, self.current.clone()) {
            self.device_settings().format = Some(f);
            self.open(key);
        }
    }

    /// Starts, switches or stops audio to match the current device's audio choice.
    fn sync_audio(&mut self) {
        let video_name = self
            .current
            .as_deref()
            .and_then(|k| self.info(k))
            .map(|i| i.human_name());
        let wanted = match video_name {
            None => None,
            Some(name) => match self.device_settings().audio.clone() {
                AudioChoice::Off => None,
                AudioChoice::Auto => {
                    devices::matching_audio(&name, &self.devices.audio).map(|a| a.name.clone())
                }
                AudioChoice::Device(d) => {
                    self.devices.audio.iter().any(|a| a.name == d).then_some(d)
                }
            },
        };
        if wanted == self.audio_name {
            return;
        }
        self.audio = None;
        self.audio_error = None;
        if let Some(name) = &wanted {
            match Audio::start(
                name,
                self.settings.volume,
                self.settings.audio_delay_ms / 1000.0,
            ) {
                Ok(a) => {
                    if let Some(r) = &self.recording {
                        a.set_tap(Some(r.input.clone()));
                    }
                    self.audio = Some(a);
                }
                Err(e) => self.audio_error = Some(format!("Audio: {e}")),
            }
        }
        self.audio_name = wanted;
    }

    fn set_fullscreen(&mut self, on: bool) {
        self.fullscreen = on;
        self.ctx
            .send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
    }

    fn device_label(&self, info: &CameraInfo) -> String {
        let name = info.human_name();
        let twins: Vec<_> = self
            .devices
            .video
            .iter()
            .filter(|d| d.human_name() == name)
            .collect();
        match twins.iter().position(|d| *d == info) {
            Some(n) if twins.len() > 1 => format!("{name} #{}", n + 1),
            _ => name,
        }
    }

    fn device_name(&self) -> String {
        self.current
            .as_deref()
            .and_then(|k| self.info(k))
            .map(|i| self.device_label(i))
            .unwrap_or_else(|| "No capture device".into())
    }

    fn full_range(&self) -> bool {
        let range = self
            .current
            .as_ref()
            .and_then(|k| self.settings.per_device.get(k))
            .map(|d| d.color_range)
            .unwrap_or_default();
        match range {
            ColorRange::Auto => self.full_range_seen,
            ColorRange::Limited => false,
            ColorRange::Full => true,
        }
    }

    /// How long to hold sound back: the user's setting, plus the half frame that frame
    /// generation delays the picture by.
    fn audio_delay(&self, active: Option<CameraFormat>) -> f32 {
        // The real frame shows (n - 1) / n of an interval late.
        let n = self.frame_gen_factor();
        let frame_gen = frame_interval(active).as_secs_f32() * (n - 1) as f32 / n as f32;
        self.settings.audio_delay_ms / 1000.0 + frame_gen
    }

    /// Frame rate multiplier: 1 without frame generation.
    fn frame_gen_factor(&self) -> u32 {
        match self.settings.frame_gen {
            true => self.settings.frame_gen_factor.clamp(2, 3),
            false => 1,
        }
    }

    fn apply_volume(&self) {
        if let Some(a) = &self.audio {
            a.set_volume(self.settings.volume);
        }
    }
}

/// The menu's sections, its left column.
const SECTIONS: [&str; 5] = ["Source", "Audio", "Picture", "Capture", "About"];

/// Where the menu is: which section, and which row of it has focus.
#[derive(Default)]
struct Menu {
    section: usize,
    row: usize,
}

/// A line of the menu.
#[derive(Clone, Copy, PartialEq)]
enum Setting {
    Device,
    Resolution,
    FrameRate,
    Colors,
    AudioInput,
    Volume,
    Delay,
    Display,
    Ambient,
    Fsr,
    SmoothEdges,
    FrameGen,
    Screenshots,
    Recordings,
    Version,
    Updates,
    SourceCode,
}

const SECTION_ROWS: [&[Setting]; 5] = [
    &[
        Setting::Device,
        Setting::Resolution,
        Setting::FrameRate,
        Setting::Colors,
    ],
    &[Setting::AudioInput, Setting::Volume, Setting::Delay],
    &[
        Setting::Display,
        Setting::Ambient,
        Setting::Fsr,
        Setting::SmoothEdges,
        Setting::FrameGen,
    ],
    &[Setting::Screenshots, Setting::Recordings],
    &[Setting::Version, Setting::Updates, Setting::SourceCode],
];

/// A value a setting can take.
#[derive(Clone, PartialEq)]
enum Value {
    Device(String),
    Resolution(nokhwa::utils::Resolution),
    Fps(u32),
    Range(ColorRange),
    Audio(AudioChoice),
    Level(f32),
    On(bool),
    Factor(u32),
    /// Upscaling off, or with this upscaler.
    Upscale(Option<Upscaler>),
}

/// The index `delta` steps from `current` among `len` options, stopping at the ends, or
/// wrapping around with `wrap`; `None` when that changes nothing.
fn step(current: Option<usize>, len: usize, delta: i32, wrap: bool) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let Some(i) = current else { return Some(0) };
    let j = match wrap {
        true => (i as i32 + delta).rem_euclid(len as i32),
        false => (i as i32 + delta).clamp(0, len as i32 - 1),
    } as usize;
    (j != i).then_some(j)
}

impl App {
    fn handle_keys(&mut self, ui: &egui::Ui, active: Option<CameraFormat>) {
        let pressed = |key| ui.input(|i| i.key_pressed(key));
        if pressed(Key::F11) {
            self.set_fullscreen(!self.fullscreen);
        }
        if pressed(Key::F12) {
            self.screenshot();
        }
        if pressed(Key::F9) {
            self.toggle_recording(active);
        }
        if pressed(Key::Escape) {
            self.menu = match self.menu {
                Some(_) => None,
                None => Some(Menu::default()),
            };
        }
        let Some(menu) = &mut self.menu else {
            if pressed(Key::ArrowUp) {
                self.nudge_volume(0.05);
            }
            if pressed(Key::ArrowDown) {
                self.nudge_volume(-0.05);
            }
            if pressed(Key::M) {
                self.toggle_mute();
            }
            return;
        };
        let rows = SECTION_ROWS[menu.section].len();
        if pressed(Key::Tab) {
            let delta = if ui.input(|i| i.modifiers.shift) {
                -1
            } else {
                1
            };
            if let Some(s) = step(Some(menu.section), SECTIONS.len(), delta, true) {
                (menu.section, menu.row) = (s, 0);
            }
            return;
        }
        if pressed(Key::ArrowDown) {
            menu.row = (menu.row + 1).min(rows - 1);
        }
        if pressed(Key::ArrowUp) {
            menu.row = menu.row.saturating_sub(1);
        }
        let setting = SECTION_ROWS[menu.section][menu.row.min(rows - 1)];
        if pressed(Key::ArrowLeft) {
            self.adjust(setting, -1, false, active);
        }
        if pressed(Key::ArrowRight) {
            self.adjust(setting, 1, false, active);
        }
        if pressed(Key::Enter) || pressed(Key::Space) {
            self.adjust(setting, 1, true, active);
        }
    }

    fn nudge_volume(&mut self, by: f32) {
        if self.audio.is_none() {
            return;
        }
        let steps = ((self.settings.volume + by) * 20.0)
            .round()
            .clamp(0.0, 20.0);
        self.settings.volume = steps / 20.0;
        self.apply_volume();
        self.overlay_until = Some(Instant::now() + Duration::from_secs(2));
    }

    fn toggle_mute(&mut self) {
        if self.settings.volume > 0.0 {
            self.unmuted_volume = self.settings.volume;
            self.settings.volume = 0.0;
        } else {
            self.settings.volume = self.unmuted_volume.max(0.05);
        }
        self.apply_volume();
        self.overlay_until = Some(Instant::now() + Duration::from_secs(2));
    }

    /// The values `setting` can take, and which it has now. Empty for rows that are actions.
    fn options(
        &self,
        setting: Setting,
        active: Option<CameraFormat>,
    ) -> (Vec<(String, Value)>, Option<usize>) {
        let on_off = |on: bool| {
            let list = vec![
                ("Off".to_string(), Value::On(false)),
                ("On".to_string(), Value::On(true)),
            ];
            (list, Some(on as usize))
        };
        let device = self
            .current
            .as_ref()
            .and_then(|k| self.settings.per_device.get(k));
        match setting {
            Setting::Device => {
                let list: Vec<_> = self
                    .devices
                    .video
                    .iter()
                    .map(|d| (self.device_label(d), Value::Device(devices::video_key(d))))
                    .collect();
                let now = list.iter().position(|(_, v)| match v {
                    Value::Device(k) => Some(k) == self.current.as_ref(),
                    _ => false,
                });
                (list, now)
            }
            Setting::Resolution => {
                let Some(active) = active else {
                    return (vec![], None);
                };
                // Smallest first, so → goes up.
                let mut list: Vec<_> = formats::resolutions(&self.formats)
                    .into_iter()
                    .map(|r| {
                        let label = format!("{} × {}", r.width(), r.height());
                        (label, Value::Resolution(r))
                    })
                    .collect();
                list.reverse();
                let now = list
                    .iter()
                    .position(|(_, v)| *v == Value::Resolution(active.resolution()));
                (list, now)
            }
            Setting::FrameRate => {
                let Some(active) = active else {
                    return (vec![], None);
                };
                let mut rates: Vec<u32> = formats::frame_rates(&self.formats, active.resolution())
                    .into_iter()
                    .filter_map(|(fps, ok)| ok.then_some(fps))
                    .collect();
                rates.sort_unstable();
                rates.dedup();
                let now = rates.iter().position(|&f| f == active.frame_rate());
                let list = rates
                    .into_iter()
                    .map(|f| (format!("{f} fps"), Value::Fps(f)))
                    .collect();
                (list, now)
            }
            Setting::Colors => {
                let auto = match self.full_range_seen {
                    true => "Auto (full)",
                    false => "Auto (limited)",
                };
                let list = vec![
                    (auto.to_string(), Value::Range(ColorRange::Auto)),
                    ("Limited".to_string(), Value::Range(ColorRange::Limited)),
                    ("Full".to_string(), Value::Range(ColorRange::Full)),
                ];
                let range = device.map(|d| d.color_range).unwrap_or_default();
                let now = list.iter().position(|(_, v)| *v == Value::Range(range));
                (list, now)
            }
            Setting::AudioInput => {
                let choice = device.map(|d| d.audio.clone()).unwrap_or_default();
                let auto = match (&choice, &self.audio_name) {
                    (AudioChoice::Auto, Some(n)) => format!("Auto · {n}"),
                    _ => "Auto".into(),
                };
                let mut list = vec![
                    (auto, Value::Audio(AudioChoice::Auto)),
                    ("Off".to_string(), Value::Audio(AudioChoice::Off)),
                ];
                // Line and capture inputs first; microphones are rarely what you want here.
                let (mics, lines): (Vec<_>, Vec<_>) =
                    self.devices.audio.iter().partition(|a| a.microphone);
                for a in lines.into_iter().chain(mics) {
                    let label = match a.microphone {
                        true => format!("{} (microphone)", a.name),
                        false => a.name.clone(),
                    };
                    list.push((label, Value::Audio(AudioChoice::Device(a.name.clone()))));
                }
                let now = list
                    .iter()
                    .position(|(_, v)| *v == Value::Audio(choice.clone()));
                (list, now)
            }
            Setting::Volume => {
                let list = (0..=20)
                    .map(|i| (format!("{}%", i * 5), Value::Level(i as f32 / 20.0)))
                    .collect();
                (list, Some((self.settings.volume * 20.0).round() as usize))
            }
            Setting::Delay => {
                let list = (0..=60)
                    .map(|i| (format!("{} ms", i * 5), Value::Level(i as f32 * 5.0)))
                    .collect();
                let now = (self.settings.audio_delay_ms / 5.0).round() as usize;
                (list, Some(now))
            }
            Setting::Display => {
                let list = vec![
                    ("Window".to_string(), Value::On(false)),
                    ("Fullscreen".to_string(), Value::On(true)),
                ];
                (list, Some(self.fullscreen as usize))
            }
            Setting::Ambient => on_off(self.settings.ambient),
            Setting::Fsr => {
                let all = [Upscaler::Fsr, Upscaler::Anime4k3d, Upscaler::Anime4k];
                let list: Vec<_> = std::iter::once(None)
                    .chain(all.map(Some))
                    .map(|u| (upscaler_name(u).to_string(), Value::Upscale(u)))
                    .collect();
                let now = list.iter().position(|(_, v)| {
                    *v == Value::Upscale(self.settings.fsr.then_some(self.settings.upscaler))
                });
                (list, now)
            }
            Setting::SmoothEdges => on_off(self.settings.smooth_edges),
            Setting::FrameGen => {
                let list = vec![
                    ("Off".to_string(), Value::Factor(1)),
                    ("2×".to_string(), Value::Factor(2)),
                    ("3×".to_string(), Value::Factor(3)),
                ];
                (list, Some(self.frame_gen_factor() as usize - 1))
            }
            _ => (vec![], None),
        }
    }

    /// Steps `setting` by `delta`, or runs it if it is an action.
    fn adjust(&mut self, setting: Setting, delta: i32, wrap: bool, active: Option<CameraFormat>) {
        let (list, now) = self.options(setting, active);
        if list.is_empty() {
            return self.activate(setting);
        }
        let Some(next) = step(now, list.len(), delta, wrap) else {
            return;
        };
        match (setting, list[next].1.clone()) {
            (_, Value::Device(key)) => self.open(key),
            (_, Value::Resolution(r)) => {
                let fps = active.map_or(60, |a| a.frame_rate());
                self.set_format(formats::pick(&self.formats, r, fps));
            }
            (_, Value::Fps(fps)) => {
                if let Some(a) = active {
                    self.set_format(formats::pick(&self.formats, a.resolution(), fps));
                }
            }
            (_, Value::Range(r)) => self.device_settings().color_range = r,
            (_, Value::Audio(choice)) => {
                self.device_settings().audio = choice;
                self.sync_audio();
            }
            (Setting::Volume, Value::Level(v)) => {
                self.settings.volume = v;
                self.apply_volume();
            }
            (_, Value::Level(ms)) => self.settings.audio_delay_ms = ms,
            (Setting::Display, Value::On(on)) => self.set_fullscreen(on),
            (Setting::Ambient, Value::On(on)) => self.settings.ambient = on,
            (_, Value::On(on)) => self.settings.smooth_edges = on,
            (_, Value::Upscale(u)) => {
                self.settings.fsr = u.is_some();
                if let Some(u) = u {
                    self.settings.upscaler = u;
                }
            }
            (_, Value::Factor(n)) => {
                self.settings.frame_gen = n > 1;
                if n > 1 {
                    self.settings.frame_gen_factor = n;
                }
            }
        }
    }

    fn activate(&mut self, setting: Setting) {
        let open_dir = |folder: &str| {
            let dir = snapshot::media_dir(folder);
            let _ = std::fs::create_dir_all(&dir);
            snapshot::reveal(&dir.join("."));
        };
        match setting {
            Setting::Screenshots => open_dir("Pictures"),
            Setting::Recordings => open_dir("Videos"),
            Setting::Updates => {
                if let Some(tag) = &self.update {
                    self.ctx.open_url(egui::OpenUrl::new_tab(update::page(tag)));
                }
            }
            Setting::SourceCode => {
                let url = env!("CARGO_PKG_REPOSITORY");
                self.ctx.open_url(egui::OpenUrl::new_tab(url));
            }
            _ => {}
        }
    }

    /// What a row shows: its name, the value of an action row, and a line explaining it.
    fn describe(&self, setting: Setting) -> (&'static str, String, String) {
        let folder = |f: &str| snapshot::media_dir(f).display().to_string();
        let none = String::new;
        match setting {
            Setting::Device => (
                "Device",
                none(),
                "The capture card to show. Cards plugged in later show up here.".into(),
            ),
            Setting::Resolution => (
                "Resolution",
                none(),
                "What the card sends. Some cards reach 60 fps only at lower resolutions.".into(),
            ),
            Setting::FrameRate => (
                "Frame rate",
                none(),
                "Frames per second the card sends at this resolution.".into(),
            ),
            Setting::Colors => (
                "Color range",
                none(),
                "Washed-out blacks or blown-out whites? Try the other range. Auto follows the card."
                    .into(),
            ),
            Setting::AudioInput => ("Sound from", none(), "Auto plays the card's own audio.".into()),
            Setting::Volume => (
                "Volume",
                none(),
                "Also the mouse wheel over the picture, or ↑ ↓ with the menu closed. M mutes."
                    .into(),
            ),
            Setting::Delay => (
                "Sound delay",
                none(),
                "Holds sound back to line it up with the picture. Raise it if sound comes first."
                    .into(),
            ),
            Setting::Display => (
                "Display",
                none(),
                "Also F11, or double-click the picture.".into(),
            ),
            Setting::Ambient => (
                "Ambient light",
                none(),
                "Fills the black bars beside the picture with its colours, softly, like a TV's ambient light."
                    .into(),
            ),
            Setting::Fsr => (
                "Upscaling",
                none(),
                "How the picture is enlarged when shown larger than captured: AMD FSR 1, or one of Anime4K's neural networks, which redraw detail at twice the size. Anime4K 3D is trained on 3D games and smooths their edges; Anime4K on animation."
                    .into(),
            ),
            Setting::SmoothEdges => (
                "Smooth edges",
                none(),
                "Softens the stair-stepped edges of games drawn at low resolution, before FSR enlarges them. Applies to FSR upscaling only."
                    .into(),
            ),
            Setting::FrameGen => (
                "Frame generation",
                none(),
                "Generated frames between captured ones, like Lossless Scaling: 60 fps becomes 120 or 180. Smoother, up to a frame later, and fast motion can show artifacts. Needs a display that fast."
                    .into(),
            ),
            Setting::Screenshots => (
                "Screenshots",
                "Open folder".into(),
                format!(
                    "F12 saves the picture as captured, as PNG, to {}.",
                    folder("Pictures")
                ),
            ),
            Setting::Recordings => {
                let note = if cfg!(windows) {
                    ""
                } else {
                    " Windows only for now."
                };
                (
                    "Recordings",
                    "Open folder".into(),
                    format!(
                        "F9 records picture and sound to MP4 with the GPU's encoder, to {}.{note}",
                        folder("Videos")
                    ),
                )
            }
            Setting::Version => (
                "Version",
                env!("CARGO_PKG_VERSION").into(),
                "Open Capture, free and open source.".into(),
            ),
            Setting::Updates => match &self.update {
                Some(tag) => (
                    "Updates",
                    format!("{tag} is out"),
                    "Enter opens its download page.".into(),
                ),
                None => (
                    "Updates",
                    "Up to date".into(),
                    "Checked on GitHub at every launch.".into(),
                ),
            },
            Setting::SourceCode => (
                "Source code",
                "GitHub".into(),
                "github.com/jpcerchiari/open-capture".into(),
            ),
        }
    }

    /// Draws the picture, with ambient light around it; returns where the picture went.
    fn draw_video(&mut self, ui: &mut egui::Ui, area: Rect) -> Option<Rect> {
        let (id, size) = self.video?;
        let ppp = ui.ctx().pixels_per_point();
        let rect = snap_to_pixels(fit(size, area), ppp);
        let px = rect.size() * ppp;
        self.video_px = Some([px.x.round() as u32, px.y.round() as u32]);
        let full = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        let painter = ui.painter();
        let bars = rect.width() < area.width() - 2.0 || rect.height() < area.height() - 2.0;
        if self.settings.ambient
            && bars
            && let Some(ambient) = self.converter.ambient()
        {
            // The blurred picture, scaled past the window so the bars take its edge colours,
            // dimmed so it lights the room rather than competes with the picture.
            let scale = (area.width() / rect.width()).max(area.height() / rect.height()) * 1.15;
            let glow = Rect::from_center_size(rect.center(), rect.size() * scale);
            let tint = Color32::from_gray(120);
            painter
                .with_clip_rect(area)
                .image(ambient, glow, full, tint);
            // Darker towards the window's edges.
            let edge = Color32::from_black_alpha(170);
            let clear = Color32::TRANSPARENT;
            let left = Rect::from_min_max(area.min, egui::pos2(rect.left(), area.bottom()));
            let right = Rect::from_min_max(egui::pos2(rect.right(), area.top()), area.max);
            let top = Rect::from_min_max(area.min, egui::pos2(area.right(), rect.top()));
            let bottom = Rect::from_min_max(egui::pos2(area.left(), rect.bottom()), area.max);
            ui::gradient(painter, left, edge, clear, true);
            ui::gradient(painter, right, clear, edge, true);
            ui::gradient(painter, top, edge, clear, false);
            ui::gradient(painter, bottom, clear, edge, false);
        }
        painter.image(id, rect, full, Color32::WHITE);
        Some(rect)
    }

    /// A message when there is no picture to look at, left of centre like a console's.
    fn draw_status(&self, ui: &egui::Ui, area: Rect, video: Option<Rect>, no_signal: bool) {
        let (icon, title, hint) = if self.devices.video.is_empty() {
            (
                ui::Icon::Gamepad,
                "No capture card",
                "Plug one in; it shows up here on its own.",
            )
        } else if no_signal {
            (
                ui::Icon::Tv,
                "No signal",
                "The card works but gets no picture. Check that the console is on\nand that its HDMI cable goes into the card's HDMI IN port.",
            )
        } else if video.is_none() {
            (ui::Icon::Hourglass, "Starting the card…", "")
        } else {
            return;
        };
        let painter = ui.painter();
        // Over the picture, never instead of it, so a dark scene misjudged as no signal stays visible.
        painter.rect_filled(area, 0, Color32::from_black_alpha(120));
        let x = area.left() + (area.width() * 0.12).max(48.0);
        let at = egui::pos2(x, area.center().y - 30.0);
        let title = ui::text(
            painter,
            at,
            egui::Align2::LEFT_BOTTOM,
            title,
            ui::display(46.0),
            ui::INK,
        );
        let icon_at = egui::pos2(x + 32.0, title.top() - 42.0);
        ui::icon(painter, icon_at, 64.0, icon, ui::INK_DIM);
        let hint = painter.layout(hint.to_owned(), ui::body(17.0), ui::INK_DIM, 640.0);
        painter.galley(
            egui::pos2(x + 2.0, title.bottom() + 10.0),
            hint,
            ui::INK_DIM,
        );
    }

    /// The overlay over the picture: what is playing, frame rates, key prompts and volume.
    fn draw_overlay(
        &mut self,
        ui: &mut egui::Ui,
        area: Rect,
        active: Option<CameraFormat>,
        error: Option<&str>,
        fade: f32,
    ) {
        let mut painter = ui.painter().clone();
        painter.set_opacity(fade);
        let margin = 40.0;
        let top = Rect::from_min_size(area.min, egui::vec2(area.width(), 150.0));
        let bottom = Rect::from_min_max(egui::pos2(area.left(), area.bottom() - 130.0), area.max);
        ui::gradient(&painter, top, ui::SCRIM, Color32::TRANSPARENT, false);
        ui::gradient(&painter, bottom, Color32::TRANSPARENT, ui::SCRIM, false);

        // Top left: the card and what it sends.
        let left = area.left() + margin;
        let name = ui::text(
            &painter,
            egui::pos2(left, area.top() + 28.0),
            egui::Align2::LEFT_TOP,
            &self.device_name(),
            ui::display(28.0),
            ui::INK,
        );
        let mut line = vec![];
        if let Some(f) = active {
            let r = f.resolution();
            line.push(format!("{} × {}", r.width(), r.height()));
            line.push(format!("{} fps", f.frame_rate()));
            line.push(match self.full_range() {
                true => "Full range".into(),
                false => "Limited range".into(),
            });
        }
        let detail = ui::text(
            &painter,
            egui::pos2(left + 1.0, name.bottom() + 4.0),
            egui::Align2::LEFT_TOP,
            &line.join("    "),
            ui::strong(15.0),
            ui::INK_DIM,
        );
        if let Some(e) = error {
            let at = egui::pos2(left + 1.0, detail.bottom() + 8.0);
            ui::text(
                &painter,
                at,
                egui::Align2::LEFT_TOP,
                e,
                ui::strong(15.0),
                ui::WARN,
            );
        }

        // Top right: frames per second shown, and how they are made.
        let right = area.right() - margin;
        let (shown, captured) = (self.display_rate.rate(), self.capture_rate.rate());
        if captured > 0.0 {
            let unit = ui::text(
                &painter,
                egui::pos2(right, area.top() + 62.0),
                egui::Align2::RIGHT_BOTTOM,
                "FPS",
                ui::strong(15.0),
                ui::INK_DIM,
            );
            let number = ui::text(
                &painter,
                egui::pos2(unit.left() - 6.0, area.top() + 68.0),
                egui::Align2::RIGHT_BOTTOM,
                &format!("{shown:.0}"),
                ui::display(36.0),
                ui::INK,
            );
            let n = self.frame_gen_factor();
            let mut notes = vec![];
            if n > 1 {
                notes.push(format!("{captured:.0} captured · frame gen {n}×"));
            }
            let upscaled = self
                .video_px
                .zip(self.video)
                .is_some_and(|([w, _], (_, size))| w as f32 > size.x);
            if self.settings.fsr && upscaled {
                notes.push(upscaler_name(Some(self.settings.upscaler)).into());
            }
            let mut y = number.bottom() + 2.0;
            if n > 1 && shown < captured * (n as f32 - 0.5) {
                // A display slower than the multiplied rate has no room for generated frames.
                let at = egui::pos2(right, y);
                let text = "Frame generation is dropping frames";
                ui::text(
                    &painter,
                    at,
                    egui::Align2::RIGHT_TOP,
                    text,
                    ui::strong(14.0),
                    ui::WARN,
                );
                y += 20.0;
            }
            if !notes.is_empty() {
                let at = egui::pos2(right, y);
                let text = notes.join(" · ");
                ui::text(
                    &painter,
                    at,
                    egui::Align2::RIGHT_TOP,
                    &text,
                    ui::strong(14.0),
                    ui::INK_DIM,
                );
            }
        }

        // Bottom left: key prompts, clickable too.
        let recording = self.recording.is_some();
        let prompts = [
            ("F12", "Screenshot"),
            (
                "F9",
                if recording {
                    "Stop recording"
                } else {
                    "Record"
                },
            ),
            (
                "F11",
                if self.fullscreen {
                    "Window"
                } else {
                    "Fullscreen"
                },
            ),
            ("Esc", "Menu"),
        ];
        let mut x = left;
        let y = area.bottom() - margin - 22.0;
        let mut clicked = None;
        for (i, (key, action)) in prompts.iter().enumerate() {
            let width = ui::prompt_width(&painter, key, action);
            let rect = Rect::from_min_size(egui::pos2(x, y), egui::vec2(width, 22.0))
                .expand2(egui::vec2(8.0, 6.0));
            let response = ui.interact(rect, ui.scope_id().with(("prompt", i)), Sense::click());
            ui::prompt(&painter, egui::pos2(x, y), key, action, response.hovered());
            if response.clicked() {
                clicked = Some(i);
            }
            self.controls_rects.push(rect);
            x += width + 32.0;
        }
        match clicked {
            Some(0) => self.screenshot(),
            Some(1) => self.toggle_recording(active),
            Some(2) => self.set_fullscreen(!self.fullscreen),
            Some(3) => self.menu = Some(Menu::default()),
            _ => {}
        }

        // Bottom right: volume; a click mutes.
        let label = match (&self.audio, self.settings.volume) {
            (None, _) => "No sound".to_string(),
            (Some(_), 0.0) => "Muted".to_string(),
            (Some(_), v) => format!("{:.0}%", v * 100.0),
        };
        let value = ui::text(
            &painter,
            egui::pos2(right, y + 11.0),
            egui::Align2::RIGHT_CENTER,
            &label,
            ui::strong(17.0),
            ui::INK,
        );
        let speaker = match (&self.audio, self.settings.volume) {
            (Some(_), v) if v > 0.0 => ui::Icon::Speaker,
            _ => ui::Icon::Muted,
        };
        if self.audio.is_none() {
            let at = egui::pos2(value.left() - 18.0, y + 11.0);
            ui::icon(&painter, at, 20.0, speaker, ui::INK_DIM);
        }
        if self.audio.is_some() {
            let bar = Rect::from_min_size(
                egui::pos2(value.left() - 14.0 - 120.0, y + 9.0),
                egui::vec2(120.0, 4.0),
            );
            painter.rect_filled(bar, 2, ui::INK_FAINT);
            let filled = egui::vec2(bar.width() * self.settings.volume, 4.0);
            painter.rect_filled(Rect::from_min_size(bar.min, filled), 2, ui::INK);
            let icon_at = egui::pos2(bar.left() - 24.0, y + 11.0);
            ui::icon(&painter, icon_at, 20.0, speaker, ui::INK);
            let hit = Rect::from_min_max(
                egui::pos2(icon_at.x - 14.0, y - 6.0),
                egui::pos2(right, y + 28.0),
            );
            if ui
                .interact(hit, ui.scope_id().with("mute"), Sense::click())
                .clicked()
            {
                self.toggle_mute();
            }
            self.controls_rects.push(hit);
        }
    }

    /// Recording time and notices, shown whether the overlay is or not.
    fn draw_notices(&mut self, ui: &mut egui::Ui, area: Rect) {
        let painter = ui.painter().clone();
        let right = area.right() - 40.0;
        let mut y = area.top() + 128.0;
        if let Some(r) = &self.recording {
            let secs = r.started.elapsed().as_secs();
            let text = format!("REC  {:02}:{:02}", secs / 60, secs % 60);
            let at = egui::pos2(right, y);
            let text = ui::text(
                &painter,
                at,
                egui::Align2::RIGHT_TOP,
                &text,
                ui::display(18.0),
                ui::INK,
            );
            painter.circle_filled(
                egui::pos2(text.left() - 12.0, text.center().y),
                6.0,
                ui::ACCENT,
            );
            y = text.bottom() + 14.0;
            ui.ctx().request_repaint_after(Duration::from_millis(500));
        }
        let mut reveal = None;
        for (i, t) in self.toasts.iter().enumerate() {
            let color = if t.error { ui::WARN } else { ui::INK };
            let title = painter.layout_no_wrap(t.text.clone(), ui::strong(16.0), color);
            let link = t.path.as_ref().map(|_| {
                painter.layout_no_wrap("Show in folder".into(), ui::strong(14.0), ui::ACCENT)
            });
            let link_size = link.as_ref().map_or(egui::Vec2::ZERO, |l| l.size());
            let width = title.size().x.max(link_size.x) + 32.0 + 30.0;
            let height = 32.0
                + title.size().y
                + if link.is_some() {
                    link_size.y + 4.0
                } else {
                    0.0
                };
            let rect = Rect::from_min_size(egui::pos2(right - width, y), egui::vec2(width, height));
            painter.rect_filled(rect, 8, ui::RAISED);
            let title_at = egui::pos2(rect.left() + 16.0 + 30.0, rect.top() + 16.0);
            let icon = if t.error {
                ui::Icon::Warning
            } else {
                ui::Icon::Check
            };
            let icon_at = egui::pos2(rect.left() + 16.0 + 10.0, title_at.y + title.size().y / 2.0);
            ui::icon(&painter, icon_at, 20.0, icon, color);
            let link_at = title_at + egui::vec2(0.0, title.size().y + 4.0);
            painter.galley(title_at, title, color);
            if let Some(link) = link {
                let hit = Rect::from_min_size(link_at, link_size).expand(4.0);
                let response = ui.interact(hit, ui.scope_id().with(("toast", i)), Sense::click());
                if response.hovered() {
                    painter.rect_filled(hit, 4, ui::HOVER);
                }
                painter.galley(link_at, link, ui::ACCENT);
                if response.clicked() {
                    reveal = t.path.clone();
                }
            }
            y = rect.bottom() + 10.0;
        }
        if let Some(path) = reveal {
            snapshot::reveal(&path);
        }
        if let Some(t) = self.toasts.iter().map(|t| t.until).min() {
            ui.ctx()
                .request_repaint_after(t.saturating_duration_since(Instant::now()));
        }
    }

    /// The menu, over the dimmed picture: sections on the left, the section's rows on the right.
    fn draw_menu(&mut self, ui: &mut egui::Ui, area: Rect, active: Option<CameraFormat>) {
        let Some(menu) = &self.menu else { return };
        let (section, focus) = (menu.section, menu.row);
        let painter = ui.painter().clone();
        let full = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        if let Some(ambient) = self.converter.ambient().filter(|_| self.video.is_some()) {
            painter.image(ambient, area, full, Color32::WHITE);
        }
        painter.rect_filled(area, 0, ui::BACKDROP);

        let margin = (area.width() * 0.06).clamp(32.0, 96.0);
        let top = area.top() + margin;
        let column = area.left() + margin;
        ui::text(
            &painter,
            egui::pos2(column, top),
            egui::Align2::LEFT_TOP,
            "Settings",
            ui::display(40.0),
            ui::INK,
        );

        // Sections.
        let mut picked_section = None;
        let mut y = top + 92.0;
        let icons = [
            ui::Icon::Gamepad,
            ui::Icon::Speaker,
            ui::Icon::Monitor,
            ui::Icon::Camera,
            ui::Icon::Info,
        ];
        for (i, name) in SECTIONS.iter().enumerate() {
            let galley =
                painter.layout_no_wrap(name.to_string(), ui::display(24.0), Color32::PLACEHOLDER);
            let rect = Rect::from_min_size(egui::pos2(column + 38.0, y), galley.size());
            let id = ui.scope_id().with(("section", i));
            let hit = rect.with_min_x(column).expand(6.0);
            let response = ui.interact(hit, id, Sense::click());
            let color = match (i == section, response.hovered()) {
                (true, _) => ui::INK,
                (false, true) => ui::INK_DIM,
                (false, false) => ui::INK_FAINT,
            };
            painter.galley(rect.min, galley, color);
            let icon_at = egui::pos2(column + 12.0, rect.center().y);
            ui::icon(&painter, icon_at, 24.0, icons[i], color);
            if i == section {
                let underline = Rect::from_min_size(
                    egui::pos2(rect.left(), rect.bottom() + 4.0),
                    egui::vec2(rect.width(), 3.0),
                );
                painter.rect_filled(underline, 1, ui::ACCENT);
            }
            if response.clicked() {
                picked_section = Some(i);
            }
            y += 54.0;
        }

        // The section's rows.
        let x0 = column + 260.0;
        let width = (area.right() - margin - x0).min(760.0);
        let mut y = top + 84.0;
        let mut change = None;
        let mut hovered_row = None;
        let rows = SECTION_ROWS[section];
        let moved = ui.input(|i| i.pointer.delta() != egui::Vec2::ZERO);
        for (i, &setting) in rows.iter().enumerate() {
            let (label, action, _) = self.describe(setting);
            let (list, now) = self.options(setting, active);
            let rect = Rect::from_min_size(egui::pos2(x0, y), egui::vec2(width, 60.0));
            let response = ui.interact(
                rect,
                ui.scope_id().with(("row", section, i)),
                Sense::click(),
            );
            if response.hovered() && moved {
                hovered_row = Some(i);
            }
            if i == focus {
                painter.rect_filled(rect, 8, ui::HOVER);
                let stroke = egui::Stroke::new(2.0, ui::ACCENT);
                painter.rect_stroke(rect, 8, stroke, egui::StrokeKind::Inside);
            }
            let label_at = egui::pos2(rect.left() + 22.0, rect.center().y);
            ui::text(
                &painter,
                label_at,
                egui::Align2::LEFT_CENTER,
                label,
                ui::strong(19.0),
                ui::INK,
            );

            let actionable = list.is_empty() && setting != Setting::Version;
            let (value, back, forward) = match (list.is_empty(), now) {
                (true, _) => (action, false, actionable),
                (false, Some(n)) => (list[n].0.clone(), n > 0, n + 1 < list.len()),
                (false, None) => ("—".to_string(), false, true),
            };
            let color = if actionable { ui::ACCENT } else { ui::INK };
            let value_at = egui::pos2(rect.right() - 44.0, rect.center().y);
            let shown = ui::text(
                &painter,
                value_at,
                egui::Align2::RIGHT_CENTER,
                &value,
                ui::strong(19.0),
                color,
            );
            let arrow_color = |on: bool| match on {
                true => ui::INK,
                false => ui::INK_FAINT.gamma_multiply(0.5),
            };
            let y_mid = rect.center().y;
            if !list.is_empty() {
                ui::arrow(
                    &painter,
                    egui::pos2(shown.left() - 18.0, y_mid),
                    false,
                    arrow_color(back),
                );
            }
            if forward || !list.is_empty() {
                ui::arrow(
                    &painter,
                    egui::pos2(rect.right() - 22.0, y_mid),
                    true,
                    arrow_color(forward),
                );
            }
            // Level settings also show how far along they are.
            if matches!(setting, Setting::Volume | Setting::Delay)
                && let Some(n) = now
            {
                let bar = Rect::from_min_size(
                    egui::pos2(shown.left() - 40.0 - 160.0, y_mid - 2.0),
                    egui::vec2(160.0, 4.0),
                );
                painter.rect_filled(bar, 2, ui::INK_FAINT);
                let part = n as f32 / (list.len() - 1).max(1) as f32;
                let filled = egui::vec2(bar.width() * part, 4.0);
                painter.rect_filled(Rect::from_min_size(bar.min, filled), 2, ui::ACCENT);
            }
            if response.clicked() {
                let on_back_arrow = !list.is_empty()
                    && response
                        .interact_pointer_pos()
                        .is_some_and(|p| p.x < shown.left() - 4.0 && p.x > shown.left() - 40.0);
                change = Some(match on_back_arrow {
                    true => (i, setting, -1, false),
                    false => (i, setting, 1, true),
                });
            }
            y += 66.0;
        }

        // What the focused row does.
        let hint = self.describe(rows[focus.min(rows.len() - 1)]).2;
        let galley = painter.layout(hint, ui::body(16.0), ui::INK_DIM, width - 44.0);
        painter.galley(egui::pos2(x0 + 22.0, y + 18.0), galley, ui::INK_DIM);

        // Key prompts; Esc is clickable.
        let y = area.bottom() - margin - 22.0;
        let mut x = column;
        let mut close = false;
        let prompts = [
            ("↑ ↓", "Select"),
            ("← →", "Change"),
            ("Tab", "Section"),
            ("Esc", "Close"),
        ];
        for (key, action) in prompts {
            let width = ui::prompt_width(&painter, key, action);
            let mut hovered = false;
            if key == "Esc" {
                let rect = Rect::from_min_size(egui::pos2(x, y), egui::vec2(width, 22.0))
                    .expand2(egui::vec2(8.0, 6.0));
                let response = ui.interact(rect, ui.scope_id().with("close"), Sense::click());
                (hovered, close) = (response.hovered(), response.clicked());
            }
            ui::prompt(&painter, egui::pos2(x, y), key, action, hovered);
            x += width + 32.0;
        }

        if close {
            self.menu = None;
            return;
        }
        if let Some(m) = &mut self.menu {
            if let Some(s) = picked_section {
                (m.section, m.row) = (s, 0);
            } else if let Some(i) = hovered_row {
                m.row = i;
            }
        }
        if let Some((i, setting, delta, wrap)) = change {
            if let Some(m) = &mut self.menu {
                m.row = i;
            }
            self.adjust(setting, delta, wrap, active);
        }
    }
}

/// Time between captured frames.
fn frame_interval(active: Option<CameraFormat>) -> Duration {
    Duration::from_secs(1) / active.map_or(60, |a| a.frame_rate()).max(1)
}

/// Largest rect with the video's aspect ratio that fits inside `area`, centered.
fn fit(video: egui::Vec2, area: Rect) -> Rect {
    let scale = (area.width() / video.x).min(area.height() / video.y);
    Rect::from_center_size(area.center(), video * scale)
}

/// Aligns `rect` to whole physical pixels, so an upscaled frame of exactly its size is shown
/// texel for pixel instead of being resampled again.
fn snap_to_pixels(rect: Rect, pixels_per_point: f32) -> Rect {
    let snap =
        |p: egui::Pos2| ((p.to_vec2() * pixels_per_point).round() / pixels_per_point).to_pos2();
    Rect::from_min_max(snap(rect.min), snap(rect.max))
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.settings);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if let Some(d) = self.watcher.take() {
            self.on_devices_changed(d);
        }

        let active_now = self
            .capture
            .as_ref()
            .and_then(|c| c.state.lock().unwrap().active);
        self.handle_keys(ui, active_now);

        let (mut active, mut error, mut frame) = (None, self.devices.error.clone(), None);
        if let Some(cap) = &self.capture {
            let mut s = cap.state.lock().unwrap();
            // A frame that comes before its predecessor's frame generation sequence is over waits
            // for it, rather than cut it short: repaints land on the display's refresh, so the
            // sequence's last step can come a little after the next frame arrives.
            if self.next_step.is_none() {
                frame = s.frame.take();
            } else if s.frame.is_some() {
                ui.ctx().request_repaint();
            }
            if !s.formats.is_empty() {
                self.formats = std::mem::take(&mut s.formats);
            }
            active = s.active;
            error = s.error.clone().or(error);
        }
        if let Some(a) = &self.audio {
            a.set_delay(self.audio_delay(active));
        }

        // Uploaded after the lock is released, so the capture thread never waits on the GPU.
        let upscale_to = self.video_px.filter(|_| self.settings.fsr);
        if let Some((arrived, f)) = frame {
            self.full_range_seen |= f.full_range;
            let full = self.full_range();
            self.converter.set_full_range(full);
            self.converter.set_smooth_edges(self.settings.smooth_edges);
            self.converter.set_upscaler(self.settings.upscaler);
            self.capture_rate.tick();
            self.display_rate.tick();
            let factor = self.frame_gen_factor();
            let shown = self.converter.show(&f, upscale_to, factor);
            self.video = Some((
                shown.texture,
                egui::vec2(f.size[0] as f32, f.size[1] as f32),
            ));
            // The other generated frames, then the real one, follow evenly spread to the next one.
            // Timed from the frame's arrival rather than from now, which lags it by up to a
            // refresh or two: timed from now, each sequence would end later, until a frame got
            // overwritten before it was shown.
            self.next_step = shown.real_pending.then(|| {
                let at = arrived + frame_interval(active) / factor;
                self.pacer.wake_at(at);
                (at, 1, factor)
            });
            self.no_signal_since = f
                .no_signal
                .then(|| self.no_signal_since.unwrap_or_else(Instant::now));
        } else if let Some((at, k, n)) = self.next_step
            && Instant::now() + Duration::from_millis(1) >= at
        {
            self.next_step = None;
            if let Some((texture, _)) = &mut self.video {
                if k + 1 < n {
                    *texture = self
                        .converter
                        .show_generated(upscale_to, (k + 1) as f32 / n as f32);
                    let next = at + frame_interval(active) / n;
                    self.pacer.wake_at(next);
                    self.next_step = Some((next, k + 1, n));
                } else {
                    *texture = self.converter.show_real(upscale_to);
                }
                self.display_rate.tick();
            }
        }

        if let Some(rx) = &self.saving
            && let Ok(result) = rx.try_recv()
        {
            self.saving = None;
            match result {
                Ok(path) => self.toast("Screenshot saved", Some(path), false),
                Err(e) => self.toast(format!("Screenshot failed: {e}"), None, true),
            }
        }
        // A recording the writer ended by itself, as when the resolution changed.
        if let Some(Ok(result)) = self.recording.as_ref().map(|r| r.done.try_recv()) {
            let path = self.recording.as_ref().map(|r| r.path.clone());
            self.stop_recording();
            self.finishing = None;
            match result {
                Ok(()) => self.toast("Recording saved", path, false),
                Err(e) => self.toast(format!("Recording stopped: {e}"), None, true),
            }
        }
        if let Some((path, done)) = &self.finishing
            && let Ok(result) = done.try_recv()
        {
            let path = path.clone();
            self.finishing = None;
            match result {
                Ok(()) => self.toast("Recording saved", Some(path), false),
                Err(e) => self.toast(format!("Recording failed: {e}"), None, true),
            }
        }
        self.toasts.retain(|t| t.until > Instant::now());
        if let Ok(tag) = self.update_check.try_recv() {
            self.update = Some(tag);
        }

        let no_signal = self
            .no_signal_since
            .is_some_and(|t| t.elapsed() >= NO_SIGNAL_AFTER);
        let error = error.or_else(|| self.audio_error.clone());

        // The overlay shows while the mouse moves, over its controls, or with nothing else to see.
        let still = ui.input(|i| i.pointer.time_since_last_movement());
        let pointer = ui.input(|i| i.pointer.hover_pos());
        let over_controls =
            pointer.is_some_and(|p| self.controls_rects.iter().any(|r| r.contains(p)));
        let shown_recently = self.overlay_until.is_some_and(|t| t > Instant::now());
        let show_overlay = over_controls
            || still < HIDE_CONTROLS_AFTER
            || shown_recently
            || self.video.is_none()
            || no_signal;
        if still < HIDE_CONTROLS_AFTER {
            // Nothing else may repaint when it is time to hide (no video frames).
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f32(HIDE_CONTROLS_AFTER - still));
        }
        if let Some(t) = self.overlay_until {
            ui.ctx()
                .request_repaint_after(t.saturating_duration_since(Instant::now()));
        }
        let fade = ui.ctx().animate_bool_with_time(
            egui::Id::unique("overlay"),
            show_overlay && self.menu.is_none(),
            0.25,
        );

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ui, |ui| {
                let area = ui.max_rect();
                let video_rect = self.draw_video(ui, area);
                let video = ui.interact(area, ui.scope_id().with("video"), Sense::click());
                if video.double_clicked() {
                    self.set_fullscreen(!self.fullscreen);
                }
                if video.hovered() && self.menu.is_none() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll != 0.0 {
                        self.nudge_volume(scroll.signum() * 0.05);
                    }
                    if !show_overlay {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                    }
                }
                self.controls_rects.clear();
                if self.menu.is_some() {
                    self.draw_menu(ui, area, active);
                } else {
                    self.draw_status(ui, area, video_rect, no_signal);
                    if fade > 0.0 {
                        self.draw_overlay(ui, area, active, error.as_deref(), fade);
                    }
                }
                self.draw_notices(ui, area);
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_through_options() {
        assert_eq!(step(Some(1), 3, 1, false), Some(2));
        assert_eq!(step(Some(2), 3, 1, false), None, "stops at the end");
        assert_eq!(step(Some(2), 3, 1, true), Some(0), "or wraps");
        assert_eq!(step(Some(0), 3, -1, true), Some(2));
        assert_eq!(
            step(None, 3, -1, false),
            Some(0),
            "unknown starts at the first"
        );
        assert_eq!(step(Some(0), 0, 1, true), None);
    }

    #[test]
    fn fit_keeps_aspect_and_centers() {
        let area = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 1000.0));
        let r = fit(egui::vec2(1920.0, 1080.0), area);
        assert_eq!(r.width(), 1000.0);
        assert!((r.height() - 562.5).abs() < 0.01);
        assert_eq!(r.center(), area.center());
    }
}
