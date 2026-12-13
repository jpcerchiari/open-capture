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
use crate::gpu::Converter;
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
        }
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
    /// When the captured frame behind a generated one is due on screen.
    /// When to show the next frame of a frame generation sequence, and which: step `k` of `n`.
    next_step: Option<(Instant, u32, u32)>,
    pacer: Pacer,
    audio: Option<Audio>,
    audio_name: Option<String>,
    audio_error: Option<String>,
    fullscreen: bool,
    settings_open: bool,
    /// Where the floating controls were drawn last frame: hovering them keeps them shown.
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
            settings_open: false,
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

    /// Status line over the top of the video: device, format, enhancements and frame rates.
    fn top_bar(
        &self,
        ui: &mut egui::Ui,
        active: Option<CameraFormat>,
        no_signal: bool,
        error: bool,
    ) {
        ui.horizontal(|ui| {
            let (color, status) = if error {
                (ui::BAD, "Error")
            } else if self.current.is_none() {
                (ui::TEXT_DIM, "No device")
            } else if no_signal {
                (ui::WARN, "No signal")
            } else if self.video.is_some() {
                (ui::OK, "Live")
            } else {
                (ui::WARN, "Starting")
            };
            ui::dot(ui, color);
            ui.label(egui::RichText::new(self.device_name()).strong());
            ui::chip(ui, status, color);
            if let Some(f) = active {
                let r = f.resolution();
                ui.label(
                    egui::RichText::new(format!(
                        "{}×{} · {} fps",
                        r.width(),
                        r.height(),
                        f.frame_rate()
                    ))
                    .color(ui::TEXT_DIM),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(tag) = &self.update {
                    let chip = ui::chip(ui, &format!("⬆ Update {tag}"), ui::OK)
                        .interact(Sense::click())
                        .on_hover_text("A new version is out. Click to open its download page.");
                    if chip.clicked() {
                        ui.ctx().open_url(egui::OpenUrl::new_tab(update::page(tag)));
                    }
                }
                let (shown, captured) = (self.display_rate.rate(), self.capture_rate.rate());
                if captured > 0.0 {
                    let text = if self.settings.frame_gen {
                        format!("{captured:.0} → {shown:.0} fps")
                    } else {
                        format!("{shown:.0} fps")
                    };
                    ui::chip(ui, &text, ui::TEXT);
                }
                let n = self.frame_gen_factor();
                if n > 1 {
                    // A display refreshing slower than the multiplied rate has no room for the
                    // generated frames; they then only add delay.
                    if captured > 0.0 && shown < captured * (n as f32 - 0.5) {
                        ui::chip(ui, "Frame gen: display too slow", ui::WARN).on_hover_text(
                            "This display refreshes too slowly to show the extra frames. Use a faster display or turn frame generation off.",
                        );
                    } else {
                        ui::chip(ui, &format!("Frame gen {n}×"), ui::ACCENT_2);
                    }
                }
                if self.settings.fsr && self.upscaling() {
                    ui::chip(ui, "FSR", ui::ACCENT_2);
                }
                if self.full_range() {
                    ui::chip(ui, "Full range", ui::TEXT_DIM);
                }
            });
        });
    }

    /// Whether the video is shown larger than captured.
    fn upscaling(&self) -> bool {
        match (self.video, self.video_px) {
            (Some((_, size)), Some([w, h])) => w as f32 > size.x && h as f32 > size.y,
            _ => false,
        }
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

    /// The floating buttons at the bottom.
    fn controls(&mut self, ui: &mut egui::Ui, active: Option<CameraFormat>) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let has_video = self.video.is_some();
            if ui
                .add_enabled_ui(has_video, |ui| ui::icon_button(ui, "📷", false))
                .inner
                .on_hover_text("Screenshot (F12)")
                .clicked()
            {
                self.screenshot();
            }
            let recording = self.recording.is_some();
            let (icon, hint) = match recording {
                true => ("⏹", "Stop recording (F9)"),
                false => ("⏺", "Record (F9)"),
            };
            if ui
                .add_enabled_ui(has_video || recording, |ui| {
                    ui::icon_button(ui, icon, recording)
                })
                .inner
                .on_hover_text(hint)
                .clicked()
            {
                self.toggle_recording(active);
            }
            ui.separator();
            let muted = self.settings.volume == 0.0 || self.audio.is_none();
            let icon = match self.settings.volume {
                _ if muted => "🔇",
                v if v < 0.5 => "🔉",
                _ => "🔊",
            };
            let hint = match &self.audio_name {
                Some(name) => format!("Audio: {name}"),
                None => "No audio input".into(),
            };
            if ui::icon_button(ui, icon, false)
                .on_hover_text(hint)
                .clicked()
                && self.audio.is_some()
            {
                // Mute toggles between silence and full volume.
                self.settings.volume = if self.settings.volume > 0.0 { 0.0 } else { 1.0 };
                self.apply_volume();
            }
            ui.spacing_mut().slider_width = 110.0;
            if ui
                .add(egui::Slider::new(&mut self.settings.volume, 0.0..=1.0).show_value(false))
                .changed()
            {
                self.apply_volume();
            }
            ui.separator();
            if ui::icon_button(ui, "⚙", self.settings_open)
                .on_hover_text("Settings")
                .clicked()
            {
                self.settings_open = !self.settings_open;
            }
            let (icon, hint) = match self.fullscreen {
                true => ("🗗", "Exit fullscreen (F11 or Esc)"),
                false => ("⛶", "Fullscreen (F11)"),
            };
            if ui::icon_button(ui, icon, false)
                .on_hover_text(hint)
                .clicked()
            {
                self.set_fullscreen(!self.fullscreen);
            }
        });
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

    /// The settings drawer.
    fn settings_panel(&mut self, ui: &mut egui::Ui, active: Option<CameraFormat>) {
        ui.horizontal(|ui| {
            ui.heading("Settings");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui::icon_button(ui, "✖", false)
                    .on_hover_text("Close (Esc)")
                    .clicked()
                {
                    self.settings_open = false;
                }
            });
        });
        ui.add_space(4.0);
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui::section(ui, "📹", "Source", |ui| self.source_settings(ui, active));
            ui.add_space(6.0);
            ui::section(ui, "🔊", "Audio", |ui| self.audio_settings(ui));
            ui.add_space(6.0);
            ui::section(ui, "✨", "Enhancements", |ui| {
                ui::switch_row(
                    ui,
                    "FSR upscaling",
                    "Sharper picture with AMD FSR 1 when the video is shown larger than captured, e.g. 720p on a bigger screen.",
                    &mut self.settings.fsr,
                );
                ui.add_space(4.0);
                ui.label("Frame generation");
                let options = [
                    (1, "Off".to_string(), None),
                    (2, "2×".to_string(), None),
                    (3, "3×".to_string(), None),
                ];
                if let Some(n) = ui::segmented(ui, self.frame_gen_factor(), &options) {
                    self.settings.frame_gen = n > 1;
                    if n > 1 {
                        self.settings.frame_gen_factor = n;
                    }
                }
                ui::caption(
                    ui,
                    "Multiplies the frame rate with generated frames between captured ones, like Lossless Scaling: 60 fps becomes 120 or 180. Smoother, but the picture shows up to a frame later and fast motion can show artifacts. Needs a display that refreshes that fast.",
                );
            });
            ui.add_space(6.0);
            ui::section(ui, "📷", "Screenshots and recordings", |ui| {
                for (folder, text) in [
                    ("Pictures", "F12 saves the picture as captured, as PNG, to"),
                    ("Videos", "F9 records video and sound as MP4, with the GPU's encoder, to"),
                ] {
                    let dir = snapshot::media_dir(folder);
                    ui::caption(ui, &format!("{text} {}", dir.display()));
                    if ui.button(format!("📁  Open {folder}")).clicked() {
                        let _ = std::fs::create_dir_all(&dir);
                        snapshot::reveal(&dir.join("."));
                    }
                }
            });
            ui.add_space(6.0);
            ui::section(ui, "ℹ", "About", |ui| {
                ui.label(format!("Open Capture {}", env!("CARGO_PKG_VERSION")));
                match &self.update {
                    Some(tag) => {
                        ui.hyperlink_to(format!("⬆  Version {tag} is out: download"), update::page(tag));
                    }
                    None => ui::caption(ui, "Checks GitHub for new versions at launch."),
                }
                ui.hyperlink_to("github.com/jpcerchiari/open-capture", env!("CARGO_PKG_REPOSITORY"));
                ui::caption(ui, "F11 fullscreen · F12 screenshot · double-click the video for fullscreen");
            });
        });
    }

    fn source_settings(&mut self, ui: &mut egui::Ui, active: Option<CameraFormat>) {
        ui::caption(ui, "Device");
        let mut picked_device = None;
        egui::ComboBox::from_id_salt("device")
            .width(ui.available_width())
            .selected_text(self.device_name())
            .show_ui(ui, |ui| {
                for d in &self.devices.video {
                    let key = devices::video_key(d);
                    let selected = Some(&key) == self.current.as_ref();
                    if ui
                        .selectable_label(selected, self.device_label(d))
                        .clicked()
                    {
                        picked_device = Some(key);
                    }
                }
            });
        if let Some(key) = picked_device.filter(|k| Some(k) != self.current.as_ref()) {
            self.open(key);
        }
        let Some(active) = active else { return };

        let mut picked = None;
        ui::caption(ui, "Resolution");
        let res_label = |r: nokhwa::utils::Resolution| format!("{} × {}", r.width(), r.height());
        egui::ComboBox::from_id_salt("resolution")
            .width(ui.available_width())
            .selected_text(res_label(active.resolution()))
            .show_ui(ui, |ui| {
                for r in formats::resolutions(&self.formats) {
                    if ui
                        .selectable_label(active.resolution() == r, res_label(r))
                        .clicked()
                    {
                        picked = formats::pick(&self.formats, r, active.frame_rate());
                    }
                }
            });

        ui::caption(ui, "Frame rate");
        let rates: Vec<_> = formats::frame_rates(&self.formats, active.resolution())
            .into_iter()
            .rev()
            .take(6)
            .collect();
        let options: Vec<_> = rates
            .iter()
            .rev()
            .map(|&(fps, ok)| {
                (
                    fps,
                    fps.to_string(),
                    (!ok).then_some("Not supported at this resolution"),
                )
            })
            .collect();
        if let Some(fps) = ui::segmented(ui, active.frame_rate(), &options) {
            picked = formats::pick(&self.formats, active.resolution(), fps);
        }
        if picked.is_some() && picked != Some(active) {
            self.set_format(picked);
        }

        ui::caption(ui, "Colors");
        let range = self.device_settings().color_range;
        let auto = if self.full_range_seen {
            "Auto · full"
        } else {
            "Auto · limited"
        };
        let options = [
            (ColorRange::Auto, auto.to_string(), None),
            (ColorRange::Limited, "Limited".to_string(), None),
            (ColorRange::Full, "Full".to_string(), None),
        ];
        if let Some(r) = ui::segmented(ui, range, &options) {
            self.device_settings().color_range = r;
        }
        ui::caption(
            ui,
            "Washed-out blacks or blown-out highlights? Try the other range.",
        );
    }

    fn audio_settings(&mut self, ui: &mut egui::Ui) {
        let choice = self.device_settings().audio.clone();
        let mut new_choice = None;
        let auto_label = match (&choice, &self.audio_name) {
            (AudioChoice::Auto, Some(n)) => format!("Auto ({n})"),
            _ => "Auto".into(),
        };
        let label = match &choice {
            AudioChoice::Auto => auto_label.clone(),
            AudioChoice::Off => "Off".into(),
            AudioChoice::Device(d) => d.clone(),
        };
        ui::caption(ui, "Input");
        egui::ComboBox::from_id_salt("audio")
            .width(ui.available_width())
            .selected_text(label)
            .show_ui(ui, |ui| {
                let mut option = |ui: &mut egui::Ui, value: AudioChoice, text: String| {
                    if ui.selectable_label(value == choice, text).clicked() {
                        new_choice = Some(value);
                    }
                };
                option(ui, AudioChoice::Auto, auto_label);
                option(ui, AudioChoice::Off, "Off".into());
                // Line and capture inputs first; microphones are rarely what you want here.
                let (mics, lines): (Vec<_>, Vec<_>) =
                    self.devices.audio.iter().partition(|a| a.microphone);
                for a in lines {
                    option(ui, AudioChoice::Device(a.name.clone()), a.name.clone());
                }
                if !mics.is_empty() {
                    ui.separator();
                    ui.weak("Microphones");
                    for a in mics {
                        option(ui, AudioChoice::Device(a.name.clone()), a.name.clone());
                    }
                }
            });
        if let Some(c) = new_choice.filter(|c| *c != choice) {
            self.device_settings().audio = c;
            self.sync_audio();
        }
        ui::caption(ui, "Volume");
        ui.spacing_mut().slider_width = ui.available_width() - 72.0;
        if ui
            .add(
                egui::Slider::new(&mut self.settings.volume, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
            )
            .changed()
        {
            self.apply_volume();
        }
        ui::caption(ui, "Delay");
        ui.add(
            egui::Slider::new(&mut self.settings.audio_delay_ms, 0.0..=300.0)
                .step_by(5.0)
                .custom_formatter(|v, _| format!("{v:.0} ms")),
        );
        ui::caption(ui, "Raise it if the sound comes before the picture.");
        if let Some(e) = &self.audio_error {
            ui.colored_label(ui::BAD, e);
        }
    }

    /// A message in the middle of the screen when there is no picture.
    fn center_card(ui: &mut egui::Ui, area: Rect, icon: &str, title: &str, hint: &str) {
        let painter = ui.painter();
        let c = area.center();
        painter.text(
            c - egui::vec2(0.0, 48.0),
            egui::Align2::CENTER_CENTER,
            icon,
            egui::FontId::proportional(44.0),
            ui::TEXT_DIM,
        );
        painter.text(
            c,
            egui::Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(24.0),
            ui::TEXT,
        );
        painter.text(
            c + egui::vec2(0.0, 30.0),
            egui::Align2::CENTER_TOP,
            hint,
            egui::FontId::proportional(15.0),
            ui::TEXT_DIM,
        );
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

        let (f11, f12, esc) = ui.input(|i| {
            (
                i.key_pressed(Key::F11),
                i.key_pressed(Key::F12),
                i.key_pressed(Key::Escape),
            )
        });
        if f11 {
            self.set_fullscreen(!self.fullscreen);
        } else if esc && self.settings_open {
            self.settings_open = false;
        } else if esc && self.fullscreen {
            self.set_fullscreen(false);
        }
        if f12 {
            self.screenshot();
        }
        if ui.input(|i| i.key_pressed(Key::F9)) {
            self.toggle_recording(
                self.capture
                    .as_ref()
                    .and_then(|c| c.state.lock().unwrap().active),
            );
        }

        let (mut active, mut error, mut frame) = (None, self.devices.error.clone(), None);
        if let Some(cap) = &self.capture {
            let mut s = cap.state.lock().unwrap();
            frame = s.frame.take();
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
        if let Some(f) = frame {
            self.full_range_seen |= f.full_range;
            let full = self.full_range();
            self.converter.set_full_range(full);
            self.capture_rate.tick();
            self.display_rate.tick();
            let factor = self.frame_gen_factor();
            let shown = self.converter.show(&f, upscale_to, factor);
            self.video = Some((
                shown.texture,
                egui::vec2(f.size[0] as f32, f.size[1] as f32),
            ));
            // The other generated frames, then the real one, follow evenly spread to the next one.
            self.next_step = shown.real_pending.then(|| {
                let at = Instant::now() + frame_interval(active) / factor;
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

        // Controls show while the mouse moves, over them, or with nothing else to look at.
        let still = ui.input(|i| i.pointer.time_since_last_movement());
        let pointer = ui.input(|i| i.pointer.hover_pos());
        let over_controls =
            pointer.is_some_and(|p| self.controls_rects.iter().any(|r| r.contains(p)));
        let show_controls = self.settings_open
            || over_controls
            || still < HIDE_CONTROLS_AFTER
            || self.video.is_none()
            || no_signal;
        if show_controls && still < HIDE_CONTROLS_AFTER {
            // Nothing else may repaint when it is time to hide (no video frames).
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f32(HIDE_CONTROLS_AFTER - still));
        }
        let fade =
            ui.ctx()
                .animate_bool_with_time(egui::Id::unique("controls"), show_controls, 0.25);
        self.controls_rects.clear();

        let central = egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ui, |ui| {
                let area = ui.max_rect();
                if let Some((id, size)) = self.video {
                    let ppp = ui.ctx().pixels_per_point();
                    let rect = snap_to_pixels(fit(size, area), ppp);
                    let px = rect.size() * ppp;
                    self.video_px = Some([px.x.round() as u32, px.y.round() as u32]);
                    let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                    ui.painter().image(id, rect, uv, Color32::WHITE);
                }
                // Drawn over the video, never instead of it, so a misjudged dark scene stays visible.
                if self.devices.video.is_empty() {
                    Self::center_card(ui, area, "🎮", "No capture device found", "Plug in a capture card; it shows up here automatically.");
                } else if no_signal {
                    Self::center_card(ui, area, "📺", "No signal", "The card works but receives no picture. Check that the console is on\nand its HDMI cable goes into the card's HDMI IN port.");
                } else if self.video.is_none() {
                    Self::center_card(ui, area, "⏳", "Waiting for video…", "");
                }
                let video = ui.interact(area, ui.scope_id().with("video"), Sense::click());
                if video.double_clicked() {
                    self.set_fullscreen(!self.fullscreen);
                }
                if video.hovered() && !show_controls {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                }
                area
            });
        let area = central.inner;

        if fade > 0.0 {
            // Top: a scrim keeps the status readable over bright pictures.
            let top = Rect::from_min_size(area.min, egui::vec2(area.width(), 110.0));
            let painter = ui.ctx().layer_painter(egui::LayerId::new(
                egui::Order::Middle,
                egui::Id::unique("scrim"),
            ));
            ui::vertical_gradient(
                &painter,
                top,
                Color32::from_black_alpha((170.0 * fade) as u8),
                Color32::TRANSPARENT,
            );
            let error = error.or_else(|| self.audio_error.clone());
            let bar = egui::Area::new(egui::Id::unique("top_bar"))
                .order(egui::Order::Foreground)
                .fixed_pos(area.min + egui::vec2(20.0, 16.0))
                .show(ui.ctx(), |ui| {
                    ui.set_opacity(fade);
                    ui.set_width(area.width() - 40.0);
                    self.top_bar(ui, active, no_signal, error.is_some());
                    if let Some(e) = &error {
                        ui.colored_label(ui::BAD, e);
                    }
                });
            self.controls_rects.push(bar.response.rect);

            let pill = egui::Area::new(egui::Id::unique("controls"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -24.0))
                .show(ui.ctx(), |ui| {
                    ui.set_opacity(fade);
                    ui::surface().show(ui, |ui| self.controls(ui, active));
                });
            self.controls_rects.push(pill.response.rect);
        }

        if self.settings_open {
            let width = 360.0_f32.min(area.width() - 32.0);
            let drawer = egui::Area::new(egui::Id::unique("settings"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0))
                .show(ui.ctx(), |ui| {
                    ui::surface()
                        .inner_margin(egui::Margin::same(16))
                        .show(ui, |ui| {
                            ui.set_width(width);
                            ui.set_max_height(area.height() - 64.0);
                            self.settings_panel(ui, active);
                        });
                });
            self.controls_rects.push(drawer.response.rect);
        }

        // Always visible while recording, controls shown or not.
        if let Some(r) = &self.recording {
            let secs = r.started.elapsed().as_secs();
            egui::Area::new(egui::Id::unique("rec"))
                .order(egui::Order::Foreground)
                .fixed_pos(area.min + egui::vec2(20.0, 52.0))
                .interactable(false)
                .show(ui.ctx(), |ui| {
                    let text = format!("⏺ REC {:02}:{:02}", secs / 60, secs % 60);
                    ui::chip(ui, &text, ui::BAD);
                });
            ui.ctx().request_repaint_after(Duration::from_millis(500));
        }

        // Toasts sit above the controls, always visible while they last.
        let mut reveal = None;
        egui::Area::new(egui::Id::unique("toasts"))
            .order(egui::Order::Tooltip)
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(20.0, -24.0))
            .interactable(true)
            .show(ui.ctx(), |ui| {
                for t in &self.toasts {
                    ui::surface().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (icon, color) = match t.error {
                                true => ("⚠", ui::BAD),
                                false => ("✔", ui::OK),
                            };
                            ui.label(egui::RichText::new(icon).color(color));
                            ui.label(&t.text);
                            if let Some(path) = &t.path
                                && ui.link("Show in folder").clicked()
                            {
                                reveal = Some(path.clone());
                            }
                        });
                    });
                }
            });
        if let Some(path) = reveal {
            snapshot::reveal(&path);
        }
        if let Some(t) = self.toasts.iter().map(|t| t.until).min() {
            ui.ctx()
                .request_repaint_after(t.saturating_duration_since(Instant::now()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_keeps_aspect_and_centers() {
        let area = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 1000.0));
        let r = fit(egui::vec2(1920.0, 1080.0), area);
        assert_eq!(r.width(), 1000.0);
        assert!((r.height() - 562.5).abs() < 0.01);
        assert_eq!(r.center(), area.center());
    }
}
