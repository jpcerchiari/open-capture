use std::collections::HashMap;

use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Key, Rect, Sense};
use nokhwa::utils::{CameraFormat, CameraInfo};
use serde::{Deserialize, Serialize};

use crate::audio::Audio;
use crate::capture::Capture;
use crate::devices::{self, Devices, Watcher};
use crate::formats;
use crate::gpu::Converter;

/// How long frames must look like no signal before saying so, to ride out brief glitches.
const NO_SIGNAL_AFTER: Duration = Duration::from_millis(1500);
/// The mouse pointer hides when left still over the video this long, as video players do.
const HIDE_POINTER_AFTER: f32 = 2.0;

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
    /// Show a generated frame between each two captured ones, see [`crate::interp`].
    frame_gen: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            device: None,
            per_device: HashMap::new(),
            volume: 1.0,
            fsr: true,
            frame_gen: false,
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
    real_due: Option<Instant>,
    pacer: Pacer,
    audio: Option<Audio>,
    audio_name: Option<String>,
    audio_error: Option<String>,
    fullscreen: bool,
}

impl App {
    pub fn new(cc: &eframe::CreationContext) -> Self {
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
            real_due: None,
            full_range_seen: false,
            pacer: Pacer::start(cc.egui_ctx.clone()),
            audio: None,
            audio_name: None,
            audio_error: None,
            fullscreen: false,
        }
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
            match Audio::start(name, self.settings.volume) {
                Ok(a) => self.audio = Some(a),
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

    fn toolbar(&mut self, ui: &mut egui::Ui, active: Option<CameraFormat>, error: Option<String>) {
        ui.horizontal_wrapped(|ui| {
            let mut picked_device = None;
            let current_label = self
                .current
                .as_deref()
                .and_then(|k| self.info(k))
                .map(|i| self.device_label(i))
                .unwrap_or_else(|| "No device".into());
            egui::ComboBox::from_label("Device")
                .selected_text(current_label)
                .show_ui(ui, |ui| {
                    for d in &self.devices.video {
                        let key = devices::video_key(d);
                        if ui
                            .selectable_label(
                                Some(&key) == self.current.as_ref(),
                                self.device_label(d),
                            )
                            .clicked()
                        {
                            picked_device = Some(key);
                        }
                    }
                });
            if let Some(key) = picked_device.filter(|k| Some(k) != self.current.as_ref()) {
                self.open(key);
            }

            let mut picked = None;
            let res_label = |r: nokhwa::utils::Resolution| format!("{}x{}", r.width(), r.height());
            egui::ComboBox::from_label("Resolution")
                .selected_text(
                    active
                        .map(|f| res_label(f.resolution()))
                        .unwrap_or_default(),
                )
                .show_ui(ui, |ui| {
                    for r in formats::resolutions(&self.formats) {
                        let selected = active.map(|f| f.resolution()) == Some(r);
                        if ui.selectable_label(selected, res_label(r)).clicked() {
                            let fps = active.map_or(0, |f| f.frame_rate());
                            picked = formats::pick(&self.formats, r, fps);
                        }
                    }
                });
            egui::ComboBox::from_label("FPS")
                .selected_text(
                    active
                        .map(|f| f.frame_rate().to_string())
                        .unwrap_or_default(),
                )
                .show_ui(ui, |ui| {
                    let Some(active) = active else { return };
                    for (fps, available) in formats::frame_rates(&self.formats, active.resolution())
                    {
                        let button =
                            egui::Button::selectable(fps == active.frame_rate(), fps.to_string());
                        if ui
                            .add_enabled(available, button)
                            .on_disabled_hover_text("Not supported at this resolution")
                            .clicked()
                        {
                            picked = formats::pick(&self.formats, active.resolution(), fps);
                        }
                    }
                });
            if picked.is_some() && picked != active {
                self.set_format(picked);
            }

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
            egui::ComboBox::from_label("Audio")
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
            if ui
                .add(egui::Slider::new(&mut self.settings.volume, 0.0..=1.0).text("Volume"))
                .changed()
                && let Some(a) = &self.audio
            {
                a.set_volume(self.settings.volume);
            }

            let range = self.device_settings().color_range;
            let auto = if self.full_range_seen { "Auto (full)" } else { "Auto (limited)" };
            let label = |r| match r {
                ColorRange::Auto => auto,
                ColorRange::Limited => "Limited",
                ColorRange::Full => "Full",
            };
            egui::ComboBox::from_label("Colors")
                .selected_text(label(range))
                .show_ui(ui, |ui| {
                    for r in [ColorRange::Auto, ColorRange::Limited, ColorRange::Full] {
                        if ui.selectable_label(range == r, label(r)).clicked() {
                            self.device_settings().color_range = r;
                        }
                    }
                })
                .response
                .on_hover_text("Black and white levels. Washed-out or crushed colors? Try the other range.");
            ui.checkbox(&mut self.settings.fsr, "FSR")
                .on_hover_text("Sharper upscaling (AMD FSR 1) when the video is shown larger than captured, e.g. 720p on a 1080p screen");
            ui.checkbox(&mut self.settings.frame_gen, "Frame gen").on_hover_text(
                "Doubles the frame rate with a generated frame between each two captured ones, \
                 like Lossless Scaling. Smoother, but every frame shows half a frame later \
                 (about 8 ms at 60 fps) and fast motion can show artifacts.",
            );
            if ui.button("Fullscreen (F11)").clicked() {
                self.set_fullscreen(true);
            }
            for e in [error, self.audio_error.clone()].into_iter().flatten() {
                ui.colored_label(Color32::LIGHT_RED, e);
            }
        });
    }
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

        let (f11, esc) = ui.input(|i| (i.key_pressed(Key::F11), i.key_pressed(Key::Escape)));
        if f11 {
            self.set_fullscreen(!self.fullscreen);
        } else if esc && self.fullscreen {
            self.set_fullscreen(false);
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

        // Uploaded after the lock is released, so the capture thread never waits on the GPU.
        let upscale_to = self.video_px.filter(|_| self.settings.fsr);
        if let Some(f) = frame {
            self.full_range_seen |= f.full_range;
            let full = match self.device_settings().color_range {
                ColorRange::Auto => self.full_range_seen,
                ColorRange::Limited => false,
                ColorRange::Full => true,
            };
            self.converter.set_full_range(full);
            let shown = self.converter.show(&f, upscale_to, self.settings.frame_gen);
            self.video = Some((
                shown.texture,
                egui::vec2(f.size[0] as f32, f.size[1] as f32),
            ));
            // The real frame goes up halfway to the next one.
            self.real_due = shown.real_pending.then(|| {
                let fps = active.map_or(60, |a| a.frame_rate()).max(1);
                let at = Instant::now() + Duration::from_secs(1) / fps / 2;
                self.pacer.wake_at(at);
                at
            });
            self.no_signal_since = f
                .no_signal
                .then(|| self.no_signal_since.unwrap_or_else(Instant::now));
        } else if let Some(at) = self.real_due
            && Instant::now() + Duration::from_millis(1) >= at
        {
            if let Some((texture, _)) = &mut self.video {
                *texture = self.converter.show_real(upscale_to);
            }
            self.real_due = None;
        }

        if !self.fullscreen {
            egui::Panel::top("toolbar").show(ui, |ui| self.toolbar(ui, active, error));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ui, |ui| {
                let area = ui.max_rect();
                let no_signal = self
                    .no_signal_since
                    .is_some_and(|t| t.elapsed() >= NO_SIGNAL_AFTER);
                if let Some((id, size)) = self.video {
                    let ppp = ui.ctx().pixels_per_point();
                    let rect = snap_to_pixels(fit(size, area), ppp);
                    let px = rect.size() * ppp;
                    self.video_px = Some([px.x.round() as u32, px.y.round() as u32]);
                    let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                    ui.painter().image(id, rect, uv, Color32::WHITE);
                }
                // Drawn over the video, never instead of it, so a misjudged dark scene stays visible.
                let msg = if self.devices.video.is_empty() {
                    Some("No capture device found")
                } else if no_signal {
                    Some("No signal\n\nThe card is working but receives no picture.\nCheck that the console is on and its HDMI cable\ngoes into the card's HDMI IN port.")
                } else if self.video.is_none() {
                    Some("Waiting for video…")
                } else {
                    None
                };
                if let Some(msg) = msg {
                    let font = egui::FontId::proportional(20.0);
                    ui.painter().text(area.center(), egui::Align2::CENTER_CENTER, msg, font, Color32::GRAY);
                }
                let video = ui.interact(area, ui.scope_id().with("video"), Sense::click());
                if video.double_clicked() {
                    self.set_fullscreen(!self.fullscreen);
                }
                if video.hovered() {
                    let still = ui.input(|i| i.pointer.time_since_last_movement());
                    if still >= HIDE_POINTER_AFTER {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                    } else {
                        // Without video frames nothing else repaints when it is time to hide.
                        ui.ctx().request_repaint_after(Duration::from_secs_f32(
                            HIDE_POINTER_AFTER - still,
                        ));
                    }
                }
            });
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
