// Hide the console window on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod capture;

use capture::Capture;
use eframe::egui::{self, Color32, Key, Rect, Sense, TextureOptions};
use nokhwa::utils::{ApiBackend, CameraFormat, CameraInfo};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Open Capture")
            .with_inner_size([1280.0, 760.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Open Capture",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc.egui_ctx.clone())))),
    )
}

struct App {
    ctx: egui::Context,
    devices: Vec<CameraInfo>,
    devices_error: Option<String>,
    device: usize,
    capture: Option<Capture>,
    texture: Option<egui::TextureHandle>,
    fullscreen: bool,
}

impl App {
    fn new(ctx: egui::Context) -> Self {
        let mut app = Self {
            ctx,
            devices: Vec::new(),
            devices_error: None,
            device: 0,
            capture: None,
            texture: None,
            fullscreen: false,
        };
        app.refresh_devices();
        app
    }

    fn refresh_devices(&mut self) {
        self.capture = None;
        match nokhwa::query(ApiBackend::Auto) {
            Ok(list) => (self.devices, self.devices_error) = (list, None),
            Err(e) => (self.devices, self.devices_error) = (Vec::new(), Some(e.to_string())),
        }
        self.device = self.device.min(self.devices.len().saturating_sub(1));
        self.restart(None);
    }

    fn restart(&mut self, format: Option<CameraFormat>) {
        // Drop the old capture first: it joins its thread and frees the device.
        self.capture = None;
        self.texture = None;
        if let Some(info) = self.devices.get(self.device) {
            self.capture = Some(Capture::start(
                info.index().clone(),
                format,
                self.ctx.clone(),
            ));
        }
    }

    fn set_fullscreen(&mut self, on: bool) {
        self.fullscreen = on;
        self.ctx
            .send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
    }
}

fn format_label(f: &CameraFormat) -> String {
    format!(
        "{}x{} @ {} fps ({:?})",
        f.width(),
        f.height(),
        f.frame_rate(),
        f.format()
    )
}

/// Largest rect with the video's aspect ratio that fits inside `area`, centered.
fn fit(video: egui::Vec2, area: Rect) -> Rect {
    let scale = (area.width() / video.x).min(area.height() / video.y);
    Rect::from_center_size(area.center(), video * scale)
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let (f11, esc) = ui.input(|i| (i.key_pressed(Key::F11), i.key_pressed(Key::Escape)));
        if f11 {
            self.set_fullscreen(!self.fullscreen);
        } else if esc && self.fullscreen {
            self.set_fullscreen(false);
        }

        let (mut formats, mut active, mut error) = (Vec::new(), None, self.devices_error.clone());
        if let Some(cap) = &self.capture {
            let mut s = cap.state.lock().unwrap();
            if let Some(f) = s.frame.take() {
                let img = egui::ColorImage::from_rgba_unmultiplied(f.size, &f.rgba);
                match &mut self.texture {
                    Some(t) => t.set(img, TextureOptions::LINEAR),
                    None => {
                        self.texture =
                            Some(ui.ctx().load_texture("video", img, TextureOptions::LINEAR))
                    }
                }
            }
            (formats, active, error) = (s.formats.clone(), s.active, s.error.clone().or(error));
        }

        if !self.fullscreen {
            egui::Panel::top("toolbar").show(ui, |ui| {
                ui.horizontal(|ui| {
                    let before = self.device;
                    let name = self.devices.get(self.device).map(|d| d.human_name());
                    egui::ComboBox::from_label("Device")
                        .selected_text(name.unwrap_or_else(|| "No device".into()))
                        .show_ui(ui, |ui| {
                            for (i, d) in self.devices.iter().enumerate() {
                                ui.selectable_value(&mut self.device, i, d.human_name());
                            }
                        });
                    if self.device != before {
                        self.restart(None);
                    }

                    let mut picked = None;
                    egui::ComboBox::from_label("Resolution / FPS")
                        .selected_text(active.as_ref().map(format_label).unwrap_or_default())
                        .show_ui(ui, |ui| {
                            for f in &formats {
                                if ui
                                    .selectable_label(Some(*f) == active, format_label(f))
                                    .clicked()
                                {
                                    picked = Some(*f);
                                }
                            }
                        });
                    if picked.is_some() && picked != active {
                        self.restart(picked);
                    }

                    if ui.button("Refresh devices").clicked() {
                        self.refresh_devices();
                    }
                    if ui.button("Fullscreen (F11)").clicked() {
                        self.set_fullscreen(true);
                    }
                    if let Some(e) = &error {
                        ui.colored_label(Color32::LIGHT_RED, e);
                    }
                });
            });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ui, |ui| {
                let area = ui.max_rect();
                match &self.texture {
                    Some(tex) => {
                        let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                        ui.painter().image(
                            tex.id(),
                            fit(tex.resolution_vec2(), area),
                            uv,
                            Color32::WHITE,
                        );
                    }
                    None => {
                        let msg = if self.devices.is_empty() {
                            "No capture device found"
                        } else {
                            "Waiting for video…"
                        };
                        ui.painter().text(
                            area.center(),
                            egui::Align2::CENTER_CENTER,
                            msg,
                            egui::FontId::proportional(20.0),
                            Color32::GRAY,
                        );
                    }
                }
                if ui
                    .interact(area, ui.scope_id().with("video"), Sense::click())
                    .double_clicked()
                {
                    self.set_fullscreen(!self.fullscreen);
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
