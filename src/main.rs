// Hide the console window on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ambient;
mod app;
mod audio;
mod capture;
mod cnn;
mod devices;
mod formats;
mod gpu;
mod interp;
mod record;
mod snapshot;
mod ui;
mod update;

fn main() -> eframe::Result {
    // Asks for camera permission on macOS; a no-op elsewhere.
    nokhwa::nokhwa_initialize(|_| {});
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Open Capture")
            .with_inner_size([1280.0, 760.0])
            .with_icon(
                eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png"))
                    .expect("bundled icon is a valid PNG"),
            ),
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            // One queued frame instead of two: the picture is a game being played.
            surface: eframe::egui_wgpu::SurfaceConfig::LOW_LATENCY,
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native(
        "Open Capture",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}
