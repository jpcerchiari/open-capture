// Hide the console window on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod audio;
mod capture;
mod devices;
mod formats;

fn main() -> eframe::Result {
    // Asks for camera permission on macOS; a no-op elsewhere.
    nokhwa::nokhwa_initialize(|_| {});
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Open Capture")
            .with_inner_size([1280.0, 760.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Open Capture",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}
