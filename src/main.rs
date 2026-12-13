// Hide the console window on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod audio;
mod capture;
mod devices;
mod formats;
mod gpu;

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
        ..Default::default()
    };
    eframe::run_native(
        "Open Capture",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}
