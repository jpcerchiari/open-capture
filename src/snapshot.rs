//! Screenshots: PNG files in the user's Pictures folder.

use std::path::{Path, PathBuf};

/// `<home>/<folder>/Open Capture`, e.g. Pictures or Videos.
pub fn media_dir(folder: &str) -> PathBuf {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(folder).join("Open Capture")
}

/// The first `<prefix> NNNN.<ext>` in `dir` that doesn't exist yet.
pub fn next_free(dir: &Path, prefix: &str, ext: &str) -> PathBuf {
    (1..)
        .map(|n| dir.join(format!("{prefix} {n:04}.{ext}")))
        .find(|p| !p.exists())
        .expect("some number is free")
}

/// Writes an RGBA frame as a PNG in Pictures/Open Capture and returns its path.
pub fn save_png([w, h]: [u32; 2], rgba: Vec<u8>) -> Result<PathBuf, String> {
    let dir = media_dir("Pictures");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = next_free(&dir, "Screenshot", "png");
    let img = image::RgbaImage::from_raw(w, h, rgba).ok_or("frame has the wrong size")?;
    // The alpha channel carries nothing, and RGB files are smaller.
    image::DynamicImage::ImageRgba8(img)
        .to_rgb8()
        .save(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Opens the system file browser with `path` selected (or its folder, where selecting isn't
/// supported).
pub fn reveal(path: &Path) {
    let result = if cfg!(target_os = "windows") {
        std::process::Command::new("explorer")
            .arg(format!("/select,{}", path.display()))
            .spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .spawn()
    } else {
        std::process::Command::new("xdg-open")
            .arg(path.parent().unwrap_or(path))
            .spawn()
    };
    if let Err(e) = result {
        eprintln!("could not open the file browser: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_files_after_existing_ones() {
        let dir = std::env::temp_dir().join(format!("oc-snap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let first = next_free(&dir, "Screenshot", "png");
        assert!(first.ends_with("Screenshot 0001.png"));
        std::fs::write(&first, b"").unwrap();
        assert!(next_free(&dir, "Screenshot", "png").ends_with("Screenshot 0002.png"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
