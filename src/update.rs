//! Tells when a newer release is out on GitHub. Asks once per launch, in the background.

use std::sync::mpsc;

const LATEST: &str = "https://api.github.com/repos/jpcerchiari/open-capture/releases/latest";

/// Starts the check; the receiver gets the newer version's tag (e.g. "v0.2.0") if there is one.
pub fn check(ctx: eframe::egui::Context) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        if let Some(tag) = latest_tag().filter(|t| is_newer(t, env!("CARGO_PKG_VERSION"))) {
            let _ = tx.send(tag);
            ctx.request_repaint();
        }
    });
    rx
}

/// The release page of `tag`.
pub fn page(tag: &str) -> String {
    format!("{}/releases/tag/{tag}", env!("CARGO_PKG_REPOSITORY"))
}

/// The latest release's tag. curl ships with Windows 10+, macOS and Linux, which spares an HTTP
/// and TLS stack in the app for one request.
fn latest_tag() -> Option<String> {
    let mut cmd = std::process::Command::new("curl");
    cmd.args([
        "-sL",
        "-m",
        "10",
        "-H",
        "Accept: application/vnd.github+json",
        LATEST,
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // No console window flashing up from a GUI app.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().ok()?;
    tag_name(&String::from_utf8_lossy(&out.stdout))
}

/// `"tag_name": "v1.2.3"` from GitHub's release JSON, without a JSON parser for one field.
fn tag_name(json: &str) -> Option<String> {
    let rest = &json[json.find("\"tag_name\"")? + "\"tag_name\"".len()..];
    let rest = &rest[rest.find('"')? + 1..];
    Some(rest[..rest.find('"')?].to_owned())
}

/// Whether tag "v1.2.3" is a later version than "1.2.2".
fn is_newer(tag: &str, current: &str) -> bool {
    let parse = |v: &str| -> Option<Vec<u32>> {
        v.trim_start_matches('v')
            .split('.')
            .map(|p| p.parse().ok())
            .collect()
    };
    matches!((parse(tag), parse(current)), (Some(t), Some(c)) if t > c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_tag() {
        let json = r#"{"url": "x", "tag_name": "v0.2.0", "name": "v0.2.0"}"#;
        assert_eq!(tag_name(json).as_deref(), Some("v0.2.0"));
        assert_eq!(tag_name(r#"{"message": "API rate limit exceeded"}"#), None);
    }

    #[test]
    fn compares_versions_numerically() {
        assert!(is_newer("v0.1.10", "0.1.9"));
        assert!(is_newer("v1.0.0", "0.9.9"));
        assert!(!is_newer("v0.1.9", "0.1.9"));
        assert!(!is_newer("v0.1.8", "0.1.9"));
        assert!(!is_newer("nightly", "0.1.9"));
    }
}
