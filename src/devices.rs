//! Background scan of video and audio inputs, so plugging a card in or out updates the lists.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::HostTrait;
use eframe::egui;
use nokhwa::utils::{ApiBackend, CameraInfo};

const SCAN_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Clone, Default, PartialEq)]
pub struct Devices {
    pub video: Vec<CameraInfo>,
    pub audio: Vec<String>,
    pub error: Option<String>,
}

pub struct Watcher {
    latest: Arc<Mutex<Option<Devices>>>,
}

impl Watcher {
    pub fn start(ctx: egui::Context) -> Self {
        let latest = Arc::new(Mutex::new(None));
        let shared = latest.clone();
        std::thread::spawn(move || {
            let mut last: Option<Devices> = None;
            loop {
                let now = scan();
                if last.as_ref() != Some(&now) {
                    *shared.lock().unwrap() = Some(now.clone());
                    ctx.request_repaint();
                    last = Some(now);
                }
                std::thread::sleep(SCAN_INTERVAL);
            }
        });
        Self { latest }
    }

    /// The device lists, if they changed since the last call.
    pub fn take(&self) -> Option<Devices> {
        self.latest.lock().unwrap().take()
    }
}

fn scan() -> Devices {
    let (video, error) = match nokhwa::query(ApiBackend::Auto) {
        Ok(list) => (list, None),
        Err(e) => (Vec::new(), Some(e.to_string())),
    };
    let audio = cpal::default_host()
        .input_devices()
        .map(|devs| devs.map(|d| d.to_string()).collect())
        .unwrap_or_default();
    Devices {
        video,
        audio,
        error,
    }
}

/// Stable key for a video device: two identical cards share a name but not their system path.
pub fn video_key(info: &CameraInfo) -> String {
    format!("{}|{}", info.human_name(), info.misc())
}

/// Capture cards usually expose an audio input whose name contains the video device's name,
/// e.g. "USB3.0 Capture" and "Digital Audio Interface (USB3.0 Capture)".
pub fn matching_audio<'a>(video_name: &str, audio: &'a [String]) -> Option<&'a String> {
    let video_name = video_name.to_lowercase();
    audio
        .iter()
        .find(|a| a.to_lowercase().contains(&video_name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_audio_named_after_the_card() {
        let audio = [
            "Microphone (Realtek)".to_string(),
            "Digital Audio Interface (USB3.0 Capture)".to_string(),
        ];
        assert_eq!(matching_audio("USB3.0 Capture", &audio), Some(&audio[1]));
        assert_eq!(matching_audio("Elgato HD60", &audio), None);
    }
}
