//! Background scan of video and audio inputs, so plugging a card in or out updates the lists.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::DeviceType;
use cpal::traits::{DeviceTrait, HostTrait};
use eframe::egui;
use nokhwa::utils::{ApiBackend, CameraInfo};

const SCAN_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Clone, Debug, PartialEq)]
pub struct AudioInput {
    pub name: String,
    /// Reported as a microphone by the system, so never a capture card's audio.
    pub microphone: bool,
}

#[derive(Clone, Default, PartialEq)]
pub struct Devices {
    pub video: Vec<CameraInfo>,
    pub audio: Vec<AudioInput>,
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
        .map(|devs| {
            devs.map(|d| AudioInput {
                name: d.to_string(),
                microphone: d
                    .description()
                    .is_ok_and(|x| x.device_type() == DeviceType::Microphone),
            })
            .collect()
        })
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

/// The capture card's own audio input, found by name: cards name it after themselves, e.g.
/// video "USB3 .0 Video" and audio "Digital Audio Interface (USB3.0  Audio)".
pub fn matching_audio<'a>(video_name: &str, audio: &'a [AudioInput]) -> Option<&'a AudioInput> {
    let key = name_key(video_name);
    // Too short to tell devices apart ("usb" would match any USB microphone).
    if key.len() < 4 {
        return None;
    }
    audio
        .iter()
        .filter(|a| !a.microphone)
        .find(|a| name_key(&a.name).contains(&key))
}

/// Lowercase, without spaces, punctuation or the words "video" and "audio".
fn name_key(name: &str) -> String {
    name.to_lowercase()
        .split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric() || *c == '.')
                .collect::<String>()
        })
        .filter(|w| w != "video" && w != "audio")
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(name: &str, microphone: bool) -> AudioInput {
        AudioInput {
            name: name.into(),
            microphone,
        }
    }

    #[test]
    fn finds_the_cards_audio_and_skips_microphones() {
        // Names as Windows reports them for an MS2130 card next to two microphones.
        let audio = [
            input("Microfone (2- USB PnP Audio Device)", true),
            input("Interface de áudio digital (USB3.0  Audio)", false),
            input("Microfone (Virtual Desktop Audio)", true),
        ];
        assert_eq!(matching_audio("USB3 .0 Video", &audio), Some(&audio[1]));
        assert_eq!(matching_audio("Elgato HD60", &audio), None);
        // A generic name must not grab a USB microphone.
        assert_eq!(
            matching_audio("USB Video", &[input("USB Audio Device", false)]),
            None
        );
        let elgato = [input("Game Capture HD60 S Audio", false)];
        assert_eq!(
            matching_audio("Game Capture HD60 S", &elgato),
            Some(&elgato[0])
        );
    }
}
