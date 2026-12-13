//! Plays an audio input (the capture card's) through the default output device.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use crate::record;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample as _, SampleFormat, SizedSample, Stream, StreamConfig};

/// Audio kept buffered to ride out scheduling jitter between the two devices.
const BASE_LATENCY_SECS: f64 = 0.03;
/// Further than this from the wanted latency, playback jumps (drops or waits for audio) instead
/// of easing back, so it never drifts behind the video.
const SLACK_SECS: f64 = 0.06;
/// Largest playback speed change used to absorb the clock drift between the devices; inaudible.
const MAX_SPEED_CHANGE: f64 = 0.005;
/// Hard cap on buffered input, should the output stall.
const MAX_BUFFER_SECS: f32 = 1.0;

// shortcut: a Mutex in the audio callbacks can glitch under heavy load; switch to a lock-free ring buffer if users hear crackles.
type Buffer = Arc<Mutex<VecDeque<f32>>>;
type Tap = Arc<Mutex<Option<mpsc::SyncSender<record::Input>>>>;

pub struct Audio {
    _input: Stream,
    _output: Stream,
    volume: Arc<AtomicU32>,
    delay: Arc<AtomicU32>,
    tap: Tap,
    pub format: record::AudioFormat,
}

impl Audio {
    /// `delay` holds audio back that many seconds, to line it up with the video.
    pub fn start(input_name: &str, volume: f32, delay: f32) -> Result<Self, String> {
        let host = cpal::default_host();
        let input = host
            .input_devices()
            .map_err(|e| e.to_string())?
            .find(|d| d.to_string() == input_name)
            .ok_or("Audio device not found")?;
        let output = host
            .default_output_device()
            .ok_or("No audio output device")?;
        let in_cfg = input.default_input_config().map_err(|e| e.to_string())?;
        let out_cfg = output.default_output_config().map_err(|e| e.to_string())?;

        let in_ch = in_cfg.channels() as usize;
        // Input frames consumed per output frame: resamples when the two rates differ.
        let step = in_cfg.sample_rate() as f64 / out_cfg.sample_rate() as f64;
        let max_len = (in_cfg.sample_rate() as f32 * MAX_BUFFER_SECS) as usize * in_ch;
        let buf: Buffer = Arc::default();
        let vol = Arc::new(AtomicU32::new(volume.to_bits()));
        let delay = Arc::new(AtomicU32::new(delay.to_bits()));
        let pace = Pace {
            in_ch,
            in_rate: in_cfg.sample_rate() as f64,
            step,
            delay: delay.clone(),
        };

        let tap = Tap::default();
        let (b, c, t) = (buf.clone(), in_cfg.config(), tap.clone());
        let in_stream = match in_cfg.sample_format() {
            SampleFormat::F32 => input_stream::<f32>(&input, c, b, max_len, t),
            SampleFormat::I16 => input_stream::<i16>(&input, c, b, max_len, t),
            SampleFormat::U16 => input_stream::<u16>(&input, c, b, max_len, t),
            SampleFormat::I32 => input_stream::<i32>(&input, c, b, max_len, t),
            f => Err(format!("Unsupported input sample format {f}")),
        }?;
        let (v, c) = (vol.clone(), out_cfg.config());
        let out_stream = match out_cfg.sample_format() {
            SampleFormat::F32 => output_stream::<f32>(&output, c, buf, pace, v),
            SampleFormat::I16 => output_stream::<i16>(&output, c, buf, pace, v),
            SampleFormat::U16 => output_stream::<u16>(&output, c, buf, pace, v),
            SampleFormat::I32 => output_stream::<i32>(&output, c, buf, pace, v),
            f => Err(format!("Unsupported output sample format {f}")),
        }?;
        in_stream.play().map_err(|e| e.to_string())?;
        out_stream.play().map_err(|e| e.to_string())?;
        Ok(Self {
            _input: in_stream,
            _output: out_stream,
            volume: vol,
            delay,
            tap,
            format: record::AudioFormat {
                rate: in_cfg.sample_rate(),
                channels: in_cfg.channels(),
            },
        })
    }

    pub fn set_volume(&self, volume: f32) {
        self.volume.store(volume.to_bits(), Ordering::Relaxed);
    }

    /// Sends a copy of the input there, while recording.
    pub fn set_tap(&self, tap: Option<mpsc::SyncSender<record::Input>>) {
        *self.tap.lock().unwrap() = tap;
    }

    pub fn set_delay(&self, seconds: f32) {
        self.delay.store(seconds.to_bits(), Ordering::Relaxed);
    }
}

/// What the output needs to keep playback at the wanted latency.
struct Pace {
    in_ch: usize,
    in_rate: f64,
    /// Input frames per output frame at normal speed.
    step: f64,
    delay: Arc<AtomicU32>,
}

/// Playback speed for `fill` seconds buffered when `target` are wanted: slightly faster when
/// behind, slower when ahead, so the buffer settles at the target despite clock drift.
fn speed(fill: f64, target: f64) -> f64 {
    1.0 + ((fill - target) / SLACK_SECS).clamp(-1.0, 1.0) * MAX_SPEED_CHANGE
}

fn input_stream<T>(
    dev: &cpal::Device,
    config: StreamConfig,
    buf: Buffer,
    max_len: usize,
    tap: Tap,
) -> Result<Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let ch = config.channels as usize;
    dev.build_input_stream(
        config,
        move |data: &[T], _: &_| {
            if let Some(tap) = &*tap.lock().unwrap() {
                let samples = data.iter().map(|&s| s.to_sample::<f32>()).collect();
                let _ = tap.try_send(record::Input::Audio(Instant::now(), samples));
            }
            let mut b = buf.lock().unwrap();
            b.extend(data.iter().map(|&s| s.to_sample::<f32>()));
            let excess = (b.len().saturating_sub(max_len).div_ceil(ch) * ch).min(b.len());
            b.drain(..excess);
        },
        |e| eprintln!("audio input error: {e}"),
        None,
    )
    .map_err(|e| e.to_string())
}

fn output_stream<T>(
    dev: &cpal::Device,
    config: StreamConfig,
    buf: Buffer,
    pace: Pace,
    volume: Arc<AtomicU32>,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let out_ch = config.channels as usize;
    let in_ch = pace.in_ch;
    let mut pos = 0.0f64;
    // Waiting for the buffer to fill to the target, at start or after running dry.
    let mut priming = true;
    dev.build_output_stream(
        config,
        move |out: &mut [T], _: &_| {
            let vol = f32::from_bits(volume.load(Ordering::Relaxed));
            let delay = f32::from_bits(pace.delay.load(Ordering::Relaxed)) as f64;
            let target = BASE_LATENCY_SECS + delay.max(0.0);
            let mut b = buf.lock().unwrap();
            let mut fill = (b.len() / in_ch) as f64 - pos;
            if fill > (target + SLACK_SECS) * pace.in_rate {
                // Far behind: skip ahead to the target.
                let skip = (fill - target * pace.in_rate) as usize;
                b.drain(..skip * in_ch);
                fill -= skip as f64;
            }
            if fill < (target - SLACK_SECS).max(0.0) * pace.in_rate {
                priming = true;
            }
            if priming && fill >= target * pace.in_rate {
                priming = false;
            }
            let step = pace.step * speed(fill / pace.in_rate, target);
            for frame in out.chunks_mut(out_ch) {
                let i = pos as usize;
                // Linear interpolation needs the next frame too.
                let have = !priming && b.len() / in_ch > i + 1;
                let t = (pos - i as f64) as f32;
                for (c, s) in frame.iter_mut().enumerate() {
                    let v = match source_channel(c, in_ch) {
                        Some(src) if have => {
                            let (a, n) = (b[i * in_ch + src], b[(i + 1) * in_ch + src]);
                            (a + (n - a) * t) * vol
                        }
                        _ => 0.0,
                    };
                    *s = v.to_sample::<T>();
                }
                if have {
                    pos += step;
                } else if !priming {
                    priming = true;
                }
            }
            let used = (pos as usize).min(b.len() / in_ch);
            b.drain(..used * in_ch);
            pos -= used as f64;
        },
        |e| eprintln!("audio output error: {e}"),
        None,
    )
    .map_err(|e| e.to_string())
}

/// Which input channel feeds output channel `c`. Mono plays on every speaker; otherwise channels
/// map one to one (front left/right first in every layout) and the rest stay silent, so a
/// stereo card on 5.1/7.1 output, or headphones with Windows Sonic or Dolby Atmos (which show
/// up as 7.1), doesn't get its right channel copied into centre, sub and rear speakers.
/// shortcut: a surround input on stereo output loses its centre and rears, downmix if a card ever
/// delivers more than 2 channels.
fn source_channel(c: usize, in_ch: usize) -> Option<usize> {
    match in_ch {
        1 => Some(0),
        _ => (c < in_ch).then_some(c),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eases_toward_the_target_latency() {
        assert_eq!(speed(0.03, 0.03), 1.0);
        assert!(speed(0.05, 0.03) > 1.0);
        assert!(speed(0.01, 0.03) < 1.0);
        // Never beyond the inaudible limit, however far off.
        assert_eq!(speed(5.0, 0.03), 1.0 + MAX_SPEED_CHANGE);
        assert_eq!(speed(0.0, 1.0), 1.0 - MAX_SPEED_CHANGE);
    }

    #[test]
    fn maps_channels_without_smearing_stereo() {
        let map = |in_ch, out_ch| {
            (0..out_ch)
                .map(|c| source_channel(c, in_ch))
                .collect::<Vec<_>>()
        };
        assert_eq!(map(2, 2), [Some(0), Some(1)]);
        assert_eq!(map(1, 2), [Some(0), Some(0)]);
        assert_eq!(
            map(2, 8),
            [Some(0), Some(1), None, None, None, None, None, None]
        );
        assert_eq!(map(6, 2), [Some(0), Some(1)]);
    }
}
