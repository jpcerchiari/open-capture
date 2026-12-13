//! Plays an audio input (the capture card's) through the default output device.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample as _, SampleFormat, SizedSample, Stream, StreamConfig};

/// Older input is dropped past this, so audio never drifts behind the video.
const MAX_LATENCY_SECS: f32 = 0.1;

// shortcut: a Mutex in the audio callbacks can glitch under heavy load; switch to a lock-free ring buffer if users hear crackles.
type Buffer = Arc<Mutex<VecDeque<f32>>>;

pub struct Audio {
    _input: Stream,
    _output: Stream,
    volume: Arc<AtomicU32>,
}

impl Audio {
    pub fn start(input_name: &str, volume: f32) -> Result<Self, String> {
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
        let max_len = (in_cfg.sample_rate() as f32 * MAX_LATENCY_SECS) as usize * in_ch;
        let buf: Buffer = Arc::default();
        let vol = Arc::new(AtomicU32::new(volume.to_bits()));

        let (b, c) = (buf.clone(), in_cfg.config());
        let in_stream = match in_cfg.sample_format() {
            SampleFormat::F32 => input_stream::<f32>(&input, c, b, max_len),
            SampleFormat::I16 => input_stream::<i16>(&input, c, b, max_len),
            SampleFormat::U16 => input_stream::<u16>(&input, c, b, max_len),
            SampleFormat::I32 => input_stream::<i32>(&input, c, b, max_len),
            f => Err(format!("Unsupported input sample format {f}")),
        }?;
        let (v, c) = (vol.clone(), out_cfg.config());
        let out_stream = match out_cfg.sample_format() {
            SampleFormat::F32 => output_stream::<f32>(&output, c, buf, in_ch, step, v),
            SampleFormat::I16 => output_stream::<i16>(&output, c, buf, in_ch, step, v),
            SampleFormat::U16 => output_stream::<u16>(&output, c, buf, in_ch, step, v),
            SampleFormat::I32 => output_stream::<i32>(&output, c, buf, in_ch, step, v),
            f => Err(format!("Unsupported output sample format {f}")),
        }?;
        in_stream.play().map_err(|e| e.to_string())?;
        out_stream.play().map_err(|e| e.to_string())?;
        Ok(Self {
            _input: in_stream,
            _output: out_stream,
            volume: vol,
        })
    }

    pub fn set_volume(&self, volume: f32) {
        self.volume.store(volume.to_bits(), Ordering::Relaxed);
    }
}

fn input_stream<T>(
    dev: &cpal::Device,
    config: StreamConfig,
    buf: Buffer,
    max_len: usize,
) -> Result<Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let ch = config.channels as usize;
    dev.build_input_stream(
        config,
        move |data: &[T], _: &_| {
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
    in_ch: usize,
    step: f64,
    volume: Arc<AtomicU32>,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let out_ch = config.channels as usize;
    let mut pos = 0.0f64;
    dev.build_output_stream(
        config,
        move |out: &mut [T], _: &_| {
            let vol = f32::from_bits(volume.load(Ordering::Relaxed));
            let mut b = buf.lock().unwrap();
            for frame in out.chunks_mut(out_ch) {
                let i = pos as usize;
                let have = b.len() / in_ch > i;
                for (c, s) in frame.iter_mut().enumerate() {
                    let v = match source_channel(c, in_ch) {
                        Some(src) if have => b[i * in_ch + src] * vol,
                        _ => 0.0,
                    };
                    *s = v.to_sample::<T>();
                }
                if have {
                    pos += step;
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
    use super::source_channel;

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
