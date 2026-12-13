//! Records the capture to MP4: H.264 video and AAC audio. On Windows, Media Foundation encodes
//! with the GPU's hardware encoder where there is one.
// Elsewhere recording isn't implemented yet, leaving the shared helpers unused.
#![cfg_attr(not(windows), allow(dead_code, unused_imports))]

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::capture::{Frame, Pixels};

/// What the capture and audio threads feed a recording, stamped when it arrived.
pub enum Input {
    Video(Instant, Frame),
    Audio(Instant, Vec<f32>),
}

pub struct AudioFormat {
    pub rate: u32,
    pub channels: u16,
}

pub struct Settings {
    pub size: [u32; 2],
    pub fps: u32,
    pub full_range: bool,
    pub audio: Option<AudioFormat>,
    /// Holds sound back to line it up with the picture, as playback does.
    pub audio_delay: Duration,
}

/// A recording in progress. It ends, and the file is finished, once every sender is dropped.
pub struct Recording {
    pub path: PathBuf,
    pub started: Instant,
    pub input: mpsc::SyncSender<Input>,
    /// Reports how writing the file ended.
    pub done: mpsc::Receiver<Result<(), String>>,
}

/// Inputs queued before frames are dropped, should the encoder fall behind or still be starting.
const QUEUE: usize = 64;
/// Audio further than this from where its sample count puts it (packets were dropped) is
/// re-timed from when it arrived.
const AUDIO_RESYNC: Duration = Duration::from_millis(50);

/// Starts recording to a new file in Videos. The encoder opens in the background, so this
/// doesn't hold up the UI; failing to open it ends the recording through [`Recording::done`].
pub fn start(settings: Settings) -> Result<Recording, String> {
    let dir = crate::snapshot::media_dir("Videos");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = crate::snapshot::next_free(&dir, "Recording", "mp4");
    let started = Instant::now();
    let (input, rx) = mpsc::sync_channel(QUEUE);
    let (done_tx, done) = mpsc::channel();
    let file = path.clone();
    std::thread::spawn(move || {
        let result =
            imp::Writer::open(&file, &settings).and_then(|w| w.run(rx, started, &settings));
        let _ = done_tx.send(result);
    });
    Ok(Recording {
        path,
        started,
        input,
        done,
    })
}

/// Video in 100 ns units, Media Foundation's time base.
fn ticks(d: Duration) -> i64 {
    (d.as_nanos() / 100) as i64
}

/// The frame as NV12, what H.264 encoders take, in the frame's own colour range.
fn to_nv12(frame: &Frame) -> Vec<u8> {
    let [w, h] = frame.size.map(|v| v as usize);
    match &frame.pixels {
        Pixels::Nv12(p) => p.clone(),
        Pixels::Yuyv(p) => {
            let mut out = vec![0; w * h * 3 / 2];
            let (luma, chroma) = out.split_at_mut(w * h);
            for y in 0..h {
                let row = &p[y * w * 2..(y + 1) * w * 2];
                for x in 0..w {
                    luma[y * w + x] = row[x * 2];
                }
                if y % 2 == 0 {
                    // Each YUYV pair carries one U and one V: NV12 interleaves them the same way.
                    for x in (0..w).step_by(2) {
                        chroma[y / 2 * w + x] = row[x * 2 + 1];
                        chroma[y / 2 * w + x + 1] = row[x * 2 + 3];
                    }
                }
            }
            out
        }
        Pixels::Rgba(p) => {
            // Limited range, with the matrix players assume: BT.709 for HD, BT.601 below.
            // Y = ry R + gy G + by B; U = ru R + gu G + 112 B; V = 112 R + gv G + bv B (x256).
            let [ry, gy, by, ru, gu, gv, bv] = match h >= 720 {
                true => [47, 157, 16, -26, -87, -102, -10],
                false => [66, 129, 25, -38, -74, -94, -18],
            };
            let mut out = vec![0; w * h * 3 / 2];
            let (luma, chroma) = out.split_at_mut(w * h);
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) * 4;
                    let [r, g, b] = [p[i], p[i + 1], p[i + 2]].map(i32::from);
                    luma[y * w + x] = (((ry * r + gy * g + by * b + 128) >> 8) + 16) as u8;
                    if y % 2 == 0 && x % 2 == 0 {
                        let u = ((ru * r + gu * g + 112 * b + 128) >> 8) + 128;
                        let v = ((112 * r + gv * g + bv * b + 128) >> 8) + 128;
                        chroma[y / 2 * w + x] = u as u8;
                        chroma[y / 2 * w + x + 1] = v as u8;
                    }
                }
            }
            out
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use windows::Win32::Media::MediaFoundation::*;
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
    use windows::core::{GUID, HSTRING};

    /// H.264 High profile, `eAVEncH264VProfile_High`.
    const H264_HIGH: u32 = 100;
    /// AAC at 192 kbit/s, one of the rates Windows' encoder takes.
    const AAC_BYTES_PER_SEC: u32 = 24_000;

    pub struct Writer {
        writer: IMFSinkWriter,
        video: u32,
        audio: Option<u32>,
    }

    fn err(what: &str) -> impl Fn(windows::core::Error) -> String + '_ {
        move |e| format!("{what}: {}", e.message())
    }

    fn pair(hi: u32, lo: u32) -> u64 {
        (hi as u64) << 32 | lo as u64
    }

    unsafe fn media_type(major: &GUID, subtype: &GUID) -> windows::core::Result<IMFMediaType> {
        unsafe {
            let t = MFCreateMediaType()?;
            t.SetGUID(&MF_MT_MAJOR_TYPE, major)?;
            t.SetGUID(&MF_MT_SUBTYPE, subtype)?;
            Ok(t)
        }
    }

    unsafe fn video_type(subtype: &GUID, s: &Settings) -> windows::core::Result<IMFMediaType> {
        unsafe {
            let t = media_type(&MFMediaType_Video, subtype)?;
            t.SetUINT64(&MF_MT_FRAME_SIZE, pair(s.size[0], s.size[1]))?;
            t.SetUINT64(&MF_MT_FRAME_RATE, pair(s.fps, 1))?;
            t.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, pair(1, 1))?;
            t.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
            let range = match s.full_range {
                true => MFNominalRange_0_255,
                false => MFNominalRange_16_235,
            };
            t.SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, range.0 as u32)?;
            Ok(t)
        }
    }

    unsafe fn audio_type(subtype: &GUID, a: &AudioFormat) -> windows::core::Result<IMFMediaType> {
        unsafe {
            let t = media_type(&MFMediaType_Audio, subtype)?;
            t.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16)?;
            t.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, a.rate)?;
            t.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, a.channels as u32)?;
            Ok(t)
        }
    }

    impl Writer {
        pub fn open(path: &std::path::Path, s: &Settings) -> Result<Self, String> {
            unsafe {
                CoInitializeEx(None, COINIT_MULTITHREADED)
                    .ok()
                    .map_err(err("COM"))?;
                MFStartup(MF_VERSION, MFSTARTUP_LITE).map_err(err("Media Foundation"))?;
                let mut attrs = None;
                MFCreateAttributes(&mut attrs, 1).map_err(err("attributes"))?;
                let attrs = attrs.ok_or("attributes")?;
                attrs
                    .SetUINT32(&MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1)
                    .map_err(err("attributes"))?;
                let writer = MFCreateSinkWriterFromURL(
                    &HSTRING::from(path.as_os_str()),
                    None::<&IMFByteStream>,
                    &attrs,
                )
                .map_err(err("Can't create the file"))?;

                let out = video_type(&MFVideoFormat_H264, s).map_err(err("video"))?;
                // About 0.15 bits per pixel: 15 Mbit/s at 1080p50, 8 at 720p60.
                let bitrate = (s.size[0] as f64 * s.size[1] as f64 * s.fps as f64 * 0.15) as u32;
                out.SetUINT32(&MF_MT_AVG_BITRATE, bitrate)
                    .map_err(err("video"))?;
                out.SetUINT32(&MF_MT_MPEG2_PROFILE, H264_HIGH)
                    .map_err(err("video"))?;
                let video = writer.AddStream(&out).map_err(err("H.264 encoder"))?;
                let input = video_type(&MFVideoFormat_NV12, s).map_err(err("video"))?;
                input
                    .SetUINT32(&MF_MT_DEFAULT_STRIDE, s.size[0])
                    .map_err(err("video"))?;
                writer
                    .SetInputMediaType(video, &input, None)
                    .map_err(err("H.264 encoder"))?;

                // Windows' AAC encoder takes 44.1 or 48 kHz, mono, stereo or 5.1.
                let audio = match &s.audio {
                    Some(a)
                        if [44_100, 48_000].contains(&a.rate)
                            && [1, 2, 6].contains(&a.channels) =>
                    {
                        let out = audio_type(&MFAudioFormat_AAC, a).map_err(err("audio"))?;
                        out.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, AAC_BYTES_PER_SEC)
                            .map_err(err("audio"))?;
                        let stream = writer.AddStream(&out).map_err(err("AAC encoder"))?;
                        let input = audio_type(&MFAudioFormat_PCM, a).map_err(err("audio"))?;
                        let block = 2 * a.channels as u32;
                        input
                            .SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, block)
                            .map_err(err("audio"))?;
                        input
                            .SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, block * a.rate)
                            .map_err(err("audio"))?;
                        writer
                            .SetInputMediaType(stream, &input, None)
                            .map_err(err("AAC encoder"))?;
                        Some(stream)
                    }
                    _ => None,
                };
                writer.BeginWriting().map_err(err("Can't start writing"))?;
                Ok(Self {
                    writer,
                    video,
                    audio,
                })
            }
        }

        fn write(
            &self,
            stream: u32,
            data: &[u8],
            time: i64,
            duration: i64,
        ) -> windows::core::Result<()> {
            unsafe {
                let buffer = MFCreateMemoryBuffer(data.len() as u32)?;
                let mut ptr = std::ptr::null_mut();
                buffer.Lock(&mut ptr, None, None)?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                buffer.Unlock()?;
                buffer.SetCurrentLength(data.len() as u32)?;
                let sample = MFCreateSample()?;
                sample.AddBuffer(&buffer)?;
                sample.SetSampleTime(time)?;
                sample.SetSampleDuration(duration)?;
                self.writer.WriteSample(stream, &sample)
            }
        }

        pub fn run(
            self,
            rx: mpsc::Receiver<Input>,
            started: Instant,
            s: &Settings,
        ) -> Result<(), String> {
            let frame_ticks = ticks(Duration::from_secs(1) / s.fps.max(1));
            let mut last_video = -1;
            // Audio is timed from its first packet on by sample count, which keeps it gapless.
            let mut audio_start = None;
            let mut audio_frames = 0u64;
            let result = (|| {
                for input in rx {
                    match input {
                        Input::Video(at, frame) => {
                            if frame.size != s.size {
                                return Err(
                                    "The resolution changed, so recording stopped".to_string()
                                );
                            }
                            let time =
                                ticks(at.saturating_duration_since(started)).max(last_video + 1);
                            last_video = time;
                            self.write(self.video, &to_nv12(&frame), time, frame_ticks)
                                .map_err(err("Writing video"))?;
                        }
                        Input::Audio(at, samples) => {
                            let (Some(stream), Some(a)) = (self.audio, &s.audio) else {
                                continue;
                            };
                            let frames = (samples.len() / a.channels as usize) as u64;
                            let counted = (audio_frames as i64 * 10_000_000) / a.rate as i64;
                            // The packet was being captured for its own length before it arrived.
                            let length = Duration::from_secs_f64(frames as f64 / a.rate as f64);
                            let arrived =
                                ticks(at.saturating_duration_since(started) + s.audio_delay)
                                    - ticks(length);
                            let start = *audio_start.get_or_insert(arrived - counted);
                            let start =
                                match (start + counted - arrived).abs() > ticks(AUDIO_RESYNC) {
                                    true => *audio_start.insert(arrived - counted),
                                    false => start,
                                };
                            let time = start + counted;
                            audio_frames += frames;
                            if time < 0 {
                                continue;
                            }
                            let pcm: Vec<u8> = samples
                                .iter()
                                .flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
                                .collect();
                            let duration = (frames as i64 * 10_000_000) / a.rate as i64;
                            self.write(stream, &pcm, time, duration)
                                .map_err(err("Writing audio"))?;
                        }
                    }
                }
                Ok(())
            })();
            let finished = unsafe { self.writer.Finalize() }.map_err(err("Finishing the file"));
            drop(self.writer);
            unsafe {
                let _ = MFShutdown();
                CoUninitialize();
            }
            result.and(finished)
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub struct Writer;

    impl Writer {
        pub fn open(_: &std::path::Path, _: &Settings) -> Result<Self, String> {
            Err("Recording is only available on Windows for now".into())
        }

        pub fn run(self, _: mpsc::Receiver<Input>, _: Instant, _: &Settings) -> Result<(), String> {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(size: [u32; 2], pixels: Pixels) -> Frame {
        Frame {
            size,
            pixels,
            no_signal: false,
            full_range: false,
        }
    }

    #[cfg(windows)]
    #[test]
    fn writes_an_mp4() {
        let path = std::env::temp_dir().join("open-capture-test.mp4");
        let _ = std::fs::remove_file(&path);
        let settings = Settings {
            size: [640, 360],
            fps: 30,
            full_range: false,
            audio: Some(AudioFormat {
                rate: 48_000,
                channels: 2,
            }),
            audio_delay: Duration::ZERO,
        };
        let writer = match imp::Writer::open(&path, &settings) {
            Ok(w) => w,
            // Windows Server, as on CI, can lack Media Foundation's encoders.
            Err(e) => return eprintln!("no encoder ({e}), skipped"),
        };
        let (tx, rx) = mpsc::sync_channel(QUEUE);
        let started = Instant::now();
        let feeder = std::thread::spawn(move || {
            // One second: a moving gradient and a 440 Hz tone.
            for i in 0..30u32 {
                let at = started + Duration::from_secs(1) * i / 30;
                let mut nv12 = vec![128u8; 640 * 360 * 3 / 2];
                for (j, y) in nv12[..640 * 360].iter_mut().enumerate() {
                    *y = ((j % 640) as u32 + i * 8) as u8;
                }
                tx.send(Input::Video(at, frame([640, 360], Pixels::Nv12(nv12))))
                    .unwrap();
                let tone = (0..1600)
                    .flat_map(|n| {
                        let t = (i * 1600 + n) as f32 / 48_000.0;
                        let v = (t * 440.0 * std::f32::consts::TAU).sin() * 0.3;
                        [v, v]
                    })
                    .collect();
                tx.send(Input::Audio(at, tone)).unwrap();
            }
        });
        let result = writer.run(rx, started, &settings);
        feeder.join().unwrap();
        result.expect("write");
        let bytes = std::fs::read(&path).expect("file written");
        let _ = std::fs::remove_file(&path);
        assert_eq!(&bytes[4..8], b"ftyp", "not an MP4");
        assert!(bytes.len() > 10_000, "only {} bytes", bytes.len());
        for box_name in [&b"avc1"[..], b"mp4a"] {
            assert!(
                bytes.windows(4).any(|w| w == box_name),
                "no {box_name:?} track"
            );
        }
    }

    #[test]
    fn converts_to_nv12() {
        // 2x2 YUYV: two rows of Y0 U Y1 V; NV12 takes the first row's chroma.
        let yuyv = frame(
            [2, 2],
            Pixels::Yuyv(vec![10, 100, 20, 200, 30, 101, 40, 201]),
        );
        assert_eq!(to_nv12(&yuyv), [10, 20, 30, 40, 100, 200]);
        // White and black in limited range.
        let rgba = frame(
            [2, 2],
            Pixels::Rgba([[255; 4], [255; 4], [0, 0, 0, 255], [0, 0, 0, 255]].concat()),
        );
        let nv12 = to_nv12(&rgba);
        assert_eq!(&nv12[..4], [235, 235, 16, 16]);
        assert!(nv12[4..].iter().all(|&c| c.abs_diff(128) <= 1), "{nv12:?}");
    }
}
