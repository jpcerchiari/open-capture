//! Turns a device's raw format list into the resolution and frame-rate choices shown in the UI.

use std::cmp::Reverse;

use nokhwa::utils::{CameraFormat, FrameFormat, Resolution};

/// Distinct resolutions the device offers, largest first.
pub fn resolutions(formats: &[CameraFormat]) -> Vec<Resolution> {
    let mut list: Vec<Resolution> = formats.iter().map(|f| f.resolution()).collect();
    list.sort_by_key(|r| Reverse((r.width(), r.height())));
    list.dedup();
    list
}

/// Every frame rate the device offers at any resolution, highest first,
/// paired with whether it is available at `res`.
pub fn frame_rates(formats: &[CameraFormat], res: Resolution) -> Vec<(u32, bool)> {
    let mut rates: Vec<u32> = formats.iter().map(|f| f.frame_rate()).collect();
    rates.sort_by_key(|&r| Reverse(r));
    rates.dedup();
    rates
        .into_iter()
        .map(|r| {
            (
                r,
                formats
                    .iter()
                    .any(|f| f.resolution() == res && f.frame_rate() == r),
            )
        })
        .collect()
}

/// The format to open for `res` at `fps`. Falls back to the highest rate `res` supports,
/// and prefers pixel formats that are cheap to decode.
pub fn pick(formats: &[CameraFormat], res: Resolution, fps: u32) -> Option<CameraFormat> {
    let at_res: Vec<&CameraFormat> = formats.iter().filter(|f| f.resolution() == res).collect();
    let rate = if at_res.iter().any(|f| f.frame_rate() == fps) {
        fps
    } else {
        at_res.iter().map(|f| f.frame_rate()).max()?
    };
    at_res
        .into_iter()
        .filter(|f| f.frame_rate() == rate)
        .min_by_key(|f| decode_cost(f.format()))
        .copied()
}

/// Format used when none is saved: 1080p (what consoles and PCs usually output) at its best
/// rate, else the largest resolution offered at the device's highest rate.
pub fn default_format(formats: &[CameraFormat]) -> Option<CameraFormat> {
    let fhd = Resolution::new(1920, 1080);
    let res = if formats.iter().any(|f| f.resolution() == fhd) {
        fhd
    } else {
        let top = formats.iter().map(|f| f.frame_rate()).max()?;
        formats
            .iter()
            .filter(|f| f.frame_rate() == top)
            .map(|f| f.resolution())
            .max_by_key(|r| (r.width(), r.height()))?
    };
    pick(formats, res, u32::MAX)
}

fn decode_cost(format: FrameFormat) -> u8 {
    match format {
        FrameFormat::RAWRGB | FrameFormat::RAWBGR | FrameFormat::GRAY => 0,
        FrameFormat::NV12 | FrameFormat::YUYV => 1,
        FrameFormat::MJPEG => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(w: u32, h: u32, fps: u32, f: FrameFormat) -> CameraFormat {
        CameraFormat::new_from(w, h, f, fps)
    }

    fn card() -> Vec<CameraFormat> {
        vec![
            fmt(3840, 2160, 30, FrameFormat::MJPEG),
            fmt(1920, 1080, 60, FrameFormat::MJPEG),
            fmt(1920, 1080, 60, FrameFormat::YUYV),
            fmt(1920, 1080, 30, FrameFormat::YUYV),
            fmt(1280, 720, 60, FrameFormat::YUYV),
        ]
    }

    #[test]
    fn lists_resolutions_largest_first() {
        let r: Vec<_> = resolutions(&card()).iter().map(|r| r.width()).collect();
        assert_eq!(r, [3840, 1920, 1280]);
    }

    #[test]
    fn greys_out_rates_the_resolution_lacks() {
        let uhd = Resolution::new(3840, 2160);
        assert_eq!(frame_rates(&card(), uhd), [(60, false), (30, true)]);
        let fhd = Resolution::new(1920, 1080);
        assert_eq!(frame_rates(&card(), fhd), [(60, true), (30, true)]);
    }

    #[test]
    fn picks_cheap_format_and_falls_back_to_best_rate() {
        let fhd = pick(&card(), Resolution::new(1920, 1080), 60).unwrap();
        assert_eq!((fhd.frame_rate(), fhd.format()), (60, FrameFormat::YUYV));
        let uhd = pick(&card(), Resolution::new(3840, 2160), 60).unwrap();
        assert_eq!(uhd.frame_rate(), 30);
        assert!(pick(&card(), Resolution::new(640, 480), 30).is_none());
    }

    #[test]
    fn defaults_to_1080p_at_best_rate() {
        let f = default_format(&card()).unwrap();
        assert_eq!((f.width(), f.height(), f.frame_rate()), (1920, 1080, 60));
        // MS2130 cards: the driver's own "highest" pick was 2560x1600 at 1 fps.
        let ms2130 = [
            fmt(2560, 1600, 50, FrameFormat::MJPEG),
            fmt(1920, 1080, 50, FrameFormat::NV12),
            fmt(1920, 1080, 30, FrameFormat::NV12),
        ];
        let f = default_format(&ms2130).unwrap();
        assert_eq!(
            (f.width(), f.frame_rate(), f.format()),
            (1920, 50, FrameFormat::NV12)
        );
        let no_fhd = [
            fmt(2560, 1440, 30, FrameFormat::MJPEG),
            fmt(1280, 720, 60, FrameFormat::YUYV),
        ];
        assert_eq!(default_format(&no_fhd).unwrap().width(), 1280);
        assert!(default_format(&[]).is_none());
    }
}
