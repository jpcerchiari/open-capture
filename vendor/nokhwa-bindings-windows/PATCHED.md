# Patched copy of nokhwa-bindings-windows 0.4.6

Original: https://github.com/l1npengtul/nokhwa (Apache-2.0).

Changes, all in `src/lib.rs`, marked "Patched for open-capture":

- Frame rates reported as fractions (e.g. 60000/1001 = 59.94 fps, the usual
  rate of consoles and HDMI sources) are rounded instead of being dropped, so
  modes like 1080p60 show up.
- The current frame rate is read as numerator / denominator instead of the
  raw low 32 bits (the denominator), which made every mode read back as 1 fps.
- The source reader is created with `MF_LOW_LATENCY`, asking Media Foundation
  not to queue frames.
