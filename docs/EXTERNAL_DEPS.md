# External dependencies

## imagia 0.3.0

- Status: to report. `Image::resize` fails with `InvalidArgument("Source cropping option is invalid: Size of the crop box is out of the image boundaries")` for some source heights, e.g. 99 -> 37 and 99 -> 74 (also 107, 161, 177, 198, 214, 235, 251), for every filter and width.
- Cause: `Band::resample` in `src/ops/resize.rs` computes `step = h / target_h` and the crop height as `step * rows`, which can end slightly above `h` in `f64`.
- Minimal example: `Image::from_u8(1, 99, ColorType::Gray, vec![0; 99])?.resize(1, 37, Filter::Nearest)`.
- Workaround: `resize_gray` in `src/backend/imagia.rs` retries with `resize_crop` and a source box shrunk by 1e-9.
