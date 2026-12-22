## Version 4.0.2 - 22.12.2026r

### General
- Fixed `attempt to multiply with overflow` panic in the Blockhash algorithm for images with very large blocks (over ~5.6M pixels per block)
- `to_hasher` now rejects zero hash sizes with a clear message and no longer overflows on huge sizes; mean hash sums in `u64`
- Updated imagia to 0.4.0, which also fixes resize failures for some image heights
- Added cargo-fuzz targets, edge case tests and `just fuzz`

## Version 4.0.1 - 19.12.2026r

### General
- Renamed the `imagia` feature to `unstable_imagia`, because imagia is still under active development and will probably get many new releases with breaking changes, which would otherwise force new image_hasher releases
- Updated imagia to 0.3.0
- Minimal Rust version lowered to 1.96.0 (the minimum required by imagia)

## Version 4.0.0 - 12.12.2026r

### General
- Added `imagers` (default) and `imagia` features to select the image backend; `imagers` behaves as before
- Minimal Rust version set to 1.99.0
- Removed the use of unstable `specialization`: grayscale images are now detected with `Any` downcasting, so the crate builds on stable Rust only
- `hash_image` binary (imagia only) accepts many images, `--hash-only`, `--algo`, `--size`, `--dct` and `--compare`, and can be installed with `cli-install-formats` or `cli-all-formats` features
- **Breaking:** removed the `nightly` feature, it enabled specialization which is no longer used

## Version 3.1.1 - 21.02.2026r

### General
- Changed the image generation algorithm to a stable one to avoid accidental changes in hash values caused by rand version updates or switching between 32-bit and 64-bit crate builds
- Added 32-bit Linux builds to CI testing

## Version 3.1.0 - 16.01.2026r

### General
- Update fast_image_resize(unstable)
- Minimal Rust version set to 1.87.0

## Version 3.0.0 - 29.12.2024r

### General
- Minimal Rust version set to 1.70.0(required by newer image-rs, update needed by fast_image_resize)
- Fix difference of gaussians prefilter - [#21](https://github.com/qarmin/img_hash/pull/21)
- Fixed u8 overflow in median hash - [#b8b](https://github.com/qarmin/img_hash/commit/b8bfa7c8e5fb48840706eb1d1e101c9af8328328)
- Added to CI, hash stability check to avoid accidental changes - [#23](https://github.com/qarmin/img_hash/pull/23)
- Added new unstable feature(it may be removed in later versions or change behavior) `fast_image_resize` to speed up image resizing(gives slightly different results than image-rs) - [#24](https://github.com/qarmin/img_hash/pull/24)

## Version 2.0.0 - 11.03.2024r

### General
- Update to image 0.25
- Minimal Rust version set to 1.67.1
- Added median hash - [#13](https://github.com/qarmin/img_hash/pull/13)
- Added bit ordering - [#14](https://github.com/qarmin/img_hash/pull/14)
- Added into_inner() function on ImageHash object - [#11](https://github.com/qarmin/img_hash/pull/11)

## Version 1.2.0 - 02.06.2023r

### General
- Update base64 to 0.21.0 - [#8](https://github.com/qarmin/img_hash/pull/8)

## Version 1.1.2 - 26.11.2022r

### General
- Revert base64 version to 0.13.1
- Set minimal Rust version to 1.61

## Version 1.1.1 - 20.11.2022r

### General
- Rustdct fix, criterion/benchmark update, tests fixes - [#3](https://github.com/qarmin/img_hash/pull/3)

# 1.1 - 20.10.2022
- Added CI, formatted code - [#2](https://github.com/qarmin/img_hash/pull/2)
- Update to rustdct 0.7 - [#1](https://github.com/qarmin/img_hash/pull/1)

# 1.0 - 02.04.2022
- First version without any logic changes with updated dependencies - [47e](47e4e243f79e170291580e2fb914b53b749cead6)
- Some clippy changes - [8da](8da30ed6e46697fa1ab99a664b579e51e62dc6ae)
