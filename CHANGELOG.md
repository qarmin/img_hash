# 4.0.0 - 12.12.2026
- Added `imagers` (default) and `imagia` features to select the image backend; `imagers` behaves as before
- Minimal Rust version set to 1.99.0
- Removed the use of unstable `specialization`: grayscale images are now detected with `Any` downcasting, so the crate builds on stable Rust only
- Added `cli-install-formats` and `cli-all-formats` features with imagia decoders for the `hash_image` binary (more can be added with e.g. `--features imagia/jxl`); the binary uses imagia only and is built only with the `imagia` feature (by God-damnit-all) - [#30](https://github.com/qarmin/img_hash/pull/30)
- Added `--hash-only` parameter to `hash_image` (by God-damnit-all) - [#31](https://github.com/qarmin/img_hash/pull/31)
- `hash_image` accepts many images, `--algo`, `--size`, `--dct` and `--compare` (Hamming distance of two images), and prints usage errors instead of panicking
- **Breaking:** removed the `nightly` feature, it enabled specialization which is no longer used

# 3.1.1 - 21.02.2026
- Changed the image generation algorithm to a stable one to avoid accidental changes in hash values caused by rand version updates or switching between 32-bit and 64-bit crate builds
- Added 32-bit Linux builds to CI testing

# 3.1.0 - 16.01.2026
- Update fast_image_resize(unstable)
- Minimal Rust version set to 1.87.0

# 3.0.0 - 29.12.2024
- Minimal Rust version set to 1.70.0(required by newer image-rs, update needed by fast_image_resize)
- Fix difference of gaussians prefilter - [#21](https://github.com/qarmin/img_hash/pull/21)
- Fixed u8 overflow in median hash - [#b8b](https://github.com/qarmin/img_hash/commit/b8bfa7c8e5fb48840706eb1d1e101c9af8328328)
- Added to CI, hash stability check to avoid accidental changes - [#23](https://github.com/qarmin/img_hash/pull/23)
- Added new unstable feature(it may be removed in later versions or change behavior) `fast_image_resize` to speed up image resizing(gives slightly different results than image-rs) - [#24](https://github.com/qarmin/img_hash/pull/24)

# 2.0.0 - 11.03.2024
- Update to image 0.25
- Minimal Rust version set to 1.67.1
- Added median hash - [#13](https://github.com/qarmin/img_hash/pull/13)
- Added bit ordering - [#14](https://github.com/qarmin/img_hash/pull/14)
- Added into_inner() function on ImageHash object - [#11](https://github.com/qarmin/img_hash/pull/11)

# 1.2.0 - 02.06.2023
- Update base64 to 0.21.0 - [#8](https://github.com/qarmin/img_hash/pull/8)

# 1.1.2 - 26.11.2022
- Revert base64 version to 0.13.1
- Set minimal Rust version to 1.61

# 1.1.1 - 20.11.2022
- Rustdct fix, criterion/benchmark update, tests fixes - [#3](https://github.com/qarmin/img_hash/pull/3)

# 1.1 - 20.10.2022
- Added CI, formatted code - [#2](https://github.com/qarmin/img_hash/pull/2)
- Update to rustdct 0.7 - [#1](https://github.com/qarmin/img_hash/pull/1)

# 1.0 - 02.04.2022
- First version without any logic changes with updated dependencies - [47e](47e4e243f79e170291580e2fb914b53b749cead6)
- Some clippy changes - [8da](8da30ed6e46697fa1ab99a664b579e51e62dc6ae)
