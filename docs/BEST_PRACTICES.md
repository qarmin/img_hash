# Best practices

How to use `image_hasher` so the hashes are stable, comparable and cheap to compute.

## Configure once, hash many

- Build the `Hasher` once with `HasherConfig::to_hasher()` and reuse it for every image: the configuration is turned into a hashing context (DCT coefficients, buffers) at that point, not on every call.
- `hash_image` takes `&self`, so one `Hasher` can be reused for all images, also from a thread pool when the type is `Sync` in your build (the transforms are behind `Arc`); do not create one per image.
- The configuration is part of the hash. Store the algorithm, size, resize filter, preprocessing and the backend next to the hashes, and never compare hashes made with different settings.

## Choosing the settings

- Start with the defaults: `Gradient`, 8x8, `Lanczos3`. Larger sizes give finer granularity with diminishing returns.
- `Mean` is the cheapest and only survives changes of resolution, aspect ratio and brightness; `Gradient` is a good default for near duplicates; `Mean` with `preproc_dct()` is the classic pHash and is the most robust against edits, at about 50-100% more time.
- With `preproc_dct()` use equal width and height, then only one set of coefficients is needed.
- `DoubleGradient` rounds the size up to a multiple of 2 and `Blockhash` to a multiple of 4; `Blockhash` does not resize, so `resize_filter` has no effect on it. `preproc_diff_gauss()` is meant for `Blockhash` only.
- Images are almost always reduced, so a cheaper filter (`Triangle`) is often enough when speed matters; measure the effect on the hashes with `tools/test_resize_diff` before changing it.

## Storage and comparison

- The default byte type is a boxed slice; for a fixed size use `HasherConfig::with_bytes_type::<[u8; N]>()` (implemented for a set of common sizes, see `src/traits.rs`) so hashes live inline without allocation. The array must hold `width * height` bits.
- Store hashes as bytes (`as_bytes`, `from_bytes`) in a database and as `to_base64` in text; both are lossless.
- Similarity is the Hamming distance (`dist`). Pick the threshold on your own data: a distance of 0 is an identical hash, small values (a few bits out of 64) are near duplicates.
- For big collections compare by distance with a BK-tree or a bucket index on a prefix instead of comparing every pair.

## Backends and speed

- Exactly one image backend is enabled: `imagers` (default, `image` crate) or `unstable_imagia`; with both enabled `unstable_imagia` is used. Hashes of the two backends are similar but not identical, so decide once per collection.
- Decode in the same step as hashing and avoid decoding twice. JPEG files can be decoded already reduced by `imagia` (`decode_scaled`), which is much cheaper than decoding the full image for a hash of 64 bits.
- `fast_resize_unstable` is faster but changes the hashes slightly and may change or disappear; do not use it for stored hashes.
- Benchmarks are behind a feature gate and need nightly (`cargo +nightly bench`).
