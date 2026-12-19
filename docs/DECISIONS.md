# Decisions

## Goals

- A library for perceptual hashes of images: Mean (aHash), Gradient (dHash), DCT (pHash) and Blockhash.io.
- Operates directly on buffers of the `image` crate.

## Design

- Exactly one image backend is enabled by a feature: `imagers` (image-rs) or `unstable_imagia`; imagia wins when both are on. Use `default-features = false` to switch.
- `fast_resize_unstable` (on top of `imagers`) uses `fast_image_resize` and may change or disappear at any time.
- The `hash_image` binary uses imagia only (`cli-install-formats`, `cli-all-formats` for every decodable format), so the library stays independent of the CLI formats.
- `benches/` and `tools/test_resize_diff` exist to measure the effect of backend and resize changes on hash values, not only on speed.

## Limitations

- Hashes computed with different backends or resize filters are not comparable; the backend and filter are part of the hash configuration.
