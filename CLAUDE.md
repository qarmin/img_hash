# image_hasher

Library: perceptual image hashes (mean, gradient, DCT, Blockhash) and hash distance, working on `image` or `imagia` buffers selected by cargo features. Fork of img_hash. `README.md` describes the API and the backends.

## Where things are

- `src/alg/` hash algorithms, `src/backend/` image library backends, `src/dct.rs` DCT, `src/traits.rs` public traits, `src/bin/` the `hash_image` demo binary.
- `tests/` integration tests for degenerate inputs, `fuzz/` cargo-fuzz targets (`just fuzz <target> <seconds> <backend>`, nightly), `benches/` benchmarks, `tools/test_resize_diff` a helper crate comparing resize results.
- `README.md` what it is, for whom, quick start.
- `CHANGELOG.md` user visible changes per version.

## Docs

- `docs/DECISIONS.md` design decisions with the reason for each, non-goals and open questions; read before changing the design.
- `docs/TODO.md` what is missing, to fix or to verify, grouped by area; read when picking the next task and update it in the same commit as the work.
- `docs/EXTERNAL_DEPS.md` problems in external crates, workarounds and their status.
- `docs/BEST_PRACTICES.md` how to use the libraries of this project optimally.
- `docs/COMPARISONS.md` feature matrix against similar applications or libraries, with exact versions.

## Workflow

Global rules apply. While editing run `just fix-noformat` and check only what the change touches; `just fix` and `just lint` before a commit. Lints come from `Cargo.toml` (suppress only with `#[expect(lint, reason = "...")]`).
