# TODO

## Code comments

Open `TODO` / `FIXME` comments in the sources (resolve them, then remove the comment).

- `src/backend/imagers.rs:149` - probably here this should be handled better, than simple fallback to imageops::resize
- `src/lib.rs:407` implement `Debug`, needs adaptor for `FilterType`
- `src/lib.rs:441` compare with `.set_len()`

## Verify

- `src/alg/blockhash.rs` slow path: `x + 1. % block_width` parses as `x + (1 % block_width)`, the Python reference has `(x + 1) % block_width`. For downscaling the weights collapse to nearest-block assignment instead of interpolation. Fixing it changes the hashes (`test_hash_stability`), so it needs a decision.
- `Cmyk` images in the imagia backend are hashed as RGBA (K treated as alpha).
