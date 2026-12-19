# Image Hasher

A library for getting perceptual hash values of images.

Thanks to Dr. Neal Krawetz for the outlines of the Mean (aHash), Gradient (dHash), and DCT (pHash) perceptual hash
algorithms:  
http://www.hackerfactor.com/blog/?/archives/432-Looks-Like-It.html (Accessed August 2014)

Also provides an implementation of [the Blockhash.io algorithm](http://blockhash.io).

This crate can operate directly on buffers from the [PistonDevelopers/image][1] crate.

[1]: https://github.com/PistonDevelopers/image

Image backends
==============

The image library is selected with cargo features:

- `imagers` (default) - image-rs, `DynamicImage` and `ImageBuffer` can be hashed.
- `unstable_imagia` - [imagia](https://github.com/qarmin/imagia), `imagia::Image` can be hashed. Decoding needs codec features of imagia, which you enable yourself (e.g. `imagia = { git = "...", features = ["png", "jpeg"] }`). The imagia crate is still under active development, so this feature may change in breaking ways between releases.

```toml
image_hasher = { version = "4.0.1", default-features = false, features = ["unstable_imagia"] }
```

If both are enabled (e.g. by `--all-features`), `unstable_imagia` is used. Hashes calculated by the two backends are similar, but not identical (different resize and blur implementations; grayscale uses the same weights), so don't mix them when comparing stored hashes.

This is fork of [img_hash](https://github.com/abonander/img_hash) library, but with updated dependencies and some new
features.

I am not familiar too much with this library, so if you have a need/willingness to develop it, I can add you as a
co-maintainer.

Usage
=====
[Documentation](https://docs.rs/img_hash)

Add `image_hasher` to your `Cargo.toml`:

```
image_hasher = "4.0.0"
```

Example program:

```rust
use image_hasher::{HasherConfig, HashAlg};

fn main() {
    let image1 = image::open("image1.png").unwrap();
    let image2 = image::open("image2.png").unwrap();

    let hasher = HasherConfig::new().to_hasher();

    let hash1 = hasher.hash_image(&image1);
    let hash2 = hasher.hash_image(&image2);

    println!("Image1 hash: {}", hash1.to_base64());
    println!("Image2 hash: {}", hash2.to_base64());

    println!("Hamming Distance: {}", hash1.dist(&hash2));
}
```

Command line tool
============
The `hash_image` binary is a small test tool built on the `imagia` backend only. It needs codec features of imagia to open anything:

```
cargo install image_hasher --no-default-features --features cli-install-formats   # common formats
cargo install image_hasher --no-default-features --features cli-all-formats       # everything imagia decodes
cargo install image_hasher --no-default-features --features cli-install-formats,imagia/jxl   # extra imagia features
hash_image a.png b.jpg                        # a.png: <hex>, one line per image
hash_image --hash-only --algo mean --size 16 a.png
hash_image --compare --dct a.png b.png        # Hamming distance
```
Run `hash_image --help` for all options.

Minimal version
============
Minimal version of Rust required to build this crate is 1.96.0.  
To be able to use it with such rust compiler, you may need to pin some external dependencies to lower versions - look at
CI to see which version is compatible with this crate.

Benchmarking
============

In order to build and test on Rust stable, the benchmarks have to be placed behind a feature gate. If you have Rust
nightly installed and want to run benchmarks, use the following command:

```
cargo +nightly bench
```

Faster Image Resize
==========
Latest version of library, allows to use `fast_image_resize` library under `fast_image_unstable` feature, that should be
a lot of faster than `image` crate in resizing images.  
Currently, it is marked as unstable feature, so it may be removed in later versions or change behavior.  
Also it gives slightly different results than `image` crate.

## License

Licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

## Documentation

- [`docs/DECISIONS.md`](docs/DECISIONS.md)
- [`docs/TODO.md`](docs/TODO.md)
- [`docs/BEST_PRACTICES.md`](docs/BEST_PRACTICES.md)
