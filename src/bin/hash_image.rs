#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::print_stdout)]
//! Hash an image and print the Base64 value

use std::env;

use image_hasher::HasherConfig;

#[cfg(not(feature = "imagia"))]
fn open_image(path: &str) -> Result<image::DynamicImage, String> {
    image::open(path).map_err(|e| format!("failed to open {path}: {e}"))
}

#[cfg(feature = "imagia")]
fn open_image(path: &str) -> Result<imagia::Image, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    imagia::decode(&bytes).map_err(|e| format!("failed to open {path}: {e}"))
}

fn main() -> Result<(), String> {
    let mut args = env::args().skip(1).collect::<Vec<_>>();
    let hash_only = args.iter().any(|a| a == "--hash-only");
    args.retain(|a| a != "--hash-only");
    let [path] = args.as_slice() else {
        return Err("usage: hash_image [--hash-only] <image>".to_string());
    };

    let image = open_image(path)?;

    let hash = HasherConfig::new()
        .hash_size(8, 8)
        .to_hasher()
        .hash_image(&image);

    #[expect(clippy::format_collect)]
    let hash_str = hash
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    if hash_only {
        println!("{hash_str}");
    } else {
        println!("{path}: {hash_str}");
    }

    Ok(())
}
