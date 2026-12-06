#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::print_stdout)]
//! Hash an image and print the Base64 value

use std::env;

use image_hasher::HasherConfig;

#[cfg(not(feature = "imgalifier"))]
fn open_image(path: &str) -> Result<image::DynamicImage, String> {
    image::open(path).map_err(|e| format!("failed to open {path}: {e}"))
}

#[cfg(feature = "imgalifier")]
fn open_image(path: &str) -> Result<imgalifier::Image, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    imgalifier::decode(&bytes).map_err(|e| format!("failed to open {path}: {e}"))
}

fn main() -> Result<(), String> {
    let args = env::args().collect::<Vec<_>>();
    assert_eq!(args.len(), 2);

    let image = open_image(&args[1])?;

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

    println!("{}: {}", &args[1], hash_str);

    Ok(())
}
