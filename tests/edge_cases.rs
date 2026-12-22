//! Degenerate inputs and sizes that must never panic or overflow.

use image_hasher::{BitOrder, FilterType, HashAlg, HasherConfig, ImageHash, InvalidBytesError};

const ALL_ALGS: [HashAlg; 6] = [
    HashAlg::Mean,
    HashAlg::Median,
    HashAlg::Gradient,
    HashAlg::VertGradient,
    HashAlg::DoubleGradient,
    HashAlg::Blockhash,
];

#[cfg(feature = "unstable_imagia")]
fn gray(width: u32, height: u32, fill: impl Fn(u32, u32) -> u8) -> imagia::Image {
    let data = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| fill(x, y))
        .collect();
    imagia::Image::from_u8(width, height, imagia::ColorType::Gray, data).unwrap()
}

#[cfg(not(feature = "unstable_imagia"))]
fn gray(width: u32, height: u32, fill: impl Fn(u32, u32) -> u8) -> image::DynamicImage {
    image::DynamicImage::ImageLuma8(image::GrayImage::from_fn(width, height, |x, y| {
        image::Luma([fill(x, y)])
    }))
}

fn pattern(x: u32, y: u32) -> u8 {
    (x.wrapping_mul(31) ^ y.wrapping_mul(17)) as u8
}

#[test]
fn tiny_images_with_every_algorithm() {
    for alg in ALL_ALGS {
        for (w, h) in [(1, 1), (1, 7), (7, 1), (2, 2), (3, 5)] {
            for dct in [false, true] {
                let mut config = HasherConfig::new().hash_alg(alg).hash_size(8, 8);
                if dct {
                    config = config.preproc_dct();
                }
                let hash = config.to_hasher().hash_image(&gray(w, h, pattern));
                assert!(!hash.as_bytes().is_empty(), "{alg:?} {w}x{h} dct={dct}");
            }
        }
    }
}

#[test]
fn hash_size_larger_than_image() {
    for alg in ALL_ALGS {
        let hasher = HasherConfig::new().hash_alg(alg).hash_size(64, 64).to_hasher();
        assert!(
            !hasher.hash_image(&gray(5, 9, pattern)).as_bytes().is_empty(),
            "{alg:?}"
        );
    }
}

#[test]
fn odd_hash_sizes_and_all_filters() {
    for alg in ALL_ALGS {
        for filter in [
            FilterType::Nearest,
            FilterType::Triangle,
            FilterType::CatmullRom,
            FilterType::Gaussian,
            FilterType::Lanczos3,
        ] {
            for bit_order in [BitOrder::LsbFirst, BitOrder::MsbFirst] {
                let hasher = HasherConfig::new()
                    .hash_alg(alg)
                    .resize_filter(filter)
                    .bit_order(bit_order)
                    .hash_size(1, 3)
                    .to_hasher();
                let img = gray(37, 23, pattern);
                assert_eq!(hasher.hash_image(&img), hasher.hash_image(&img));
            }
        }
    }
}

#[test]
fn flat_image_is_stable() {
    for alg in ALL_ALGS {
        let hasher = HasherConfig::new().hash_alg(alg).hash_size(8, 8).to_hasher();
        for value in [0, 128, 255] {
            let img = gray(64, 64, |_, _| value);
            assert_eq!(hasher.hash_image(&img), hasher.hash_image(&img), "{alg:?} {value}");
        }
    }
}

#[test]
fn zero_hash_size_is_rejected_up_front() {
    for alg in ALL_ALGS {
        for (w, h) in [(0, 8), (8, 0), (0, 0)] {
            let result = std::panic::catch_unwind(|| HasherConfig::new().hash_alg(alg).hash_size(w, h).to_hasher());
            // Blockhash rounds 0 up to 0 and the other algorithms keep it, so all must refuse it
            assert!(result.is_err(), "{alg:?} {w}x{h} must be rejected");
        }
    }
}

#[test]
fn huge_hash_size_does_not_overflow() {
    for alg in ALL_ALGS {
        let result = std::panic::catch_unwind(|| {
            HasherConfig::with_bytes_type::<[u8; 8]>()
                .hash_alg(alg)
                .hash_size(u32::MAX, u32::MAX)
                .to_hasher()
        });
        assert!(result.is_err(), "{alg:?} must refuse a hash larger than the container");
    }
}

#[test]
fn blockhash_with_blocks_larger_than_one_pixel() {
    let hasher = HasherConfig::new()
        .hash_alg(HashAlg::Blockhash)
        .hash_size(8, 8)
        .to_hasher();
    let img = gray(800, 640, pattern);
    assert_eq!(hasher.hash_image(&img), hasher.hash_image(&img));
}

/// Block area of 16.9M pixels makes `255 * area` exceed `u32::MAX`; allocates about 270 MB.
#[test]
#[ignore = "allocates about 270 MB"]
fn blockhash_huge_block_area_does_not_overflow() {
    let hasher = HasherConfig::new()
        .hash_alg(HashAlg::Blockhash)
        .hash_size(4, 4)
        .to_hasher();
    let img = gray(4, 17_000_000 * 4, |x, y| if (x + y / 1000) % 2 == 0 { 255 } else { 0 });
    assert!(!hasher.hash_image(&img).as_bytes().is_empty());
}

#[test]
fn invalid_hash_bytes_are_errors() {
    assert_eq!(
        ImageHash::<Box<[u8]>>::from_bytes(&[]),
        Err(InvalidBytesError::BytesEmpty)
    );
    assert!(matches!(
        ImageHash::<[u8; 8]>::from_bytes(&[0; 9]),
        Err(InvalidBytesError::BytesWrongLength { expected: 8, found: 9 })
    ));
    assert!(matches!(
        ImageHash::<Box<[u8]>>::from_base64("not base64!"),
        Err(InvalidBytesError::Base64(_))
    ));
    assert_eq!(
        ImageHash::<Box<[u8]>>::from_base64(""),
        Err(InvalidBytesError::BytesEmpty)
    );
}

#[test]
fn distance_properties() {
    let hasher = HasherConfig::new().hash_size(8, 8).to_hasher();
    let a = hasher.hash_image(&gray(64, 64, pattern));
    let b = hasher.hash_image(&gray(64, 64, |x, y| pattern(y, x)));
    assert_eq!(a.dist(&a), 0);
    assert_eq!(a.dist(&b), b.dist(&a));
    assert!(a.dist(&b) <= 64);
}

/// Heights like 99 -> 37 made `imagia` 0.3.0 fail the resize because of float rounding (fixed in 0.4.0).
#[test]
fn resize_heights_that_round_badly() {
    for alg in ALL_ALGS {
        let hasher = HasherConfig::new()
            .hash_alg(alg)
            .hash_size(36, 36)
            .preproc_dct()
            .to_hasher();
        for height in [99, 107, 161, 177, 198, 214, 235, 251] {
            let img = gray(5, height, pattern);
            assert_eq!(
                hasher.hash_image(&img),
                hasher.hash_image(&img),
                "{alg:?} height {height}"
            );
        }
    }
}
