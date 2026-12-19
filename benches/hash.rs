#[macro_use]
extern crate criterion;

use criterion::{BenchmarkId, Criterion};
use image_hasher::{HashAlg, HasherConfig};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

#[cfg(not(feature = "unstable_imagia"))]
type RgbaBuf = image::ImageBuffer<image::Rgba<u8>, Vec<u8>>;
#[cfg(feature = "unstable_imagia")]
type RgbaBuf = imagia::Image;

#[expect(clippy::uninit_vec)] // Safe because we immediately fill the buffer.
fn gen_test_img(width: u32, height: u32) -> RgbaBuf {
    let len = (width * height * 4) as usize;
    let mut buf = Vec::with_capacity(len);
    // SAFETY:
    // We immediately fill the buffer.
    unsafe {
        buf.set_len(len);
    }
    let mut rng = SmallRng::seed_from_u64(0xc0ffee);
    rng.fill_bytes(&mut buf);

    #[cfg(not(feature = "unstable_imagia"))]
    {
        image::ImageBuffer::from_raw(width, height, buf).expect("buffer length should be correct")
    }
    #[cfg(feature = "unstable_imagia")]
    {
        imagia::Image::from_u8(width, height, imagia::ColorType::Rgba, buf)
            .expect("buffer length should be correct")
    }
}

fn bench_functions(c: &mut Criterion) {
    const BENCH_HASH_SIZE: u32 = 8;
    const TEST_IMAGE_SIZE: u32 = 64;

    let mut group = c.benchmark_group("hash");

    let img = gen_test_img(TEST_IMAGE_SIZE, TEST_IMAGE_SIZE);

    for alg in [
        HashAlg::Mean,
        HashAlg::Median,
        HashAlg::Gradient,
        HashAlg::DoubleGradient,
        HashAlg::VertGradient,
        HashAlg::Blockhash,
    ] {
        group.bench_with_input(
            BenchmarkId::new("hash", format!("{alg:?}")),
            &img,
            |b, img| {
                let hasher = HasherConfig::new()
                    .hash_size(BENCH_HASH_SIZE, BENCH_HASH_SIZE)
                    .hash_alg(alg)
                    .to_hasher();

                b.iter(|| {
                    hasher.hash_image(img);
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_functions);
criterion_main!(benches);
