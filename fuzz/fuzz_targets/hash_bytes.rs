#![no_main]

use image_hasher::ImageHash;
use libfuzzer_sys::fuzz_target;

fn roundtrip<B: image_hasher::HashBytes>(data: &[u8]) {
    if let Ok(hash) = ImageHash::<B>::from_bytes(data) {
        assert_eq!(hash.dist(&hash), 0);
        let decoded = ImageHash::<B>::from_base64(&hash.to_base64()).expect("own base64 must decode");
        assert_eq!(decoded.dist(&hash), 0);
        assert!(hash.as_bytes().len() >= data.len().min(1));
    }
}

fuzz_target!(|data: &[u8]| {
    roundtrip::<Box<[u8]>>(data);
    roundtrip::<Vec<u8>>(data);
    roundtrip::<[u8; 8]>(data);
    roundtrip::<[u8; 64]>(data);
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = ImageHash::<Box<[u8]>>::from_base64(text);
        let _ = ImageHash::<[u8; 16]>::from_base64(text);
    }
});
