#![no_main]

#[path = "../common.rs"]
mod common;

use common::{Case, build_image, check_hash_invariants};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|case: Case| {
    let image = build_image(&case);
    let hasher = case.config().to_hasher();
    let hash = hasher.hash_image(&image);
    check_hash_invariants(&hash, &hasher.hash_image(&image));
});
