bench:
    cargo +nightly bench

format:
    cargo +nightly fmt

init:
    cargo install nightly
    cargo install stable

fix:
    cargo +nightly fmt
    cargo clippy --fix --allow-dirty --allow-staged --all-targets
    cargo clippy --fix --allow-dirty --allow-staged --all-targets --all-features
    cargo +nightly fmt

fixn:
    RUSTUP_TOOLCHAIN=nightly just fix

test:
    cargo test
    cargo test --features fast_resize_unstable
    cargo test --no-default-features --features unstable_imagia

upgrade:
    cargo +nightly -Z unstable-options update --breaking
    cargo update

# tests, clippy and a dry run, then asks; only a capital Y publishes. Fails unless the branch is master with a clean tree. Needs `cargo login`.
publish:
    #!/usr/bin/env bash
    set -euo pipefail
    branch=$(git branch --show-current)
    if [ "$branch" != "master" ]; then
        echo "publish only from the master branch, this is '$branch'" >&2
        exit 1
    fi
    if [ -n "$(git status --porcelain)" ]; then
        echo "publish needs a clean working tree" >&2
        exit 1
    fi
    version=$(cargo pkgid | sed 's/.*[#@]//')
    cargo test --release
    cargo test --release --features fast_resize_unstable
    cargo test --release --no-default-features --features unstable_imagia
    cargo clippy --all-targets -- -D warnings
    echo "== dry run: image_hasher $version"
    cargo publish --dry-run
    read -r -p "Publish image_hasher $version to crates.io? Type Y to confirm: " answer
    if [ "$answer" != "Y" ]; then
        echo "Not published."
        exit 1
    fi
    cargo publish
