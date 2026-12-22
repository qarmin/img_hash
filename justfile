
BIN_NAME := "hash_image"
default:
    @just --list

[group('bench')]
bench:
    scripts/timed.sh bench cargo +nightly bench

[group('misc')]
format:
    cargo +nightly fmt

[group('setup')]
init:
    cargo install nightly
    cargo install stable

[group('fix')]
fix:
    scripts/timed.sh fix cargo +nightly fmt
    scripts/timed.sh fix cargo clippy --fix --allow-dirty --allow-staged --all-targets
    scripts/timed.sh fix cargo clippy --fix --allow-dirty --allow-staged --all-targets --all-features
    scripts/timed.sh fix cargo +nightly fmt

[group('fix')]
fixn:
    RUSTUP_TOOLCHAIN=nightly just fix

[group('test')]
test:
    scripts/timed.sh test cargo test
    scripts/timed.sh test cargo test --features fast_resize_unstable
    scripts/timed.sh test cargo test --no-default-features --features unstable_imagia
    scripts/timed.sh test cargo test --release --test edge_cases -- --ignored

# fuzz one target for a number of seconds on a backend: `just fuzz hash_image 120 unstable_imagia`
[group('test')]
fuzz target='hash_image' seconds='60' backend='imagers':
    scripts/timed.sh fuzz cargo +nightly fuzz run --no-default-features --features {{backend}} {{target}} -- -max_total_time={{seconds}} -rss_limit_mb=6000 -timeout=20 -max_len=4096

[group('setup')]
upgrade:
    cargo upgrade --compatible ignore --incompatible allow
    cargo update

# tests, clippy and a dry run, then asks; only a capital Y publishes. Fails unless the branch is master with a clean tree. Needs `cargo login`.
[group('release')]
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


# clippy autofix without formatting, for the edit loop
[group('fix')]
fix-noformat:
    scripts/timed.sh fix-noformat cargo clippy --fix --allow-dirty --allow-staged --all-features --all-targets

# checks only: formatting and clippy as errors
[group('fix')]
lint:
    scripts/timed.sh lint cargo fmt --all --check
    scripts/timed.sh lint cargo clippy --workspace --all-features --all-targets -- -D warnings

# debug
[group('run')]
run *args:
    cargo run --bin {{BIN_NAME}} {{args}}

# release
[group('run')]
runr *args:
    cargo run --release --bin {{BIN_NAME}} {{args}}

[group('install')]
install *args:
    cargo install --locked --path . {{args}}

# just samply
[group('profiling')]
samply *args:
    cargo build --bin {{BIN_NAME}} --profile rdebug
    samply record target/rdebug/{{BIN_NAME}} {{args}}

# just heaptrack; heaptrack_gui "$(ls -t heaptrack.* 2>/dev/null | head -n1)"
[group('profiling')]
heaptrack *args:
    cargo build --profile rdebug --bin {{BIN_NAME}}
    heaptrack target/rdebug/{{BIN_NAME}} {{args}}

# just hotspot; hotspot perf.data
[group('profiling')]
hotspot *args:
    cargo build --bin {{BIN_NAME}} --profile rdebug
    perf record -o perf.data --call-graph dwarf,8192 --aio -z --sample-cpu target/rdebug/{{BIN_NAME}} {{args}}
    hotspot

# read-only health check
[group('setup')]
doctor:
    #!/usr/bin/env bash
    set +e
    fail=0
    # Pokazuje wersje (pierwsza linia stdout+stderr polecenia), nie tylko OK/BRAK - inaczej
    # "jest" potrafi znaczyc zbyt stara, zeby cokolwiek z tego dzialalo.
    check() {
        local name="$1"; shift
        local out
        if out="$("$@" 2>&1)"; then
            printf "  [OK]   %-32s %s\n" "$name" "$(head -n1 <<<"$out")"
        else
            printf "  [BRAK] %s\n" "$name"
            fail=$((fail + 1))
        fi
    }
    info() {
        local name="$1"; shift
        local out
        if out="$("$@" 2>&1)"; then
            printf "  [OK]   %-32s %s\n" "$name" "$(head -n1 <<<"$out")"
        else
            printf "  [-]    %s (opcjonalne)\n" "$name"
        fi
    }

    echo "Toolchain Rust:"
    check "rustc"              rustc --version
    check "cargo"              cargo --version
    check "toolchain nightly"  rustup run nightly rustc --version
    check "rustfmt (nightly)"  rustup run nightly cargo fmt --version
    check "clippy"             cargo clippy --version
    check "cargo-edit (cargo upgrade)" cargo upgrade --version

    echo ""
    echo "Narzędzia opcjonalne (potrzebne tylko do konkretnych recipe):"
    info "samply"                          samply --version
    info "heaptrack"                       heaptrack --version
    info "perf"                            perf --version
    info "llvm-symbolizer (do 'just runs')" bash -c "command -v llvm-symbolizer"
    info "nightly: rust-src (do 'just runs')" bash -c "rustup component list --toolchain nightly --installed | grep -q rust-src"
    info "nightly: llvm-tools-preview (do 'just runs')" bash -c "rustup component list --toolchain nightly --installed | grep -q llvm-tools"

    echo ""
    echo "Cross-kompilacja (do 'just binaries'):"
    info "cargo-zigbuild"                       cargo-zigbuild --version
    info "zig"                                  zig version
    info "target x86_64-unknown-linux-gnu"      bash -c "rustup target list --installed | grep -q x86_64-unknown-linux-gnu"
    info "target x86_64-pc-windows-gnu"         bash -c "rustup target list --installed | grep -q x86_64-pc-windows-gnu"
    info "mingw-w64 (x86_64-w64-mingw32-gcc)"   bash -c "command -v x86_64-w64-mingw32-gcc"

    echo ""
    if [ "$fail" -eq 0 ]; then
        echo "Wszystko OK."
    else
        echo "$fail wymaganych narzędzi brakuje - uruchom 'just setup', żeby je zainstalować."
        exit 1
    fi

# installs whatever `doctor` flagged as missing
[group('setup')]
setup:
    #!/usr/bin/env bash
    set -e
    # Installs nightly only when missing - updating it is `rustup update`'s job, not setup's.
    rustup toolchain list | grep -q '^nightly' || rustup toolchain install nightly --profile minimal
    rustup component add rustfmt rust-src llvm-tools-preview --toolchain nightly
    rustup component add clippy
    command -v cargo-upgrade >/dev/null 2>&1 || cargo install cargo-edit --locked

    rustup target add x86_64-unknown-linux-gnu
    rustup target add x86_64-pc-windows-gnu
    command -v cargo-zigbuild >/dev/null 2>&1 || cargo install cargo-zigbuild --locked

    # No sudo needed: unpacks straight into ~/.cargo, which is already on PATH. Pinned to
    # x86_64-linux - bump the version or adjust the tarball name for other platforms.
    if ! command -v zig >/dev/null 2>&1; then
        zig_version="0.16.0"
        zig_home="$HOME/.cargo/zig-x86_64-linux-${zig_version}"
        mkdir -p "$HOME/.cargo/bin"
        if [ ! -x "$zig_home/zig" ]; then
            curl -fsSL "https://ziglang.org/download/${zig_version}/zig-x86_64-linux-${zig_version}.tar.xz" \
                | tar -C "$HOME/.cargo" -xJf -
        fi
        ln -sf "$zig_home/zig" "$HOME/.cargo/bin/zig"
    fi

    if ! command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
        echo "mingw-w64 nie znaleziony - zainstaluj: sudo apt install gcc-mingw-w64-x86-64"
    fi

    echo "Gotowe - uruchom 'just doctor', żeby zweryfikować."

# non-Rust dependency sync (npm/python/...), mostly empty for a pure-Rust project
[group('setup')]
sync:
    # cd frontend && npm ci && npm run build
