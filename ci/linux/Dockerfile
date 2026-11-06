FROM rust:1.89.0-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libvulkan1 \
        mesa-vulkan-drivers \
        python3 \
        python3-dev \
        python3-venv \
        vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

RUN rustup component add clippy rustfmt

RUN mkdir -p /tmp/calotype-runtime && chmod 700 /tmp/calotype-runtime

ENV CARGO_TARGET_DIR=/tmp/calotype-target \
    PYTEST_ADDOPTS="-p no:cacheprovider" \
    RUFF_CACHE_DIR=/tmp/calotype-ruff-cache \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/tmp/calotype-venv \
    XDG_RUNTIME_DIR=/tmp/calotype-runtime

WORKDIR /workspace
COPY . /workspace

COPY ci/linux/verify.sh /usr/local/bin/calotype-verify-linux
RUN chmod +x /usr/local/bin/calotype-verify-linux

ENTRYPOINT ["/usr/local/bin/calotype-verify-linux"]

