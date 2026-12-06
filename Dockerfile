# torch's pip wheels bundle their own CUDA and cuDNN, and the NVIDIA container
# runtime injects the host driver, so a plain Ubuntu base is all that is needed
ARG BASE_IMAGE=docker.io/ubuntu:22.04
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.6

FROM ${UV_IMAGE} AS uv


# ---- Requirements stage: the locked dependencies, without the project ------
# pyproject.toml and uv.lock change with every version bump; the exported list
# does not, so the install below stays cached across releases that leave the
# dependencies alone

FROM ${BASE_IMAGE} AS requirements

COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /chatter

COPY pyproject.toml uv.lock ./

RUN uv export --locked --no-hashes --no-header --no-emit-project \
      --no-emit-package tts-webui-chatterbox-tts \
      --output-file /requirements.txt


# ---- Build stage: install the venv -----------------------------------------

FROM ${BASE_IMAGE} AS build

COPY --from=uv /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# The venv's interpreter symlinks into UV_PYTHON_INSTALL_DIR, so the runtime
# stage must copy it to the same path
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy

WORKDIR /chatter

# The commit uv.lock resolves chatterbox's faster branch to; keep them in step
ARG CHATTERBOX_COMMIT=1a2e63a15632a3c470c3337f44d85f923693a6b0
ARG PYTHON_VERSION=3.11

# Shallow fetch of one commit (deep clone is too slow under QEMU emulation)
RUN git init -q /tmp/chatterbox && \
    git -C /tmp/chatterbox fetch -q --depth 1 \
      https://github.com/rsxdalv/chatterbox.git ${CHATTERBOX_COMMIT} && \
    git -C /tmp/chatterbox checkout -q FETCH_HEAD

COPY --from=requirements /requirements.txt /tmp/requirements.txt

# fatterbox itself is not installed: it runs from /chatter as `python -m
# fatterbox`, so its code ships in its own small layer below
RUN uv venv --python ${PYTHON_VERSION} /chatter/.venv && \
    uv pip install --python /chatter/.venv --no-cache -r /tmp/requirements.txt && \
    uv pip install --python /chatter/.venv --no-cache --no-deps /tmp/chatterbox


# ---- Runtime stage ---------------------------------------------------------

FROM ${BASE_IMAGE}

# ffmpeg transcodes .mp3 voice sources; gcc and libc6-dev are needed by
# torch.compile when --backend inductor is selected
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    gcc \
    libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /chatter

COPY --from=build /opt/python /opt/python
COPY --from=build /chatter/.venv /chatter/.venv
COPY fatterbox ./fatterbox

# Model weights are downloaded here on first start; mount a volume to keep them
VOLUME /chatter/models

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

CMD ["/chatter/.venv/bin/python", "-m", "fatterbox"]
