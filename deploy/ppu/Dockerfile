FROM asllm:1.9.5-pytorch2.9.0-ubuntu24.04-sail2.0.0-cuda12.9-vllm0.16.0-sglang0.5.9-py312 AS cuda12
FROM reg.docker.alibaba-inc.com/ai_container/asllm:2.0.1-temp-pytorch2.11.0-ubuntu24.04-sail2.1.1-cuda13.0-sglang0.5.16-py312

# Keep the CUDA 12 compatibility libraries local to the MiDAS image.
COPY --from=cuda12 /usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcudart.so.12.9.37 /opt/midas-cu12/libcudart.so.12
COPY --from=cuda12 /usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcublas.so.12.9.0.13 /opt/midas-cu12/libcublas.so.12
COPY --from=cuda12 /usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcublasLt.so.12.9.0.13 /opt/midas-cu12/libcublasLt.so.12

# Install host-side rendering and video libraries and isolate Python packages.
ENV PYTHONPATH="" \
    HF_ENDPOINT="" \
    LD_LIBRARY_PATH="/opt/midas-cu12:/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib" \
    PATH="/opt/midas-venv/bin:$PATH" \
    TMPDIR="/var/cache/midas-build"
RUN mkdir -p "$TMPDIR" \
    && sed -i -E 's@http://(archive|security)[.]ubuntu[.]com/ubuntu/@https://mirrors.aliyun.com/ubuntu/@g' /etc/apt/sources.list.d/ubuntu.sources \
    && apt-get -o APT::Update::Error-Mode=any update \
    && apt-get install -y --no-install-recommends \
        ffmpeg libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglib2.0-0t64 libosmesa6 \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python3.12 -m venv /opt/midas-venv

# Install CPU Torch separately so a retry of the MiDAS profile reuses its layer.
COPY . /opt/midas-build/
ARG TORCH_WHEEL_SPEC=torch==2.7.1+cpu
ARG PIP_NO_INDEX=0
RUN python -m pip install --timeout 120 --no-cache-dir --index-url https://mirrors.aliyun.com/pypi/simple \
        --find-links /opt/midas-build --extra-index-url https://download.pytorch.org/whl/cpu "$TORCH_WHEEL_SPEC"

# Resolve the MiDAS profile with the vendor wheels in the same installation.
RUN python -m pip install --timeout 120 --no-cache-dir --index-url https://mirrors.aliyun.com/pypi/simple \
        --find-links /opt/midas-build -r /opt/midas-build/requirements.txt \
    && python -m pip check

WORKDIR /workspace/midas
ENV PYTHONPATH="/workspace/midas:/workspace/midas/openpi/src:/workspace/midas/openpi/packages/openpi-client/src:/workspace/midas/robocasa"
ENTRYPOINT []
CMD ["bash"]
