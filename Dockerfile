FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates python3 python3-pip \
    && python3 -m pip install --no-cache-dir cmake==3.28.4 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/pang
COPY CMakeLists.txt run.py ./
COPY include/ include/
COPY src/ src/
COPY configs/ configs/
RUN chmod -R a+rX /opt/pang && mkdir build && chmod 1777 build
ENV HOME=/tmp
# Compile after the GPU is visible so CMake can detect its architecture.
ENTRYPOINT ["python3", "run.py"]
