FROM python:3.12-slim

# CPU build of PyTorch by default; docker-compose.gpu.yml overrides this.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG LLAMA_CPP_TAG=b13259

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.15.0 --index-url ${TORCH_INDEX}
RUN pip install --no-cache-dir transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 \
    sentencepiece protobuf

# llama.cpp is only needed for its HF -> GGUF converter.
RUN git clone --depth 1 --branch ${LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
    && pip install --no-cache-dir /opt/llama.cpp/gguf-py

WORKDIR /work
COPY scripts/ /work/scripts/
CMD ["sh", "/work/scripts/pipeline.sh"]
