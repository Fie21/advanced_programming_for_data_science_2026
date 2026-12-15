#!/bin/sh
# Train, then convert the merged model to an 8-bit GGUF file for llama.cpp.
set -e
python /work/scripts/train.py
python /opt/llama.cpp/convert_hf_to_gguf.py /work/outputs/merged \
    --outtype q8_0 --outfile /work/models/model.new.gguf
mv /work/models/model.new.gguf /work/models/model.gguf
echo "Done: models/model.gguf. Start it with: docker compose up -d serve"
