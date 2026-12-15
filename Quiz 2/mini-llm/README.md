# Mini LLM: fine-tune on your PC, serve from Docker

Base model: **Qwen3-0.6B** (Apache 2.0). Method: LoRA, merged and exported to an 8-bit GGUF.
Server: llama.cpp, with a chat page and an OpenAI-compatible API.

The sample data teaches facts about an invented bike shop. Replace it with your own.

## You need
- Docker Desktop (Windows/Mac) or Docker Engine with Compose (Linux)
- 8 GB of memory available to Docker, about 15 GB of free disk (more for the GPU build)
- Internet for the first run (images, libraries, base model)
- Optional NVIDIA GPU: current driver, plus WSL2 on Windows or NVIDIA Container Toolkit on Linux

## Run it (CPU)
Open a terminal in this folder:

    docker compose build train
    docker compose run --rm train
    docker compose up -d serve

Open http://localhost:8080 and ask "What are your opening hours?"

## Run it (NVIDIA GPU)

    docker compose -f docker-compose.yml -f docker-compose.gpu.yml build train
    docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm train
    docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d serve

## Call the API

    python scripts/ask.py "Do you rent bikes?"

or POST to http://localhost:8080/v1/chat/completions.

## Use your own data
Edit `data/train.jsonl`, one JSON object per line:

    {"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}

- Start with 100-500 examples; word each fact several different ways.
- Fine-tuning suits tone, format and a small set of fixed answers. For large or changing
  documents, use retrieval (RAG): a 0.6B model will mix up facts.

Then retrain and restart:

    docker compose run --rm train
    docker compose restart serve

## Settings
Put these in a `.env` file next to `docker-compose.yml`:

| Name | Default | Meaning |
|---|---|---|
| BASE_MODEL | Qwen/Qwen3-0.6B | For a lighter try: Qwen/Qwen2.5-0.5B-Instruct |
| EPOCHS | 8 | Raise if answers ignore your data |
| BATCH_SIZE | 2 | Use 1 if memory runs out |
| LEARNING_RATE | 2e-4 | |

## Problems
- **Train container "Killed"**: give Docker more memory (Windows: `.wslconfig`), or set BATCH_SIZE=1.
- **serve keeps restarting**: `models/model.gguf` is missing. Run the train step, then check `docker compose logs serve`.
- **Port 8080 in use**: change the left-hand `8080` in `docker-compose.yml`.
- **Stop**: `docker compose down`
