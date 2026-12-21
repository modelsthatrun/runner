"""Adapter for Gemma 4: which GGUF files the pinned llama.cpp build runs.

A language model needs no code here. The tool starts llama-server with the protocol's settings
(tools/measure/src/mtr_measure/protocol.py) and times a fixed workload. You only name the files.
- `mtr check <id> --size <size>` builds llama.cpp once and downloads the files.
- `mtr queue add <id> --size <size>` queues the timed run.

Where the files come from:
- Prefer the GGUF that the model's own organization publishes on Hugging Face.
- If there is none, a third-party quantization may be used. Name its repository and say so in the
  pull request. Licenses still come from the original model card (CONTRIBUTING.md).
- Pin `revision` to the repository's commit: "sha" in https://huggingface.co/api/models/<repo>.
"""

KIND = "llm"
TASK = "chat"

SIZES = ["e2b-q4_0", "e4b-q4_0", "12b-q4_0", "26b-a4b-q4_0", "31b-q4_0"]  # one row per GGUF file: <parameters>-<quant>, lowercase

# Google's own GGUF releases, quantized with quantization-aware training. Their licenses come from the model card.
# 26B-A4B is a mixture of experts: 26B parameters with 4B active per token.
# E2B and E4B read a per-layer embedding table, more than half of E2B's file. llama.cpp keeps that table off the
# GPU: it is an input tensor, and at the build's default `--lazy-mode auto` it is mapped from the file and read on
# demand. Every layer is still on the GPU.
WEIGHTS = {
    "e2b-q4_0": {
        "repo": "google/gemma-4-E2B-it-qat-q4_0-gguf",
        "revision": "675cff42a74c774d6cb76f76d8eacb49b48c9b93",
        "files": ["gemma-4-E2B_q4_0-it.gguf"],
        "quant": "Q4_0",
    },
    "e4b-q4_0": {
        "repo": "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "revision": "4b4a2c1d584be7264f87aac328a1bc739ce81b6c",
        "files": ["gemma-4-E4B_q4_0-it.gguf"],
        "quant": "Q4_0",
    },
    "12b-q4_0": {
        "repo": "google/gemma-4-12B-it-qat-q4_0-gguf",
        "revision": "29d097773436b69ff9feafd636ab4cf873786537",
        "files": ["gemma-4-12b-it-qat-q4_0.gguf"],
        "quant": "Q4_0",
    },
    "26b-a4b-q4_0": {
        "repo": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
        "revision": "d1c082be9cf3c8a514acf63b8761f4b41935842e",
        "files": ["gemma-4-26B_q4_0-it.gguf"],
        "quant": "Q4_0",
    },
    "31b-q4_0": {
        "repo": "google/gemma-4-31B-it-qat-q4_0-gguf",
        "revision": "59dde24573e7e61570dba08b18a2e1fe246955ed",
        "files": ["gemma-4-31B_q4_0-it.gguf"],
        "quant": "Q4_0",
    },
}

# Optional: llama-server flags the official model card requires, such as "--jinja". The tool refuses
# the flags the protocol sets itself (context, GPU layers, batch sizes, cache types, slots).
# SERVER_ARGS = []

# The Gemma 4 model card switches thinking off with enable_thinking=False in the chat template. The
# larger sizes' template then fills in the empty thought block itself, so the answer starts right after
# it. E2B's and E4B's template adds none: the card says those two don't generate the empty block.
THINKING_OFF_ARGS = ["--chat-template-kwargs", '{"enable_thinking": false}']
