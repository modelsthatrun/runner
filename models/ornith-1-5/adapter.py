"""Adapter for Ornith-1.5: which GGUF files the pinned llama.cpp build runs.

A language model needs no code here. The tool starts llama-server with the protocol's settings
(tools/measure/src/mtr_measure/protocol.py) and times a fixed workload. You only name the files.
- `mtr check <id> --size <size>` builds llama.cpp once and downloads the files.
- `mtr queue add <id> --size <size>` queues the timed run.

Where the files come from:
- Prefer the GGUF that the model's own organization publishes on Hugging Face.
- If there is none, a third-party quantization may be used. Name its repository and say so in the
  pull request. Licenses still come from the original model card (CONTRIBUTING.md).
- Pin `revision` to the repository's commit: "sha" in https://huggingface.co/api/models/<repo>.

35B-A3B is a mixture of experts: 35B parameters with 3B active per token. Both files hold a multi-token
prediction head, which plain decoding doesn't use.
"""

KIND = "llm"
TASK = "chat"

SIZES = ["9b-q4_k_m", "35b-a3b-q4_k_m"]  # one row per GGUF file: <parameters>-<quant>, lowercase

# Ornith's own GGUF releases. The license comes from its model cards and its GitHub repository.
WEIGHTS = {
    "9b-q4_k_m": {
        "repo": "ornith-ai/Ornith-1.5-9B-GGUF",
        "revision": "abdd624b12ebf020b767fff532ff44fe552b28c3",
        "files": ["Ornith-1.5-9B-Q4_K_M.gguf"],
        "quant": "Q4_K_M",
    },
    "35b-a3b-q4_k_m": {
        "repo": "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
        "revision": "12393612fd4f730ff5aadc23e9b8f9648aa49ceb",
        "files": ["Ornith-1.5-35B-Q4_K_M.gguf"],
        "quant": "Q4_K_M",
    },
}

# Optional: llama-server flags the official model card requires, such as "--jinja". The tool refuses
# the flags the protocol sets itself (context, GPU layers, batch sizes, cache types, slots).
# SERVER_ARGS = []

# The model cards say that the model thinks by default and don't say how to switch it off. The chat template
# in the GGUF files does: with enable_thinking=False it closes an empty think block before the answer.
THINKING_OFF_ARGS = ["--chat-template-kwargs", '{"enable_thinking": false}']
