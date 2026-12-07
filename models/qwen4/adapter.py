"""Adapter for Qwen4: which GGUF files the pinned llama.cpp build runs.

A language model needs no code here. The tool starts llama-server with the protocol's settings
(tools/measure/src/mtr_measure/protocol.py) and times a fixed workload. You only name the files.
- `mtr check <id> --size <size>` builds llama.cpp once and downloads the files.
- `mtr queue add <id> --size <size>` queues the timed run.

Where the files come from:
- Prefer the GGUF that the model's own organization publishes on Hugging Face.
- If there is none, a third-party quantization may be used. Name its repository and say so in the
  pull request. Licenses still come from the original model card (CONTRIBUTING.md).
- Pin `revision` to the repository's commit: "sha" in https://huggingface.co/api/models/<repo>.

Qwen4-35B-A3B is a mixture of experts: 35B parameters with 3B active per token, plus a 20B n-gram
embedding table read at layer 2. llama.cpp keeps that table off the GPU: it is an input tensor, and
at the build's default `--lazy-mode auto` it is mapped from the file and read on demand. Every layer
is still on the GPU.
"""

KIND = "llm"
TASK = "chat"

SIZES = ["35b-a3b-q4_k_m"]  # one row per GGUF file: <parameters>-<quant>, lowercase

# Qwen publishes no GGUF of Qwen4. This is the ggml-org quantization, a third party, split into three
# files that llama.cpp loads as one when given the first. Its card: Q4_K_M without an imatrix, the n-gram
# table at IQ4_NL, small non-expert tensors at Q8_0. The multi-token prediction head is a separate file,
# left out. The license comes from Qwen's own model card.
WEIGHTS = {
    "35b-a3b-q4_k_m": {
        "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
        "revision": "d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e",
        "files": [
            "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
        ],
        "quant": "Q4_K_M",
    },
}

# Optional: llama-server flags the official model card requires, such as "--jinja". The tool refuses
# the flags the protocol sets itself (context, GPU layers, batch sizes, cache types, slots).
# SERVER_ARGS = []

# The Qwen4 model card: enable_thinking=False in the chat template equals reasoning_effort="off".
THINKING_OFF_ARGS = ["--chat-template-kwargs", '{"enable_thinking": false}']
