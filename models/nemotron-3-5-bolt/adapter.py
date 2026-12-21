"""Adapter for Nemotron 3.5 Bolt: which GGUF files the pinned llama.cpp build runs.

A language model needs no code here. The tool starts llama-server with the protocol's settings
(tools/measure/src/mtr_measure/protocol.py) and times a fixed workload. You only name the files.
- `mtr check <id> --size <size>` builds llama.cpp once and downloads the files.
- `mtr queue add <id> --size <size>` queues the timed run.

Where the files come from:
- Prefer the GGUF that the model's own organization publishes on Hugging Face.
- If there is none, a third-party quantization may be used. Name its repository and say so in the
  pull request. Licenses still come from the original model card (CONTRIBUTING.md).
- Pin `revision` to the repository's commit: "sha" in https://huggingface.co/api/models/<repo>.

74B-A9B is a hybrid Mamba-Transformer mixture of experts: 74B parameters with 9B active per token,
trained at 2 bits to fit 24 GB. The vision encoder and the speculative drafter are separate files, left out.
"""

KIND = "llm"
TASK = "chat"

SIZES = ["74b-a9b-iq2_xxs"]  # one row per GGUF file: <parameters>-<quant>, lowercase

# NVIDIA's own GGUF release. Its model card: the experts are IQ2_XXS, the Mamba layers NVFP4, and the embedding
# and output layers Q8_0. llama.cpp names the file by its experts. The license comes from the same card.
WEIGHTS = {
    "74b-a9b-iq2_xxs": {
        "repo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
        "revision": "e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246",
        "files": ["NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"],
        "quant": "IQ2_XXS",
    },
}

# Optional: llama-server flags the official model card requires, such as "--jinja". The tool refuses
# the flags the protocol sets itself (context, GPU layers, batch sizes, cache types, slots).
# SERVER_ARGS = []

# The model card switches thinking off with enable_thinking=False in the chat template.
THINKING_OFF_ARGS = ["--chat-template-kwargs", '{"enable_thinking": false}']
