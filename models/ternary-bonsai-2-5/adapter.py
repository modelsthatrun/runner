"""Adapter for Ternary Bonsai 2.5: which GGUF files the pinned llama.cpp build runs.

A language model needs no code here. The tool starts llama-server with the protocol's settings
(tools/measure/src/mtr_measure/protocol.py) and times a fixed workload. You only name the files.
- `mtr check <id> --size <size>` builds llama.cpp once and downloads the files.
- `mtr queue add <id> --size <size>` queues the timed run.

Where the files come from:
- Prefer the GGUF that the model's own organization publishes on Hugging Face.
- If there is none, a third-party quantization may be used. Name its repository and say so in the
  pull request. Licenses still come from the original model card (CONTRIBUTING.md).
- Pin `revision` to the repository's commit: "sha" in https://huggingface.co/api/models/<repo>.

27B is Qwen3.8-27B with ternary weights. Q2_0 is the packing its authors publish for stock llama.cpp; the
smaller PTQ1_0 and PQ2_0 need their fork. The weights are stored in a rotated basis, and llama.cpp applies
the matching transform since build b11556: the card says that older builds load the file and produce garbage.
"""

KIND = "llm"
TASK = "chat"

SIZES = ["27b-q2_0"]  # one row per GGUF file: <parameters>-<quant>, lowercase

# Prism ML's own GGUF release, without the multi-token prediction head. The license is the LICENSE in the same repository.
WEIGHTS = {
    "27b-q2_0": {
        "repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "revision": "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
        "files": ["Ternary-Bonsai-2.5-27B-Q2_0.gguf"],
        "quant": "Q2_0",
    },
}

# Optional: llama-server flags the official model card requires, such as "--jinja". The tool refuses
# the flags the protocol sets itself (context, GPU layers, batch sizes, cache types, slots).
# SERVER_ARGS = []

# The model card gives settings for a non-thinking mode, and the chat template in the GGUF file switches to it
# with enable_thinking=False, as its base model's does.
THINKING_OFF_ARGS = ["--chat-template-kwargs", '{"enable_thinking": false}']
