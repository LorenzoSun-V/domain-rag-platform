"""Load FLUX Fill once and encode prompts (PRD 9.2, 9.3).

Two memory strategies, chosen in M1:
- "gpu": every model, text encoders included, stays on the GPU (about 33 GB).
- "cpu": the text encoders stay on the CPU and encode there; only the transformer and the VAE
  use the GPU (about 25 GB). Prompts are encoded once per task, never per image.

The text encoders are detached from the pipeline in the "cpu" strategy. Otherwise diffusers may
pick the CPU as the execution device, because it takes the device of whichever module it finds
first.
"""

from dataclasses import dataclass, field
import os
import time

from .tokens import A_TOKENS, B_TOKENS  # noqa: F401  (T5 limits, also importable from here)

DEFAULT_MODEL = os.environ.get(
    "DEFECTGEN_FLUX_FILL", "/data01/JJJ/bigmodels/Domain-RAG/model/FLUX.1-Fill-dev"
)
CPU_THREADS = 24  # Encoding threads in the "cpu" strategy; more threads were slower on the shared host.


@dataclass
class Generator:
    pipe: object
    device: object
    strategy: str
    encoders: tuple = None          # (CLIP, T5) kept on the CPU in the "cpu" strategy.
    timings: dict = field(default_factory=dict)


def load_pipeline(device="cuda:0", strategy="gpu", model_dir=DEFAULT_MODEL, encoder_dtype=None,
                  cpu_threads=CPU_THREADS):
    """Load the pipeline once; method A and B share it."""
    import torch
    from diffusers import FluxFillPipeline

    if strategy not in ("gpu", "cpu"):
        raise ValueError(f"unknown strategy {strategy!r}")
    started = time.perf_counter()
    pipe = FluxFillPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    device = torch.device(device)
    encoders = None
    if strategy == "cpu":
        if cpu_threads:
            torch.set_num_threads(cpu_threads)
        encoders = (pipe.text_encoder, pipe.text_encoder_2)
        if encoder_dtype is not None:
            encoders = tuple(model.to(dtype=encoder_dtype) for model in encoders)
        pipe.text_encoder = pipe.text_encoder_2 = None
    pipe.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    generator = Generator(pipe, device, strategy, encoders)
    generator.timings["load_s"] = time.perf_counter() - started
    return generator


def encode_prompts(generator, texts, max_sequence_length):
    """Encode each distinct text once; return {text: (prompt_embeds, pooled_prompt_embeds)}."""
    import torch

    pipe, result = generator.pipe, {}
    started = time.perf_counter()
    with torch.inference_mode():
        for text in dict.fromkeys(texts):
            if generator.strategy == "gpu":
                embeds = pipe.encode_prompt(prompt=text, prompt_2=text, device=generator.device,
                                            max_sequence_length=max_sequence_length)[:2]
            else:
                pipe.text_encoder, pipe.text_encoder_2 = generator.encoders
                try:
                    embeds = pipe.encode_prompt(prompt=text, prompt_2=text, device=torch.device("cpu"),
                                                max_sequence_length=max_sequence_length)[:2]
                finally:
                    pipe.text_encoder = pipe.text_encoder_2 = None
                embeds = tuple(value.to(generator.device, dtype=torch.bfloat16) for value in embeds)
            result[text] = embeds
    generator.timings["encode_s"] = generator.timings.get("encode_s", 0.0) + time.perf_counter() - started
    return result
