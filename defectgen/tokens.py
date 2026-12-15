"""The texts given to FLUX's T5 encoder and their token counts (PRD F-B-7, F-B-8). No torch.

The web service shows the counts under the prompt boxes. They are read with the `tokenizers`
library from the model's tokenizer_2/tokenizer.json, the file FluxFillPipeline's T5 tokenizer is
built from, so the counts are the pipeline's: they include the closing </s>, and the pipeline
cuts every text to its limit (max_sequence_length).
"""

from pathlib import Path

A_TOKENS = 128  # T5 length limit of the method A edge prompt, as in the original script.
B_TOKENS = 256  # T5 length limit of the method B prompt plus scene description.


def b_prompt_text(prompt, scene):
    """Text encoded for method B: the defect prompt followed by the scene description (F-B-7)."""
    return f"{prompt}. {scene}" if scene else prompt


_loaded = {}   # path -> Tokenizer. Only successes: a read that failed once (NFS) is tried again.


def _tokenizer(path):
    if path in _loaded:
        return _loaded[path]
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    try:
        tokenizer = Tokenizer.from_file(path)
    except Exception:   # an unreadable or foreign file: no counts rather than a broken page
        return None
    _loaded[path] = tokenizer
    return tokenizer


def counter(model_dir=None):
    """A function text -> T5 token count, or None when the tokenizer cannot be read (no model
    folder on this machine, or the tokenizers package is missing)."""
    if model_dir is None:
        from .pipeline import DEFAULT_MODEL   # no torch at import time
        model_dir = DEFAULT_MODEL
    path = Path(model_dir) / "tokenizer_2" / "tokenizer.json"
    tokenizer = _tokenizer(str(path)) if path.is_file() else None
    if tokenizer is None:
        return None
    return lambda text: len(tokenizer.encode(text).ids)
