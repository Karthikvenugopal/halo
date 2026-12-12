"""Select a compiled vocabulary by content. Every incompatible request uses the ordinary tokenizer."""

import hashlib
import json
import logging
import platform
from pathlib import Path

import pyarrow as pa
import tokenizers
import transformers
from transformers import AutoTokenizer

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.ranked_text.codec import Encoder
from halo.env import env_flag

logger = logging.getLogger(__name__)
_DIRECTORY = Path(__file__).parent
_LIBRARY = _DIRECTORY / "linux-x86_64.so"
_LIBRARY_SHA256 = "10fd85c1bfbc1f118c91fcaa8cf1112cb4bd83ab85aa6affa0d49855e667beb6"
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)


def enabled() -> bool:
    return env_flag("HALO_RANKED_TEXT")


def compatible(config: PreprocessingConfig) -> bool:
    return (
        config.mode == "text"
        and config.pack_sequences
        and config.tokenizer_backend == "hf"
        and not any(
            (
                config.is_vlm,
                config.train_on_completions_only,
                config.trust_remote_code,
                config.pad_token,
                config.eos_token,
                config.bos_token,
                config.chat_template,
                config.reasoning_effort_field,
                config.tools_field,
                config.images_field,
            )
        )
    )


class RankedTokenizer:
    """The packed-text interface owns its graph. Requesting another HF operation gives HF full ownership."""

    def __init__(self, source: str, encoder: Encoder, pad: int | None):
        self._source = source
        self._encoder = encoder
        self._pad = pad
        self._hf = None

    def encoder_for(self, config: PreprocessingConfig) -> Encoder | None:
        if self._hf is None and self._source == config.model_name_or_path and compatible(config):
            return self._encoder
        return None

    def full_tokenizer(self):
        if self._hf is None:
            tokenizer = AutoTokenizer.from_pretrained(self._source, local_files_only=True, trust_remote_code=False)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            self._hf = tokenizer
        return self._hf

    def __len__(self):
        return len(self._hf) if self._hf is not None else self._encoder.vocab_size

    @property
    def eos_token_id(self):
        return self._hf.eos_token_id if self._hf is not None else self._encoder.eos

    @property
    def pad_token_id(self):
        if self._hf is not None:
            return self._hf.pad_token_id
        return self._pad if self._pad is not None else self.eos_token_id

    def __call__(self, *args, **kwargs):
        return self.full_tokenizer()(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.full_tokenizer(), name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.full_tokenizer(), name, value)

    def __reduce__(self):
        # Never pickle native handles for a worker.
        return self.full_tokenizer().__reduce__()


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_ranked_tokenizer(config: PreprocessingConfig) -> RankedTokenizer | None:
    if not enabled():
        return None
    source = Path(config.model_name_or_path)
    if not compatible(config) or not source.is_dir():
        logger.warning("Ranked text requires packed plain text and a local HF tokenizer. Using AutoTokenizer.")
        return None
    if (
        platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or pa.runtime_info().detected_simd_level not in ("avx2", "avx512")
        or tokenizers.__version__ != "0.23.1"
        or transformers.__version__ != "5.24.1"
    ):
        logger.warning("Ranked text requires the supported Linux CPU and tokenizer versions. Using AutoTokenizer.")
        return None
    files = {name: _sha256(source / name) for name in _TOKENIZER_FILES if (source / name).is_file()}
    for spec_path in sorted(_DIRECTORY.glob("*/grammar.json")):
        spec = json.loads(spec_path.read_bytes())
        if spec["files"] == files:
            if _sha256(_LIBRARY) != _LIBRARY_SHA256:
                raise ValueError("Ranked text library differs from the reviewed build")
            encoder = Encoder(_LIBRARY, spec_path.parent, spec)
            logger.info(f"Loaded ranked text grammar for {source} with {spec['reachable']} reachable joins")
            return RankedTokenizer(config.model_name_or_path, encoder, spec["pad"])
    logger.warning(f"No matching ranked text grammar for {source}. Using AutoTokenizer.")
    return None
