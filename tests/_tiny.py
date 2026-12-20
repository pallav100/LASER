"""Shared by the tests: a tiny random causal LM saved to disk (CPU, seconds to train), with the Qwen tokenizer from the Hugging Face cache."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LASER_HOME", str(ROOT))
sys.path.insert(0, str(ROOT))


def make_tiny(folder=None):
    """Returns (model_path, tokenizer)."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    folder = Path(folder or tempfile.mkdtemp()) / "tiny"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512))
    model.generation_config.eos_token_id = tok.eos_token_id
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    return str(folder), tok
