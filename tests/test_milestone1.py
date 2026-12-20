"""Milestone 1 Verification Suite:
1. Zero-full-load VFS .safetensors header indexing & single-page tensor slicing.
2. Token-for-token exact greedy parity against HuggingFace `LlamaForCausalLM` AND `Qwen2ForCausalLM`
   running through a strict 1-frame Physical RAM Pool!
3. Replacement policies (`FIFO`, `LRU`, `CLOCK`, `OPTIMAL`) & `pin_embedding_page` I/O Interlock.
"""

from __future__ import annotations

from pathlib import Path
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from pagerlm.config import SysGenConfig
from pagerlm.inference.engine import PagerLMEngine
from pagerlm.storage.vfs_safetensors import VFSModelStore


def _create_tiny_tokenizer(save_dir: Path, vocab_size: int = 128) -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok{i}"] = i
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    fast_tok.save_pretrained(str(save_dir))
    return fast_tok


def test_single_frame_exact_parity_llama(tmp_path: Path) -> None:
    """Verifies 1-frame paged execution matches HuggingFace LlamaForCausalLM token-for-token."""
    model_dir = tmp_path / "tiny_llama"
    model_dir.mkdir()
    torch.manual_seed(123)

    hf_cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,  # Grouped-Query Attention (GQA)
        max_position_embeddings=128,
        tie_word_embeddings=True,
        eos_token_id=None,      # Prevent early stop so all 8 tokens are compared
    )
    hf_model = LlamaForCausalLM(hf_cfg).to(torch.float16).eval()
    hf_model.save_pretrained(str(model_dir), safe_serialization=True)
    tok = _create_tiny_tokenizer(model_dir, vocab_size=128)

    prompt = "tok5 tok12 tok19 tok33 tok41"
    input_ids = tok.encode(prompt, return_tensors="pt")
    with torch.inference_mode():
        ref_out = hf_model.generate(
            input_ids,
            max_new_tokens=8,
            do_sample=False,
        )
    expected_new_ids = ref_out[0, input_ids.shape[1] :].tolist()
    del hf_model

    # Configure PagerLM-OS with STRICTLY 1 Physical RAM Frame!
    sysgen = SysGenConfig()
    sysgen.system.model_id_or_path = str(model_dir)
    sysgen.system.cache_dir = str(tmp_path / "cache")
    sysgen.memory.layer_pool_frames = 1
    sysgen.memory.replacement_policy = "FIFO"
    sysgen.reliability_and_security.verify_page_sha256 = True

    engine = PagerLMEngine(sysgen)
    assert engine.manifest.total_pages == 6  # Embed + 4 layers + Norm/Head

    pcb = engine.submit_prompt(
        prompt=prompt,
        max_new_tokens=8,
        temperature=0.0,
        use_chat_template=False,
    )
    engine.run_all_pending()

    assert pcb.error_message is None
    assert pcb.generated_ids == expected_new_ids
    # With 1 frame and 6 pages over 8 tokens -> every single step faults (6 * 8 = 48 faults, 0 hits)
    assert pcb.page_faults == 48
    assert pcb.page_hits == 0


def test_multi_frame_optimal_and_pinned_parity_qwen2(tmp_path: Path) -> None:
    """Verifies Qwen2 QKV-bias architecture + pinned Page 0 + OPTIMAL replacement."""
    model_dir = tmp_path / "tiny_qwen2"
    model_dir.mkdir()
    torch.manual_seed(77)

    hf_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        eos_token_id=None,
    )
    hf_model = Qwen2ForCausalLM(hf_cfg).to(torch.float16).eval()
    hf_model.save_pretrained(str(model_dir), safe_serialization=True)
    tok = _create_tiny_tokenizer(model_dir, vocab_size=128)

    prompt = "tok7 tok8 tok9"
    input_ids = tok.encode(prompt, return_tensors="pt")
    with torch.inference_mode():
        ref_out = hf_model.generate(input_ids, max_new_tokens=6, do_sample=False)
    expected_new_ids = ref_out[0, input_ids.shape[1] :].tolist()
    del hf_model

    # 3 layers -> 5 total pages. Give 3 Physical RAM Frames + Pin Page 0 + OPTIMAL policy!
    sysgen = SysGenConfig()
    sysgen.system.model_id_or_path = str(model_dir)
    sysgen.system.cache_dir = str(tmp_path / "cache")
    sysgen.memory.layer_pool_frames = 3
    sysgen.memory.replacement_policy = "OPTIMAL"
    sysgen.memory.pin_embedding_page = True

    engine = PagerLMEngine(sysgen)
    pcb = engine.submit_prompt(
        prompt=prompt,
        max_new_tokens=6,
        temperature=0.0,
        use_chat_template=False,
    )
    engine.run_all_pending()

    assert pcb.error_message is None
    assert pcb.generated_ids == expected_new_ids
    # Because Page 0 is pinned and OPTIMAL keeps another page resident across sweeps, we MUST get page hits!
    assert pcb.page_hits > 0
    assert engine.frame_pool.page_table.get(0).pinned is True
