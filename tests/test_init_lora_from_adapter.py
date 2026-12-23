"""utils/init_lora_from_adapter.py 단위 테스트 (CPU, 초소형 Llama 사용).

실행: CUDA_VISIBLE_DEVICES="" python tests/test_init_lora_from_adapter.py   (pytest가 있으면 pytest로도 실행 가능)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.init_lora_from_adapter import init_lora_from_adapter  # noqa: E402

TARGETS = ["q_proj", "v_proj", "up_proj"]
CONFIG = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, num_labels=1, pad_token_id=0)


def _lora(task_type: str, r: int = 4, alpha: int = 2) -> LoraConfig:
    return LoraConfig(r=r, lora_alpha=alpha, target_modules=TARGETS, task_type=task_type, lora_dropout=0.0)


def _setup(tmp: Path, sft_r: int = 4, sft_alpha: int = 2) -> tuple[LlamaForCausalLM, PeftModel, Path]:
    """같은 base 가중치를 공유하는 (CausalLM + SFT 어댑터 저장본, SEQ_CLS PeftModel)을 만든다."""
    torch.manual_seed(0)
    causal = LlamaForCausalLM(CONFIG)
    seqcls = LlamaForSequenceClassification(CONFIG)
    seqcls.model.load_state_dict(causal.model.state_dict())

    sft = get_peft_model(causal, _lora("CAUSAL_LM", sft_r, sft_alpha))
    for name, param in sft.named_parameters():
        if "lora_" in name:
            torch.nn.init.normal_(param, std=0.2)
    sft.save_pretrained(tmp / "sft")
    return sft, get_peft_model(seqcls, _lora("SEQ_CLS")), tmp / "sft"


def _raises(fragment: str, func, *args) -> None:
    try:
        func(*args)
    except ValueError as error:
        assert fragment in str(error), error
        return
    raise AssertionError(f"ValueError({fragment})가 발생해야 함")


def test_reward_model_hidden_states_match_sft_model_after_init():
    with tempfile.TemporaryDirectory() as tmp:
        sft, rm, path = _setup(Path(tmp))
        ids = torch.randint(1, 64, (2, 10))
        backbone = lambda m: m.base_model.model.model(input_ids=ids).last_hidden_state  # noqa: E731
        with torch.no_grad():
            assert not torch.allclose(backbone(sft), backbone(rm), atol=1e-4)
            init_lora_from_adapter(rm, path)
            assert torch.allclose(backbone(sft), backbone(rm), atol=1e-6)


def test_score_head_and_trainable_flags_and_dtype_are_preserved():
    with tempfile.TemporaryDirectory() as tmp:
        _, rm, path = _setup(Path(tmp))
        for param in rm.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.bfloat16)
        before = {n: (p.requires_grad, p.dtype) for n, p in rm.named_parameters()}
        score = {n: p.detach().clone() for n, p in rm.named_parameters() if "score" in n}
        loaded = init_lora_from_adapter(rm, path)
        assert before == {n: (p.requires_grad, p.dtype) for n, p in rm.named_parameters()}
        assert score and all(torch.equal(v, dict(rm.named_parameters())[n]) for n, v in score.items())
        assert loaded == CONFIG.num_hidden_layers * len(TARGETS) * 2


def test_raises_when_rank_or_alpha_differs():
    for r, alpha in ((8, 2), (4, 4)):
        with tempfile.TemporaryDirectory() as tmp:
            _, rm, path = _setup(Path(tmp), sft_r=r, sft_alpha=alpha)
            _raises("LoRA 설정", init_lora_from_adapter, rm, path)


def test_raises_when_adapter_is_missing_tensors():
    with tempfile.TemporaryDirectory() as tmp:
        _, rm, path = _setup(Path(tmp))
        file = path / "adapter_model.safetensors"
        tensors = load_file(file)
        save_file({k: v.clone() for k, v in list(tensors.items())[1:]}, file)
        _raises("텐서 구성", init_lora_from_adapter, rm, path)


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print(f"PASS {name}")
