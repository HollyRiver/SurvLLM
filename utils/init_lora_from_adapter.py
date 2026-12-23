"""학습할 PeftModel의 LoRA 초기값을 기존 어댑터(예: SFT 어댑터)의 가중치로 교체한다.

QLoRA 어댑터를 nf4 base에 병합하면 delta가 유실되므로(CLAUDE.md 참고), 병합 대신 같은 구조의 LoRA에
가중치를 그대로 복사한다. base model, 양자화, 학습 파라미터 수는 랜덤 초기화로 시작할 때와 같다.
"""
from __future__ import annotations

from pathlib import Path

from peft import PeftConfig, PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from peft.utils import load_peft_weights

ADAPTER = "default"
MATCHED_FIELDS = ("r", "lora_alpha", "use_rslora", "use_dora")


def _lora_only(state_dict: dict) -> dict:
    return {key: value for key, value in state_dict.items() if "lora_" in key}


def _check_config(model: PeftModel, adapter_path: str) -> None:
    source, target = PeftConfig.from_pretrained(adapter_path), model.peft_config[ADAPTER]
    diff = {f: (getattr(source, f), getattr(target, f)) for f in MATCHED_FIELDS if getattr(source, f) != getattr(target, f)}
    if diff:
        raise ValueError(f"LoRA 설정이 초기값 어댑터와 다릅니다 (어댑터, 학습 설정): {diff}")


def init_lora_from_adapter(model: PeftModel, adapter_path: str | Path) -> int:
    """adapter_path의 LoRA 가중치를 model에 복사하고, 복사한 텐서 수를 반환한다. score head는 건드리지 않는다."""
    adapter_path = str(adapter_path)
    _check_config(model, adapter_path)

    source = _lora_only(load_peft_weights(adapter_path, device="cpu"))
    current = get_peft_model_state_dict(model, adapter_name=ADAPTER)
    target = _lora_only(current)
    if {k: v.shape for k, v in source.items()} != {k: v.shape for k, v in target.items()}:
        raise ValueError(f"텐서 구성이 다릅니다. 이름이 다른 텐서: {sorted(source.keys() ^ target.keys())[:5]}")

    ## PEFT가 modules_to_save(score)도 요구하므로 현재 값을 그대로 함께 전달
    set_peft_model_state_dict(model, {**current, **source}, adapter_name=ADAPTER)
    return len(source)
