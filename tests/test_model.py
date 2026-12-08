import pytest
import torch

from zero1b.config import ModelConfig
from zero1b.model import ZERO1B, count_parameters, count_parameters_from_config


def tiny_config():
    return ModelConfig(
        vocab_size=128, context_length=32, hidden_size=32,
        num_layers=2, num_attention_heads=4, intermediate_size=64,
    )


def test_forward_backward_and_shape():
    model = ZERO1B(tiny_config())
    tokens = torch.randint(0, 128, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 128)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()


def test_generation_adds_tokens():
    model = ZERO1B(tiny_config())
    tokens = torch.randint(0, 128, (1, 5))
    assert model.generate(tokens, max_new_tokens=2).shape == (1, 7)


def test_context_limit():
    model = ZERO1B(tiny_config())
    with pytest.raises(ValueError, match="context_length"):
        model(torch.randint(0, 128, (1, 33)))


def test_tied_embedding_weights():
    model = ZERO1B(tiny_config())
    assert model.lm_head.weight is model.token_embedding.weight
    assert count_parameters(model) == count_parameters(model, trainable_only=True)
    assert count_parameters_from_config(tiny_config()) == count_parameters(model)


def test_parameter_estimator_does_not_need_model_allocation():
    config = ModelConfig(
        vocab_size=16000, context_length=2048, hidden_size=2048,
        num_layers=20, num_attention_heads=16, intermediate_size=8192,
    )
    assert count_parameters_from_config(config) == 1_043_763_200


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"vocab_size": 32, "surprise": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        ModelConfig.from_json(path)
