import pytest
import torch

from zero1b import ModelConfig, ZEROTransformer


@pytest.fixture
def config():
    return ModelConfig(
        vocab_size=32,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
    )


def test_forward_shapes_and_loss(config):
    model = ZEROTransformer(config)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_attention_is_causal(config):
    torch.manual_seed(3)
    model = ZEROTransformer(config).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    changed_future = torch.tensor([[1, 2, 3, 9]])
    first_logits, _ = model(first)
    changed_logits, _ = model(changed_future)
    torch.testing.assert_close(first_logits[:, :3], changed_logits[:, :3])


def test_embeddings_are_tied_when_configured(config):
    model = ZEROTransformer(config)
    assert model.lm_head.weight is model.token_embedding.weight


def test_count_matches_allocated_model(config):
    model = ZEROTransformer(config)
    actual = sum(parameter.numel() for parameter in model.parameters())
    assert config.parameter_count() == actual


def test_nepali_design_config_is_about_one_billion_parameters():
    target = ModelConfig(
        vocab_size=16000,
        block_size=2048,
        n_layer=25,
        n_head=28,
        n_embd=1792,
        n_ffn=7552,
        dropout=0.0,
    )
    assert target.parameter_count() == 1_030_723_200


def test_invalid_head_dimensions_are_rejected():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(vocab_size=32, block_size=8, n_layer=1, n_head=3, n_embd=32)


def test_context_limit_is_enforced(config):
    model = ZEROTransformer(config)
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(torch.zeros((1, 17), dtype=torch.long))
