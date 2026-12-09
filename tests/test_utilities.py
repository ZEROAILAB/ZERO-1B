import pytest

from zero1b.evaluation.metrics import bits_per_byte
from zero1b.tokenizer.metrics import bytes_per_token, fertility
from zero1b.training.schedule import cosine_with_warmup


def test_schedule_warmup_and_end():
    assert cosine_with_warmup(
        0, peak_lr=1.0, min_lr=0.1, warmup_steps=2, total_steps=10
    ) == 0.5
    assert cosine_with_warmup(
        10, peak_lr=1.0, min_lr=0.1, warmup_steps=2, total_steps=10
    ) == 0.1


def test_schedule_rejects_invalid_values():
    with pytest.raises(ValueError):
        cosine_with_warmup(
            0, peak_lr=1.0, min_lr=2.0, warmup_steps=2, total_steps=10
        )


def test_tokenizer_diagnostics():
    ids = [1, 2, 3]
    assert fertility(ids, "नेपाल") > 0
    assert bytes_per_token(ids, "नेपाल") > 0


def test_bits_per_byte():
    assert bits_per_byte(10.0, 10) > 0
    with pytest.raises(ValueError):
        bits_per_byte(10.0, 0)
