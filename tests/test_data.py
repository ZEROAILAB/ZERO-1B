import numpy as np
import pytest
import torch

from zero1b.data import load_token_data, sample_batch


def test_load_token_data_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="at least 2 uint16 tokens"):
        load_token_data(path)


def test_sample_batch_shapes_and_shift():
    tokens = np.arange(100, dtype=np.uint16)
    x, y = sample_batch(tokens, 3, 8, torch.device("cpu"))
    assert x.shape == y.shape == (3, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_sample_batch_rejects_short_stream():
    with pytest.raises(ValueError, match="Need at least"):
        sample_batch(np.arange(4, dtype=np.uint16), 2, 4, torch.device("cpu"))
