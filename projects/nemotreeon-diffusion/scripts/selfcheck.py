"""CPU functional invariants of the unchanged tree builder and normalizer."""

import math
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))


def main():
    assert "HOME" not in os.environ
    import numpy as np
    import torch
    from singleton_compressed_v1 import conditional_tree, corrected_edges

    tokens = ["A", "B", "C", "D", "E", "F", "r"]
    ids = np.array([[0, 1], [2, 3], [4, 5]])
    q = np.array([[0.6, 0.4], [0.7, 0.3], [0.8, 0.2]])
    edges = np.log(np.repeat(q[:, None, :], 2, axis=1))
    edges[1, 1] = np.log([0.05, 0.95])
    tree = conditional_tree(6, ids, edges, 7)
    paths = [tuple(tokens[tree["tokens"][n]] for n in a[1:]) for a in tree["ancestor"]]
    assert paths == [(), ("A",), ("A", "C"), ("B",), ("B", "D"), ("A", "C", "E"), ("B", "D", "E")]
    assert tree["ancestor"][6] == [0, 3, 4, 6]
    logq = torch.tensor([[0.3, 0.2]]).log()
    delta = torch.tensor([[[0.0, 0.0], [math.log(2), math.log(0.5)]]])
    gate = torch.tensor([[False, True]])
    out = corrected_edges(logq, delta, gate, 1.0, 4.0).exp()
    assert torch.allclose(out[0, 0], logq.exp()[0])
    expected = torch.tensor([0.6 / 1.2, 0.1 / 1.2])
    assert torch.allclose(out[0, 1], expected, atol=1e-6)
    assert abs(float(out[0, 1].sum()) + 0.5 / 1.2 - 1) < 1e-6
    bank = torch.load(ROOT / "banks/ar_singletons_compressed_v1/rank128.pt", map_location="cpu", weights_only=True)
    z = torch.load(ROOT / "banks/ar_normalizers_v1/normalizers.pt", map_location="cpu", weights_only=True)
    assert bank["left"].shape == bank["right"].shape == (131072, 128)
    assert z["log_normalizers"].shape == (131072,)
    assert bank["left"].dtype == bank["right"].dtype == torch.float16
    assert z["log_normalizers"].dtype == torch.float32
    print(
        "PASS: tree insertion, ancestor isolation, outside-mass normalization, zero gate, frozen bank shapes/dtypes. No GPU/model loaded."
    )


if __name__ == "__main__":
    main()
