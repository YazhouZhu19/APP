"""Run one synthetic episode on CPU, without training data or checkpoints."""

import torch

from models.cdfs import FewShotSeg


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    model = FewShotSeg({}, pretrained_weights=None).cpu().eval()
    support = torch.randn(1, 3, 64, 64)
    query = torch.randn_like(support)
    mask = torch.zeros(1, 64, 64)
    mask[:, 16:48, 16:48] = 1

    prediction, *losses = model([[support]], [[mask]], [query], None, None, train=False)
    assert len(losses) == 6
    assert prediction.shape == (1, 2, 64, 64)
    assert torch.isfinite(prediction).all()
    assert ((0 <= prediction) & (prediction <= 1)).all()
    torch.testing.assert_close(prediction.sum(dim=1), torch.ones_like(mask))
    print(f"CPU inference passed. Output shape {tuple(prediction.shape)}")


if __name__ == "__main__":
    main()
