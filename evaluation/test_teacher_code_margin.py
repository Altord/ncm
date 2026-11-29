"""Check margin objective pushes an encoder vector toward the teacher code."""
import torch
from training.train_searched_code_encoder import teacher_code_margin


class TinyVQ:
    levels = [1]

    def __init__(self):
        self.embeddings = [torch.nn.Embedding.from_pretrained(torch.tensor([[0.0], [2.0]]))]

    def _distances(self, x, weights):
        return (x[:, None, :] - weights[None, :, :]).square().sum(-1)

    def _apply_quant_resi(self, x, _):
        return x


def main():
    x = torch.tensor([[[0.2]]], requires_grad=True)
    loss = teacher_code_margin(TinyVQ(), x, torch.tensor([[1]]), {0})
    loss.backward()
    assert loss.item() > 0 and x.grad.item() < 0
    y = torch.tensor([[[1.8]]], requires_grad=True)
    correct = teacher_code_margin(TinyVQ(), y, torch.tensor([[1]]), {0})
    assert correct.item() == 0
    print('Teacher code margin gradient checks passed.')


if __name__ == '__main__':
    main()
