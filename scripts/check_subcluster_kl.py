import ast
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F

REL = "src/clustering_models/clusternet_modules/utils/training_utils.py"

def regression(root, device):
    tree = ast.parse((Path(root)/REL).read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "training_utils")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("batched_Log_mapping", "subcluster_loss_function_new")]
    assert len(methods) == 2
    # Use the actual methods, independently of the rest of the trainer.
    namespace = {"torch": torch, "F": F}
    for method in methods:
        exec(compile(ast.Module(body=[method], type_ignores=[]), REL, "exec"), namespace)
    class Harness:
        hparams = SimpleNamespace(subcluster_loss="KL_GMM_2")
        batched_Log_mapping = namespace["batched_Log_mapping"]
        subcluster_loss_function_new = namespace["subcluster_loss_function_new"]
    obj = Harness()
    obj.device = device
    torch.manual_seed(0)
    n, d, k, m = 12, 128, 3, 6
    codes = F.normalize(torch.randn(n, d, device=device), dim=-1)
    logits = F.one_hot(torch.arange(n, device=device) % k, k).float()
    mus = F.normalize(torch.randn(m, d, device=device), dim=-1)
    # Match the historical isotropic NIW prior: float64 covariances.
    covs = torch.eye(d, dtype=torch.float64, device=device).repeat(m, 1, 1)*0.3
    pis = torch.full((m,), 1.0/m, device=device)
    weights = torch.randn(n, m, device=device, dtype=torch.float32, requires_grad=True)
    responses = weights.reshape(n, k, 2).softmax(-1).reshape(n, m)
    original_kl = F.kl_div
    seen = []
    def checked_kl(inp, target, *args, **kwargs):
        assert inp.dtype == target.dtype, (inp.dtype, target.dtype)
        seen.append(str(inp.dtype))
        return original_kl(inp, target, *args, **kwargs)
    try:
        F.kl_div = checked_kl
        loss = obj.subcluster_loss_function_new(codes, logits, responses, k, [2]*k, mus, covs, pis)
        assert len(seen) == k and all(x == 'torch.float64' for x in seen), seen
        assert torch.isfinite(loss)
        loss.backward()
        assert weights.grad is not None and weights.grad.dtype == torch.float32
        assert torch.isfinite(weights.grad).all() and weights.grad.abs().sum() > 0
    finally:
        F.kl_div = original_kl
    print(f"SUBCLUSTER_KL_BACKWARD_OK device={device} loss={loss.item():.8f} operands={seen}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    regression(args.root, 'cpu')
    if args.cuda:
        assert torch.cuda.is_available(), 'CUDA indisponible'
        regression(args.root, 'cuda:0')
