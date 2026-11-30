"""Inference from a trusted Lightning checkpoint of the fixed-embedding model.
Run as a module from the repository root: python -m scripts.predict_from_checkpoint --help
"""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from src.runtime_io import trusted_load
from src.clustering_models.clusternet_modules.models.Classifiers import MLP_Classifier


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True, help="Preprocessed [N,D] tensor, same input preprocessing as training")
    p.add_argument("--output", required=True, help="Output .pt vector of predicted cluster IDs")
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    cp = trusted_load(args.checkpoint)
    params = cp["hyper_parameters"]
    if isinstance(params, argparse.Namespace):
        params = vars(params)
    hp = argparse.Namespace(**params)
    hp.gpus = None
    state = {k[len("cluster_net."):]: v for k, v in cp["state_dict"].items() if k.startswith("cluster_net.")}
    if not state:
        raise ValueError("Checkpoint does not contain the fixed-embedding cluster_net state")
    k = state["class_fc2.weight"].shape[0]
    d = state["class_fc1.weight"].shape[1]
    model = MLP_Classifier(hp, codes_dim=d, k=k)
    model.load_state_dict(state, strict=True)
    model.eval()
    x = torch.as_tensor(trusted_load(args.data)).float()
    if x.ndim != 2 or len(x) == 0 or x.shape[1] != d or not torch.isfinite(x).all():
        raise ValueError(f"Expected nonempty finite [N,{d}] data")
    if args.batch_size <= 0:
        p.error("--batch-size must be positive")
    with torch.no_grad():
        labels = torch.cat([model(F.normalize(batch, p=2, dim=-1)).argmax(dim=1) for batch in x.split(args.batch_size)])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(labels, path)
    print(f"Saved {len(labels)} assignments; {labels.unique().numel()} occupied clusters")

if __name__ == "__main__":
    main()
