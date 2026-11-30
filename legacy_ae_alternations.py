#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Legacy AE + ClusterNet alternating pipeline (not the paper entry point).
"""
import os
import sys
import time
import torch
import argparse
import pytorch_lightning as pl
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend

from pytorch_lightning.loggers.base import DummyLogger
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.metrics import adjusted_rand_score as ARI
from src.AE_ClusterPipeline import AE_ClusterPipeline
from src.datasets import MNIST, REUTERS, CustomDataset, STL10, FashionMNIST, HAR
from src.clustering_models.clusternet_modules.clusternetasmodel import ClusterNetModel
from src.utils import cluster_acc, check_args
from src.runtime_io import trainer_gpu_ids, trusted_load
from DeepDP_TGMM import parse_bool
from src.clustering_models.clusternet_modules.utils.plotting_utils import PlotUtils


def parse_args():
    parser = argparse.ArgumentParser()

    # Dataset parameters
    parser.add_argument("--dir", default="/path/to/dataset/", help="dataset directory")
    parser.add_argument("--dataset", default="custom")

    # Training parameters
    parser.add_argument("--lr", type=float, default=0.002, help="learning rate")
    parser.add_argument("--wd", type=float, default=5e-4, help="weight decay")
    parser.add_argument("--batch-size", type=int, default=128, help="input batch size")
    parser.add_argument("--epoch", type=int, default=100, help="number of epochs to train")
    parser.add_argument("--pretrain_epochs", type=int, default=0, help="number of pre-train epochs")
    parser.add_argument("--pretrain", action="store_true", help="whether to use pre-training")
    parser.add_argument("--pretrain_path", type=str, default="./saved_models/ae_weights/mnist_e2e", help="pretrained weights path")
    parser.add_argument("--use_labels_for_eval", action="store_true", help="whether to use labels for evaluation")

    # Logging performance to file
    parser.add_argument(
        "--log_perf_file",
        type=str,
        default=None,
        help="If specified, append the final evaluation (ACC,NMI,ARI,K) to this text file"
    )

    # Model parameters
    parser = AE_ClusterPipeline.add_model_specific_args(parser)
    parser = ClusterNetModel.add_model_specific_args(parser)

    # Utility parameters
    parser.add_argument("--n-jobs", type=int, default=1, help="parallel jobs")
    parser.add_argument("--device", type=str, default="cuda", help="computation device")
    parser.add_argument("--log-interval", type=int, default=400, help="batches between logs")
    parser.add_argument("--test-run", action="store_true", help="short test run")
    parser.add_argument("--debug", type=int, default=None, help="debug flag")
    parser.add_argument("--tag", type=str, default="Replicate git results", help="experiment tag")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--features_dim", type=int, default=128, help="embedded feature dim")
    parser.add_argument("--max_epochs", type=int, default=300, help="AE epochs")
    parser.add_argument("--number_of_ae_alternations", type=int, default=3, help="number of alternations")
    parser.add_argument("--save_checkpoints", type=parse_bool, default=False)
    parser.add_argument("--exp_name", type=str, default="default_exp")
    parser.add_argument("--offline", action="store_true", help="offline (no Neptune)")
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=10)

    return parser.parse_args()


def load_pretrained(args, model):
    if args.pretrain_path and args.pretrain_path != "None":
        state = trusted_load(args.pretrain_path)
        new_state = {}
        for key in state:
            if key.startswith("autoencoder"):
                new_state["feature_extractor." + key] = state[key]
            else:
                new_state[key] = state[key]
        model.load_state_dict(new_state)


def train_clusternet_with_alternations():
    args = parse_args()
    gpu_ids = trainer_gpu_ids(args.gpus)
    args.n_clusters = args.init_k
    if args.seed is not None:
        pl.utilities.seed.seed_everything(args.seed)

    # Load data
    if args.dataset == "mnist":
        data = MNIST(args)
    elif args.dataset == "reuters10k":
        data = REUTERS(args, how_many=10000)
    elif args.dataset == "stl-10":
        data = STL10(args)
    elif args.dataset == "fashionmnist":
        data = FashionMNIST(args)
    elif args.dataset == "har":
        data = HAR(args)
    else:
        data = CustomDataset(args)

    train_loader, val_loader = data.get_loaders()
    args.data_dim = data.data_dim
    check_args(args, args.latent_dim)

    # Optional legacy remote logging; offline by default.
    logger = DummyLogger()
    if not args.offline and os.environ.get("NEPTUNE_API_TOKEN") and os.environ.get("NEPTUNE_PROJECT"):
        from pytorch_lightning.loggers.neptune import NeptuneLogger
        logger = NeptuneLogger(api_key=os.environ["NEPTUNE_API_TOKEN"], project_name=os.environ["NEPTUNE_PROJECT"], experiment_name=args.tag, params=vars(args), tags=["Legacy AE alternations", args.tag])

    # Model setup
    if args.dataset == 'mnist':
        model = AE_ClusterPipeline(args=args, logger=logger, input_dim=data.data_dim,
                                   data_to_emb=data.get_train_data().data,
                                   labels=data.get_train_data().targets)
    # ... other dataset cases ...
    else:
        model = AE_ClusterPipeline(args=args, logger=logger, input_dim=data.data_dim,
                                   data_to_emb=data.get_train_data().tensors[0].numpy(),
                                   labels=data.get_train_data().tensors[1])

    if not args.pretrain:
        load_pretrained(args, model)

    max_epochs = args.pretrain_epochs + args.epoch * args.number_of_ae_alternations + 1
    print(f"MAX_EPOCHS: {max_epochs}, GPUs: {args.gpus}")

    trainer = pl.Trainer(
        logger=logger, max_epochs=max_epochs, gpus=gpu_ids,
        num_sanity_val_steps=0, checkpoint_callback=False)
    trainer.fit(model, train_loader, val_loader)

    # Final evaluation on train and test
    device = f"cuda:{args.gpus}" if torch.cuda.is_available() and args.gpus is not None else "cpu"
    cluster_model = model.clustering.model.cluster_model.to(device)
    net_pred = []
    for i, dataset in enumerate([data.get_train_data(), data.get_test_data()]):
        x = dataset.data.to(device).float()
        pred = cluster_model(x).argmax(dim=1).cpu().numpy()
        net_pred.append(pred)
        if args.use_labels_for_eval:
            true = dataset.targets if hasattr(dataset, 'targets') else dataset.labels
            acc = np.round(cluster_acc(true, pred), 5)
            nmi = np.round(NMI(pred, true), 5)
            ari = np.round(ARI(pred, true), 5)
            split = "Train" if i==0 else "Validation"
            print(f"{split} evaluation: ACC={acc}, NMI={nmi}, ARI={ari}, K={len(np.unique(pred))}")

    # ------ Append to log_perf_file if requested ------
    if args.log_perf_file is not None and args.use_labels_for_eval:
        parent = os.path.dirname(os.path.abspath(args.log_perf_file))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        with open(args.log_perf_file, 'a') as f:
            f.write(f"ACC:{acc:.5f}, NMI:{nmi:.5f}, ARI:{ari:.5f}, K:{len(np.unique(pred))}\n")
        print(f"Appended final metrics to `{args.log_perf_file}`.")

    model.cpu()
    cluster_model.cpu()
    return net_pred


if __name__ == "__main__":
    train_clusternet_with_alternations()
