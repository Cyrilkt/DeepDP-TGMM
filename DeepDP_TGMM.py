"""Entry point for DeepDP-TGMM on precomputed embeddings."""

import argparse
from argparse import ArgumentParser
import os
from pytorch_lightning.loggers.base import DummyLogger
import pytorch_lightning as pl
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.metrics import adjusted_rand_score as ARI
import numpy as np
import torch

from src.datasets import CustomDataset, GMM_dataset
from src.clustering_models.clusternet_modules.clusternetasmodel import ClusterNetModel
from src.utils import check_args, cluster_acc
from src.runtime_io import trainer_gpu_ids


def parse_bool(value):
    """Parse explicit true/false CLI values (argparse type=bool does not)."""
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value (true or false)")


def parse_minimal_args(parser):
    parser.add_argument("--split_merge_mode",
            type=str,
            default="both",
            choices=["both", "split_only", "merge_only"],
            help=(
                "How to use split/merge during clustering: "
                "'both' = alternate split and merge (default), "
                "'split_only' = replace merge phases by split phases, "
                "'merge_only' = replace split phases by merge phases."
            ),
        )
    parser.add_argument(
        "--covariance",
        type=str,
        default="full",
        choices=["iso", "diag", "full"],
        help="choose a covariance constraint during EM inferrence , default is full ",
    )
    parser.add_argument(
            "--nosplit",
            action="store_true",
            default=False,
        )
    parser.add_argument(
        "--nomerge",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--nofsub",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--log_perf_cyril",
        type=str,
        default="None",
        help="Path to save the best clustering accuracy, NMI, and ARI for each run"
    )
    parser.add_argument(
        "--log_perf_file",
        type=str,
        default=None,
        help="If specified, append the last evaluation (ACC,NMI,ARI) to this text file (one line per run)"
    )
    parser.add_argument(
        "--log_perf_per_epoch",
        type=str,
        default=None,
        help="If specified, append the  evaluation (ACC,NMI,ARI , K) each epoch to this text file (be careful it overwrites  path and file name if already exist"
    )
    # Dataset parameters
    parser.add_argument("--dir", default="./pretrained_embeddings/umap_embedded_datasets/", help="dataset directory")
    parser.add_argument("--dataset", default="custom")
    # Training parameters
    parser.add_argument(
        "--lr", type=float, default=0.002, help="learning rate (default: 1e-4)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="input batch size for training"
    )
    parser.add_argument("--num-workers", type=int, default=10, help="train DataLoader workers; use 0 or 2 on Colab")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=1, help="number of jobs to run in parallel"
    )
    parser.add_argument(
        "--debug", type=int, default=None, help="save_data_to_debug"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="device for computation (default: cpu)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run training without Neptune Logger"
    )
    parser.add_argument(
        "--tag", type=str, default="MNIST_UMAPED",
    )
    parser.add_argument(
        "--max_epochs", type=int, default=500,
    )
    parser.add_argument(
        "--limit_train_batches", type=float, default=1., help="used for debugging"
    )
    parser.add_argument(
        "--limit_val_batches", type=float, default=1., help="used for debugging"
    )
    parser.add_argument(
        "--save_checkpoints", type=parse_bool, default=False
    )
    parser.add_argument(
        "--exp_name", type=str, default="default_exp"
    )
    parser.add_argument(
        "--use_labels_for_eval",
        action="store_true",
        help="whether to use labels for evaluation"
    )
    return parser


def run_on_embeddings_hyperparams(parent_parser):
    parser = ArgumentParser(parents=[parent_parser], add_help=False)
    parser.add_argument(
        "--init_k", default=1, type=int, help="number of initial clusters"
    )
    parser.add_argument(
        "--clusternet_hidden",
        type=int,
        default=50,
        help="The dimensions of the hidden dim of the clusternet. Defaults to 50.",
    )
    parser.add_argument(
        "--clusternet_hidden_layer_list",
        type=int,
        nargs="+",
        default=[50],
        help="The hidden layers in the clusternet. Defaults to [50, 50].",
    )
    parser.add_argument(
        "--transform_input_data",
        type=str,
        default="None",
        choices=["normalize", "min_max", "standard", "None", "standard_l2"],
        help="Use normalization for embedded data",
    )
    parser.add_argument(
        "--cluster_loss_weight",
        type=float,
        default=1,
    )
    parser.add_argument(
        "--init_cluster_net_weights",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--when_to_compute_mu",
        type=str,
        choices=["once", "every_epoch", "every_5_epochs"],
        default="every_epoch",
    )
    parser.add_argument(
        "--how_to_compute_mu",
        type=str,
        choices=["kmeans", "soft_assign"],
        default="soft_assign",
    )
    parser.add_argument(
        "--how_to_init_mu",
        type=str,
        choices=["kmeans", "soft_assign", "kmeans_1d","umap"],
        default="umap",
    )
    parser.add_argument(
        "--how_to_init_mu_sub",
        type=str,
        choices=["kmeans", "soft_assign", "kmeans_1d","umap"],
        default="umap",
    )
    parser.add_argument(
        "--log_emb_every",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--log_emb",
        type=str,
        default="never",
        choices=["every_n_epochs", "only_sampled", "never"]
    )
    parser.add_argument(
        "--train_cluster_net",
        type=int,
        default=300,
        help="Number of epochs to pretrain the cluster net",
    )
    parser.add_argument(
        "--cluster_lr",
        type=float,
        default=0.0005,
    )
    parser.add_argument(
        "--subcluster_lr",
        type=float,
        default=0.005,
    )
    parser.add_argument(
        "--lr_scheduler", type=str, default="StepLR", choices=["StepLR", "None", "ReduceOnP"]
    )
    parser.add_argument(
        "--start_sub_clustering",
        type=int,
        default=45,
    )
    parser.add_argument(
        "--subcluster_loss_weight",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--start_splitting",
        type=int,
        default=55,
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--softmax_norm",
        type=float,
        default=1,
    )
    parser.add_argument(
        "--subcluster_softmax_norm",
        type=float,
        default=1,
    )
    parser.add_argument(
        "--split_prob",
        type=float,
        default=None,
        help="Split with this probability even if split rule is not met. If None, use min(1,H).",
    )
    parser.add_argument(
        "--merge_prob",
        type=float,
        default=None,
        help="Merge with this probability even if merge rule is not met. If None, use min(1,H).",
    )
    parser.add_argument(
        "--init_new_weights",
        type=str,
        default="same",
        choices=["same", "random", "subclusters"],
        help="How to create new weights after split: 'same', 'random', or 'subclusters'.",
    )
    parser.add_argument(
        "--start_merging",
        type=int,
        default=55,
        help="Epoch at which to start considering merge proposals",
    )
    parser.add_argument(
        "--merge_init_weights_sub",
        type=str,
        default="highest_ll",
        help="How to initialize subcluster weights of merged clusters. Defaults to 'highest_ll'.",
    )
    parser.add_argument(
        "--split_init_weights_sub",
        type=str,
        default="random",
        choices=["same_w_noise", "same", "random"],
        help="How to initialize subcluster weights after splitting. Defaults to 'random'.",
    )
    parser.add_argument(
        "--split_every_n_epochs",
        type=int,
        default=10,
        help="If set to N, split proposals are considered every N epochs",
    )
    parser.add_argument(
        "--split_merge_every_n_epochs",
        type=int,
        default=30,
        help="If set to N, split‐merge proposals are considered every N epochs",
    )
    parser.add_argument(
        "--merge_every_n_epochs",
        type=int,
        default=10,
        help="If set to N, merge proposals are considered every N epochs",
    )
    parser.add_argument(
        "--raise_merge_proposals",
        type=str,
        default="brute_force_NN",
        help="Method to raise merge proposals (e.g. 'brute_force_NN')",
    )
    parser.add_argument(
        "--cov_const",
        type=float,
        default=0.005,
        help="Covariance constant for GMM (used in Hastings ratio): torch.eye * cov_const",
    )
    parser.add_argument(
        "--freeze_mus_submus_after_splitmerge",
        type=int,
        default=5,
        help="Epochs to freeze (sub)mus after a split/merge step",
    )
    parser.add_argument(
        "--freeze_mus_after_init",
        type=int,
        default=5,
        help="Epochs to freeze (sub)mus after initial clustering",
    )
    parser.add_argument(
        "--use_priors",
        type=int,
        default=1,
        help="Whether to use priors when computing parameters",
    )
    parser.add_argument("--prior", type=str, default="NIW", choices=["NIW", "NIG"])
    parser.add_argument(
        "--pi_prior", type=str, default="uniform", choices=["uniform", None]
    )
    parser.add_argument(
        "--prior_dir_counts",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--prior_kappa",
        type=float,
        default=0.0001,
    )
    parser.add_argument(
        "--NIW_prior_nu",
        type=float,
        default=None,
        help="Must be at least codes_dim + 1",
    )
    parser.add_argument(
        "--prior_mu_0",
        type=str,
        default="data_mean",
    )
    parser.add_argument(
        "--prior_sigma_choice",
        type=str,
        default="isotropic",
        choices=["isotropic","iso_005", "iso_001", "iso_0001", "data_std"],
    )
    parser.add_argument(
        "--prior_sigma_scale",
        type=float,
        default=".005",
    )
    parser.add_argument(
        "--prior_sigma_scale_step",
        type=float,
        default=1.,
        help="Increment to change sigma scale between alternations",
    )
    parser.add_argument(
        "--compute_params_every",
        type=int,
        default=1,
        help="Frequency (in epochs) to recompute clustering parameters (mus, sub, pis)",
    )
    parser.add_argument(
        "--start_computing_params",
        type=int,
        default=25,
        help="Epoch at which to start computing clustering parameters (mus, sub, pis)",
    )
    parser.add_argument(
        "--cluster_loss",
        type=str,
        default="KL_GMM_2",
        choices=["diag_NIG", "isotropic", "isotropic_2", "isotropic_3", "isotropic_4", "KL_GMM_2"],
        help="Which clustering loss to use",
    )
    parser.add_argument(
        "--subcluster_loss",
        type=str,
        default="KL_GMM_2",
        choices=["cosine","diag_NIG", "isotropic", "KL_GMM_2"],
        help="Which sub‐clustering loss to use",
    )
    parser.add_argument(
        "--ignore_subclusters",
        type=parse_bool,
        default=False,
    )
    parser.add_argument(
        "--log_metrics_at_train",
        type=parse_bool,
        default=True,
    )
    parser.add_argument(
        "--gpus",
        type=int, default=None, help="single visible GPU index (0 for Colab); omit for CPU"
    )
    parser.add_argument(
        "--evaluate_every_n_epochs",
        type=int,
        default=5,
        help="How often to evaluate the net during training"
    )
    parser.add_argument("--n_sub", default=2, type=int, help='number of subcluster candidates')
    parser.add_argument("--n_merge", default=2, type=int, help='number of merge candidates')
    return parser


def train_cluster_net(argv=None):
    parser = argparse.ArgumentParser(description="DeepDP-TGMM clustering of precomputed embeddings")
    parser = parse_minimal_args(parser)
    parser = run_on_embeddings_hyperparams(parser)
    args = parser.parse_args(argv)

    if args.debug is not None and args.debug <= 0:
        parser.error("--debug must be a positive epoch interval")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    gpu_ids = trainer_gpu_ids(args.gpus)

    # Preserve the historical schedule: train_cluster_net follows max_epochs.
    args.train_cluster_net = args.max_epochs

    # Instantiate the appropriate dataset object
    if args.dataset == "synthetic":
        if args.seed is not None:
            pl.utilities.seed.seed_everything(args.seed)
        dataset_obj = GMM_dataset(args)
    else:
        dataset_obj = CustomDataset(args)

    # Create DataLoaders
    train_loader, val_loader = dataset_obj.get_loaders()

    # The data loaders already load the embeddings and optional labels.
    # Avoid reloading raw tensors solely for unused debugging variables.
    check_args(args, dataset_obj.data_dim)

    # Offline is the default when Neptune credentials are not configured.
    # Import Neptune only when remote logging is explicitly configured.
    logger = DummyLogger()
    if not args.offline:
        api_token = os.environ.get("NEPTUNE_API_TOKEN")
        project = os.environ.get("NEPTUNE_PROJECT")
        if api_token and project:
            from pytorch_lightning.loggers.neptune import NeptuneLogger

            logger = NeptuneLogger(
                api_key=api_token,
                project_name=project,
                experiment_name=args.exp_name,
                params=vars(args),
                tags=["umap_embedded_dataset"],
            )
        else:
            print("Neptune credentials not configured; running without remote logging.")

    if args.seed is not None:
        pl.utilities.seed.seed_everything(args.seed)

    # Instantiate the ClusterNet model
    model = ClusterNetModel(hparams=args, input_dim=dataset_obj.data_dim, init_k=args.init_k)
    print("input_dim : ", dataset_obj.data_dim)

    # Configure PyTorch‐Lightning Trainer
    trainer = pl.Trainer(
        logger=logger,
        max_epochs=args.max_epochs,
        gpus=gpu_ids,
        num_sanity_val_steps=0,
        # Historical default: no checkpoint callback.
        checkpoint_callback=args.save_checkpoints,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
    )

    # Train
    trainer.fit(model, train_loader, val_loader)
    print("Finished training!")

    # ============================================
    # FINAL EVALUATION (TRAIN & TEST) + LOGGING
    # ============================================
    if args.use_labels_for_eval:
        # The original final readout is kept; disable training-mode layers for inference.
        model.eval()
        # -------- Evaluate on TRAIN split --------
        train_dataset = dataset_obj.get_train_data()
        train_data_tensor = train_dataset.data      # shape = [N_train, D]
        train_label_tensor = train_dataset.targets   # shape = [N_train]

        with torch.no_grad():
            train_logits = model(train_data_tensor)            # [N_train, K]
            train_pred_labels = train_logits.argmax(dim=1).cpu().numpy()

        true_train_labels = train_label_tensor.cpu().numpy()
        train_acc = cluster_acc(true_train_labels, train_pred_labels)
        train_nmi = NMI(true_train_labels, train_pred_labels)
        train_ari = ARI(true_train_labels, train_pred_labels)
        train_K = len(np.unique(train_pred_labels))

        print(f"=== TRAIN SPLIT EVALUATION ===")
        print(f"  ACC (train): {train_acc:.5f}")
        print(f"  NMI (train): {train_nmi:.5f}")
        print(f"  ARI (train): {train_ari:.5f}")
        print(f"  # Predicted Clusters (train): {train_K}\n")

        # -------- Evaluate on TEST split if available --------
        test_dataset = dataset_obj.get_test_data()
        # get_test_data() yields empty tensors if no test files exist
        if test_dataset.data.numel() > 0:
            test_data_tensor = test_dataset.data
            test_label_tensor = test_dataset.targets

            with torch.no_grad():
                test_logits = model(test_data_tensor)
                test_pred_labels = test_logits.argmax(dim=1).cpu().numpy()

            true_test_labels = test_label_tensor.cpu().numpy()
            test_acc = cluster_acc(true_test_labels, test_pred_labels)
            test_nmi = NMI(true_test_labels, test_pred_labels)
            test_ari = ARI(true_test_labels, test_pred_labels)
            test_K=len(np.unique(test_pred_labels))

            print(f"=== TEST SPLIT EVALUATION ===")
            print(f"  ACC (test):  {test_acc:.5f}")
            print(f"  NMI (test):  {test_nmi:.5f}")
            print(f"  ARI (test):  {test_ari:.5f}")
            print(f" Predicted Clusters (test_K): {test_K}\n")

            # Decide which metrics to log (test because available)
            final_acc = test_acc
            final_nmi = test_nmi
            final_ari = test_ari
            final_K = test_K

        else:
            print("No test labels/data found; skipping test-split evaluation.\n")
            # If test isn’t available, log the train metrics
            final_acc = train_acc
            final_nmi = train_nmi
            final_ari = train_ari
            final_K = train_K

        # -------- Append to the specified text file if requested --------
        if args.log_perf_file is not None:
            # Ensure parent directory exists
            parent_dir = os.path.dirname(os.path.abspath(args.log_perf_file))
            if parent_dir and not os.path.isdir(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)

            # Append one line with explicit labels
            with open(args.log_perf_file, 'a') as f:
                f.write(f"ACC:{final_acc:.5f}, NMI:{final_nmi:.5f}, ARI:{final_ari:.5f} , K:{final_K}\n")

            print(f"Appended final metrics to `{args.log_perf_file}`.")

    return


if __name__ == "__main__":
    train_cluster_net()
