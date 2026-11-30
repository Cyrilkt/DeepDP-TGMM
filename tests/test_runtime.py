import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src.datasets import CustomDataset, transform_embeddings
from src.utils import cluster_acc, check_args
from src.runtime_io import debug_save, trainer_gpu_ids, trusted_load
from src.clustering_models.clusternet_modules.models.Classifiers import MLP_Classifier


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.args = Namespace(dir=str(self.root), batch_size=2, num_workers=0, use_labels_for_eval=True, transform_input_data="None")
        self.x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        self.y = torch.tensor([0, 1, 1])
        torch.save(self.x, self.root / "train_data.pt")
        torch.save(self.y, self.root / "train_labels.pt")

    def tearDown(self):
        self.tmp.cleanup()

    def test_train_only(self):
        ds = CustomDataset(self.args)
        train, test = ds.get_loaders()
        self.assertIsNone(test)
        self.assertTrue(torch.equal(train.dataset.data, self.x))
        self.assertTrue(torch.equal(train.dataset.targets, self.y))
        self.assertEqual(ds.data_dim, 2)

    def test_numpy_and_pth_precedence(self):
        torch.save(self.x.numpy().astype(np.float64), self.root / "train_data.pth")
        torch.save(self.y.numpy().reshape(-1, 1), self.root / "train_labels.pth")
        ds = CustomDataset(self.args).get_train_data()
        self.assertEqual(ds.data.dtype, torch.float32)
        self.assertTrue(torch.equal(ds.data, self.x))
        self.assertTrue(torch.equal(ds.targets, self.y))

    def test_missing_test_labels_fail_when_eval_enabled(self):
        torch.save(self.x, self.root / "test_data.pt")
        ds = CustomDataset(self.args)
        ds.get_train_data()
        with self.assertRaises(FileNotFoundError): ds.get_test_data()

    def test_unlabeled_test(self):
        self.args.use_labels_for_eval = False
        (self.root / "train_labels.pt").unlink()
        torch.save(self.x, self.root / "test_data.pt")
        ds = CustomDataset(self.args)
        train, test = ds.get_loaders()
        self.assertEqual(len(test.dataset), 3)
        self.assertTrue(torch.equal(train.dataset.targets, torch.zeros(3, dtype=torch.long)))

    def test_dimension_mismatch(self):
        torch.save(torch.ones(3, 4), self.root / "test_data.pt")
        ds = CustomDataset(self.args)
        ds.get_train_data()
        with self.assertRaises(ValueError): ds.get_test_data()

    def test_standard_l2(self):
        x = transform_embeddings("standard_l2", self.x)
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue(torch.allclose(x.norm(dim=1), torch.tensor([1., 0., 1.])))

    def test_hungarian(self):
        self.assertEqual(cluster_acc(np.array([0, 0, 1, 1]), np.array([2, 2, 0, 0])), 1.)
        self.assertEqual(cluster_acc(np.array([0, 0, 1, 1]), np.array([0, 1, 2, 2])), .75)
        a = Namespace(NIW_prior_nu=None, use_labels_for_eval=False, evaluate_every_n_epochs=5)
        check_args(a, 8)
        self.assertEqual(a.NIW_prior_nu, 10)
        self.assertEqual(a.evaluate_every_n_epochs, 0)

    def test_debug_opt_in(self):
        with patch.dict(os.environ, {"DEEPDP_OUTPUT_DIR": str(self.root / "outputs")}, clear=True):
            debug_save(self.x, "sample.pt")
            self.assertFalse((self.root / "outputs/debug/sample.pt").exists())
            debug_save(self.x, "sample.pt", enabled=True)
            self.assertTrue(torch.equal(trusted_load(self.root / "outputs/debug/sample.pt"), self.x))
        self.assertIsNone(trainer_gpu_ids(None))

    def test_inference_readout(self):
        hp = Namespace(clusternet_hidden_layer_list=[4], softmax_norm=1., gpus=None)
        model = MLP_Classifier(hp, codes_dim=2, k=2)
        model.eval()
        cp = {"hyper_parameters": vars(hp), "state_dict": {"cluster_net." + k: v for k, v in model.state_dict().items()}}
        torch.save(cp, self.root / "fixture.ckpt")
        subprocess.run([sys.executable, "-m", "scripts.predict_from_checkpoint", "--checkpoint", str(self.root / "fixture.ckpt"), "--data", str(self.root / "train_data.pt"), "--output", str(self.root / "pred.pt")], check=True)
        with torch.no_grad(): expected = model(torch.nn.functional.normalize(self.x, dim=1)).argmax(1)
        self.assertTrue(torch.equal(trusted_load(self.root / "pred.pt"), expected))


if __name__ == "__main__": unittest.main()
