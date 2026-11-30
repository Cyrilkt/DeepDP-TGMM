#
# Created on March 2022
#
# Copyright (c) 2022 Meitar Ronen
#

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pandas as pd
from src.runtime_io import trusted_load

def _safe_std(x, dim=0, eps=1e-8, keepdim=True):
    # unbiased=False (population std) avoids huge std with tiny batches
    return x.std(dim=dim, unbiased=False, keepdim=keepdim).clamp_min(eps)
    
def transform_embeddings(transform_type, data):
    if transform_type == "normalize":
        # Min-max scaling to [-1, 1]
        data_min = data.min(dim=0, keepdim=True)[0]  # Shape: (1, feature_dim)
        data_max = data.max(dim=0, keepdim=True)[0]  # Shape: (1, feature_dim)
        
        eps = 1e-8
        return 2 * (data - data_min) / (data_max - data_min + eps) - 1

    elif transform_type == "min_max":
        return torch.tensor(MinMaxScaler(feature_range=(0, 1)).fit_transform(data))

    elif transform_type == "standard":
        return torch.tensor(StandardScaler().fit_transform(data))

    elif transform_type == "standard_l2":  # standardize then L2-normalize each sample
        mean = data.mean(dim=0, keepdim=True)
        std  = _safe_std(data, dim=0, eps=1e-8, keepdim=True)
        z = (data - mean) / std
        l2 = z.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
        return z / l2

    elif transform_type == "None":
        return data  # No transformation

    else:
        raise NotImplementedError(f"Unknown transform_type: {transform_type}")



    

class MyDataset:
    @property
    def data_dim(self):
        """
        The dimension of the loaded data
        """
        return self._data_dim

    def __init__(self, args):
        self.args = args
        self.data_dir = args.dir

    def get_train_data(self):
        raise NotImplementedError()

    def get_test_data(self):
        raise NotImplementedError()

    def get_train_loader(self):
        train_loader = torch.utils.data.DataLoader(
            self.get_train_data(),
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=getattr(self.args, "num_workers", 10),
        )
        return train_loader

    def get_test_loader(self):
        test_data = self.get_test_data()
        if len(test_data) > 0:     
            return torch.utils.data.DataLoader(test_data, batch_size=self.args.batch_size, shuffle=False, num_workers=0) #num_workers=6 by default 
        else:
            return None

    def get_loaders(self):
        return self.get_train_loader(), self.get_test_loader()


class MNIST(MyDataset):
    def __init__(self, args):
        super().__init__(args)
        self.transformer = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        self._data_dim = 28 * 28

    def get_train_data(self):
        return datasets.MNIST(self.data_dir, train=True, download=True, transform=self.transformer)

    def get_test_data(self):
        return datasets.MNIST(self.data_dir, train=False, transform=self.transformer)
    
    def get_train_labels(self): #Ajout K.Cyril
        train_dataset = self.get_train_data()
        train_labels = [label for _, label in train_dataset]
        return train_labels

class FashionMNIST(MyDataset):
    def __init__(self, args):
        super().__init__(args)
        # Normalization values for FashionMNIST; adjust if necessary.
        """
        self.transformer = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])"""
        self.transformer = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
            transforms.Pad(2),  # pad the normalized 28x28 image to 32x32
        ])
        self._data_dim = 32 * 32

    def get_train_data(self):
        return datasets.FashionMNIST(self.data_dir, train=True, download=True, transform=self.transformer)

    def get_test_data(self):
        return datasets.FashionMNIST(self.data_dir, train=False, transform=self.transformer)
    
    def get_train_labels(self):  # Added K.Cyril
        train_dataset = self.get_train_data()
        train_labels = [label for _, label in train_dataset]
        return train_labels



class HAR(MyDataset):
    def __init__(self, args):
        super().__init__(args)
        # Define a transformer that converts numpy arrays to torch tensors.
        self.transformer = transforms.Compose([
            transforms.Lambda(lambda x: torch.tensor(x, dtype=torch.float32))
        ])
        # UCI HAR dataset has 561 features per sample.
        self._data_dim = 561

    def get_train_data(self):
        # Build the paths using self.data_dir
        train_x_path = os.path.join(self.data_dir, 'har', 'train', 'X_train.txt')
        train_y_path = os.path.join(self.data_dir, 'har', 'train', 'y_train.txt')
        
        # Load training data
        x_train = pd.read_csv(train_x_path, sep=r'\s+', header=None).values
        y_train = pd.read_csv(train_y_path, header=None).values
        
        # Adjust labels: labels start at 1 in the original data, so subtract 1.
        y_train = (y_train - 1).reshape(-1)
        
        # Apply transformation to features (convert to tensor)
        x_train_tensor = self.transformer(x_train)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
        return TensorDataset(x_train_tensor, y_train_tensor)

    def get_test_data(self):
        # Build the paths using self.data_dir
        test_x_path = os.path.join(self.data_dir, 'har', 'test', 'X_test.txt')
        test_y_path = os.path.join(self.data_dir, 'har', 'test', 'y_test.txt')
        
        # Load testing data
        x_test = pd.read_csv(test_x_path, sep=r'\s+', header=None).values
        y_test = pd.read_csv(test_y_path, header=None).values
        y_test = (y_test - 1).reshape(-1)
        
        x_test_tensor = self.transformer(x_test)
        y_test_tensor = torch.tensor(y_test, dtype=torch.long)
        return TensorDataset(x_test_tensor, y_test_tensor)
    
    def get_train_labels(self):
        # Extract and return training labels from the train dataset.
        train_dataset = self.get_train_data()
        train_labels = [label.item() for _, label in train_dataset]
        return train_labels


class STL10(MyDataset):
    def __init__(self, args, split="train"):
        super().__init__(args)
        self.transformer = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self._data_dim = 96 * 96 * 3
        self.split = split

    def get_train_data(self):
        return datasets.STL10(self.data_dir, split=self.split, download=True, transform=self.transformer)

    def get_test_data(self):
        return datasets.STL10(self.data_dir, split="test", transform=self.transformer)


class USPS(MyDataset):
    """
    https://github.com/nairouz/DynAE/blob/master/DynAE/datasets.py
    """
    def __init__(self, args):
        super().__init__(args)
        self.transformer = transforms.Compose(
            [transforms.ToTensor()]
            # , transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
        )
        self._data_dim = 16 * 16

    def get_train_data(self):
        if not os.path.exists(self.data_dir + "/usps_train.jf"):
            if not os.path.exists(self.data_dir + "/usps_train.jf.gz"):
                url_train = "http://www-i6.informatik.rwth-aachen.de/~keysers/usps_train.jf.gz"
                url_test = "http://www-i6.informatik.rwth-aachen.de/~keysers/usps_test.jf.gz"
                os.system(f"wget {url_train} -P %s" % self.data_dir)
                os.system(f"wget {url_test} -P %s" % self.data_dir)
            os.system("gunzip %s/usps_train.jf.gz" % self.data_dir)
            os.system("gunzip %s/usps_test.jf.gz" % self.data_dir)

        with open(self.data_dir + "/usps_train.jf") as f:
            data = f.readlines()
        data = data[1:-1]
        data = [list(map(float, line.split())) for line in data]
        data = torch.Tensor(data)

        imgs = data[:, 1:]
        labels = data[:, 0]

        if self.args.transform_input_data:
            data = transform_embeddings(self.args.transform_input_data, imgs.numpy())
        train_set = TensorDataset(imgs, labels)
        del data, imgs, labels
        return train_set

    def get_test_data(self):
        with open(self.data_dir + "/usps_test.jf") as f:
            data = f.readlines()
        data = data[1:-1]
        data = [list(map(float, line.split())) for line in data]
        data = torch.Tensor(data)
        imgs = data[:, 1:]
        labels = data[:, 0]
        if self.args.transform_input_data:
            data = transform_embeddings(self.args.transform_input_data, imgs.numpy())
        test_set = TensorDataset(imgs, labels)
        del data, imgs, labels
        return test_set


class REUTERS(MyDataset):
    """
    code adapted from
    https://github.com/nairouz/DynAE/blob/master/DynAE/datasets.py
    """
    def __init__(self, args, how_many=None):
        super().__init__(args)
        self.transformer = transforms.Compose(
            [transforms.ToTensor()]
            # , transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
        )
        self._data_dim = 2000
        self.how_many = how_many  # How many samples of REUTERS (e.g., 10K), if None it takes all the dataset
        if how_many is None:
            name = 'reuters'
        elif how_many == 10000:
            name = 'reuters10k'
        else:
            name = f'reuters_{how_many}'
        self.filename = name

    def get_train_data(self):
        if not os.path.exists(os.path.join(self.data_dir, f"{self.filename}.npy")):
            print("making reuters idf features")
            self.make_reuters_data(self.data_dir, self.how_many)
            print((f"{self.filename} saved to " + self.data_dir))

        # data = np.load(os.path.join(data_dir, f"{self.filename}.npy"), allow_pickle=True).item()
        import pickle
        infile = open(os.path.join(self.data_dir, f"{self.filename}.npy"), 'rb')
        data = pickle.load(infile)
        infile.close()
        # has been shuffled
        x = data["data"]
        y = data["label"]
        x = x.reshape((x.shape[0], -1))
        y = y.reshape((y.size,))
        ##########
        #from sklearn.preprocessing import StandardScaler 
        #scaler = StandardScaler()
        #x = scaler.fit_transform(x)
        ########
        train_set = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())
        self.x,self.y=x,y
        del x, y
        return train_set
    def get_data_emb(self):
        import pickle
        infile = open(os.path.join(self.data_dir, f"{self.filename}.npy"), 'rb')
        data = pickle.load(infile)
        infile.close()
        # has been shuffled
        x = data["data"]
        y = data["label"]
        x = x.reshape((x.shape[0], -1))
        y = y.reshape((y.size,))
        x=torch.from_numpy(x).float()
        y=torch.from_numpy(y).float()
        return x,y
        
    
    def get_test_data(self):
        if self.how_many == 10000:
            return self.get_train_data()
        else:
            # randomly sample
            data_dir = os.path.join(self.args.dir, "REUTERS")
            data = np.load(os.path.join(data_dir, f"{self.filename}.npy"), allow_pickle=True)
            # has been shuffled
            x = data["data"]
            y = data["label"]
            x = x.reshape((x.shape[0], -1))
            y = y.reshape((y.size,))
            test_set = TensorDataset(torch.from_numpy(x)[:8000].float(), torch.from_numpy(y)[:8000].float())
            del x, y
            return test_set

    def make_reuters_data(self, data_dir, how_many):
        np.random.seed(1234)
        from sklearn.feature_extraction.text import CountVectorizer
        from os.path import join

        did_to_cat = {}
        cat_list = ["CCAT", "GCAT", "MCAT", "ECAT"]
        with open(join(data_dir, "rcv1-v2.topics.qrels")) as fin:
            for line in fin.readlines():
                line = line.strip().split(" ")
                cat = line[0]
                did = int(line[1])
                if cat in cat_list:
                    did_to_cat[did] = did_to_cat.get(did, []) + [cat]
            # did_to_cat = {k: did_to_cat[k] for k in list(did_to_cat.keys()) if len(did_to_cat[k]) > 1}
            for did in list(did_to_cat.keys()):
                if len(did_to_cat[did]) > 1:
                    del did_to_cat[did]

        dat_list = ["lyrl2004_tokens_test_pt0.dat",
                    "lyrl2004_tokens_test_pt1.dat",
                    "lyrl2004_tokens_test_pt2.dat",
                    "lyrl2004_tokens_test_pt3.dat",
                    "lyrl2004_tokens_train.dat"]
        data = []
        target = []
        cat_to_cid = {"CCAT": 0, "GCAT": 1, "MCAT": 2, "ECAT": 3}
        del did
        doc = 0
        did = 0
        for dat in dat_list:
            with open(join(data_dir, dat)) as fin:
                for line in fin.readlines():
                    if line.startswith(".I"):
                        if "did" in locals():
                            assert doc != ""
                            if did in did_to_cat:
                                data.append(doc)
                                target.append(cat_to_cid[did_to_cat[did][0]])
                        did = int(line.strip().split(" ")[1])
                        doc = ""
                    elif line.startswith(".W"):
                        assert doc == ""
                    else:
                        doc += line

        print((len(data), "and", len(did_to_cat)))
        assert len(data) == len(did_to_cat)

        x = CountVectorizer(dtype=np.float64, max_features=2000).fit_transform(data)
        y = np.asarray(target)

        from sklearn.feature_extraction.text import TfidfTransformer

        x = TfidfTransformer(norm="l2", sublinear_tf=True).fit_transform(x)
        N = how_many or x.shape[0]
        x = x[:N].astype(np.float32)
        print(x.dtype, x.size)
        y = y[:N]
        x = np.asarray(x.todense()) * np.sqrt(x.shape[1])
        print("todense succeed")

        p = np.random.permutation(x.shape[0])
        x = x[p]
        y = y[p]
        print("permutation finished")

        assert x.shape[0] == y.shape[0]
        x = x.reshape((x.shape[0], -1))
        if how_many is None:
            name = 'reuters'
        elif how_many == 10000:
            name = 'reuters10k'
        else:
            name = f'reuters_{how_many}'
        import pickle
        outfile = open(join(data_dir, f"{name}.npy"), 'wb')
        pickle.dump({"data": x, "label": y}, outfile, protocol=4)
        outfile.close()


class GMM_dataset(MyDataset):
    "Synthetic data for visualizations."

    def __init__(self, args, samples=None, labels=None):
        super().__init__(args)
        self.transformer = transforms.Compose([transforms.ToTensor()])
        self._data_dim = 2
        self.k = 15

        if samples is not None:
            if labels is None:
                raise ValueError("labels are required when supplying synthetic samples")
            self.samples = samples
            self.labels = labels
        else:
            self.mus = [
                    torch.tensor([-5., -5.]),
                    torch.tensor([-5., -3.]),
                    torch.tensor([-5., 0.]),
                    torch.tensor([-5., 3.]),
                    torch.tensor([-5., 5.]),

                    torch.tensor([0., -5.]),
                    torch.tensor([0., -3.]),
                    torch.tensor([0., 0.]),
                    torch.tensor([0., 3.]),
                    torch.tensor([0., 5.]),

                    torch.tensor([5., -5.]),
                    torch.tensor([5., -3.]),
                    torch.tensor([5., 0.]),
                    torch.tensor([5., 3.]),
                    torch.tensor([5., 5.]),
                ]

            # covs = [(torch.rand(2, 2) - 0.5) for _ in range(self.k)]
            covs = [torch.eye(2)*0.5 + (torch.rand(2, 2)*0.5 - 0.3) for _ in range(self.k)]
            self.covs = [covs[k] @ covs[k].T for k in range(self.k)]
            self.weights = torch.div(torch.ones((self.k)), self.k)
            self.GMMs = [
                    torch.distributions.multivariate_normal.MultivariateNormal(loc=self.mus[i], covariance_matrix=self.covs[i])
                for i in range(self.k)
            ]
            self.samples, self.labels = self._sample(10000)


    def _sample(self, n_samples):
        """Sample n_samples from the GMM

        Args:
            n_samples ([int]): Number of samples.
        """
        components = np.random.choice(self.k, n_samples, p=self.weights.numpy())
        samples = [self.GMMs[comp].rsample() for comp in components]

        tensor_samples = torch.cat(
            samples, out=torch.Tensor(n_samples, self.data_dim)
        ).reshape(n_samples, -1)
        return tensor_samples, torch.tensor(components)

    def get_train_data(self):
        return TensorDatasetWrapper(self.samples, self.labels)

    def get_test_data(self):
        return self.get_train_data()


class TensorDatasetWrapper(TensorDataset):
    def __init__(self, data, labels):
        super().__init__(data, labels)
        self.data = data
        self.targets = labels

class CustomDataset(MyDataset):
    """Precomputed embeddings. No raw images or SSL training are required."""

    def __init__(self, args):
        super().__init__(args)
        self._data_dim = 0
        print("TRANSFORM INPUT DATA:", self.args.transform_input_data)

    def _get_file_path(self, filename_base):
        # Preserve the historical extension priority.
        for ext in (".pth", ".pt"):
            path = os.path.join(self.data_dir, filename_base + ext)
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(f"Missing {filename_base}.pth/.pt in {self.data_dir}")

    def _format_labels(self, labels, n_samples, label_type="train"):
        labels = torch.as_tensor(labels).cpu()
        if labels.ndim not in (1, 2) or (labels.ndim == 2 and labels.shape[1] != 1):
            raise ValueError(f"{label_type} labels must have shape [N] or [N, 1]")
        labels = labels.reshape(-1)
        if labels.numel() != n_samples:
            raise ValueError(f"{label_type}: {n_samples} embeddings but {labels.numel()} labels")
        if labels.is_complex() or not torch.isfinite(labels).all() or (labels < 0).any() or (labels != labels.long()).any():
            raise ValueError(f"{label_type} labels must be finite nonnegative integer class IDs")
        return labels.long()

    def _load_split(self, split, optional=False):
        try:
            path = self._get_file_path(split + "_data")
        except FileNotFoundError:
            if not optional:
                raise
            print("Test data not found; running with train data only.")
            return TensorDatasetWrapper(torch.empty((0, self._data_dim)), torch.empty(0, dtype=torch.long))
        data = torch.as_tensor(trusted_load(path)).cpu()
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError(f"{path}: expected a nonempty [N, D] tensor")
        if data.is_complex() or not torch.isfinite(data).all():
            raise ValueError(f"{path}: embeddings must be real and finite")
        if split == "test" and self._data_dim and data.shape[1] != self._data_dim:
            raise ValueError(f"Train/test embedding dimensions differ: {self._data_dim} vs {data.shape[1]}")
        if self.args.use_labels_for_eval:
            labels = self._format_labels(trusted_load(self._get_file_path(split + "_labels")), len(data), split)
        else:
            labels = torch.zeros(len(data), dtype=torch.long)
        # Preserve the historical per-split preprocessing. Do not silently fit on train and transform test.
        transform = self.args.transform_input_data
        if transform and transform != "None":
            if not data.is_floating_point():
                data = data.float()
            data = transform_embeddings(transform, data)
        # The original network uses float32 weights; support float64 NumPy files as well.
        data = data.float()
        if not torch.isfinite(data).all():
            raise ValueError(f"{path}: non-finite embeddings after preprocessing/casting")
        if split == "train":
            self._data_dim = data.shape[1]
        return TensorDatasetWrapper(data, labels)

    def get_train_data(self):
        return self._load_split("train")

    def get_test_data(self):
        return self._load_split("test", optional=True)


def merge_datasets(set_1, set_2):
    """
    Merged two TensorDatasets into one
    """
    merged = torch.utils.data.ConcatDataset([set_1, set_2])
    return merged


def generate_mock_dataset(dim, len=3, dtype=torch.float32):
    """Generates a mock TensorDataset

    Args:
        dim (tuple): shape of the sample
        len (int): number of samples. Defaults to 10.
    """
    # Make sure train and test set are of the same type
    if type(dim) == int:
        data = torch.rand((len, dim))
    else:
        data = torch.rand((len, *dim))
    data = torch.tensor(data.clone().detach(), dtype=dtype)
    return TensorDataset(data, torch.zeros(len))
