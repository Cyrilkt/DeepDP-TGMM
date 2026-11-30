#
# Created on March 2022
#
# Copyright (c) 2022 Meitar Ronen
#

import torch
import numpy as np
import torch.nn as nn
from datetime import datetime

from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
import pytorch_lightning as pl

from src.clustering_models.clusternet import ClusterNet
from src.feature_extractors.feature_extractor import FeatureExtractor
from src.clustering_models.clusternet_modules.utils.training_utils import training_utils
from src.clustering_models.clusternet_modules.utils.plotting_utils import PlotUtils
import os
from src.runtime_io import output_path
import torch.nn.functional as F

from torch.utils.data import Subset, DataLoader
'''
Based on the implementation from (https://github.com/xuyxu/Deep-Clustering-Network)
to "Towards k-means-friendly spaces: Simultaneous deep learning and clustering", Yang et al. ICML 2017:
http://proceedings.mlr.press/v70/yang17b/yang17b.pdf.

'''

def stratified_undersample_loader(
        dataset,
        batch_size: int,
        sampling_ratio: float,
        num_workers: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
    ):
        """
        Create a DataLoader that undersamples each class by a fixed ratio r,
        while maintaining class‐proportional representation (stratification).
    
        Let N_c = number of examples in class c.
        We select n_c = floor(N_c * r) examples from class c.
    
        Parameters
        ----------
        dataset
            A torch Dataset with attribute `targets` or `labels` (array‐like of ints).
        batch_size : int
            Mini‐batch size for the new DataLoader.
        sampling_ratio : float
            Fraction in (0,1], the proportion of each class to keep.
        num_workers : int, default=0
            Number of workers for data loading.
        shuffle : bool, default=True
            Whether to shuffle the sampled indices.
        drop_last : bool, default=False
            Whether to drop the last batch if its size is < batch_size.
    
        Returns
        -------
        DataLoader
            A DataLoader over the undersampled, stratified subset.
        """
        if not 0 < sampling_ratio <= 1:
            raise ValueError(f"sampling_ratio must be in (0,1], got {sampling_ratio}")
    
        # 1. Extract labels array
        if hasattr(dataset, 'targets'):
            labels = np.asarray(dataset.targets)
        elif hasattr(dataset, 'labels'):
            labels = np.asarray(dataset.labels)
        else:
            raise AttributeError("Dataset must have `targets` or `labels` attribute.")
    
        # 2. Compute per‐class original counts
        classes, counts = np.unique(labels, return_counts=True)
        # 3. Compute number to sample per class: n_c = floor(N_c * r)
        sample_counts = {c: int(np.floor(cnt * sampling_ratio)) for c, cnt in zip(classes, counts)}
    
        # 4. Draw without replacement
        selected_indices = []
        for c in classes:
            idxs = np.where(labels == c)[0]
            k = sample_counts[c]
            if k < 1:
                raise ValueError(f"After sampling ratio={sampling_ratio}, class {c} has zero samples.")
            chosen = np.random.choice(idxs, size=k, replace=False)
            selected_indices.extend(chosen.tolist())
    
        # 5. Shuffle if desired and build Subset + DataLoader
        if shuffle:
            np.random.shuffle(selected_indices)
        subset = Subset(dataset, selected_indices)
    
        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=False,       # already shuffled above
            num_workers=num_workers,
            drop_last=drop_last
        )

class AE_ClusterPipeline(pl.LightningModule):
    def __init__(self, logger, args, input_dim,data_to_emb,labels):
        super(AE_ClusterPipeline, self).__init__()
        self.args = args
        self.pretrain_logger = logger
        self.args = args
        self.beta = args.beta  # coefficient of the clustering term
        self.lambda_ = args.lambda_  # coefficient of the reconstruction term
        self.n_clusters = self.args.n_clusters
        self.device_name = f"cuda:{args.gpus}" if torch.cuda.is_available() and args.gpus is not None else "cpu"
        
        #if args.dataset == 'mnist':
        if isinstance(data_to_emb, torch.Tensor):
          self.data_to_emb=data_to_emb.to(self.device_name)
        else:
          self.data_to_emb=torch.from_numpy(data_to_emb).to(self.device_name)
        
        print('TRAINING DEVICE:',self.device_name)
        print('DATA EMB DEVICE:',self.data_to_emb.device)
        self.labels=labels
        if self.args.seed is not None:
            pl.utilities.seed.seed_everything(self.args.seed)

        # Validation check
        if not self.beta > 0:
            msg = "beta should be greater than 0 but got value = {}."
            raise ValueError(msg.format(self.beta))

        if not self.lambda_ > 0:
            msg = "lambda should be greater than 0 but got value = {}."
            raise ValueError(msg.format(self.lambda_))

        if len(self.args.hidden_dims) == 0:
            raise ValueError("No hidden layer specified.")

        self.feature_extractor = FeatureExtractor(args, input_dim)
        self.args.latent_dim = self.feature_extractor.latent_dim
        #before
        self.criterion_mse = nn.MSELoss(reduction="sum")  
        #self.criterion_mse = nn.MSELoss(reduction="mean")         
        self.criterion = nn.CosineSimilarity(dim=-1)
        self.clustering = ClusterNet(args, self)
        self.init_clusternet_num = 0  # number of times the clustering net was initialized
        self.plot_utils = PlotUtils(hparams=self.args)
        print("UPDATE CLUSTERS PARAMS :",self.args.update_clusters_params)
        self.next_alternation=self.args.pretrain_epochs

    def configure_optimizers_DPM(self):
        """Configure the optimizers of the AE model
        """
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.args.lr, weight_decay=self.args.wd
        )
        return optimizer
    
    def configure_optimizers(self):
        
        self.optimizer = torch.optim.Adam(
            self.parameters(), lr=self.args.lr, weight_decay=self.args.wd
        )
        # Define the ReduceLROnPlateau scheduler
        
        self.scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 
                                                                    mode='min', 
                                                                    factor=0.1, 
                                                                    patience=10, 
                                                                    verbose=True),
            'monitor': 'pretrain/loss',  # The metric to monitor
            'interval': 'epoch',      # Apply after each epoch
            'frequency': 1            # How often to check the metric
        }
        return [self.optimizer],[self.scheduler]
    def transition_to_training_phase(self, lr_percentage=0.5):
      """Transition from pretraining to training phase with new LR and scheduler."""
      self.pretrain = False
      print("Transitioning to training phase...")
  
      # Set the new learning rate as a percentage of the initial learning rate
      new_lr = self.args.lr * lr_percentage
      print(f"Setting new learning rate to {new_lr:.6f} ({lr_percentage * 100:.0f}% of initial LR)")
  
      # Update the optimizer's learning rate
      for param_group in self.optimizer.param_groups:
          param_group['lr'] = new_lr
  
      # Update the scheduler for the training phase
      self.scheduler = {
          'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
              self.optimizer,
              mode='min',
              factor=0.1,
              patience=10,
              verbose=True
          ),
          'monitor': 'train/loss',  # Change to the training phase metric
          'interval': 'epoch',      # Apply after each epoch
          'frequency': 1            # How often to check the metric
      }
      print("Scheduler updated to monitor 'train/loss'.")

    def generate_masked_inputs(self,inputs, mask_ratio=0.8):
        #print(inputs.shape)
        mask = torch.rand(inputs.shape) < mask_ratio  # Random mask based on mask_ratio
        mask=mask.to(inputs.device)
        masked_inputs = inputs * mask.float()  # Apply mask by element-wise multiplication
        return(masked_inputs)
        
    def _loss(self, X, latent_X, cluster_assignment):
        """Compute batch loss

        Args:
            X ([torch.tensor]): The current batch of data ([N, D])
            cluster_assignment ([torch.tensor]): (soft) cluster assignments for each data point

        Returns:
            Tuple: the loss (reconstruction + distance loss) and both losses seperately for logging
        """
        #print('INTO LOSS FUNCTION')
        batch_size = X.size()[0]
        if self.args.pretext_task =='MAE_reconstruction':
          X=self.generate_masked_inputs(X,mask_ratio=0.6)
        rec_X = self.feature_extractor.decode(latent_X)
        # latent_X = self.autoencoder(X, latent=True)

        # Reconstruction error
        X = self.feature_extractor.extract_features(X) if self.feature_extractor.feature_extractor else X
        #rec_loss = self.lambda_ * self.criterion(X, rec_X)
        
          
        rec_loss = self.lambda_ * torch.sum(1-self.criterion(X, rec_X))
        
        #rec_loss = self.lambda_ * (self.criterion_mse(X,rec_X)+0.3*torch.sum(1-self.criterion(X, rec_X)))
        #rec_loss = self.lambda_ * self.criterion_mse(X,rec_X)
        #print('REC LOSS:',rec_loss)

        # Regularization term on clustering
        #if self.args.regularization == "dist_loss":
        """ original
        if self.args.regularization == "radial_dist_loss":
            dist_loss = torch.tensor(0.0).to(self.device_name)
            clusters = torch.FloatTensor(self.clustering.clusters).to(self.device_name)
            for i in range(batch_size):
                #diff_vec = latent_X[i] - clusters[cluster_assignment.argmax(-1)[i]]
                diff_vec=1-self.criterion(latent_X[i],clusters[cluster_assignment.argmax(-1)[i]])
                dist_loss += self.beta * diff_vec
                #dist_loss += 0.5 * self.beta * diff_vec
                #sample_dist_loss = torch.matmul(diff_vec.view(1, -1), diff_vec.view(-1, 1))
                #dist_loss += 0.5 * self.beta * diff_vec
                #dist_loss += 0.5 * self.beta * torch.squeeze(sample_dist_loss)
            reg_loss = dist_loss
        """
        if self.args.regularization == "radial_dist_loss":
            # 1. pick cluster indices
            clusters = torch.FloatTensor(self.clustering.clusters).to(self.device_name)
            assigned = cluster_assignment.argmax(dim=1)           # (B,)
        
            # 2. gather centers
            centers_sel = clusters[assigned]                      # (B, D)
        
            # 3. one‑shot cosine‐based distances
            #    self.criterion should be nn.CosineSimilarity(dim=1)
            diff = 1 - self.criterion(latent_X, centers_sel)      # (B,)
        
            # 4. final weighted sum
            reg_loss = self.beta * diff.sum()
 
        elif self.args.regularization == "cluster_loss":
            # const clustering variables (w.r.t this training stage)
            mus, covs, pi, K = self.clustering.get_model_params()
            reg_loss = self.clustering.model.cluster_model.training_utils.cluster_loss_function(
                latent_X.detach(),
                cluster_assignment,
                model_mus=torch.from_numpy(mus),
                K=K,
                codes_dim=self.args.latent_dim,
                model_covs=torch.from_numpy(covs) if self.args.cluster_loss in ("diag_NIG", "KL_GMM_2") else None,
                pi=torch.from_numpy(pi)
            ) * batch_size * self.beta
        elif self.args.regularization == "cluster_loss_v2":
            #reg_loss=self.clustering.model.cluster_model.training_utils.target_assignment_loss(cluster_assignment.detach())*batch_size
            mus, covs, pi, K = self.clustering.get_model_params()
            reg_loss=self.clustering.model.cluster_model.training_utils.cosine_dissimilarity_loss(latent_X, torch.from_numpy(mus), cluster_assignment)*batch_size* self.beta
            #mus, covs, pi, K = self.clustering.get_model_params()
            #reg_loss = self.clustering.model.cluster_model.training_utils.cluster_loss_function_hard_assign(
            #    latent_X,
            #    cluster_assignment,
            #    model_mus=torch.from_numpy(mus),
            #    K=K,
            #    codes_dim=self.args.latent_dim,
            #    model_covs=torch.from_numpy(covs) if self.args.cluster_loss in ("diag_NIG", "KL_GMM_2") else None,
            #    pi=torch.from_numpy(pi)
            #) * batch_size
        return (
            rec_loss + reg_loss,
            rec_loss.detach(),
            reg_loss.detach(),
        )
    
    

    

    def _init_clusters(self, verbose=True, centers=None):
        if verbose:
            print(f"========== Alternation {self.init_clusternet_num}: Running DeepDPM clustering ==========\n")
        if self.args.clustering == "cluster_net":
            ##To decoch
            self.clustering.init_cluster(self.train_dataloader(), self.val_dataloader(), logger=self.logger, centers=centers, init_num=self.init_clusternet_num)
            ##
            ### to suppr
            """
            orig_train = self.train_dataloader()
            orig_val   = self.val_dataloader()
            # build undersampled loaders
            train_loader = stratified_undersample_loader(
                dataset    = orig_train.dataset,
                batch_size = orig_train.batch_size,
                num_workers= orig_train.num_workers,
                sampling_ratio  = 0.7,
            )
            val_loader = stratified_undersample_loader(
                dataset    = orig_val.dataset,
                batch_size = orig_val.batch_size,
                num_workers= orig_val.num_workers,
                sampling_ratio  = 0.7,
            )
            self.clustering.init_cluster(train_loader, val_loader, logger=self.logger, centers=centers, init_num=self.init_clusternet_num)"""
            ###
            self.n_clusters = self.clustering.n_clusters
            if self.args.save_checkpoints:
                # Checkpoint
                print('Checkpoint ...')
                import os
                save_dict = {}
                clustering_module = self.clustering.model.cluster_model
                """
                if len(clustering_module.optimizers_dict_idx) > 1:
                    for key, value in clustering_module.optimizers_dict_idx.items():
                        save_dict[key] = clustering_module.optimizers()[value].state_dict()
                else:
                    save_dict["clusternet_opt"] = clustering_module.optimizers().state_dict()"
                save_dict['model'] = clustering_module.state_dict(),
                save_dict['K'] = clustering_module.K,
                save_dict['epoch'] = clustering_module.current_epoch
                save_dict['alt_num'] = self.init_clusternet_num
                torch.save(save_dict, f'./saved_models/{self.args.dataset}/{self.args.exp_name}/alt_{self.init_clusternet_num}_checkpoint.pth.tar')"""
            self.init_clusternet_num += 1
            self.log("alt_num", self.init_clusternet_num)

        else:
            batch_X, batch_Y = [], []
            for data, labels in self.train_dataloader():
                batch_size = data.size()[0]
                data = data.to(self.device_name).view(batch_size, -1)
                latent_X = self.feature_extractor(data, latent=True)
                batch_X.append(latent_X.detach().cpu().numpy())
                batch_Y.append(labels)
            batch_X = np.vstack(batch_X)
            batch_Y = torch.cat(batch_Y)
            self.clustering.init_cluster(batch_X)
            
            if self.args.evaluate_every_n_epochs and self.current_epoch % self.args.evaluate_every_n_epochs == 0:
                y_pred = self.clustering.update_assign(torch.from_numpy(batch_X))
                init_nmi = normalized_mutual_info_score(batch_Y.numpy(), y_pred.argmax(-1))
                self.log("train/k_means_init_nmi", init_nmi)

        if verbose:
            print("========== End initializing clusters ==========\n")
        

    def _comp_clusters(self, verbose=True):
        used_centers_for_initialization = self.clustering.clusters if self.args.init_cluster_net_using_centers else None
        if self.args.reinit_net_at_alternation or self.args.clustering != "cluster_net":
            self._init_clusters(verbose, centers=used_centers_for_initialization)
        else:
            self.clustering.fit_cluster(self.train_dataloader(), self.val_dataloader(), logger=self.logger, centers=used_centers_for_initialization)
            self.n_clusters = self.clustering.n_clusters

    def _pre_step_DPM(self, x, y=None):
        if len(self.sampled_codes) < 10000:
            with torch.no_grad():
                latent_X = self.feature_extractor(x, latent=True)
                self.sampled_codes = torch.cat([self.sampled_codes, latent_X.detach().cpu()])
                self.sampled_gt = torch.cat([self.sampled_gt, y.cpu()])
        rec_X = self.feature_extractor(x)
        x = self.feature_extractor.extract_features(x) if self.feature_extractor.feature_extractor else x
        loss = self.criterion(x, rec_X)
        return loss
    
    def spherical_reg(self,x):
        m = x.size(0)
        dot_product_matrix = x @ x.T
        sum_dot_products_squared = (dot_product_matrix.pow(2)).sum()
        sum_self_dot_products_squared = m  # Since each z_i · z_i = 1
        sum_pairwise_dot_products_squared = (sum_dot_products_squared - sum_self_dot_products_squared) / 2
        loss_reg = sum_pairwise_dot_products_squared /2 #/ (m * (m - 1) / 2)
        return loss_reg
    def add_gaussian_noise(self, inputs, mean=0.0, std=0.1):
        # Generate Gaussian noise with the same shape as inputs
        noise = torch.normal(mean=mean, std=std, size=inputs.shape)
        noise = noise.to(inputs.device)  # Match device with inputs
        noisy_inputs = inputs + noise  # Add noise to original inputs
        return noisy_inputs
    def _pre_step(self, x, y=None):
        x=x.float()
        if len(self.sampled_codes) < 10000:
            with torch.no_grad():
                latent_X = self.feature_extractor(x, latent=True)
                self.sampled_codes = torch.cat([self.sampled_codes, latent_X.detach().cpu()])
                self.sampled_gt = torch.cat([self.sampled_gt, y.cpu()])
        
        if self.args.pretext_task =='MAE_reconstruction':
          x=self.generate_masked_inputs(x,mask_ratio=0.7)
        
        x=self.add_gaussian_noise(x,std=0.0005)#0.5
        rec_X = self.feature_extractor(x)
        #rec_X = self.feature_extractor(x)
        #print('REC_x: ',rec_X)
        #print('X',x)
        x = self.feature_extractor.extract_features(x) if self.feature_extractor.feature_extractor else x
        #before
        #loss = torch.sum(1-self.criterion(x, rec_X))
        #loss = torch.mean(1-self.criterion(x, rec_X))
        # A supprimer
        loss=self.criterion_mse(x,rec_X)#1*loss#+0.005*self.criterion_mse(x,rec_X)#+0.05*self.spherical_reg(self.feature_extractor(x, latent=True))
        #loss=0.3*loss+self.criterion_mse(x,rec_X) #0.3 on loss term
        return loss


    def _step(self, x, y):
        """Implementing one optimization step.
        1. gets the latent features using a forward pass on the AE
        2. gets the cluster assignments for the latent features (the closest cluster id to each sample is chosen)
        3. updates the clusters centers in an online fashion (eta = 1 / (N_k + x_i) , (1-eta)*mu + eta*x_i)
        4. Compute and return loss

        Args:
            x (torch.tensor): batch [N, D]

        Returns:
            loss and losses for logging
        """
        # Get the latent features
        # latent_X = self(x, latent=True) # constant w.r.t to net weights
        # Update the assignments
        if self.args.pretext_task =='MAEreconstruction':
          x=self.generate_masked_inputs(x,mask_ratio=0.7)
        latent_X, cluster_assign = self(x)
        # save for plotting
        if len(self.sampled_codes) < 10000:
            self.sampled_codes = torch.cat([self.sampled_codes, latent_X.detach().cpu()])
            self.sampled_gt = torch.cat([self.sampled_gt, y.cpu()])

        if self.args.update_clusters_params != "False":
            # [Step-2] Update clusters in batch Clustering
            self._update_clusters(latent_X, cluster_assign)

        # Update the network parameters
        loss, rec_loss, dist_loss = self._loss(x, latent_X, cluster_assign)
        return loss, rec_loss, dist_loss

    def _update_clusters(self, latent_X, cluster_assign):
        if self.args.update_clusters_params == "only_centers":
            elem_count = cluster_assign.sum(axis=0)
            for k in range(self.n_clusters):
                # avoid empty slicing
                if elem_count[k] == 0:
                    continue
                self.clustering.update_cluster_center(latent_X.detach().cpu().numpy(), k, cluster_assign.detach().cpu().numpy())

    def forward(self, x, latent=False):
        # Get the latent features
        latent_X = self.feature_extractor(x, latent=True)
        if latent:
            # used by the clusternet. net is frozen so no grad accumulated
            return latent_X.detach().cpu().numpy()
        # [Step-1] Update/Get the assignment results - returns a vector sized N_samples X N_classes (could be one-hot)
        if len(latent_X.size()) > 2:
            latent_X = latent_X.view(latent_X.size(0), -1)
        if self.args.cluster_assignments != "pseudo_label" and not self.pretrain:
            return latent_X, self.clustering.update_assign(latent_X, self.args.cluster_assignments)         
        if self.args.cluster_assignments != "pseudo_label" and self.pretrain:
            return latent_X, None
        else:
            return 0
    def save_validation_umap(self, save_path):
        """
        Extract validation embeddings, run UMAP (cosine), 
        and save a 2D scatter plot colored by ground-truth labels to `save_path`.
        """
        import os
        import torch.nn.functional as F
        import umap
        import matplotlib.pyplot as plt
        
        print('INTO VAL UMAP')
        self.eval()
        device = self.device_name
    
        # --- collect validation embeddings & labels ---
        val_loader = self.val_dataloader()
        embs, lbls = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.view(x.size(0), -1).to(device)
                emb = self.feature_extractor(x, latent=True)
                embs.append(emb.cpu())
                lbls.append(y.cpu())
    
        embs = torch.cat(embs, dim=0)  # [N_val, D]
        lbls = torch.cat(lbls, dim=0)  # [N_val]
        embs = F.normalize(embs, p=2, dim=1)
        
        # --- UMAP projection ---
        reducer = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            metric='cosine',
            random_state=42,
            n_components=2,
        )
        umap_2d = reducer.fit_transform(embs.numpy())
    
        # --- plot & save ---
        plt.figure(figsize=(8, 8))
        scatter = plt.scatter(
            umap_2d[:, 0], umap_2d[:, 1],
            c=lbls.numpy(),
            cmap='tab10',
            s=5,
            alpha=0.8
        )
        plt.legend(
            *scatter.legend_elements(),
            title="Classes",
            bbox_to_anchor=(1.05, 1),
            loc='upper left'
        )
        plt.title("UMAP (cosine) of Validation Embeddings")
        plt.tight_layout()
    
        # Ensure output directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def save_embeddings_to_disk(self, tag=""):
        """
        Extract, normalize, and save embeddings + labels 
        for train and test sets under '.../byol/mnist/'.
        """
        import torch.nn.functional as F
    
        self.eval()
        device = self.device_name
    
        # Allow the caller to choose an export directory.
        base_dir = os.environ.get("DEEPDP_EMBEDDINGS_DIR", output_path("embeddings/.keep").rsplit(os.sep, 1)[0])
        os.makedirs(base_dir, exist_ok=True)
    
        # --- TRAIN SET ---
        train_embs, train_lbls = [], []
        with torch.no_grad():
            for x, y in self.train_dataloader():
                x = x.view(x.size(0), -1).to(device)
                emb = self.feature_extractor(x, latent=True)  # could be np.ndarray or torch.Tensor
                emb_tensor = torch.as_tensor(emb, device=device)  # safe conversion
                train_embs.append(emb_tensor.cpu())
                train_lbls.append(y.cpu())
    
        train_embs = torch.cat(train_embs, dim=0)  # [N_train, D]
        train_lbls = torch.cat(train_lbls, dim=0)
    
        # L2-normalize each row
        train_embs = F.normalize(train_embs, p=2, dim=1)
    
        torch.save(train_embs, os.path.join(base_dir, f"train_data.pt"))
        torch.save(train_lbls, os.path.join(base_dir, f"train_labels.pt"))
    
        # --- TEST/VAL SET (if any) ---
        try:
            val_loader = self.val_dataloader()
        except Exception:
            return
    
        test_embs, test_lbls = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.view(x.size(0), -1).to(device)
                emb = self.feature_extractor(x, latent=True)
                emb_tensor = torch.as_tensor(emb, device=device)
                test_embs.append(emb_tensor.cpu())
                test_lbls.append(y.cpu())
    
        if test_embs:
            test_embs = torch.cat(test_embs, dim=0)
            test_lbls = torch.cat(test_lbls, dim=0)
    
            test_embs = F.normalize(test_embs, p=2, dim=1)
    
            torch.save(test_embs, os.path.join(base_dir, f"test_data.pt"))
            torch.save(test_lbls, os.path.join(base_dir, f"test_labels.pt"))


    def on_train_epoch_start(self):
        #print(f"self.current_epoch  & self.args.pretrain_epochs : {self.current_epoch} ,{self.args.pretrain_epochs}")
        #print("self.current_epoch == self.args.pretrain_epochs and self.args.pretrain and self.pretrain",self.current_epoch == self.args.pretrain_epochs and self.args.pretrain and self.pretrain)
        # for plotting
        self.sampled_codes = torch.empty(0)
        self.sampled_gt = torch.empty(0)
        current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
        print(f"Epoch {self.current_epoch}: Learning Rate = {current_lr}")
        #print("self.args.pretrain_epochs " ,self.args.pretrain_epochs)
        #print('SELF.CURRENT EPOCH:',self.current_epoch)
        if self.current_epoch == 0:
            #self.log('data_stats/train_n_samples', len(self.train_dataloader().dataset))
            #self.log('data_stats/val_n_samples', len(self.val_dataloader().dataset))
            if self.args.pretrain:
                assert self.args.pretrain_epochs > 0
                print("========== Start pretraining ==========")
                self.pretrain = True
            else:
                self.pretrain = False
                # using pretrained weights only initialize clusters
                assert self.args.pretrain_path is not None
                print('INTO PRETRAIN MODE')
                #embedding=self.forward(self.data_to_emb.reshape(self.data_to_emb.size()[0], -1).float(),latent=True)   

                #embedding=self.data_to_emb.reshape(self.data_to_emb.size()[0], -1).float()
                print('AFTER DEBUGG VISUALIZE')
                self._init_clusters()

        if self.args.pretrain and self.pretrain and self.current_epoch in (5, 10, 15, 20, 25, 30, 35, 40, 50, 100, 500):
            print(self.current_epoch )
            print(self.args.pretrain_epochs)
            print( self.args.pretrain )
            print( self.pretrain)
            print("loop 5,10,15..")
            print("Saving weights...")
            #torch.save(self.state_dict(), f"./saved_models/{self.args.dataset}_{self.current_epoch}_{datetime.now()}")
            dir_path = './saved_models/'
            # Create the directory if it does not exist
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
            #torch.save(self.state_dict(), f"./saved_models/{self.args.dataset}_{self.current_epoch}_{datetime.now()}")
            timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            filename = f"./saved_models/{self.args.dataset}_{self.current_epoch}_{timestamp}"
            torch.save(self.state_dict(), filename)

        if self.current_epoch == self.args.pretrain_epochs and self.args.pretrain and self.pretrain:
            print("========== End pretraining ==========")
            print("self.train_dataloader().dataset ",self.train_dataloader().dataset)
            if self.val_dataloader() is not None:
              print("self.val().dataset ",self.val_dataloader().dataset)
            self.pretrain = False
            self.next_alternation=self.current_epoch+self.args.epoch
            #print("Saving weights...")
            #dir_path = './saved_models/'
            # Create the directory if it does not exist
            #if not os.path.exists(dir_path):
            #    os.makedirs(dir_path)
            #torch.save(self.state_dict(), f"./saved_models/{self.args.dataset}_{self.current_epoch}_{datetime.now()}")
            #timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            #filename = f"./saved_models/{self.args.dataset}_{self.current_epoch}_{timestamp}"
            #torch.save(self.state_dict(), filename)
            ##plot embedding K.cyril
            #print("DATA: ",self.data_to_emb.shape) 
            #if self.args.dataset=='fashionmnist':
            #  embedding=self.forward(self.data_to_emb.float(),latent=True)
            #else :
            embedding=self.forward(self.data_to_emb.reshape(self.data_to_emb.size()[0], -1).float(),latent=True)
            PlotUtils.debugging_visualize_embeddings(self.args.latent_dim,torch.from_numpy(embedding), self.labels,self.args.pretrain_epochs, UMAP=True, centers=None,fname=output_path('debug/encoder_embedding.png'),metric='euclidean')
            if self.val_dataloader() is not None:
              self.save_validation_umap(output_path("debug/val_umap.png"))
            #self.save_embeddings_to_disk(tag=f"alt{self.init_clusternet_num}_")
            print('AFTER DEBUGG VISUALIZE')
            self._init_clusters()
        
        if self.args.alternate:
            #if self.current_epoch >= self.args.epoch and self.current_epoch % self.args.retrain_cluster_net_every == 0 and not self.pretrain:
            if  self.current_epoch==self.next_alternation and not self.pretrain:
                embedding=self.forward(self.data_to_emb.reshape(self.data_to_emb.size()[0], -1).float(),latent=True)
                mus, covs, pi, K = self.clustering.get_model_params()
                self.next_alternation=self.current_epoch+self.args.epoch
                
                PlotUtils.debugging_visualize_embeddings(self.args.latent_dim, 
                                         torch.from_numpy(embedding), 
                                         self.labels, 
                                         self.args.pretrain_epochs, 
                                         UMAP=True, 
                                         centers=mus,
                                         fname=output_path(f'debug/encoder_embedding_{self.init_clusternet_num}.png'))
                print(self.pretrain)
                print(self.args.retrain_cluster_net_every)
                print(self.current_epoch)
                print(self.args.epoch)
                print("comp cluster essaie d'etre lancé")
                self._comp_clusters()
                self.transition_to_training_phase(lr_percentage=1)
                print("========== Finished clustering ==========")

    def validation_step(self, batch, batch_idx):
        x, y = batch
        x = x.view(x.size(0), -1)

        if self.pretrain:
            stage = "val_pretrain"
            loss = self._pre_step(x, y)
            rec_loss = loss
            dist_loss = torch.tensor([0.])
        else:
            stage = "val"
            loss, rec_loss, dist_loss = self._step(x, y)
        self.log(f"{stage}/loss", loss)
        self.log(f"{stage}/reconstruction_loss", rec_loss)
        self.log(f"{stage}/dist_loss", dist_loss)
        
        _, assign = self(x)
        if assign is not None:
          y_pred = assign.argmax(-1).cpu().numpy()
        else:
           return {"loss": loss, "y_gt": y, "y_pred": None}
        return {"loss": loss, "y_gt": y, "y_pred": y_pred}

    def training_step(self, batch, batch_idx,):
        x, y = batch
        #print("X ",x.size())
        #print("Y ",y.size())
        #print("BATCH_IDX ", batch_idx)
        x = x.view(x.size(0), -1)
        #x=F.normalize(x , p=2, dim=-1).to(device=self.device_name)
        if self.pretrain:
            stage = "pretrain"
            if self.args.pretrain_noise_factor > 0:
                x = x + self.args.pretrain_noise_factor * torch.randn(*x.shape).to(device=self.device_name)
                # Clip the images to be between 0 and 1
                x = np.clip(x.cpu(), 0., 1.).to(device=self.device_name)
            loss = self._pre_step(x, y)
            rec_loss = loss
            dist_loss = torch.tensor([0.])

        else:
            stage = "train"
            loss, rec_loss, dist_loss = self._step(x, y)
        self.log(f"{stage}/loss", loss)
        self.log(f"{stage}/reconstruction_loss", rec_loss)
        self.log(f"{stage}/dist_loss", dist_loss)

        return loss

    def validation_epoch_end(self, validation_step_outputs):
        losses, y_gt = [], []
        y_pred= [] if not self.pretrain else None
        for out_dict in validation_step_outputs:
            losses.append(out_dict['loss'])
            if y_pred is not None:
              y_gt += list(out_dict['y_gt'].cpu().numpy())
              y_pred += list(out_dict['y_pred'])

        avg_loss = torch.tensor(losses).mean()
        if y_pred is not None:
          y_pred = np.vstack(y_pred).reshape(-1)
        if self.args.evaluate_every_n_epochs and self.current_epoch % self.args.evaluate_every_n_epochs == 0:
            NMI = normalized_mutual_info_score(y_gt, y_pred) if y_pred is not None else None
            ARI = adjusted_rand_score(y_gt, y_pred) if y_pred is not None else None
            ACC_top5, ACC = training_utils.cluster_acc(torch.tensor(y_gt), torch.from_numpy(y_pred)) if y_pred is not None else None,None
            self.log("val/avg_loss", avg_loss)
            self.log("val/NMI", NMI)
            self.log("val/ARI", ARI)
            self.log("val/ACC", ACC)

        if not self.pretrain and self.args.log_emb != "never" and self.current_epoch in (0, 5, 10, 50, 100, 200, 400, 499, 500, 600, 700, 800, 900, 100):
            self.plot_utils.visualize_embeddings(
                self.args,
                self.logger,
                self.args.latent_dim,
                vae_means=self.sampled_codes,
                vae_labels=self.sampled_gt,
                val_resp=None,
                current_epoch=self.current_epoch,
                y_hat=None,
                centers=None,
                training_stage='train_AE',
                UMAP=False
            )

    @staticmethod
    def add_model_specific_args(parser):
        parser.add_argument("--pretext_task", type=str,default="reconstruction", choices=["reconstruction","MAE_reconstruction"],help="choose the method to train AE")
        parser.add_argument(
            "--lambda_",
            type=float,
            default=0.005,
            help="coefficient of the reconstruction loss",
        )
        parser.add_argument(
            "--beta",
            type=float,
            default=1,
            help="coefficient of the regularization term on " "clustering",
        )
        parser.add_argument(
            "--hidden-dims", type=int, nargs="+", default=[500, 500, 2000], help="hidden AE dims"
        )
        parser.add_argument(
            "--latent_dim", type=int, default=10, help="latent space dimension"
        )
        parser.add_argument(
            "--n-clusters",
            type=int,
            default=10,
            help="number of clusters in the latent space",
        )
        parser.add_argument(
            "--pretrain_noise_factor", type=float, default=0, help="the noise factor to be used in pretraining" 
        )
        parser.add_argument(
            "--clustering",
            type=str,
            default="cluster_net",
            help="choose a clustering method",
        )
        parser.add_argument(
            "--alternate",
            action="store_true"
        )
        parser.add_argument(
            "--retrain_cluster_net_every",
            type=int,
            default=100,
        )
        parser.add_argument(
            "--init_cluster_net_using_centers",
            action="store_true"
        )
        parser.add_argument(
            "--reinit_net_at_alternation",
            action="store_true"
        )
        parser.add_argument(
            "--regularization",
            type=str,
            choices=["radial_dist_loss", "cluster_loss","cluster_loss_v2"],
            help="which cluster regularization to use on the AE",
            default="radial_dist_loss"
        )
        parser.add_argument(
            "--cluster_assignments",
            type=str,
            help="how to get the cluster assignment while training the AE, min_dist (hard assignment), forward_pass (soft assignment), pseudo_label (hard/soft assignment, TBD)",
            choices=["min_dist", "forward_pass", "pseudo_label"],
            default="min_dist"
        )
        parser.add_argument(
            "--update_clusters_params",
            type=str,
            choices=["False", "only_centers", "all_params", "all_params_w_prior"],
            default="False",
            help="whether and how to update the clusters params (e.g., center) during the AE training"
        )
        return parser
