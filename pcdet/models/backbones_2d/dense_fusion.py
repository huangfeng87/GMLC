import torch
import torch.nn as nn
import torch.nn.functional as F

class DenseFusion(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = model_cfg.NUM_BEV_FEATURES 
    def forward(self, batch_dict):
        encoded_spconv_tensor = batch_dict['encoded_spconv_tensor'] 
        spatial_features = encoded_spconv_tensor.dense()
        voxel_bev, _ = torch.max(spatial_features, dim=2) 
        batch_dict['spatial_features'] = voxel_bev
        batch_dict['spatial_features_stride'] = 1   
        return batch_dict
