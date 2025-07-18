import math
import numpy as np
import torch
import torch.nn as nn
import torch_scatter
from mamba_ssm import Block as MambaBlock
from torch.nn import functional as F
from functools import partial

from ..model_utils.retnet_attn import Block as RetNetBlock
from ..model_utils.rwkv_cls import Block as RWKVBlock
from ..model_utils.vision_lstm2 import xLSTM_Block
from ..model_utils.ttt import TTTBlock
from ...utils.spconv_utils import replace_feature, spconv
import torch.utils.checkpoint as cp

@torch.inference_mode()
def get_window_coors_shift_v2(coords, sparse_shape, window_shape, shift=False):
    sparse_shape_z, sparse_shape_y, sparse_shape_x = sparse_shape
    win_shape_x, win_shape_y, win_shape_z = window_shape

    if shift:
        shift_x, shift_y, shift_z = win_shape_x // 2, win_shape_y // 2, win_shape_z // 2
    else:
        shift_x, shift_y, shift_z = 0, 0, 0  # win_shape_x, win_shape_y, win_shape_z

    max_num_win_x = int(np.ceil((sparse_shape_x / win_shape_x)) + 1)  # plus one here to meet the needs of shift.
    max_num_win_y = int(np.ceil((sparse_shape_y / win_shape_y)) + 1)  # plus one here to meet the needs of shift.
    max_num_win_z = int(np.ceil((sparse_shape_z / win_shape_z)) + 1)  # plus one here to meet the needs of shift.

    max_num_win_per_sample = max_num_win_x * max_num_win_y * max_num_win_z

    x = coords[:, 3] + shift_x
    y = coords[:, 2] + shift_y
    z = coords[:, 1] + shift_z

    win_coors_x = x // win_shape_x
    win_coors_y = y // win_shape_y
    win_coors_z = z // win_shape_z

    coors_in_win_x = x % win_shape_x
    coors_in_win_y = y % win_shape_y
    coors_in_win_z = z % win_shape_z

    batch_win_inds_x = coords[:, 0] * max_num_win_per_sample + win_coors_x * max_num_win_y * max_num_win_z + \
                       win_coors_y * max_num_win_z + win_coors_z
    batch_win_inds_y = coords[:, 0] * max_num_win_per_sample + win_coors_y * max_num_win_x * max_num_win_z + \
                       win_coors_x * max_num_win_z + win_coors_z

    coors_in_win = torch.stack([coors_in_win_z, coors_in_win_y, coors_in_win_x], dim=-1)

    return batch_win_inds_x, batch_win_inds_y, coors_in_win


def get_window_coors_shift_v1(coords, sparse_shape, window_shape):
    _, m, n = sparse_shape
    n2, m2, _ = window_shape

    n1 = int(np.ceil(n / n2) + 1)  # plus one here to meet the needs of shift.
    m1 = int(np.ceil(m / m2) + 1)  # plus one here to meet the needs of shift.

    x = coords[:, 3]
    y = coords[:, 2]

    x1 = x // n2
    y1 = y // m2
    x2 = x % n2
    y2 = y % m2

    return 2 * n2, 2 * m2, 2 * n1, 2 * m1, x1, y1, x2, y2


class FlattenedWindowMapping(nn.Module):
    def __init__(
            self,
            window_shape,
            group_size,
            shift,
            win_version='v2'
    ) -> None:
        super().__init__()
        self.window_shape = window_shape
        self.group_size = group_size
        self.win_version = win_version
        self.shift = shift

    def forward(self, coords: torch.Tensor, batch_size: int, sparse_shape: list):
        coords = coords.long()
        _, num_per_batch = torch.unique(coords[:, 0], sorted=False, return_counts=True)
        batch_start_indices = F.pad(torch.cumsum(num_per_batch, dim=0), (1, 0))
        num_per_batch_p = (
                torch.div(
                    batch_start_indices[1:] - batch_start_indices[:-1] + self.group_size - 1,
                    self.group_size,
                    rounding_mode="trunc",
                )
                * self.group_size
        )

        batch_start_indices_p = F.pad(torch.cumsum(num_per_batch_p, dim=0), (1, 0))
        flat2win = torch.arange(batch_start_indices_p[-1], device=coords.device)  # .to(coords.device)
        win2flat = torch.arange(batch_start_indices[-1], device=coords.device)  # .to(coords.device)

        for i in range(batch_size):
            if num_per_batch[i] != num_per_batch_p[i]:
                
                bias_index = batch_start_indices_p[i] - batch_start_indices[i]
                flat2win[
                    batch_start_indices_p[i + 1] - self.group_size + (num_per_batch[i] % self.group_size):
                    batch_start_indices_p[i + 1]
                    ] = flat2win[
                        batch_start_indices_p[i + 1]
                        - 2 * self.group_size
                        + (num_per_batch[i] % self.group_size): batch_start_indices_p[i + 1] - self.group_size
                        ] if (batch_start_indices_p[i + 1] - batch_start_indices_p[i]) - self.group_size != 0 else \
                        win2flat[batch_start_indices[i]: batch_start_indices[i + 1]].repeat(
                            (batch_start_indices_p[i + 1] - batch_start_indices_p[i]) // num_per_batch[i] + 1)[
                        : self.group_size - (num_per_batch[i] % self.group_size)] + bias_index


            win2flat[batch_start_indices[i]: batch_start_indices[i + 1]] += (
                    batch_start_indices_p[i] - batch_start_indices[i]
            )

            flat2win[batch_start_indices_p[i]: batch_start_indices_p[i + 1]] -= (
                    batch_start_indices_p[i] - batch_start_indices[i]
            )

        mappings = {"flat2win": flat2win, "win2flat": win2flat}

        get_win = self.win_version

        if get_win == 'v1':
            for shifted in [False]:
                (
                    n2,
                    m2,
                    n1,
                    m1,
                    x1,
                    y1,
                    x2,
                    y2,
                ) = get_window_coors_shift_v1(coords, sparse_shape, self.window_shape)
                vx = (n1 * y1 + (-1) ** y1 * x1) * n2 * m2 + (-1) ** y1 * (m2 * x2 + (-1) ** x2 * y2)
                vx += coords[:, 0] * sparse_shape[2] * sparse_shape[1] * sparse_shape[0]
                vy = (m1 * x1 + (-1) ** x1 * y1) * m2 * n2 + (-1) ** x1 * (n2 * y2 + (-1) ** y2 * x2)
                vy += coords[:, 0] * sparse_shape[2] * sparse_shape[1] * sparse_shape[0]
                _, mappings["x" + ("_shift" if shifted else "")] = torch.sort(vx)
                _, mappings["y" + ("_shift" if shifted else "")] = torch.sort(vy)

        elif get_win == 'v2':
            batch_win_inds_x, batch_win_inds_y, coors_in_win = get_window_coors_shift_v2(coords, sparse_shape,
                                                                                         self.window_shape, self.shift)
            vx = batch_win_inds_x * self.window_shape[0] * self.window_shape[1] * self.window_shape[2]
            vx += coors_in_win[..., 2] * self.window_shape[1] * self.window_shape[2] + coors_in_win[..., 1] * \
                  self.window_shape[2] + coors_in_win[..., 0]

            vy = batch_win_inds_y * self.window_shape[0] * self.window_shape[1] * self.window_shape[2]
            vy += coors_in_win[..., 1] * self.window_shape[0] * self.window_shape[2] + coors_in_win[..., 2] * \
                  self.window_shape[2] + coors_in_win[..., 0]

            _, mappings["x"] = torch.sort(vx)
            _, mappings["y"] = torch.sort(vy)

        elif get_win == 'v3':
            batch_win_inds_x, batch_win_inds_y, coors_in_win = get_window_coors_shift_v2(coords, sparse_shape,
                                                                                         self.window_shape)
            vx = batch_win_inds_x * self.window_shape[0] * self.window_shape[1] * self.window_shape[2]
            vx_xy = vx + coors_in_win[..., 2] * self.window_shape[1] * self.window_shape[2] + coors_in_win[..., 1] * \
                    self.window_shape[2] + coors_in_win[..., 0]
            vx_yx = vx + coors_in_win[..., 1] * self.window_shape[0] * self.window_shape[2] + coors_in_win[..., 2] * \
                    self.window_shape[2] + coors_in_win[..., 0]

            vy = batch_win_inds_y * self.window_shape[0] * self.window_shape[1] * self.window_shape[2]
            vy_xy = vy + coors_in_win[..., 2] * self.window_shape[1] * self.window_shape[2] + coors_in_win[..., 1] * \
                    self.window_shape[2] + coors_in_win[..., 0]
            vy_yx = vy + coors_in_win[..., 1] * self.window_shape[0] * self.window_shape[2] + coors_in_win[..., 2] * \
                    self.window_shape[2] + coors_in_win[..., 0]

            _, mappings["x_xy"] = torch.sort(vx_xy)
            _, mappings["y_xy"] = torch.sort(vy_xy)
            _, mappings["x_yx"] = torch.sort(vx_yx)
            _, mappings["y_yx"] = torch.sort(vy_yx)

        return mappings


class PatchMerging3D(nn.Module):
    def __init__(self, dim, out_dim=-1, down_scale=[2, 2, 2], norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim

        self.sub_conv = spconv.SparseSequential(
            spconv.SubMConv3d(dim, dim, 3, bias=False, indice_key='subm'),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

        if out_dim == -1:
            self.norm = norm_layer(dim)
        else:
            self.norm = norm_layer(out_dim)

        self.sigmoid = nn.Sigmoid()
        self.down_scale = down_scale

        self.num_points = 6 #3

    def forward(self, x, coords_shift=1):
        x = self.sub_conv(x)

        d, h, w = x.spatial_shape
        down_scale = self.down_scale


        coords = x.indices.clone()
        final_diffusion_feats = x.features.clone()

        coords[:, 3:4] = coords[:, 3:4] // down_scale[0]
        coords[:, 2:3] = coords[:, 2:3] // down_scale[1]
        coords[:, 1:2] = coords[:, 1:2] // down_scale[2]

        scale_xyz = (x.spatial_shape[0] // down_scale[2]) * (x.spatial_shape[1] // down_scale[1]) * (
                x.spatial_shape[2] // down_scale[0])
        scale_yz = (x.spatial_shape[0] // down_scale[2]) * (x.spatial_shape[1] // down_scale[1])
        scale_z = (x.spatial_shape[0] // down_scale[2])


        merge_coords = coords[:, 0].int() * scale_xyz + coords[:, 3] * scale_yz + coords[:, 2] * scale_z + coords[:, 1]

        features_expand = final_diffusion_feats

        new_sparse_shape = [math.ceil(x.spatial_shape[i] / down_scale[2 - i]) for i in range(3)]
        unq_coords, unq_inv = torch.unique(merge_coords, return_inverse=True, return_counts=False, dim=0)

        x_merge = torch_scatter.scatter_add(features_expand, unq_inv, dim=0)

        unq_coords = unq_coords.int()
        voxel_coords = torch.stack((unq_coords // scale_xyz,
                                    (unq_coords % scale_xyz) // scale_yz,
                                    (unq_coords % scale_yz) // scale_z,
                                    unq_coords % scale_z), dim=1)
        voxel_coords = voxel_coords[:, [0, 3, 2, 1]]

        x_merge = self.norm(x_merge)

        x_merge = spconv.SparseConvTensor(
            features=x_merge,
            indices=voxel_coords.int(),
            spatial_shape=new_sparse_shape,
            batch_size=x.batch_size
        )
        return x_merge, unq_inv


class PatchExpanding3D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, up_x, unq_inv):
        # z, y, x
        n, c = x.features.shape

        x_copy = torch.gather(x.features, 0, unq_inv.unsqueeze(1).repeat(1, c))
        up_x = up_x.replace_feature(up_x.features + x_copy)
        return up_x


LinearOperatorMap = {
    'Mamba': MambaBlock,
    'RWKV': RWKVBlock,
    'RetNet': RetNetBlock,
    'xLSTM': xLSTM_Block,
    'TTT': TTTBlock,
}


class LIONLayer(nn.Module):
    def __init__(self, dim, nums, window_shape, group_size, direction, shift, operator=None, layer_id=0, n_layer=0):
        super(LIONLayer, self).__init__()

        self.window_shape = window_shape
        self.group_size = group_size
        self.dim = dim
        self.direction = direction

        operator_cfg = operator.CFG
        operator_cfg['d_model'] = dim

        block_list = []
        for i in range(len(direction)):
            operator_cfg['layer_id'] = i + layer_id
            operator_cfg['n_layer'] = n_layer
            operator_cfg['with_cp'] = layer_id >= 0
            print('### use part of checkpoint!!')
            block_list.append(LinearOperatorMap[operator.NAME](**operator_cfg))

        self.blocks = nn.ModuleList(block_list)
        self.window_partition = FlattenedWindowMapping(self.window_shape, self.group_size, shift)
        

    def forward(self, x):
        mappings = self.window_partition(x.indices, x.batch_size, x.spatial_shape)
        
        for i, block in enumerate(self.blocks):
            indices = mappings[self.direction[i]]
            x_features = x.features[indices][mappings["flat2win"]]
            x_features = x_features.view(-1, self.group_size, x.features.shape[-1])

            x_features = block(x_features)

            x.features[indices] = x_features.view(-1, x_features.shape[-1])[mappings["win2flat"]]

        return x


class PositionEmbeddingLearned(nn.Module):
    """
    Absolute pos embedding, learned.
    """

    def __init__(self, input_channel, num_pos_feats):
        super().__init__()
        self.position_embedding_head = nn.Sequential(
            nn.Linear(input_channel, num_pos_feats),
            nn.BatchNorm1d(num_pos_feats),
            nn.ReLU(inplace=True),
            nn.Linear(num_pos_feats, num_pos_feats))

    def forward(self, xyz):
        position_embedding = self.position_embedding_head(xyz)
        return position_embedding


class CONVBlock(nn.Module):
    """conv block """
    def __init__(self, dim, depth, down_scales, norm_fn, batch_norm_fn, indice_key_base):
        super().__init__()
        
        self.down_scales = down_scales
        self.depth = depth
        self.encoder = nn.ModuleList()
        self.downsample_list = nn.ModuleList()
        for idx in range(depth):
            self.encoder.append(
                spconv.SparseSequential(
                    SparseBasicBlock3D(dim, dim, norm_fn=batch_norm_fn, indice_key=f'{indice_key_base}_enc{idx}_1'),
                    SparseBasicBlock3D(dim, dim, norm_fn=batch_norm_fn, indice_key=f'{indice_key_base}_enc{idx}_2')
                )
            )
            self.downsample_list.append(
                PatchMerging3D(dim, dim, down_scale=down_scales[idx], norm_layer=norm_fn)
            )
        self.decoder = nn.ModuleList()
        self.decoder_norm = nn.ModuleList()
        self.upsample_list = nn.ModuleList()
        for idx in range(depth):
            self.decoder.append(
                spconv.SparseSequential(
                    SparseBasicBlock3D(dim, dim, norm_fn=batch_norm_fn, indice_key=f'{indice_key_base}_dec{idx}_1'),
                    SparseBasicBlock3D(dim, dim, norm_fn=batch_norm_fn, indice_key=f'{indice_key_base}_dec{idx}_2')
                )
            )
            self.decoder_norm.append(norm_fn(dim))
            self.upsample_list.append(
                PatchExpanding3D(dim)
            )
    
    def forward(self, x):
        features = []
        index = []
        for idx, enc in enumerate(self.encoder):
            x = enc(x)
            features.append(x)
            x, unq_inv = self.downsample_list[idx](x)  
            index.append(unq_inv)
        
        i = 0
        for dec, norm, up_x, unq_inv, up_scale in zip(self.decoder, self.decoder_norm, features[::-1],
                                                     index[::-1], self.down_scales[::-1]):
            x = dec(x)
            x = self.upsample_list[i](x, up_x, unq_inv)
            x = replace_feature(x, norm(x.features))
            i = i + 1
            
        return x



class LIONBlock(nn.Module):
    def __init__(self, dim: int, depth: int, down_scales: list, window_shape, group_size, direction, shift=False,
                 operator=None, layer_id=0, n_layer=0):
        super().__init__()

        self.down_scales = down_scales

        self.encoder = nn.ModuleList()
        self.downsample_list = nn.ModuleList()
        self.pos_emb_list = nn.ModuleList()

        norm_fn = partial(nn.LayerNorm)

        shift = [False, shift]
        for idx in range(depth):
            self.encoder.append(LIONLayer(dim, 1, window_shape, group_size, direction, shift[idx], operator, layer_id + idx * 2, n_layer))
            self.pos_emb_list.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))
            self.downsample_list.append(PatchMerging3D(dim, dim, down_scale=down_scales[idx], norm_layer=norm_fn))

        self.decoder = nn.ModuleList()
        self.decoder_norm = nn.ModuleList()
        self.upsample_list = nn.ModuleList()
        for idx in range(depth):
            self.decoder.append(LIONLayer(dim, 1, window_shape, group_size, direction, shift[idx], operator, layer_id + 2 * (idx + depth), n_layer))
            self.decoder_norm.append(norm_fn(dim))
            
            self.upsample_list.append(PatchExpanding3D(dim))
            

    def forward(self, x):
        features = []
        index = []

        for idx, enc in enumerate(self.encoder):
            pos_emb = self.get_pos_embed(spatial_shape=x.spatial_shape, coors=x.indices[:, 1:],
                                         embed_layer=self.pos_emb_list[idx])

            x = replace_feature(x, pos_emb + x.features)  # x + pos_emb
            x = enc(x)
            features.append(x)
            x, unq_inv = self.downsample_list[idx](x)
            index.append(unq_inv)

        i = 0
        for dec, norm, up_x, unq_inv, up_scale in zip(self.decoder, self.decoder_norm, features[::-1],
                                                      index[::-1], self.down_scales[::-1]):
            x = dec(x)
            x = self.upsample_list[i](x, up_x, unq_inv)
            x = replace_feature(x, norm(x.features))
            i = i + 1
        return x

    def get_pos_embed(self, spatial_shape, coors, embed_layer, normalize_pos=True):
        '''
        Args:
        coors_in_win: shape=[N, 3], order: z, y, x
        '''
        # [N,]
        window_shape = spatial_shape[::-1]  # spatial_shape:   win_z, win_y, win_x ---> win_x, win_y, win_z

        embed_layer = embed_layer
        if len(window_shape) == 2:
            ndim = 2
            win_x, win_y = window_shape
            win_z = 0
        elif window_shape[-1] == 1:
            ndim = 2
            win_x, win_y = window_shape[:2]
            win_z = 0
        else:
            win_x, win_y, win_z = window_shape
            ndim = 3

        z, y, x = coors[:, 0] - win_z / 2, coors[:, 1] - win_y / 2, coors[:, 2] - win_x / 2

        if normalize_pos:
            x = x / win_x * 2 * 3.1415  # [-pi, pi]
            y = y / win_y * 2 * 3.1415  # [-pi, pi]
            z = z / win_z * 2 * 3.1415  # [-pi, pi]

        if ndim == 2:
            location = torch.stack((x, y), dim=-1)
        else:
            location = torch.stack((x, y, z), dim=-1)
        pos_embed = embed_layer(location)

        return pos_embed


class MLPBlock(nn.Module):
    def __init__(self, input_channel, out_channel, norm_fn):
        super().__init__()
        self.mlp_layer = nn.Sequential(
            nn.Linear(input_channel, out_channel),
            norm_fn(out_channel),
            nn.GELU())

    def forward(self, x):
        mpl_feats = self.mlp_layer(x)
        return mpl_feats

def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None):
    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(),
    )
    return m


class SparseBasicBlock3D(spconv.SparseModule):
    def __init__(self, inplanes, planes, stride=1, bias=None, norm_fn=None, indice_key=None):
        super(SparseBasicBlock3D, self).__init__()

        assert norm_fn is not None
        if bias is None:
            bias = norm_fn is not None

        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))

        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))

        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))

        return out

#for waymo and nuscenes, kitti, once
class GMLC(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()

        self.model_cfg = model_cfg

        self.sparse_shape = grid_size[::-1]  # + [1, 0, 0]
        norm_fn = partial(nn.LayerNorm)
        batch_norm_fn = partial(nn.LayerNorm)

        dim = model_cfg.FEATURE_DIM
        num_layers = model_cfg.NUM_LAYERS
        depths_conv = model_cfg.DEPTHS_CONV
        depths = model_cfg.DEPTHS
        layer_down_conv = model_cfg.LAYER_DOWN_CONV
        layer_down_scales = model_cfg.LAYER_DOWN_SCALES
        direction = model_cfg.DIRECTION
        shift = model_cfg.SHIFT
        self.window_shape = model_cfg.WINDOW_SHAPE
        self.group_size = model_cfg.GROUP_SIZE
        self.layer_dim = model_cfg.LAYER_DIM
        self.linear_operator = model_cfg.OPERATOR
        
        self.n_layer = len(depths) * depths[0] * 2 * 2 + 2

        down_scale_list = [[2, 2, 2],
                           [2, 2, 2],
                           [2, 2, 1],
                           [1, 1, 2],
                           [1, 1, 2]
                           ]
        total_down_scale_list = [down_scale_list[0]]
        for i in range(len(down_scale_list) - 1):
            tmp_dow_scale = [x * y for x, y in zip(total_down_scale_list[i], down_scale_list[i + 1])]
            total_down_scale_list.append(tmp_dow_scale)

        assert num_layers == len(depths)
        assert len(layer_down_scales) == len(depths)
        assert len(layer_down_scales[0]) == depths[0]
        assert len(self.layer_dim) == len(depths)

        #position learning
        self.position_learning = spconv.SparseSequential(
            SparseBasicBlock3D(self.layer_dim[0] * 2, self.layer_dim[0] * 2, norm_fn=batch_norm_fn, indice_key='res1')
        )

        
        #mamba1
        self.linear_1 = LIONBlock(self.layer_dim[0], depths[0], layer_down_scales[0], self.window_shape[0],
                                    self.group_size[0], direction, shift=shift, operator=self.linear_operator, layer_id=0, n_layer=self.n_layer)
        
        #conv1
        self.conv_1 = CONVBlock(
            dim=self.layer_dim[0], 
            depth=depths_conv[0], 
            # depth=depths[0],
            down_scales=layer_down_conv[0],  
            # down_scales=layer_down_scales[0],
            norm_fn=norm_fn,
            batch_norm_fn=batch_norm_fn,
            indice_key_base='conv1'
        )
        self.dow1 = PatchMerging3D(self.layer_dim[0]*2, self.layer_dim[0]*2, down_scale=[1, 1, 2],
                                     norm_layer=norm_fn)
        
        # Mamba2
        self.linear_2 = LIONBlock(self.layer_dim[1], depths[1], layer_down_scales[1], self.window_shape[1],
                                    self.group_size[1], direction, shift=shift, operator=self.linear_operator, layer_id=8, n_layer=self.n_layer)
        
        # conv2
        self.conv_2 = CONVBlock(
            dim=self.layer_dim[1], 
            depth=depths_conv[1],
            # depth=depths[1],
            down_scales=layer_down_conv[1],
            # down_scales=layer_down_scales[1],
            norm_fn=norm_fn,
            batch_norm_fn=batch_norm_fn,
            indice_key_base='conv2'
        )
        self.dow2 = PatchMerging3D(self.layer_dim[1]*2, self.layer_dim[1]*2, down_scale=[1, 1, 2],
                                     norm_layer=norm_fn)

        # Mamba3
        self.linear_3 = LIONBlock(self.layer_dim[2], depths[2], layer_down_scales[2], self.window_shape[2],
                                    self.group_size[2], direction, shift=shift, operator=self.linear_operator, layer_id=16, n_layer=self.n_layer)
        
        # conv3
        self.conv_3 = CONVBlock(
            dim=self.layer_dim[2], 
            depth=depths_conv[2],
            # depth=depths[2],
            down_scales=layer_down_conv[2],
            # down_scales=layer_down_scales[2],
            norm_fn=norm_fn,
            batch_norm_fn=batch_norm_fn,
            indice_key_base='conv3'
        )
        self.dow3 = PatchMerging3D(self.layer_dim[2]*2, self.layer_dim[2]*2, down_scale=[1, 1, 2],
                                     norm_layer=norm_fn)

        # Mamba4
        self.linear_4 = LIONBlock(self.layer_dim[3], depths[3], layer_down_scales[3], self.window_shape[3],
                                    self.group_size[3], direction, shift=shift, operator=self.linear_operator, layer_id=24, n_layer=self.n_layer)
        
        #conv4
        self.conv_4 = CONVBlock(
            dim=self.layer_dim[3], 
            depth=depths_conv[3],
            # depth=depths[3],
            down_scales=layer_down_conv[3],
            # down_scales=layer_down_scales[3],
            norm_fn=norm_fn,
            batch_norm_fn=batch_norm_fn,
            indice_key_base='conv4'
        )
        self.dow4 = PatchMerging3D(self.layer_dim[3]*2, self.layer_dim[3]*2, down_scale=[1, 1, 2],
                                     norm_layer=norm_fn)

        #FFE
        self.linear_out = LIONLayer(self.layer_dim[3]*2, 1, [13, 13, 2], 256, direction=['x', 'y'], shift=shift,
                                      operator=self.linear_operator, layer_id=32, n_layer=self.n_layer)
        self.conv_out = spconv.SparseSequential(
            spconv.SparseConv3d(self.layer_dim[3]*2, self.layer_dim[3]*2, (2,3,3), stride=1, padding=(0,1,1),
                                bias=False, indice_key='spconv_down2'),
            norm_fn(self.layer_dim[3]*2),
            nn.ReLU(),
        )

        self.num_point_features = dim
    def fuse_input_with_mamba(self, input_tensor, mamba_output, method='add'):
        """
        feature fusion
        """
        if method == 'add':
            fused_features = input_tensor.features + mamba_output.features
            fused_tensor = spconv.SparseConvTensor(
                features=fused_features,
                indices=input_tensor.indices,
                spatial_shape=input_tensor.spatial_shape,
                batch_size=input_tensor.batch_size
            )
            return fused_tensor
        elif method == 'concat':
            concat_features = torch.cat([input_tensor.features, mamba_output.features], dim=1)
            
            fused_tensor = spconv.SparseConvTensor(
                features=concat_features,
                indices=input_tensor.indices,
                spatial_shape=input_tensor.spatial_shape,
                batch_size=input_tensor.batch_size
            )
            return fused_tensor
        else:
            return input_tensor


    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']
        voxel_coords = batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']

        x = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        x = self.position_learning(x)

        x_mamba, x_conv = self.split_features(x)
        x_mamba = self.linear_1(x_mamba) 
        x_conv_input = self.fuse_input_with_mamba(x_conv, x_mamba)
        x_conv = self.conv_1(x_conv_input)    
        x_fused = self.fuse_features(x_mamba, x_conv)
        x1, _ = self.dow1(x_fused)
        
        x_mamba, x_conv = self.split_features(x1)
        x_mamba = self.linear_2(x_mamba)  
        x_conv_input = self.fuse_input_with_mamba(x_conv, x_mamba)
        x_conv = self.conv_2(x_conv_input)      
        x_fused = self.fuse_features(x_mamba, x_conv)
        x_fused = replace_feature(x_fused, x_fused.features + x1.features)  
        x2, _ = self.dow2(x_fused)
        
        x_mamba, x_conv = self.split_features(x2)
        x_mamba = self.linear_3(x_mamba)  
        x_conv_input = self.fuse_input_with_mamba(x_conv, x_mamba)
        x_conv = self.conv_3(x_conv_input)     
        x_fused = self.fuse_features(x_mamba, x_conv)
        x_fused = replace_feature(x_fused, x_fused.features + x2.features) 
        x3, _ = self.dow3(x_fused)
        
        x_mamba, x_conv = self.split_features(x3)
        x_mamba = self.linear_4(x_mamba)  
        x_conv_input = self.fuse_input_with_mamba(x_conv, x_mamba)
        x_conv = self.conv_4(x_conv_input)      
        x_fused = self.fuse_features(x_mamba, x_conv)
        x_fused = replace_feature(x_fused, x_fused.features + x3.features)  
        x4, _ = self.dow4(x_fused)

        x = self.linear_out(x4)
        x = self.conv_out(x)
        batch_dict.update({
            'encoded_spconv_tensor': x,
            'encoded_spconv_tensor_stride': 1
        })

        return batch_dict
        
    def split_features(self, x):
        """channel grouping"""
        features = x.features
        half_dim = features.shape[1] // 2
        mamba_features = features[:, :half_dim]
        conv_features = features[:, half_dim:]
        x_mamba = spconv.SparseConvTensor(
            features=mamba_features,
            indices=x.indices,
            spatial_shape=x.spatial_shape,
            batch_size=x.batch_size
        )
        
        x_conv = spconv.SparseConvTensor(
            features=conv_features,
            indices=x.indices,
            spatial_shape=x.spatial_shape,
            batch_size=x.batch_size
        )
        
        return x_mamba, x_conv
    
    def fuse_features(self, x_mamba, x_conv):
        assert torch.equal(x_mamba.indices, x_conv.indices), "Indices of two branches must be the same"
        assert x_mamba.spatial_shape == x_conv.spatial_shape, "Spatial shapes of two branches must be the same"
        fused_features = torch.cat([x_mamba.features, x_conv.features], dim=1)
        # channel shuffling
        shuffled_features = self.channel_shuffle(fused_features, groups=2)
        x_fused = spconv.SparseConvTensor(
            features=shuffled_features,
            indices=x_mamba.indices,
            spatial_shape=x_mamba.spatial_shape,
            batch_size=x_mamba.batch_size
        )
        return x_fused
    
    def channel_shuffle(self, features, groups):
        """
        channel shuffling
        """
        batch_size, channels = features.shape
        channels_per_group = channels // groups
        reshaped = features.view(batch_size, groups, channels_per_group)
        transposed = reshaped.transpose(1, 2)
        shuffled_features = transposed.reshape(batch_size, -1)
        return shuffled_features
