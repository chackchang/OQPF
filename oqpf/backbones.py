import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.layers import DropPath, trunc_normal_

# Optional compiled CUDA extensions.  On Windows 7 / portable builds they are
# usually absent, so both fall back to pure-PyTorch implementations below.
try:  # pragma: no cover - depends on the deployment environment
    from pointnet2_ops import pointnet2_utils as _PN2_CUDA
except ImportError:  # pragma: no cover
    _PN2_CUDA = None

try:  # pragma: no cover
    from knn_cuda import KNN
except ImportError:  # pragma: no cover
    KNN = None

from oqpf.pointnet2_utils import farthest_point_sample, index_points
from oqpf.point_ops import _knn_indices


def _layer_scale(block, name: str):
    for attr in (name, name.replace("ls", "gamma_")):
        value = getattr(block, attr, None)
        if value is not None:
            return value
    return None


def _masked_attention(attn, x, key_mask):
    """Run a timm Attention with a boolean key mask [B,N] (True = keep)."""
    b, n, c = x.shape
    qkv = attn.qkv(x).reshape(
        b, n, 3, attn.num_heads, c // attn.num_heads
    ).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    scale = getattr(attn, "scale", (c // attn.num_heads) ** -0.5)
    logits = (q * scale) @ k.transpose(-2, -1)
    logits = logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
    probs = logits.softmax(dim=-1)
    if getattr(attn, "attn_drop", None) is not None:
        probs = attn.attn_drop(probs)
    out = (probs @ v).transpose(1, 2).reshape(b, n, c)
    out = attn.proj(out)
    if getattr(attn, "proj_drop", None) is not None:
        out = attn.proj_drop(out)
    return out


def _apply_layer_scale(block, name, y):
    scale = _layer_scale(block, name)
    if scale is None:
        return y
    return scale(y) if callable(scale) else y * scale


def _masked_block(block, x, key_mask):
    y = block.norm1(x)
    y = _masked_attention(block.attn, y, key_mask)
    y = _apply_layer_scale(block, "ls1", y)
    dp1 = getattr(block, "drop_path1", None)
    x = x + (dp1(y) if dp1 is not None else block.drop_path(y))

    y = block.norm2(x)
    y = block.mlp(y)
    y = _apply_layer_scale(block, "ls2", y)
    dp2 = getattr(block, "drop_path2", None)
    x = x + (dp2(y) if dp2 is not None else block.drop_path(y))
    return x

class Model(torch.nn.Module):

    def __init__(self, device, rgb_backbone_name='vit_base_patch8_224_dino', out_indices=None, checkpoint_path='',
                 rgb_pretrained=True,
                 pool_last=False, xyz_backbone_name='Point_MAE', group_size=128, num_group=1024,
                 point_ckpt_path='checkpoints/pointmae_pretrain.pth'):
        super().__init__()
        # 'vit_base_patch8_224_dino'
        # Determine if to output features.
        self.device = device

        kwargs = {'features_only': True if out_indices else False}
        if out_indices:
            kwargs.update({'out_indices': out_indices})

        ## RGB backbone
        # If a manual checkpoint is given, build without timm's auto-download
        # and load it ourselves (official DINO and timm checkpoints differ).
        self.rgb_backbone = timm.create_model(
            model_name=rgb_backbone_name,
            pretrained=rgb_pretrained and not bool(checkpoint_path),
            checkpoint_path='',
            **kwargs,
        )
        if checkpoint_path:
            self._load_rgb_checkpoint(checkpoint_path)
        
        ## XYZ backbone
        
        if xyz_backbone_name=='Point_MAE':
            self.xyz_backbone=PointTransformer(group_size=group_size, num_group=num_group)
            if point_ckpt_path:
                self.xyz_backbone.load_model_from_ckpt(point_ckpt_path)
        elif xyz_backbone_name=='Point_Bert':
            self.xyz_backbone=PointTransformer(group_size=group_size, num_group=num_group, encoder_dims=256)
            if point_ckpt_path:
                self.xyz_backbone.load_model_from_pb_ckpt(point_ckpt_path)



    def _load_rgb_checkpoint(self, path: str) -> None:
        """Load a manually downloaded RGB checkpoint.

        Accepts a plain state_dict, a timm checkpoint (``state_dict``), or the
        official DINO checkpoint (``model`` / ``teacher``). Common
        ``module.`` / ``backbone.`` prefixes are stripped.
        """
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file

            state_dict = load_file(path)
        else:
            ckpt = torch.load(path, map_location="cpu")
            if isinstance(ckpt, dict):
                for key in ("state_dict", "model", "state_dict_ema"):
                    if key in ckpt:
                        state_dict = ckpt[key]
                        break
                else:
                    state_dict = ckpt
            else:
                state_dict = ckpt

        cleaned = {}
        for key, value in state_dict.items():
            for prefix in ("module.", "backbone."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            cleaned[key] = value

        incompatible = self.rgb_backbone.load_state_dict(cleaned, strict=False)
        print(
            f"[RGB] loaded {path} "
            f"(missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)})"
        )

    def forward_rgb_features(self, x, keep_mask=None):
        """DINO global self-attention on the kept patch tokens.

        ``keep_mask`` is a ``[B, 28, 28]`` / ``[B, 1, 28, 28]`` bool mask.  When
        given, only CLS + kept patch tokens enter the transformer blocks; the
        removed tokens never take part in any attention.  The output is a dense
        ``[B, C, 28, 28]`` map with zeros at the dropped positions.
        """
        x = self.rgb_backbone.patch_embed(x)
        x = self.rgb_backbone._pos_embed(x)
        x = self.rgb_backbone.norm_pre(x)

        if keep_mask is None:
            if self.rgb_backbone.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint_seq(self.rgb_backbone.blocks, x)
            else:
                x = self.rgb_backbone.blocks(x)
            x = self.rgb_backbone.norm(x)
            return x[:, 1:].permute(0, 2, 1).reshape(x.shape[0], -1, 28, 28)

        b = x.shape[0]
        cls = x[:, :1]
        tokens = x[:, 1:]
        n = tokens.shape[1]
        h = w = int(round(n ** 0.5))
        if h * w != n:
            raise ValueError(f"token count {n} is not a square patch grid")
        keep = keep_mask.reshape(b, -1).bool()
        out = tokens.new_zeros(tokens.shape)
        for i in range(b):
            idx = keep[i].nonzero(as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            seq = torch.cat([cls[i : i + 1], tokens[i : i + 1, idx]], dim=1)
            seq = self.rgb_backbone.blocks(seq)
            seq = self.rgb_backbone.norm(seq)
            out[i, idx] = seq[0, 1:]
        return out.permute(0, 2, 1).reshape(b, -1, h, w)

    def forward_rgb_tokens(self, patches, patch_coords, token_mask=None,
                           grid_size=None):
        """DINO forward on native 8x8 patches.

        ``patches``       [B,N,3,8,8]
        ``patch_coords``  [B,N,2] global (gy,gx) in the calibration image grid
        ``token_mask``    [B,N] bool, False = padding
        ``grid_size``     (Gy,Gx) of the full native grid

        Returns patch tokens ``[B,N,D]`` (CLS excluded).  Positional encoding
        is sampled from the pretrained 28x28 grid at the token's *global*
        normalized coordinate, which is equivalent to bicubic-interpolating
        the full 390x512 position map but without materializing it.
        """
        b, n, c, ph, pw = patches.shape
        if ph != 8 or pw != 8:
            raise ValueError(f"native patches must be 8x8, got {ph}x{pw}")
        if token_mask is None:
            token_mask = torch.ones(
                (b, n), dtype=torch.bool, device=patches.device
            )
        if grid_size is None:
            gy = int(patch_coords[..., 0].max().item()) + 1
            gx = int(patch_coords[..., 1].max().item()) + 1
        else:
            gy, gx = int(grid_size[0]), int(grid_size[1])

        pe = self.rgb_backbone.patch_embed
        x = pe.proj(patches.reshape(b * n, c, ph, pw))
        x = x.flatten(2).transpose(1, 2)              # [B*N,1,D]
        if getattr(pe, "norm", None) is not None:
            x = pe.norm(x)
        x = x.reshape(b, n, -1)

        pos_embed = getattr(self.rgb_backbone, "pos_embed", None)
        if pos_embed is not None and pos_embed.dim() == 4:
            cls_pos = None
            patch_pos = pos_embed
        elif pos_embed is not None:
            p = int(round(pos_embed.shape[1] ** 0.5))
            if pos_embed.shape[1] == 1 + p * p:
                cls_pos = pos_embed[:, :1]
                patch_pos = pos_embed[:, 1:].reshape(
                    1, p, p, pos_embed.shape[-1]
                )
            else:
                cls_pos = None
                patch_pos = pos_embed.reshape(
                    1, p, p, pos_embed.shape[-1]
                )
            patch_pos = patch_pos.permute(0, 3, 1, 2).contiguous()
            coords = patch_coords.to(patch_pos.dtype)
            nx = 2.0 * (coords[..., 1] + 0.5) / float(gx) - 1.0
            ny = 2.0 * (coords[..., 0] + 0.5) / float(gy) - 1.0
            grid = torch.stack([nx, ny], dim=-1).unsqueeze(2)
            pos_tokens = F.grid_sample(
                patch_pos.expand(b, -1, -1, -1),
                grid,
                mode="bicubic",
                padding_mode="border",
                align_corners=False,
            )                                        # [B,D,N,1]
            pos_tokens = pos_tokens.squeeze(-1).transpose(1, 2)
        else:
            cls_pos = None
            pos_tokens = torch.zeros_like(x)

        cls = getattr(self.rgb_backbone, "cls_token", None)
        if cls is not None:
            cls = cls.expand(b, -1, -1)
            if cls_pos is not None:
                cls = cls + cls_pos
        else:
            cls = torch.zeros(
                (b, 1, x.shape[-1]), dtype=x.dtype, device=x.device
            )
        x = torch.cat([cls, x + pos_tokens], dim=1)
        if getattr(self.rgb_backbone, "norm_pre", None) is not None:
            x = self.rgb_backbone.norm_pre(x)

        key_mask = torch.cat([
            torch.ones((b, 1), dtype=torch.bool, device=x.device),
            token_mask.bool(),
        ], dim=1)
        all_valid = bool(key_mask.all())
        for block in self.rgb_backbone.blocks:
            x = block(x) if all_valid else _masked_block(block, x, key_mask)
        x = self.rgb_backbone.norm(x)
        return x[:, 1:]

    def forward(self, rgb, xyz, keep_mask=None):

        rgb_features = self.forward_rgb_features(rgb, keep_mask=keep_mask)

        xyz_features, center, ori_idx, center_idx = self.xyz_backbone(xyz)

        return rgb_features, xyz_features, center, ori_idx, center_idx



def fps(data, number):
    '''
        data B N 3
        number int
    '''
    if _PN2_CUDA is not None:
        fps_idx = _PN2_CUDA.furthest_point_sample(data, number)
        fps_data = _PN2_CUDA.gather_operation(
            data.transpose(1, 2).contiguous(), fps_idx
        ).transpose(1, 2).contiguous()
    else:
        # Pure-PyTorch fallback for portable builds without pointnet2_ops.
        fps_idx = farthest_point_sample(data, number)
        fps_data = index_points(data, fps_idx)
    return fps_data, fps_idx

class Group(nn.Module):
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        # knn_cuda is optional; the pure-PyTorch chunked cdist path is used
        # when the compiled extension is unavailable.
        self.knn = (
            KNN(k=self.group_size, transpose_mode=True)
            if KNN is not None else None
        )

    def forward(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        if num_points < self.group_size:
            raise ValueError(
                f"Point-MAE needs at least group_size={self.group_size} points "
                f"for kNN, got {num_points}.  Check the union mask and the "
                "point/SDK alignment before training."
            )
        # Token dropping can remove points, so never ask FPS for more centres
        # than there are points.  The transformer handles a variable G.
        number = min(self.num_group, num_points)
        # fps the centers out
        center, center_idx = fps(xyz.contiguous(), number)  # B G 3
        # kNN to get the neighbourhood (CUDA kernel when available).
        if self.knn is not None:
            _, idx = self.knn(xyz, center)  # B G M
        else:
            idx = _knn_indices(xyz, center, self.group_size)
        assert idx.size(1) == number
        assert idx.size(2) == self.group_size
        ori_idx = idx
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.reshape(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.reshape(batch_size, number, self.group_size, 3).contiguous()
        # normalize
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center, ori_idx, center_idx


class Encoder(nn.Module):
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        feature = self.first_conv(point_groups.transpose(2, 1))
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
        feature = self.second_conv(feature)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]
        return feature_global.reshape(bs, g, self.encoder_channel)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TransformerEncoder(nn.Module):
    """ Transformer Encoder without hierarchical structure
    """

    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
        super().__init__()

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])

    def forward(self, x, pos):
        feature_list = []
        fetch_idx = [3, 7, 11]
        for i, block in enumerate(self.blocks):
            x = block(x + pos)
            if i in fetch_idx:
                feature_list.append(x)
        return feature_list


class PointTransformer(nn.Module):
    def __init__(self, group_size=128, num_group=1024, encoder_dims=384):
        super().__init__()

        self.trans_dim = 384
        self.depth = 12
        self.drop_path_rate = 0.1
        self.num_heads = 6

        self.group_size = group_size
        self.num_group = num_group
        # grouper
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        # define the encoder
        self.encoder_dims = encoder_dims
        if self.encoder_dims != self.trans_dim:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
            self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))
            self.reduce_dim = nn.Linear(self.encoder_dims,  self.trans_dim)
        self.encoder = Encoder(encoder_channel=self.encoder_dims)
        # bridge encoder and transformer

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads
        )

        self.norm = nn.LayerNorm(self.trans_dim)

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path, map_location="cpu")
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder'):
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)
            missing = len(incompatible.missing_keys)
            unexpected = len(incompatible.unexpected_keys)
            if missing or unexpected:
                print(
                    f"[PointTransformer] loaded {bert_ckpt_path} "
                    f"(missing={missing}, unexpected={unexpected})"
                )
            else:
                print(f"[PointTransformer] loaded {bert_ckpt_path} (all keys matched)")

    def load_model_from_pb_ckpt(self, bert_ckpt_path):
        ckpt = torch.load(bert_ckpt_path, map_location="cpu")
        base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}
        for k in list(base_ckpt.keys()):
            if k.startswith('transformer_q') and not k.startswith('transformer_q.cls_head'):
                base_ckpt[k[len('transformer_q.'):]] = base_ckpt[k]
            elif k.startswith('base_model'):
                base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
            del base_ckpt[k]

        incompatible = self.load_state_dict(base_ckpt, strict=False)

        if incompatible.missing_keys:
            print('missing_keys')
            print(
                    incompatible.missing_keys
                )
        if incompatible.unexpected_keys:
            print('unexpected_keys')
            print(
                    incompatible.unexpected_keys

                )
                
        print(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}')


    def forward(self, pts):
        if self.encoder_dims != self.trans_dim:
            B,C,N = pts.shape
            pts = pts.transpose(-1, -2) # B N 3
            # divide the point clo  ud in the same form. This is important
            neighborhood,  center, ori_idx, center_idx = self.group_divider(pts)
            # # generate mask
            # bool_masked_pos = self._mask_center(center, no_mask = False) # B G
            # encoder the input cloud blocks
            group_input_tokens = self.encoder(neighborhood)  #  B G N
            group_input_tokens = self.reduce_dim(group_input_tokens)
            # prepare cls
            cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)  
            cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)  
            # add pos embedding
            pos = self.pos_embed(center)
            # final input
            x = torch.cat((cls_tokens, group_input_tokens), dim=1)
            pos = torch.cat((cls_pos, pos), dim=1)
            # transformer
            feature_list = self.blocks(x, pos)
            feature_list = [self.norm(x)[:,1:].transpose(-1, -2).contiguous() for x in feature_list]
            x = torch.cat((feature_list[0],feature_list[1],feature_list[2]), dim=1) #1152
            return x, center, ori_idx, center_idx 
        else:
            B, C, N = pts.shape
            pts = pts.transpose(-1, -2)  # B N 3
            # divide the point clo  ud in the same form. This is important
            neighborhood, center, ori_idx, center_idx = self.group_divider(pts)

            group_input_tokens = self.encoder(neighborhood)  # B G N

            pos = self.pos_embed(center)
            # final input
            x = group_input_tokens
            # transformer
            feature_list = self.blocks(x, pos)
            feature_list = [self.norm(x).transpose(-1, -2).contiguous() for x in feature_list]
            x = torch.cat((feature_list[0],feature_list[1],feature_list[2]), dim=1) #1152
            return x, center, ori_idx, center_idx
        