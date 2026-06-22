# '''
# This is the Meditag Only model, that takes just the meditag data from the dataset
# and performs action recognition using meditag data only.
# '''
# import math
# from functools import partial
# from einops import rearrange
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from .model_utils import Block

# class MeditagRecogTransformer(nn.Module):
#     def __init__(self, device, meditag_frames=150, meditag_coords=3, meditag_embed=32, mdepth=4,
#                  num_heads=8, mlp_ratio=2., qkv_bias=True, qk_scale=None, op_type='cls', embed_type='lin',
#                  drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2, norm_layer=None, num_classes=6):
#         """
#         Args:
#             meditag_frames (int): input frames for meditag sensor
#             meditag_coords (int): number of coords in one meditag reading (x, y, z)
#             meditag_embed (int): embedding dimension for meditag input
#             mdepth (int): depth of meditag transformer
#             num_heads (int): number of attention heads
#             mlp_ratio (int): ratio of mlp hidden dim to embedding dim
#             qkv_bias (bool): enable bias for qkv if True
#             qk_scale (float): override default qk scale of head_dim ** -0.5 if set
#             drop_rate (float): dropout rate
#             attn_drop_rate (float): attention dropout rate
#             drop_path_rate (float): stochastic depth rate
#             norm_layer: (nn.Module): normalization layer
#             op_type (str): 'cls' or 'gap', output of transformer is cls token or global avg pool of features
#             embed_type (str): convolutional 'conv' or linear 'lin'
#             num_classes (int): number of output classes
#         """
#         super().__init__()

#         norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

#         self.op_type = op_type
#         self.embed_type = embed_type

#         print("MEDITAG Only Model!")
#         print("-------------MEDITAG-------------")
#         print(f"Frames: {meditag_frames}")
#         print(f"Embedding Dim: {meditag_embed}")
#         print(f"Depth: {mdepth}")
#         print("-------------Regularization-----------")
#         print(f"Drop Rate: {drop_rate}")
#         print(f"Attention Drop Rate: {attn_drop_rate}")
#         print(f"Drop Path Rate: {drop_path_rate}")

#         # Meditag patch and positional embeddings
#         if embed_type == 'lin':
#             self.Meditag_coords_to_embedding = nn.Linear(meditag_coords, meditag_embed)  # Linear embedding
#         else:
#             self.Meditag_coords_to_embedding = nn.Conv1d(meditag_coords, meditag_embed, 1, 1)  # Convolutional embedding
        
#         self.Meditag_pos_embed = nn.Parameter(torch.zeros(1, meditag_frames + 1, meditag_embed))  # Position embedding
#         self.meditag_token = nn.Parameter(torch.zeros(1, 1, meditag_embed))
#         self.meditag_frames = meditag_frames

#         # Stochastic depth decay rule
#         mdpr = [x.item() for x in torch.linspace(0, drop_path_rate, mdepth)]
        
#         # Meditag Transformer Blocks
#         self.Meditag_blocks = nn.ModuleList([
#             Block(
#                 dim=meditag_embed, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
#                 drop=drop_rate, attn_drop=attn_drop_rate, drop_path=mdpr[i], norm_layer=norm_layer
#             )
#             for i in range(mdepth)
#         ])

#         self.Meditag_norm = norm_layer(meditag_embed)
#         self.pos_drop = nn.Dropout(p=drop_rate)

#         # Classification head
#         self.class_head = nn.Sequential(
#             nn.LayerNorm(meditag_embed),
#             nn.Linear(meditag_embed, num_classes)
#         )

#     def Meditag_forward_features(self, x):
#         """
#         Process meditag data through the transformer.
#         """
#         b, f, c = x.shape  # Batch size, frames, coordinates
#         if self.embed_type == 'conv':
#             x = rearrange(x, '(b f) c -> (b f) c 1', b=b)  # Prepare for Conv1D
#             x = self.Meditag_coords_to_embedding(x)  # Embedding
#             x = rearrange(x, '(b f) c -> (b f) c', b=b)
#         else:
#             x = self.Meditag_coords_to_embedding(x)  # Linear embedding

#         meditag_cls_token = torch.tile(self.meditag_token, (b, 1, 1))  # Class token
#         x = torch.cat((x, meditag_cls_token), dim=1)  # Add class token

#         x += self.Meditag_pos_embed  # Add positional embeddings
#         x = self.pos_drop(x)

#         for blk in self.Meditag_blocks:
#             x = blk(x)

#         x = self.Meditag_norm(x)

#         # Extract class token
#         meditag_cls_token = x[:, -1, :] if self.op_type == 'cls' else F.adaptive_avg_pool1d(x.permute(0, 2, 1), 1).squeeze(-1)
#         return meditag_cls_token

#     def forward(self, x):
#         """
#         Forward pass for meditag-only model.
#         """
#         meditag_features = self.Meditag_forward_features(x)  # Process meditag features
#         output = self.class_head(meditag_features)  # Classification head
#         return F.log_softmax(output, dim=1)
    
#     def forward(self, inputs):
#         """
#         Forward pass for meditag-only model.
#         """
#         b,_,_,c = inputs.shape

#         #Extract skeletal signal from input
#         # x is not used here can be commented. X is skeleton
#         x = inputs[:,:, :self.num_joints, :self.joint_coords] #B x Fs x num_joints x 3

#         #Extract acc signal from input
#         #sxf = inputs[:, 0, self.num_joints:self.num_joints+self.acc_features, 0 ] #B x 1 x acc_features x 1
#         sx = inputs[:, 0 , self.num_joints+self.acc_features+self.med:, :self.acc_coords] #B x 1 x Fa x 3
#         sx = torch.reshape(sx, (b,-1,1,self.acc_coords) ) #B x Fa x 1 x 3

#         meditag_features = self.Meditag_forward_features(x)  # Process meditag features
#         output = self.class_head(meditag_features)  # Classification head
#         return F.log_softmax(output, dim=1)

'''
This is the Meditag Only model, which takes only the Meditag data from the data sample and performs action recognition using Meditag data exclusively.
'''

import math
from functools import partial
from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model_utils import Block



class ActRecogTransformer(nn.Module):
    def __init__(self, device, meditag_frames=150, meditag_coords=3, meditag_embed=32, meditag_features=18, adepth=4, 
                 num_heads=8, mlp_ratio=2., qkv_bias=True, qk_scale=None, op_type='cls', embed_type='lin', 
                 fuse_meditag_features=False, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2, 
                 norm_layer=None, num_classes=6,acc_frames=150, num_joints=29, in_chans=3, acc_coords=3, acc_embed=32, acc_features=18,acc_sig=150):
        """
        Args:
            meditag_frames (int): Number of Meditag frames for the sensor.
            meditag_coords (int): Number of coordinates in one Meditag reading (e.g., x, y, pressure = 3).
            meditag_features (int): Number of precomputed statistical features from the Meditag data.
            adepth (int): Depth of the transformer.
            num_heads (int): Number of attention heads.
            mlp_ratio (float): Ratio of MLP hidden dim to embedding dim.
            qkv_bias (bool): Enable bias for qkv if True.
            qk_scale (float): Override default qk scale of head_dim ** -0.5 if set.
            drop_rate (float): Dropout rate.
            attn_drop_rate (float): Attention dropout rate.
            drop_path_rate (float): Stochastic depth rate.
            norm_layer: Normalization layer.
            op_type (string): 'cls' or 'gap', output type of the encoder.
            embed_type (string): Convolutional ('conv') or linear ('lin') embedding.
            fuse_meditag_features (bool): Whether to fuse Meditag statistical features with raw signal.
        """
        super().__init__()

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.op_type = op_type
        self.embed_type = embed_type
        self.fuse_meditag_features = fuse_meditag_features
        self.meditag_frames = meditag_frames
        self.meditag_features = meditag_features
        self.acc_features = acc_features
        self.acc_sig = acc_sig
        self.num_joints=num_joints
        self.meditag_coords=meditag_coords

        print("MEDITAG Only Model!")
        print("-------------MEDITAG-------------")
        print("Meditag Frames: ", meditag_frames)
        print("Meditag Embed Dim: ", meditag_embed)
        print("Meditag Depth: ", adepth)

        print("-------------Regularization-----------")
        print("Drop Rate: ", drop_rate)
        print("Attn Drop Rate: ", attn_drop_rate)
        print("Drop Path Rate: ", drop_path_rate)

        # Meditag patch and positional embeddings
        if embed_type == 'lin':
            self.Meditag_coords_to_embedding = nn.Linear(meditag_coords, meditag_embed)
        else:
            self.Meditag_coords_to_embedding = nn.Conv1d(meditag_coords, meditag_embed, 1, 1)

        self.Meditag_pos_embed = nn.Parameter(torch.zeros(1, meditag_frames + 1, meditag_embed))  # +1 for class token
        self.meditag_token = nn.Parameter(torch.zeros(1, 1, meditag_embed))

        # Transformer blocks
        drop_path_rates = [x.item() for x in torch.linspace(0, drop_path_rate, adepth)]
        self.Meditag_blocks = nn.ModuleList([
            Block(dim=meditag_embed, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                  drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rates[i], norm_layer=norm_layer)
            for i in range(adepth)
        ])
        self.Meditag_norm = norm_layer(meditag_embed)

        # Meditag feature embedding
        self.meditag_features_embed = nn.Linear(meditag_features, meditag_embed)

        # Classification head
        self.class_head = nn.Sequential(
            nn.LayerNorm(meditag_embed),
            nn.Linear(meditag_embed, num_classes)
        )

    def Meditag_forward_features(self, x):
        """
        Forward pass for Meditag features.
        Args:
            x: Input tensor of shape (B, Frames, 1, Coords).
        Returns:
            Encoded feature tensor of shape (B, Embed Dim).
        """
        b, f, p, c = x.shape  # Batch size, frames, patches, coords
        x = rearrange(x, 'b f p c -> b f (p c)')  # Reshape to (B, Frames, Coords)

        if self.embed_type == 'conv':
            x = rearrange(x, '(b f) p c -> (b f) c p', b=b)
            x = self.Meditag_coords_to_embedding(x)
            x = rearrange(x, '(b f) Sa p -> b f Sa', b=b)
        else:
            x = self.Meditag_coords_to_embedding(x)

        class_token = torch.tile(self.meditag_token, (b, 1, 1))  # Add class token
        x = torch.cat((x, class_token), dim=1)
        x += self.Meditag_pos_embed
        for blk in self.Meditag_blocks:
            x = blk(x)
        x = self.Meditag_norm(x)
        return x[:, -1, :] if self.op_type == 'cls' else x.mean(dim=1)

    def forward(self, inputs):
        """
        Forward pass of the model.
        Args:
            inputs: Input tensor of shape (B, Frames, Features, Coords).
        Returns:
            Classification logits.
        """
        b, _, _, c = inputs.shape

        # Extract Meditag raw signal and features
        # meditag_features = inputs[:, 0, self.num_joints+self.acc_features:self.num_joints+self.acc_features+self.meditag_features, 0]  # Statistical features (B x Features)
        meditag_raw = inputs[:, 0, self.num_joints+self.acc_features+self.acc_sig:, :self.meditag_coords] # can use c instead of self.meditag_coords # Raw Meditag signal (B x Frames x 1 x Coords)
        meditag_raw = torch.reshape(meditag_raw, (b, -1, 1, self.meditag_coords)) # can use c instead of self.meditag_coords 

        # Forward pass
        meditag_encoded = self.Meditag_forward_features(meditag_raw)
        # meditag_features_embedded = self.meditag_features_embed(meditag_features)

        # if self.fuse_meditag_features:
        #     meditag_encoded += meditag_features_embedded

        logits = self.class_head(meditag_encoded)
        return F.log_softmax(logits, dim=1)
