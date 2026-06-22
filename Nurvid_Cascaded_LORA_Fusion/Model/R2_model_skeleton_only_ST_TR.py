import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_init(module):
    n = module.out_channels
    for k in module.kernel_size:
        n = n * k
    module.weight.data.normal_(0, math.sqrt(2.0 / n))


class Unit2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0.0, bias=True):
        super().__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.dropout = nn.Dropout(dropout, inplace=False)
        conv_init(self.conv)

    def forward(self, x):
        return self.relu(self.bn(self.conv(self.dropout(x))))


class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, use_local_bn=False, kernel_size=1, stride=1, mask_learning=False):
        super().__init__()
        self.V = A.size()[-1]
        self.A = A.clone().view(-1, self.V, self.V)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mask_learning = mask_learning
        self.num_A = self.A.size()[0]
        self.use_local_bn = use_local_bn

        self.conv_list = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(kernel_size, 1),
                    padding=(int((kernel_size - 1) / 2), 0),
                    stride=(stride, 1),
                )
                for _ in range(self.num_A)
            ]
        )
        if mask_learning:
            self.mask = nn.Parameter(torch.ones(self.A.size()))
        if use_local_bn:
            self.bn = nn.BatchNorm1d(out_channels * self.V)
        else:
            self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        for conv in self.conv_list:
            conv_init(conv)

    def forward(self, x, label=None, name=None):
        n, c, t, v = x.size()
        A = self.A.to(x.device)
        if self.mask_learning:
            A = A * self.mask
        y = None
        for i, a in enumerate(A):
            xa = x.reshape(-1, v).mm(a).reshape(n, c, t, v)
            out = self.conv_list[i](xa)
            y = out if y is None else y + out
        if self.use_local_bn:
            y = y.permute(0, 1, 3, 2).contiguous().view(n, self.out_channels * v, t)
            y = self.bn(y)
            y = y.view(n, self.out_channels, v, t).permute(0, 1, 3, 2)
        else:
            y = self.bn(y)
        return self.relu(y)


class spatial_attention(nn.Module):
    def __init__(
        self,
        in_channels,
        dk,
        dv,
        Nh,
        relative,
        A,
        more_channels,
        drop_connect,
        adjacency,
        num,
        num_point,
        stride=1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.dk = dk
        self.dv = dv
        self.Nh = Nh
        self.relative = relative
        self.num_point = num_point
        self.more_channels = more_channels
        self.drop_connect = drop_connect
        self.adjacency = adjacency
        self.num = num
        self.A = A[0] + A[1] + A[2]
        if adjacency:
            self.mask = nn.Parameter(torch.ones(self.A.size()))
        if more_channels:
            self.qkv_conv = nn.Conv2d(in_channels, (2 * dk + dv) * Nh // num, kernel_size=1, stride=stride)
            self.attn_out = nn.Conv2d(dv * Nh // num, dv, kernel_size=1)
        else:
            self.qkv_conv = nn.Conv2d(in_channels, 2 * dk + dv, kernel_size=1, stride=stride)
            self.attn_out = nn.Conv2d(dv, dv, kernel_size=1)
        if relative:
            rel_dim = dk // num if more_channels else dk // Nh
            self.key_rel = nn.Parameter(torch.randn(((num_point ** 2) - num_point, rel_dim), requires_grad=True))
            self.key_rel_diagonal = nn.Parameter(torch.randn((1, rel_dim), requires_grad=True))

    def split_heads_2d(self, x, Nh):
        B, channels, T, V = x.size()
        return torch.reshape(x, (B, Nh, channels // Nh, T, V))

    def combine_heads_2d(self, x):
        batch, Nh, dv, T, V = x.size()
        return torch.reshape(x, (batch, Nh * dv, T, V))

    def compute_flat_qkv(self, x):
        qkv = self.qkv_conv(x)
        N, _, T, V = qkv.size()
        if self.more_channels:
            q, k, v = torch.split(qkv, [self.dk * self.Nh // self.num, self.dk * self.Nh // self.num, self.dv * self.Nh // self.num], dim=1)
        else:
            q, k, v = torch.split(qkv, [self.dk, self.dk, self.dv], dim=1)
        q = self.split_heads_2d(q, self.Nh)
        k = self.split_heads_2d(k, self.Nh)
        v = self.split_heads_2d(v, self.Nh)
        dkh = self.dk // self.Nh
        q = q * (dkh ** -0.5)
        if self.more_channels:
            flat_q = torch.reshape(q, (N, self.Nh, self.dk // self.num, T * V))
            flat_k = torch.reshape(k, (N, self.Nh, self.dk // self.num, T * V))
            flat_v = torch.reshape(v, (N, self.Nh, self.dv // self.num, T * V))
        else:
            flat_q = torch.reshape(q, (N, self.Nh, dkh, T * V))
            flat_k = torch.reshape(k, (N, self.Nh, dkh, T * V))
            flat_v = torch.reshape(v, (N, self.Nh, self.dv // self.Nh, T * V))
        return flat_q, flat_k, flat_v, q

    def rel_to_abs(self, rel_logits, rel_logits_diagonal):
        B, V = rel_logits_diagonal.size()
        rel_logits = torch.reshape(rel_logits, (B, V - 1, V))
        row_pad = torch.zeros(B, 1, V).to(rel_logits)
        rel_logits = torch.cat((rel_logits, row_pad), dim=1)
        rel_logits_diagonal = torch.reshape(rel_logits_diagonal, (B, V, 1))
        rel_logits = torch.cat((rel_logits_diagonal, rel_logits), dim=2)
        rel_logits = torch.reshape(rel_logits, (B, V + 1, V))
        return torch.reshape(rel_logits[:, :V, :], (B, V, V))

    def relative_logits(self, q):
        B, Nh, dk, T, V = q.size()
        q = torch.transpose(q, 2, 4).transpose(2, 3)
        q_first = q.unsqueeze(4).expand((B, Nh, T, V, V - 1, dk))
        q_first = torch.reshape(q_first, (B * Nh * T, -1, dk))
        q = torch.reshape(q, (B * Nh * T, V, dk))
        param_diagonal = self.key_rel_diagonal.expand((V, dk))
        rel_logits = torch.einsum("bmd,md->bm", q_first, self.key_rel)
        rel_logits_diagonal = torch.einsum("bmd,md->bm", q, param_diagonal)
        rel_logits = self.rel_to_abs(rel_logits, rel_logits_diagonal)
        return torch.reshape(rel_logits, (-1, Nh, V, V))

    def forward(self, x, label=None, name=None):
        B, _, T, V = x.size()
        flat_q, flat_k, flat_v, q = self.compute_flat_qkv(x)
        logits = torch.matmul(flat_q.transpose(2, 3), flat_k)
        if self.adjacency:
            A = self.A.to(x.device)
            logits = logits.reshape(-1, V, V)
            A = (A * self.mask).unsqueeze(0).expand(logits.shape[0], V, V)
            logits = (logits + A).reshape(B, self.Nh, V, V)
        if self.relative:
            logits = logits + self.relative_logits(q)
        weights = F.softmax(logits, dim=-1)
        attn_out = torch.matmul(weights, flat_v.transpose(2, 3))
        if self.more_channels:
            attn_out = torch.reshape(attn_out, (B, self.Nh, T, V, self.dv // self.num))
        else:
            attn_out = torch.reshape(attn_out, (B, self.Nh, T, V, self.dv // self.Nh))
        attn_out = attn_out.permute(0, 1, 4, 2, 3)
        attn_out = self.combine_heads_2d(attn_out)
        return self.attn_out(attn_out)


class gcn_unit_attention(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        incidence,
        num,
        dv_factor,
        dk_factor,
        Nh,
        relative,
        only_attention,
        more_channels,
        drop_connect,
        data_normalization,
        skip_conn,
        adjacency,
        num_point,
    ):
        super().__init__()
        self.incidence = incidence.clone().view(-1, incidence.size()[-1], incidence.size()[-1])
        self.relu = nn.ReLU(inplace=False)
        self.in_channels = in_channels
        self.more_channels = more_channels
        self.data_normalization = data_normalization
        self.skip_conn = skip_conn
        self.num_point = num_point
        self.adjacency = adjacency
        if not only_attention:
            self.out_channels = out_channels - int(out_channels * dv_factor)
        else:
            self.out_channels = out_channels
        self.data_bn = nn.BatchNorm1d(in_channels * num_point)
        self.bn = nn.BatchNorm2d(out_channels)
        self.only_attention = only_attention

        if not only_attention:
            self.g_convolutions = nn.ModuleList(
                [
                    nn.Conv2d(in_channels, self.out_channels, kernel_size=(1, 1), stride=(1, 1))
                    for _ in range(self.incidence.size()[0])
                ]
            )
            for conv in self.g_convolutions:
                conv_init(conv)

        self.attention_conv = spatial_attention(
            in_channels=in_channels,
            dk=int(out_channels * dk_factor),
            dv=int(out_channels if only_attention else out_channels * dv_factor),
            Nh=Nh,
            relative=relative,
            A=self.incidence,
            num=num,
            more_channels=more_channels,
            drop_connect=drop_connect,
            adjacency=adjacency,
            num_point=num_point,
        )

    def forward(self, x, label=None, name=None):
        N, C, T, V = x.size()
        x_sum = x
        if self.data_normalization:
            x = x.permute(0, 1, 3, 2).reshape(N, C * V, T)
            x = self.data_bn(x)
            x = x.reshape(N, C, V, T).permute(0, 1, 3, 2)
        incidence = self.incidence.to(x.device)
        xa = x.permute(0, 2, 1, 3).reshape(-1, C, 1, V)
        attn_out = self.attention_conv(xa, label, name)
        attn_out = attn_out.reshape(N, T, -1, V).permute(0, 2, 1, 3)
        if not self.only_attention:
            y = None
            for i, partition in enumerate(incidence):
                xp = x.reshape(-1, V).mm(partition.float()).reshape(N, C, T, V)
                out = self.g_convolutions[i](xp)
                y = out if y is None else y + out
            y = torch.cat((y, attn_out), dim=1)
        else:
            y = attn_out + x_sum if self.skip_conn and self.in_channels == self.out_channels else attn_out
        return self.relu(self.bn(y))


def normalize_digraph(A):
    Dl = np.sum(A, 0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node))
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    return np.dot(A, Dn)


def edge2mat(link, num_node):
    A = np.zeros((num_node, num_node))
    for i, j in link:
        A[j, i] = 1
    return A


class NurViDGraph:
    def __init__(self, num_point):
        self.num_node = num_point
        self.self_link = [(i, i) for i in range(num_point)]
        body_edges = [
            (0, 1), (0, 2), (1, 3), (2, 4),
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16),
            (15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22),
        ]
        face_offset = 23
        face_edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8)]
        face_edges = [(face_offset + i, face_offset + j) for i, j in face_edges]
        left_hand_offset = 32
        right_hand_offset = 47
        hand_edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (0, 10), (10, 11), (11, 12), (0, 13), (13, 14)]
        left_hand_edges = [(left_hand_offset + i, left_hand_offset + j) for i, j in hand_edges]
        right_hand_edges = [(right_hand_offset + i, right_hand_offset + j) for i, j in hand_edges]
        connectors = [(0, face_offset), (9, left_hand_offset), (10, right_hand_offset)]
        inward = body_edges + face_edges + left_hand_edges + right_hand_edges + connectors
        inward = [(i, j) for i, j in inward if i < num_point and j < num_point]
        outward = [(j, i) for i, j in inward]
        I = edge2mat(self.self_link, num_point)
        In = normalize_digraph(edge2mat(inward, num_point))
        Out = normalize_digraph(edge2mat(outward, num_point))
        self.A = np.stack((I, In, Out))


class TCN_GCN_unit(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        A,
        attention,
        only_attention,
        relative,
        dv,
        dk,
        Nh,
        num,
        num_point,
        more_channels,
        drop_connect,
        starting_ch,
        all_layers,
        adjacency,
        data_normalization,
        skip_conn,
        layer=0,
        kernel_size=9,
        stride=1,
        dropout=0.5,
        use_local_bn=False,
        mask_learning=False,
    ):
        super().__init__()
        if out_channel >= starting_ch and attention or (all_layers and attention):
            self.gcn1 = gcn_unit_attention(
                in_channel,
                out_channel,
                incidence=A,
                num=num,
                dv_factor=dv,
                dk_factor=dk,
                Nh=Nh,
                relative=relative,
                only_attention=only_attention,
                more_channels=more_channels,
                drop_connect=drop_connect,
                data_normalization=data_normalization,
                skip_conn=skip_conn,
                adjacency=adjacency,
                num_point=num_point,
            )
        else:
            self.gcn1 = unit_gcn(in_channel, out_channel, A, use_local_bn=use_local_bn, mask_learning=mask_learning)

        self.tcn1 = Unit2D(out_channel, out_channel, kernel_size=kernel_size, dropout=dropout, stride=stride)
        self.down1 = Unit2D(in_channel, out_channel, kernel_size=1, stride=stride) if (in_channel != out_channel or stride != 1) else None

    def forward(self, x, label=None, name=None):
        return self.tcn1(self.gcn1(x, label, name)) + (x if self.down1 is None else self.down1(x))


class OriginalSTTRSpatialModel(nn.Module):
    def __init__(
        self,
        channel,
        num_class,
        window_size,
        num_point,
        num_person=1,
        use_data_bn=True,
        mask_learning=False,
        use_local_bn=False,
        dropout=0.5,
        more_channels=False,
        drop_connect=False,
        adjacency=True,
        data_normalization=True,
        skip_conn=True,
        dv=0.25,
        dk=0.25,
        Nh=8,
        n=4,
        attention=True,
        only_attention=True,
        relative=True,
        all_layers=False,
    ):
        super().__init__()
        self.graph = NurViDGraph(num_point)
        self.A = torch.from_numpy(self.graph.A.astype(np.float32))
        self.num_class = num_class
        self.use_data_bn = use_data_bn
        self.M_dim_bn = True
        self.all_layers = all_layers
        self.concat_original = False
        self.double_channel = False
        self.starting_ch = 128 if not all_layers else 64
        self.data_bn = nn.BatchNorm1d(channel * num_point * num_person) if self.M_dim_bn else nn.BatchNorm1d(channel * num_point)
        backbone_config = [(64, 64, 1), (64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 256, 1)]

        self.gcn0 = unit_gcn(channel, 64, self.A, use_local_bn=use_local_bn, mask_learning=mask_learning)
        self.tcn0 = Unit2D(64, 64, kernel_size=9)

        kwargs = dict(
            A=self.A,
            attention=attention,
            only_attention=only_attention,
            relative=relative,
            dv=dv,
            dk=dk,
            Nh=Nh,
            num=n,
            num_point=num_point,
            more_channels=more_channels,
            drop_connect=drop_connect,
            starting_ch=self.starting_ch,
            all_layers=all_layers,
            adjacency=adjacency,
            data_normalization=data_normalization,
            skip_conn=skip_conn,
            dropout=dropout,
            use_local_bn=use_local_bn,
            mask_learning=mask_learning,
        )

        self.backbone = nn.ModuleList(
            [
                TCN_GCN_unit(in_c, out_c, stride=stride, layer=i, **kwargs)
                for i, (in_c, out_c, stride) in enumerate(backbone_config)
            ]
        )
        backbone_out_c = backbone_config[-1][1]
        self.person_bn = nn.BatchNorm1d(backbone_out_c)
        self.fcn = nn.Conv1d(backbone_out_c, num_class, kernel_size=1)
        conv_init(self.fcn)
        self.feature_dim = backbone_out_c

    def forward_features(self, x, label=None, name="nurvid"):
        N, C, T, V, M = x.size()
        if self.use_data_bn:
            x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
            x = self.data_bn(x)
            x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
        else:
            x = x.permute(0, 4, 1, 2, 3).contiguous().view(N * M, C, T, V)

        x = self.gcn0(x, label, name)
        x = self.tcn0(x)
        for m in self.backbone:
            x = m(x, label, name)
        x = F.avg_pool2d(x, kernel_size=(1, V))
        c = x.size(1)
        t = x.size(2)
        x = x.view(N, M, c, t).mean(dim=1).view(N, c, t)
        x = F.avg_pool1d(x, kernel_size=x.size(2))
        x = x.squeeze(-1)
        return x

    def forward(self, x, label=None, name="nurvid"):
        x = self.forward_features(x, label=label, name=name)
        x = x.unsqueeze(-1)
        x = self.fcn(x)
        x = F.avg_pool1d(x, x.size()[2:])
        return x.view(x.size(0), self.num_class)


def _load_checkpoint_state(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    cleaned = {}
    for key, value in checkpoint.items():
        new_key = key
        for prefix in ("module.", "model."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = value
    return cleaned


class SkeletonOnlySTTR(nn.Module):
    def __init__(self, num_frames, num_persons, num_keypoints, in_chans, num_classes=177, pretrained_weights_path=None):
        super().__init__()
        self.base_model = OriginalSTTRSpatialModel(
            channel=in_chans,
            num_class=num_classes,
            window_size=num_frames,
            num_point=num_keypoints,
            num_person=num_persons,
            use_data_bn=True,
        )
        self.feature_dim = self.base_model.feature_dim
        if pretrained_weights_path:
            self.load_partial_pretrained(pretrained_weights_path)

    def load_partial_pretrained(self, checkpoint_path):
        checkpoint_state = _load_checkpoint_state(checkpoint_path)
        model_state = self.base_model.state_dict()
        matched_state = {}
        skipped = []
        for key, value in checkpoint_state.items():
            if key not in model_state:
                skipped.append((key, "missing_key"))
                continue
            if model_state[key].shape != value.shape:
                skipped.append((key, f"shape_mismatch {tuple(value.shape)} != {tuple(model_state[key].shape)}"))
                continue
            matched_state[key] = value
        model_state.update(matched_state)
        self.base_model.load_state_dict(model_state, strict=False)
        print(f"Loaded {len(matched_state)} pretrained ST-TR tensors from {checkpoint_path}")
        if skipped:
            print(f"Skipped {len(skipped)} pretrained tensors due to missing keys or shape mismatch")
            for key, reason in skipped[:20]:
                print(f"  skipped: {key} ({reason})")
            if len(skipped) > 20:
                print(f"  ... and {len(skipped) - 20} more")

    def forward(self, skeleton_inputs):
        x = skeleton_inputs.permute(0, 4, 1, 3, 2).contiguous()
        return self.base_model(x)

    def forward_features(self, skeleton_inputs):
        x = skeleton_inputs.permute(0, 4, 1, 3, 2).contiguous()
        return self.base_model.forward_features(x)
