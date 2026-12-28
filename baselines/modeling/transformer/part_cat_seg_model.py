"""Cost-aggregation network ("Aggregator") of PartCATSeg and its building blocks.

PartCATSegPredictor (part_cat_seg_predictor.py) builds one ``Aggregator`` and calls it with dense CLIP
image features, two sets of CLIP text embeddings and the appearance guidance from the backbone
(DINOv2 or RADIO). PartMaterialAggregator (part_material_cat_seg_predictor.py) subclasses it and adds
pathway ③ (materials) through ``forward_material``; that code lives in the other file.

Notation used in shapes throughout this file:
    B  batch size
    P  prompt templates per class (80 for the ImageNet template set)
    T  number of text classes (depends on the pathway)
    C  channels (CLIP embedding dim for features, ``hidden_dim`` = 128 for embedded costs)
    H, W  spatial size of the cost grid (24 x 24 = CLIP ViT-B/16 at 384 px)

Pipeline inside ``Aggregator.forward`` (names match the architecture figure):

    pathway ① part + object (E_po: generic part names + object names [+ BG]):
        correlation()          cosine(image, text) per template            -> (B, P, T, H, W)
        corr_embed() / conv1   7x7 conv over the P axis, 80 -> 128         -> (B, 128, T, H, W)
        layers[i]              AggregatorLayer x NUM_LAYERS:
                                 spatial Swin blocks per class, guidance (24x24) concatenated into Q, K
                                 + class attention across T, projected text concatenated into Q, K
        conv_decoder()         decoder1 (24->48, + guidance 48), decoder2 (48->96, + guidance 96), head
                                                                            -> part_obj_logit (B, T, 96, 96)

    pathway ② object-specific part (E_s: "<object>'s <part>" names [+ BG]):
        gather the aggregated ① embeddings of the class's part and of its object, concatenate (2C),
        conv_proj_feat (1x1) to the text dim, correlation_cost() against E_s -> (B, P, T, H, W)
        cost_corr_embed() / conv2  7x7 conv 80 -> 128
        (+ radio_gain * extra_specific_cost: optional dual cost volume, MODEL.RADIO.TEXT_COST)
        layers_specific_part[i], then the same conv_decoder() -> logit (B, T, 96, 96)

``layers_object`` is constructed here and initialised/frozen by PartCATSeg.__init__, but the current
forward (the "one-pass" branch) does not call it; see the comment in ``Aggregator.forward``.

Several classes (LinearAttention, FullAttention, Bottleneck, AggregatorResNetLayer) and helpers
(feature_map, corr_projection, upsample) are inherited from CAT-Seg's model.py and are not used by
the PartCATSeg forward pass.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from timm.layers import PatchEmbed, Mlp, DropPath, to_2tuple, to_ntuple, trunc_normal_, _assert

def window_partition(x, window_size: int):
    """Cut a feature map into non-overlapping square windows (Swin).

    H and W must be multiples of ``window_size``. The windows of every batch item are stacked along
    the first dim, so attention can then run independently per window.

    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    # (B, H, W, C) -> (B, nH, ws, nW, ws, C): split each spatial axis into (window index, offset in window)
    x = x.view(
        B,
        H // window_size, window_size,
        W // window_size, window_size,
        C
    )
    # -> (B, nH, nW, ws, ws, C) -> (B*nH*nW, ws, ws, C): window indices next to each other, then flattened
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size: int, H: int, W: int):
    """Inverse of ``window_partition``: stitch windows back into a (B, H, W, C) map.

    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    # recover B from (num_windows*B) / (windows per image)
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    # (B*nH*nW, ws, ws, C) -> (B, nH, nW, ws, ws, C) -> permute -> (B, nH, ws, nW, ws, C) -> (B, H, W, C)
    x = windows.view(
        B,
        H // window_size,
        W // window_size,
        window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    CAT-Seg variant: the input tokens are ``[cost embedding (dim) ; appearance guidance]``
    concatenated on the channel axis. Q and K see both (so the guidance decides *which* positions
    attend to each other), while V is built from the cost part only (so the guidance is never mixed
    into the output). Note: unlike the original Swin there is no relative position bias here,
    despite the first line above.

    Args:
        dim (int): Number of input channels.
        appearance_guidance_dim (int): Channels of the guidance concatenated after the ``dim`` channels
            (0 = no guidance).
        num_heads (int): Number of attention heads.
        head_dim (int): Number of channels per head (dim // num_heads if not set)
        window_size (tuple[int]): The height and width of the window.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, appearance_guidance_dim, num_heads, head_dim=None, window_size=7, qkv_bias=True, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = to_2tuple(window_size)  # Wh, Ww
        win_h, win_w = self.window_size
        self.window_area = win_h * win_w
        self.num_heads = num_heads
        head_dim = head_dim or dim // num_heads
        attn_dim = head_dim * num_heads
        self.scale = head_dim ** -0.5

        # Q, K take cost + guidance; V takes the cost only (see class docstring)
        self.q = nn.Linear(dim + appearance_guidance_dim, attn_dim, bias=qkv_bias)
        self.k = nn.Linear(dim + appearance_guidance_dim, attn_dim, bias=qkv_bias)
        self.v = nn.Linear(dim, attn_dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(attn_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C), N = Wh*Ww tokens per window,
                C = dim + appearance_guidance_dim
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
                (SwinTransformerBlock passes 0 / -100.)

        Returns:
            (num_windows*B, N, dim): attended cost tokens (guidance channels are dropped).
        """
        B_, N, C = x.shape

        # (B_, N, heads*hd) -> (B_, N, heads, hd) -> (B_, heads, N, hd)
        q = self.q(x).reshape(B_, N, self.num_heads, -1).permute(0, 2, 1, 3)
        k = self.k(x).reshape(B_, N, self.num_heads, -1).permute(0, 2, 1, 3)
        # V from the first `dim` channels only, i.e. the cost embedding without the guidance
        v = self.v(x[:, :, :self.dim]).reshape(
            B_, N, self.num_heads, -1).permute(0, 2, 1, 3)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        if mask is not None:
            num_win = mask.shape[0]
            # (B_, heads, N, N) -> (B_/num_win, num_win, heads, N, N) so the per-window mask
            # (num_win, N, N) broadcasts over the batch and the heads
            attn = attn.view(B_ // num_win, num_win, self.num_heads,
                             N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        # (B_, heads, N, hd) -> (B_, N, heads, hd) -> (B_, N, heads*hd)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.

    LayerNorm -> (shifted) window attention with guidance in Q/K -> residual -> LayerNorm -> MLP ->
    residual. In the Aggregator it runs on the cost embedding of one class at a time (classes are
    folded into the batch by SwinTransformerBlockWrapper), so it aggregates the cost *spatially*.

    Args:
        dim (int): Number of input channels.
        appearance_guidance_dim (int): Channels of the appearance guidance concatenated to the
            normalised input before attention (0 = none).
        input_resolution (tuple[int]): Input resulotion.
        window_size (int): Window size.
        num_heads (int): Number of attention heads.
        head_dim (int): Enforce the number of channels per head
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(
            self, dim, appearance_guidance_dim, input_resolution, num_heads=4, head_dim=None, window_size=7, shift_size=0,
            mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
            act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, appearance_guidance_dim=appearance_guidance_dim, num_heads=num_heads, head_dim=head_dim, window_size=to_2tuple(
                self.window_size),
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(
            dim * mlp_ratio), act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            # calculate attention mask for SW-MSA
            # After the cyclic shift in forward(), some windows contain pixels that came from opposite
            # image borders. Label the 3x3 grid of regions created by the shift with ids 0..8; tokens
            # in the same window may only attend to tokens with the same id.
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            cnt = 0
            for h in (
                    slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None)):
                for w in (
                        slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None)):
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            # num_win, window_size, window_size, 1
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1,
                                             self.window_size * self.window_size)
            # (num_win, N, N): non-zero where the two tokens belong to different regions
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            # -100 before softmax ~ zero weight; 0 keeps the pair
            attn_mask = attn_mask.masked_fill(
                attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x, appearance_guidance):
        """Apply one (shifted) window-attention block.

        Args:
            x: (B', H*W, C) tokens; in the Aggregator B' = B*T (one sequence per image and class).
            appearance_guidance: (B', H*W, Cg) normalised guidance tokens, or None.

        Returns:
            (B', H*W, C)
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)  # (B', H*W, C) -> (B', H, W, C)
        if appearance_guidance is not None:
            # guidance enters here: concatenated channel-wise -> (B', H, W, C + Cg); WindowAttention
            # uses it for Q/K only. Only the cost (not the guidance) went through norm1 / the residual.
            appearance_guidance = appearance_guidance.view(B, H, W, -1)
            x = torch.cat([x, appearance_guidance], dim=-1)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows
        # num_win*B, window_size, window_size, C
        x_windows = window_partition(shifted_x, self.window_size)
        # num_win*B, window_size*window_size, C
        x_windows = x_windows.view(-1, self.window_size *
                                   self.window_size, x_windows.shape[-1])

        # W-MSA/SW-MSA
        # num_win*B, window_size*window_size, C
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        # merge windows
        # attention output has C channels again (V excluded the guidance), so view with C, not C + Cg
        attn_windows = attn_windows.view(-1,
                                         self.window_size, self.window_size, C)
        shifted_x = window_reverse(
            attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(
                self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class SwinTransformerBlockWrapper(nn.Module):
    """Spatial aggregation: a regular + a shifted Swin block applied to every class's cost map.

    This is the "spatial Swin blocks per class with G24 into Q,K" half of an AggregatorLayer. Each
    class's (C, H, W) cost embedding is treated as an independent image; the same appearance
    guidance (24x24 in the Aggregator) is shared by all classes.

    Args:
        dim: channels of the cost embedding (hidden_dim, 128).
        appearance_guidance_dim: channels of the projected guidance (0 = none).
        input_resolution: (H, W) of the cost grid, e.g. (24, 24).
        nheads: attention heads.
        window_size: Swin window; the second block shifts by window_size // 2.
            The Aggregator passes WINDOW_SIZES (12), i.e. 2x2 windows on a 24x24 grid.
    """

    def __init__(self, dim, appearance_guidance_dim, input_resolution, nheads=4, window_size=5):
        super().__init__()
        self.block_1 = SwinTransformerBlock(dim, appearance_guidance_dim, input_resolution,
                                            num_heads=nheads, head_dim=None, window_size=window_size, shift_size=0)
        self.block_2 = SwinTransformerBlock(dim, appearance_guidance_dim, input_resolution,
                                            num_heads=nheads, head_dim=None, window_size=window_size, shift_size=window_size // 2)
        self.guidance_norm = nn.LayerNorm(
            appearance_guidance_dim) if appearance_guidance_dim > 0 else None

    def forward(self, x, appearance_guidance):
        """
        Arguments:
            x: B C T H W
            appearance_guidance: B C H W

        Returns:
            B C T H W, same shape as ``x``.
        """
        B, C, T, H, W = x.shape
        # fold classes into the batch and flatten space: one token sequence of length H*W per (image, class)
        x = rearrange(x, 'B C T H W -> (B T) (H W) C')
        if appearance_guidance is not None:
            # copy the image's guidance for each of the T classes, same token layout as x, then LayerNorm
            appearance_guidance = self.guidance_norm(
                repeat(appearance_guidance, 'B C H W -> (B T) (H W) C', T=T))
        x = self.block_1(x, appearance_guidance)  # window attention
        x = self.block_2(x, appearance_guidance)  # shifted-window attention (links neighbouring windows)
        # unfold back: (B*T, H*W, C) -> (B, C, T, H, W)
        x = rearrange(x, '(B T) (H W) C -> B C T H W', B=B, T=T, H=H, W=W)
        return x


def elu_feature_map(x):
    """Positive feature map elu(x) + 1 used by linear attention (keeps the kernel non-negative)."""
    return torch.nn.functional.elu(x) + 1


class LinearAttention(nn.Module):
    """Linear (kernelised) attention, O(L) instead of O(L^2). Not used by PartCATSeg's Aggregator,
    which hard-codes ``attention_type="query"``."""

    def __init__(self, eps=1e-6):
        super().__init__()
        self.feature_map = elu_feature_map
        self.eps = eps

    def forward(self, queries, keys, values):
        """ Multi-Head linear attention proposed in "Transformers are RNNs"
        Args:
            queries: [N, L, H, D]
            keys: [N, S, H, D]
            values: [N, S, H, D]
            q_mask: [N, L]
            kv_mask: [N, S]
        Returns:
            queried_values: (N, L, H, D)
        """
        Q = self.feature_map(queries)
        K = self.feature_map(keys)

        v_length = values.size(1)
        values = values / v_length  # prevent fp16 overflow
        KV = torch.einsum("nshd,nshv->nhdv", K, values)  # (S,D)' @ S,V
        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)
        queried_values = torch.einsum(
            "nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length

        return queried_values.contiguous()


class FullAttention(nn.Module):
    """Standard softmax attention over the keys. Not used by PartCATSeg's Aggregator (see
    ``QueryAttention``)."""

    def __init__(self, use_dropout=False, attention_dropout=0.1):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        """ Multi-head scaled dot-product attention, a.k.a full attention.
        Args:
            queries: [N, L, H, D]
            keys: [N, S, H, D]
            values: [N, S, H, D]
            q_mask: [N, L]
            kv_mask: [N, S]
        Returns:
            queried_values: (N, L, H, D)
        """

        # Compute the unnormalized attention and apply the masks
        QK = torch.einsum("nlhd,nshd->nlsh", queries, keys)
        if kv_mask is not None:
            QK.masked_fill_(
                ~(q_mask[:, :, None, None] * kv_mask[:, None, :, None]), float('-inf'))

        # Compute the attention and the weighted average
        softmax_temp = 1. / queries.size(3)**.5  # sqrt(D)
        A = torch.softmax(softmax_temp * QK, dim=2)
        if self.use_dropout:
            A = self.dropout(A)

        queried_values = torch.einsum("nlsh,nshd->nlhd", A, values)

        return queried_values.contiguous()


class QueryAttention(nn.Module):
    """Attention whose softmax runs over the *queries* (slot-attention style); this is the one the
    PartCATSeg Aggregator uses for class attention (``attention_type="query"``).

    Each key distributes its weight over the queries (softmax over L), then every query's weights are
    renormalised to sum to 1 over the keys. In class attention L = S = T classes, so classes compete
    for each other's support instead of each class freely averaging all others.
    """

    def __init__(self, use_dropout=False, attention_dropout=0.1, eps=1e-8):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(attention_dropout)
        self.eps = eps

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        """ Multi-head scaled dot-product attention, a.k.a full attention.

        (Docstring copied from FullAttention: the difference is that the softmax is taken over the
        query axis, then renormalised over the keys; see the class docstring.)

        Args:
            queries: [N, L, H, D]
            keys: [N, S, H, D]
            values: [N, S, H, D]
            q_mask: [N, L]
            kv_mask: [N, S]
        Returns:
            queried_values: (N, L, H, D)
        """

        # Compute the unnormalized attention and apply the masks
        QK = torch.einsum("nlhd,nshd->nlsh", queries, keys)
        if kv_mask is not None:
            QK.masked_fill_(
                ~(q_mask[:, :, None, None] * kv_mask[:, None, :, None]), float('-inf'))

        # Compute the attention and the weighted average
        softmax_temp = 1. / queries.size(3)**.5  # sqrt(D)
        # QK is (N, L, S, H): softmax over dim=1 = over the queries L (not over the keys as in FullAttention)
        A = (softmax_temp * QK).softmax(dim=1) + self.eps
        # then renormalise over the keys S so each query's output is still a weighted average of values
        A = A / A.sum(dim=2, keepdim=True)
        # A = torch.softmax(softmax_temp * QK, dim=2)
        if self.use_dropout:
            A = self.dropout(A)

        # queried_values = torch.einsum("nlsh,nshd->nlhd", A, values)
        queried_values = torch.einsum("nshd,nlsh->nlhd", values, A)

        return queried_values.contiguous()


class AttentionLayer(nn.Module):
    """Multi-head attention with optional guidance concatenated into Q and K (V from ``x`` only).

    Args:
        hidden_dim: channels of ``x`` (and of the output).
        guidance_dim: channels of the guidance concatenated to ``x`` for Q/K (projected text, 128).
        nheads: heads; hidden_dim must be divisible by it.
        attention_type: 'linear' | 'full' | 'query' (see the classes above).
    """

    def __init__(self, hidden_dim, guidance_dim, nheads=8, attention_type='linear'):
        super().__init__()
        self.nheads = nheads
        self.q = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)

        if attention_type == 'linear':
            self.attention = LinearAttention()
        elif attention_type == 'full':
            self.attention = FullAttention()
        elif attention_type == 'query':
            self.attention = QueryAttention()
        else:
            raise NotImplementedError

    def forward(self, x, guidance):
        """
        Arguments:
            x: B, L, C
            guidance: B, L, C

        Returns:
            B, L, C
        """
        # Note: if guidance is None, self.q / self.k (built for hidden_dim + guidance_dim inputs) only
        # work when guidance_dim == 0.
        q = self.q(torch.cat([x, guidance], dim=-1)
                   ) if guidance is not None else self.q(x)
        k = self.k(torch.cat([x, guidance], dim=-1)
                   ) if guidance is not None else self.k(x)
        v = self.v(x)

        # split channels into heads: (B, L, H*D) -> (B, L, H, D); here H means heads, not height
        q = rearrange(q, 'B L (H D) -> B L H D', H=self.nheads)
        k = rearrange(k, 'B S (H D) -> B S H D', H=self.nheads)
        v = rearrange(v, 'B S (H D) -> B S H D', H=self.nheads)

        out = self.attention(q, k, v)
        out = rearrange(out, 'B L H D -> B L (H D)')  # merge heads back
        return out


class ClassTransformerLayer(nn.Module):
    """Class aggregation: attention across the T classes at each (pooled) spatial position.

    This is the "class attention with Tg(text) into Q,K" half of an AggregatorLayer. The cost
    embedding is average-pooled (24x24 -> 4x4 with pooling 6x6) to keep it cheap, each pooled pixel
    becomes a sequence of T class tokens, a pre-norm transformer block (attention + MLP) runs over
    them, and the result is bilinearly upsampled and added back as a residual.

    Args:
        hidden_dim: channels of the cost embedding (128).
        guidance_dim: channels of the projected text guidance (128).
        nheads: attention heads.
        attention_type: passed to AttentionLayer ('query' in PartCATSeg).
        pooling_size: AvgPool2d kernel (= stride) applied before attention.
    """

    def __init__(self, hidden_dim=64, guidance_dim=64, nheads=8, attention_type='linear', pooling_size=(4, 4)) -> None:
        super().__init__()
        self.pool = nn.AvgPool2d(pooling_size)
        self.attention = AttentionLayer(
            hidden_dim, guidance_dim, nheads=nheads, attention_type=attention_type)
        self.MLP = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def pool_features(self, x):
        """
        Intermediate pooling layer for computational efficiency.
        Arguments:
            x: B, C, T, H, W
        """
        B = x.size(0)
        x = rearrange(x, 'B C T H W -> (B T) C H W')  # fold classes into batch: AvgPool2d needs 4D
        x = self.pool(x)
        x = rearrange(x, '(B T) C H W -> B C T H W', B=B)
        return x

    def forward(self, x, guidance):
        """
        Arguments:
            x: B, C, T, H, W
            guidance: B, T, C

        Returns:
            B, C, T, H, W (input + upsampled class-attention update)
        """
        B, _, _, H, W = x.size()
        x_pool = self.pool_features(x)  # (B, C, T, H/p, W/p)
        *_, H_pool, W_pool = x_pool.size()

        # one sequence of T class tokens per (image, pooled pixel): (B, C, T, Hp, Wp) -> (B*Hp*Wp, T, C)
        x_pool = rearrange(x_pool, 'B C T H W -> (B H W) T C')
        if guidance is not None:
            # text guidance enters here: the class's projected text embedding, copied to every pooled
            # pixel, (B, T, C) -> (B*Hp*Wp, T, C); AttentionLayer concatenates it into Q and K
            guidance = repeat(
                guidance, 'B T C -> (B H W) T C', H=H_pool, W=W_pool)

        x_pool = x_pool + \
            self.attention(self.norm1(x_pool), guidance)  # Attention
        x_pool = x_pool + self.MLP(self.norm2(x_pool))  # MLP

        # back to per-class maps for interpolation: (B*Hp*Wp, T, C) -> (B*T, C, Hp, Wp)
        x_pool = rearrange(
            x_pool, '(B H W) T C -> (B T) C H W', H=H_pool, W=W_pool)
        # upsample the pooled update back to the full cost grid (Hp, Wp) -> (H, W)
        x_pool = F.interpolate(x_pool, size=(
            H, W), mode='bilinear', align_corners=True)
        x_pool = rearrange(x_pool, '(B T) C H W -> B C T H W', B=B)

        x = x + x_pool  # Residual
        return x


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    """ResNet bottleneck block (1x1 -> 3x3 -> 1x1, x4 expansion). Only used by AggregatorResNetLayer,
    which PartCATSeg does not use."""

    expansion = 4
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        """(N, inplanes, H, W) -> (N, planes*4, H', W') with a residual connection."""
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class AggregatorLayer(nn.Module):
    """One cost-aggregation layer: spatial aggregation (Swin) then class aggregation (attention over T).

    The Aggregator stacks NUM_LAYERS of these per pathway (``layers``, ``layers_object``,
    ``layers_specific_part``). Input and output are cost embeddings of shape (B, C, T, H, W).

    Args:
        hidden_dim: C of the cost embedding.
        text_guidance_dim: channels of the projected text guidance.
        appearance_guidance: channels of the projected appearance guidance (an int, despite the name).
        nheads, input_resolution, pooling_size, window_size, attention_type: see the sub-blocks.
    """

    def __init__(self, hidden_dim=64, text_guidance_dim=512, appearance_guidance=512, nheads=4, input_resolution=(20, 20), pooling_size=(5, 5), window_size=(10, 10), attention_type='linear') -> None:
        super().__init__()
        self.swin_block = SwinTransformerBlockWrapper(
            hidden_dim, appearance_guidance, input_resolution, nheads, window_size)
        self.attention = ClassTransformerLayer(
            hidden_dim, text_guidance_dim, nheads=nheads, attention_type=attention_type, pooling_size=pooling_size)

    def forward(self, x, appearance_guidance=None, text_guidance=None):
        """
        Arguments:
            x: B C T H W
            appearance_guidance: (B, Cg, H, W) projected guidance at the cost resolution (24x24), or None
            text_guidance: (B, T, Ct) projected text embeddings of the same T classes as x, or None

        Returns:
            B C T H W
        """
        # Note: each half is *skipped entirely* when its guidance is None, not run without guidance.
        if appearance_guidance is not None:
            x = self.swin_block(x, appearance_guidance)  # spatial aggregation, per class
        if text_guidance is not None:
            x = self.attention(x, text_guidance)  # class aggregation, per pooled pixel
        return x


class AggregatorResNetLayer(nn.Module):
    """Convolutional alternative to AggregatorLayer (guidance concat + 1x1 conv + Bottleneck).
    Not used by PartCATSeg."""

    def __init__(self, hidden_dim=64, appearance_guidance=512) -> None:
        super().__init__()
        self.conv_linear = nn.Conv2d(
            hidden_dim + appearance_guidance, hidden_dim, kernel_size=1, stride=1)
        self.conv_layer = Bottleneck(hidden_dim, hidden_dim // 4)

    def forward(self, x, appearance_guidance):
        """
        Arguments:
            x: B C T H W
        """
        B, T = x.size(0), x.size(2)
        x = rearrange(x, 'B C T H W -> (B T) C H W')  # fold classes into batch
        # same guidance for every class: (B, Cg, H, W) -> (B*T, Cg, H, W)
        appearance_guidance = repeat(
            appearance_guidance, 'B C H W -> (B T) C H W', T=T)

        x = self.conv_linear(torch.cat([x, appearance_guidance], dim=1))
        x = self.conv_layer(x)
        x = rearrange(x, '(B T) C H W -> B C T H W', B=B)
        return x


class DoubleConv(nn.Module):
    """(convolution => [GN] => ReLU) * 2

    GroupNorm uses channels // 16 groups, so the channel counts must be multiples of 16. Note that
    the second GroupNorm is sized with ``mid_channels``; this is only correct because every caller
    leaves mid_channels == out_channels.
    """

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(mid_channels // 16, mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(mid_channels // 16, mid_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """(N, in_channels, H, W) -> (N, out_channels, H, W)"""
        return self.double_conv(x)


class Up(nn.Module):
    """Upscaling then double conv

    One decoder stage: a 2x2 transposed conv doubles the resolution, the backbone guidance of that
    resolution is concatenated, and a DoubleConv mixes them. In the Aggregator, decoder1 does
    24 -> 48 (+ guidance 48x48) and decoder2 does 48 -> 96 (+ guidance 96x96).

    The transposed conv outputs ``in_channels - guidance_channels`` so that, after concatenating the
    guidance, DoubleConv again sees ``in_channels`` channels. (If guidance is None the channel count
    would not match, so the decoder in practice always receives guidance.)
    """

    def __init__(self, in_channels, out_channels, guidance_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels, in_channels - guidance_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, guidance=None):
        """
        Args:
            x: (B*T, in_channels, h, w), classes folded into the batch.
            guidance: (B, guidance_channels, 2h, 2w) projected backbone features, or None.

        Returns:
            (B*T, out_channels, 2h, 2w)
        """
        x = self.up(x)
        if guidance is not None:
            # x has classes folded in the batch, guidance does not: copy it T times
            T = x.size(0) // guidance.size(0)
            guidance = repeat(guidance, "B C H W -> (B T) C H W", T=T)
            x = torch.cat([x, guidance], dim=1)
        return self.conv(x)


class Aggregator(nn.Module):
    """PartCATSeg cost aggregator: builds, aggregates and decodes the cost volumes of pathways ① and ②.

    See the module docstring for the data flow. Pathway ③ (materials) is added by
    PartMaterialAggregator in part_material_cat_seg_predictor.py, which reuses ``correlation``,
    ``guidance_projection``, ``text_guidance_projection`` and ``decoder_guidance_projection``.

    Args:
        text_guidance_dim: dim of the CLIP text embeddings (768 in the PartCATSeg configs).
        text_guidance_proj_dim: projected text guidance dim used in class attention (128).
        appearance_guidance_dim: channels of the coarsest backbone guidance map (24x24).
        appearance_guidance_proj_dim: its projected channels used in the Swin blocks (128).
        decoder_dims: output channels of decoder1 / decoder2.
        decoder_guidance_dims: channels of the 48x48 / 96x96 backbone guidance maps.
        decoder_guidance_proj_dims: their projected channels concatenated in the decoder.
        num_layers: AggregatorLayers per pathway (config NUM_LAYERS; 2 in the zero-shot PartCATSeg configs).
        nheads: attention heads in both attention types.
        hidden_dim: C of the cost embedding (128).
        pooling_size: AvgPool kernel before class attention.
        feature_resolution: (H, W) of the cost grid (24, 24).
        window_size: Swin window size.
        attention_type: ignored; the layers below hard-code "query".
        prompt_channel: P, number of prompt templates (input channels of conv1 / conv2).
    """

    def __init__(self,
                 text_guidance_dim=512,
                 text_guidance_proj_dim=128,
                 appearance_guidance_dim=512,
                 appearance_guidance_proj_dim=128,
                 decoder_dims=(64, 32),
                 decoder_guidance_dims=(256, 128),
                 decoder_guidance_proj_dims=(32, 16),
                 num_layers=4,
                 nheads=4,
                 hidden_dim=128,
                 pooling_size=(6, 6),
                 feature_resolution=(24, 24),
                 window_size=12,
                 attention_type='linear',
                 prompt_channel=80,
                 ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # Three parallel stacks of identical architecture. PartCATSeg.__init__ copies the weights of
        # `layers` into `layers_object` and `layers_specific_part` after loading, and freezes
        # `layers_object`.
        # pathway ① (part + object cost):
        self.layers = nn.ModuleList([
            AggregatorLayer(
                hidden_dim=hidden_dim, text_guidance_dim=text_guidance_proj_dim, appearance_guidance=appearance_guidance_proj_dim,
                nheads=nheads, input_resolution=feature_resolution, pooling_size=pooling_size, window_size=window_size, attention_type="query", # attention_type=attention_type,
            ) for _ in range(num_layers)
        ])

        # object-only stack (not called by the current one-pass forward, see forward()):
        self.layers_object = nn.ModuleList([
            AggregatorLayer(
                hidden_dim=hidden_dim, text_guidance_dim=text_guidance_proj_dim, appearance_guidance=appearance_guidance_proj_dim,
                nheads=nheads, input_resolution=feature_resolution, pooling_size=pooling_size, window_size=window_size, attention_type="query", # attention_type=attention_type,
            ) for _ in range(num_layers)
        ])

        # pathway ② (object-specific part cost):
        self.layers_specific_part = nn.ModuleList([
            AggregatorLayer(
                hidden_dim=hidden_dim, text_guidance_dim=text_guidance_proj_dim, appearance_guidance=appearance_guidance_proj_dim,
                nheads=nheads, input_resolution=feature_resolution, pooling_size=pooling_size, window_size=window_size, attention_type="query", # attention_type=attention_type,
            ) for _ in range(num_layers)
        ])

        # cost embedding convs: treat the P template scores of a class as P input channels, 7x7, P -> C
        self.conv1 = nn.Conv2d(prompt_channel, hidden_dim,  # pathway ① (corr_embed)
                               kernel_size=7, stride=1, padding=3)

        self.conv2 = nn.Conv2d(prompt_channel, hidden_dim,  # pathway ② (cost_corr_embed)
                               kernel_size=7, stride=1, padding=3)

        # pathway ②: [part embedding ; object embedding] (2C) -> text dim, so it can be compared with E_s
        self.conv_proj_feat = nn.Conv2d(hidden_dim * 2, text_guidance_dim, kernel_size=1)

        # coarsest backbone guidance (24x24) -> appearance_guidance_proj_dim, used in the Swin blocks
        self.guidance_projection = nn.Sequential(
            nn.Conv2d(
                appearance_guidance_dim, appearance_guidance_proj_dim,
                kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
        ) if appearance_guidance_dim > 0 else None

        # template-averaged text embedding -> text_guidance_proj_dim, used in class attention
        self.text_guidance_projection = nn.Sequential(
            nn.Linear(text_guidance_dim, text_guidance_proj_dim),
            nn.ReLU(),
        ) if text_guidance_dim > 0 else None

        # TODO: decoder_guidance_dims
        # finer backbone guidance (48x48, 96x96) -> decoder_guidance_proj_dims, used in decoder1 / decoder2
        self.decoder_guidance_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(d, dp, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
            ) for d, dp in zip(decoder_guidance_dims, decoder_guidance_proj_dims)
        ]) if decoder_guidance_dims[0] > 0 else None

        # decoder shared by pathways ① and ② (conv_decoder): 24 -> 48 -> 96, then a 1-channel logit per class
        self.decoder1 = Up(
            hidden_dim, decoder_dims[0], decoder_guidance_proj_dims[0])
        self.decoder2 = Up(
            decoder_dims[0], decoder_dims[1], decoder_guidance_proj_dims[1])
        self.head = nn.Conv2d(
            decoder_dims[1], 1, kernel_size=3, stride=1, padding=1)

    def feature_map(self, img_feats, text_feats):
        """Concatenate image and (template-averaged) text features per class instead of correlating
        them. Inherited from CAT-Seg; not called in this file.

        Returns:
            (B, 2C, T, H, W)
        """
        img_feats = F.normalize(img_feats, dim=1)  # B C H W
        img_feats = repeat(img_feats, "B C H W -> B C T H W",
                           T=text_feats.shape[1])
        text_feats = F.normalize(text_feats, dim=-1)  # B T P C
        text_feats = text_feats.mean(dim=-2)
        text_feats = F.normalize(text_feats, dim=-1)  # B T C
        text_feats = repeat(text_feats, "B T C -> B C T H W",
                            H=img_feats.shape[-2], W=img_feats.shape[-1])
        return torch.cat((img_feats, text_feats), dim=1)  # B 2C T H W

    def correlation(self, img_feats, text_feats):
        """Raw cost volume: cosine similarity of every pixel with every class, separately per template.

        Used by pathway ① here and by pathway ③ in PartMaterialAggregator.

        Args:
            img_feats: (B, C, H, W) dense CLIP image features.
            text_feats: (B, T, P, C) CLIP text embeddings, one per class and template.

        Returns:
            (B, P, T, H, W) cosine similarities in [-1, 1].
        """
        img_feats = F.normalize(img_feats, dim=1)  # B C H W
        text_feats = F.normalize(text_feats, dim=-1)  # B T P C
        # dot product over C for each (template p, class t, pixel h, w)
        corr = torch.einsum('bchw, btpc -> bpthw', img_feats, text_feats)  # B P T H W
        return corr

    def correlation_cost(self, cost_feats, text_feats):
        """Pathway ② cost volume: cosine between a *per-class* feature map and that class's text.

        Unlike ``correlation``, the "image" side already has a class axis: class t's map is only
        compared with class t's text (the einsum shares the index t), so no T x T product is formed.

        Args:
            cost_feats: (B, T, C, H, W) per-class features (from conv_proj_feat in forward()).
            text_feats: (B, T, P, C) text embeddings of the object-specific part classes.

        Returns:
            (B, P, T, H, W)
        """
        cost_feats = F.normalize(cost_feats, dim=2)  # B T C H W
        text_feats = F.normalize(text_feats, dim=-1)  # B T P C
        corr = torch.einsum('btchw, btpc -> bpthw', cost_feats, text_feats)
        return corr

    def corr_embed(self, x):
        """Pathway ① cost embedding (conv1): (B, P, T, H, W) -> (B, C, T, H, W).

        The P template scores of each class are the input channels of a 7x7 conv, applied to every
        class independently (classes folded into the batch).
        """
        B = x.shape[0]
        corr_embed = rearrange(x, 'B P T H W -> (B T) P H W')  # templates become conv input channels
        corr_embed = self.conv1(corr_embed)  # (B*T, P, H, W) -> (B*T, C, H, W)
        corr_embed = rearrange(corr_embed, '(B T) C H W -> B C T H W', B=B)
        return corr_embed

    def cost_corr_embed(self, x):
        """Pathway ② cost embedding: same as ``corr_embed`` but with its own conv, ``conv2``."""
        B = x.shape[0]
        corr_embed = rearrange(x, 'B P T H W -> (B T) P H W')
        corr_embed = self.conv2(corr_embed)
        corr_embed = rearrange(corr_embed, '(B T) C H W -> B C T H W', B=B)
        return corr_embed

    def corr_projection(self, x, proj):
        """Apply a channel-last module ``proj`` (e.g. nn.Linear) to a (B, C, T, H, W) tensor.
        Inherited from CAT-Seg; not called in this file."""
        corr_embed = rearrange(x, 'B C T H W -> B T H W C')
        corr_embed = proj(corr_embed)
        corr_embed = rearrange(corr_embed, 'B T H W C -> B C T H W')
        return corr_embed

    def upsample(self, x):
        """Bilinear 2x upsampling of a (B, C, T, H, W) tensor. Inherited from CAT-Seg; not called here."""
        B = x.shape[0]
        corr_embed = rearrange(x, 'B C T H W -> (B T) C H W')
        corr_embed = F.interpolate(
            corr_embed, scale_factor=2, mode='bilinear', align_corners=True)
        corr_embed = rearrange(corr_embed, '(B T) C H W -> B C T H W', B=B)
        return corr_embed

    def conv_decoder(self, x, guidance):
        """Decode an aggregated cost embedding to one logit map per class (decoder1, decoder2, head).

        Shared by pathways ① and ② (same weights).

        Args:
            x: (B, C, T, 24, 24) aggregated cost embedding.
            guidance: [(B, c1, 48, 48), (B, c2, 96, 96)] projected decoder guidance (or [None, None]).

        Returns:
            (B, T, 96, 96) logits.
        """
        B = x.shape[0]
        corr_embed = rearrange(x, 'B C T H W -> (B T) C H W')  # every class decoded independently
        corr_embed = self.decoder1(corr_embed, guidance[0])  # 24 -> 48, + guidance 48
        corr_embed = self.decoder2(corr_embed, guidance[1])  # 48 -> 96, + guidance 96
        corr_embed = self.head(corr_embed)  # (B*T, 1, 96, 96)
        # '()' is the singleton channel being dropped: (B*T, 1, H, W) -> (B, T, H, W)
        corr_embed = rearrange(corr_embed, '(B T) () H W -> B T H W', B=B)
        return corr_embed

    def forward(self, 
                img_feats, 
                text_part_obj_feats, 
                text_specific_part_feats, 
                appearance_guidance,
                part_index_map,
                obj_index_map,
                num_part_classes,
                return_cost=True,
                extra_specific_cost=None,
                ):
        """
        Arguments:
            img_feats: (B, C, H, W)
            text_feats: (B, T, P, C)
            appearance_guidance: tuple of (B, C, H, W)

        Full argument list:
            img_feats: (B, C, 24, 24) dense CLIP image features.
            text_part_obj_feats: (B, T_po, P, C) text of pathway ① (E_po): generic part names first,
                then object names, then the learned background embedding last (when BG_ON).
            text_specific_part_feats: (B, T_s, P, C) text of pathway ② (E_s): one per
                "<object>'s <part>" class, background last.
            appearance_guidance: list of backbone maps, coarsest first: [24x24, 48x48, 96x96]
                (the predictor reverses the backbone's res2/res3/res4 order).
            part_index_map: (1, 1, 1, T_s - 1) long, for each specific class the index of its part in
                the part slice of E_po.
            obj_index_map: (1, 1, 1, T_s - 1) long, for each specific class the index of its object
                within the object slice of E_po.
            num_part_classes: number of generic part names, i.e. where the object slice of E_po starts.
            return_cost: also return the raw / embedded cost volumes (used by the losses).
            extra_specific_cost: optional (B, 1, T_s, 24, 24) second cost volume for pathway ②
                (dual cost volume from RADIO, MODEL.RADIO.TEXT_COST); needs ``self.radio_gain``.

        Returns:
            part_obj_logit: (B, T_po, 96, 96) pathway ① logits.
            logit: (B, T_s, 96, 96) pathway ② logits.
            costs: dict of cost volumes (see the end of this method) or None.
        """
        # Cost Aggregation for Generalized Parts and Objects
        # ---- pathway ①: part + object cost volume ----
        corr = self.correlation(img_feats, text_part_obj_feats)  # (B, P, T_po, H, W)

        # Part Normalization
        # part_corr = corr[:, :, :num_part_classes]
        # norm_part_corr = F.softmax(part_corr, dim=2)
        # corr[:, :, :num_part_classes] = norm_part_corr

        corr_embed = self.corr_embed(corr)  # conv1: (B, P, T_po, H, W) -> (B, C, T_po, H, W)

        # TOD0: 2024.11.04

        projected_guidance, projected_text_guidance, projected_decoder_guidance = None, None, [None, None]

        if self.guidance_projection is not None:
            # appearance_guidance[0]  # 4, 1024, 24, 24
            # appearance_guidance[0]  # 4, 1408, 24, 24  # 1024+384
            # projected_guidance  # 4, 128, 24, 24
            # coarsest guidance (24x24, same grid as the cost) -> used by the Swin blocks of every layer
            projected_guidance = self.guidance_projection(appearance_guidance[0])
        if self.decoder_guidance_projection is not None:
            # 48x48 and 96x96 guidance -> used by decoder1 / decoder2 (both pathways)
            projected_decoder_guidance = [
                proj(g)
                for proj, g
                in zip(self.decoder_guidance_projection, appearance_guidance[1:])
            ]
            # projected_decoder_guidance[0].shape: torch.Size([4, 32, 48, 48])
            # projected_decoder_guidance[1].shape: torch.Size([4, 16, 96, 96])

        if self.text_guidance_projection is not None:
            # text guidance for class attention: average the P templates, re-normalise, project
            text_part_obj_feats = text_part_obj_feats.mean(dim=-2)  # (B, T_po, P, C) -> (B, T_po, C)
            text_part_obj_feats = text_part_obj_feats / text_part_obj_feats.norm(dim=-1, keepdim=True)
            projected_text_guidance = self.text_guidance_projection(text_part_obj_feats)  # (B, T_po, 128)

        # Aggregation layers of pathway ①. `layer_object` is zipped in but unused by the active
        # one-pass branch below; only the commented-out split-pass variant called it.
        for i, (layer, layer_object) in enumerate(zip(self.layers, self.layers_object)):
            """
            # # 2) Split-pass (separate branches)
            if i == len(self.layers) - 1:
                part_corr_embed = layer(corr_embed, projected_guidance, projected_text_guidance)[:, :, :num_part_classes]
                # part_corr_embed = layer(corr_embed, text_guidance=projected_text_guidance)[:, :, :num_part_classes]
            else:
                part_corr_embed = layer(corr_embed[:, :, :num_part_classes], projected_guidance, projected_text_guidance[:, :num_part_classes])
                # part_corr_embed = layer(corr_embed[:, :, :num_part_classes], text_guidance=projected_text_guidance[:, :num_part_classes])
            obj_corr_embed = layer_object(corr_embed[:, :, num_part_classes:], projected_guidance, projected_text_guidance[:, num_part_classes:])
            # obj_corr_embed = layer_object(corr_embed[:, :, num_part_classes:], text_guidance=projected_text_guidance[:, num_part_classes:])
                # TODO: object freeze or duplicate
                #
                # obj_corr_embed = layer(corr_embed[:, :, num_part_classes:], projected_guidance, projected_text_guidance[:, num_part_classes:])

                # corr_embed = torch.cat([part_corr_embed, obj_corr_embed], dim=2)
            """
            # 1) One-pass (entangled branch with weight sharing)
            # All T_po classes (parts, objects, BG) go through the same `layers[i]`, so class attention
            # can mix part and object classes. The split + concat below restores the same tensor
            # (it is a no-op, kept from the split-pass variant).
            agg_output = layer(corr_embed, projected_guidance, projected_text_guidance)
            part_corr_embed, obj_corr_embed = agg_output[:, :, :num_part_classes], agg_output[:, :, num_part_classes:]

            corr_embed = torch.cat([part_corr_embed, obj_corr_embed], dim=2)

        part_obj_logit = self.conv_decoder(corr_embed, projected_decoder_guidance)  # (B, T_po, 96, 96)

        # ---- pathway ②: object-specific part cost, built from pathway ①'s aggregated embeddings ----
        b, c, t, h, w = corr_embed.shape
        num_text_classes = text_specific_part_feats.shape[1]  # T_s, including the BG class (last)

        # (B, C, T_po, H, W) -> (B, T_po, C, H*W): class axis at dim 1 so torch.gather can index it
        re_corr_embed = rearrange(corr_embed, 'B C T H W -> B T C (H W)')

        # For each of the T_s - 1 real "<obj>'s <part>" classes build a 2C feature:
        #   channels [:c]  = aggregated embedding of its generic part (index from part_index_map)
        #   channels [c:]  = aggregated embedding of its object      (index from obj_index_map)
        # The index maps (1, 1, 1, T_s-1) are permuted to (1, T_s-1, 1, 1) and repeated to
        # (B, T_s-1, C, H*W), the shape torch.gather needs to pick whole class slices along dim 1.
        specific_part_embed = torch.zeros((b, num_text_classes - 1, c * 2, h * w), device=re_corr_embed.device)
        specific_part_embed[..., :c, :] += torch.gather(re_corr_embed[:, :num_part_classes], 1, part_index_map.permute(0, 3, 1, 2).repeat(b, 1, *re_corr_embed.shape[2:]))
        specific_part_embed[..., c:, :] += torch.gather(re_corr_embed[:, num_part_classes:], 1, obj_index_map.permute(0, 3, 1, 2).repeat(b, 1, *re_corr_embed.shape[2:]))
        # Background class: the last E_po class (BG) embedding, duplicated to 2C:
        # (B, C, H*W) -> repeat -> (B, 2C, H*W) -> (B, 1, 2C, H*W); appended last -> (B, T_s, 2C, H*W)
        specific_part_embed = torch.cat([specific_part_embed, re_corr_embed[:,-1].repeat(1, 2, 1).unsqueeze(1)], dim=1)

        # (B, T_s, 2C, H*W) -> (B, T_s, 2C, H, W)
        cost_feats = specific_part_embed.reshape(b, num_text_classes, -1, h, w)
        cost_feats = rearrange(cost_feats, 'B T C H W -> (B T) C H W', B=b)  # fold classes for the 1x1 conv
        cost_feats = self.conv_proj_feat(cost_feats)  # 2C -> text dim (e.g. 768)
        cost_feats = rearrange(cost_feats, '(B T) C H W -> B T C H W', B=b)

        # Cost Aggregation for Object Specific Parts
        # cosine of each class's projected feature map with that class's E_s text, per template
        cost_corr = self.correlation_cost(cost_feats, text_specific_part_feats)  # (B, P, T_s, H, W)

        # Specific Part Normalization
        # cost_corr = F.softmax(cost_corr, dim=2)

        cost_corr_embed = self.cost_corr_embed(cost_corr)  # conv2: (B, P, T_s, H, W) -> (B, C, T_s, H, W)
        if extra_specific_cost is not None:
            # second cost volume (B 1 T H W), e.g. RADIO's text-aligned features (MODEL.RADIO.TEXT_COST),
            # through a per-channel gain created at zero by the predictor
            # Dual cost volume: radio_gain is (1, C, 1, 1, 1), so the single RADIO cost plane is broadcast
            # to all C channels with a learned weight each, after conv2 and before aggregation. Zero init
            # means a freshly built model gives exactly the same output as the checkpoint it fine-tunes;
            # training then decides how much of the RADIO cost to let in.
            cost_corr_embed = cost_corr_embed + self.radio_gain * extra_specific_cost

        if self.text_guidance_projection is not None:
            # same text-guidance recipe as pathway ①, now for the E_s classes: (B, T_s, P, C) -> (B, T_s, 128)
            text_specific_part_feats = text_specific_part_feats.mean(dim=-2)
            text_specific_part_feats = text_specific_part_feats / text_specific_part_feats.norm(dim=-1, keepdim=True)
            projected_text_guidance = self.text_guidance_projection(text_specific_part_feats)

        # Aggregation layers of pathway ②; same 24x24 appearance guidance as pathway ①
        for layer in self.layers_specific_part:
            cost_corr_embed = layer(
                cost_corr_embed, projected_guidance, projected_text_guidance
            )
            # cost_corr_embed = layer(
            #     cost_corr_embed, text_guidance=projected_text_guidance
            # )

        # same decoder weights as pathway ①
        logit = self.conv_decoder(cost_corr_embed, projected_decoder_guidance)  # (B, T_s, 96, 96)

        if return_cost:
            costs = {
                "part_obj_cost": corr, # B P T H W
                # note: the raw pathway ② cost, *without* the RADIO extra cost (that is added after conv2)
                "specific_part_cost": cost_corr, # B P T H W
                "part_obj_cost_emb": corr_embed, # B C T H W
                "specific_part_cost_emb": cost_corr_embed, # B C T H W
            }

            return part_obj_logit, logit, costs

        return part_obj_logit, logit, None
