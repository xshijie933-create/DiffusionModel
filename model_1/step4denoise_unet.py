#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""条件去噪 U-Net：支持 DDPM 的 ε-prediction 与 v-prediction。

与上游脚本的衔接：
    step2acc_residual.py → r0 = (observation - prediction) / s_r   （无效格点 NaN）
    step3noised.py     → r_t = sqrt(ᾱ_t)·r0 + sqrt(1-ᾱ_t)·ε
    本文件      → model_output = DenoiseUNet(r_t, t[, cond])，训练目标由 Step5 决定

设计要点：
    - 编码器 4 级（64/128/256/512），每级残差块 + 2× 下采样；瓶颈 2 个残差块；
      解码器逐级上采样并拼接跳连，输出与输入同形状、同分辨率。
    - 181×360 含奇数维：下采样前补偶、上采样后按 skip 尺寸左上裁剪，
      因此支持任意 (H,W)，无需把网格 resize 到 192×368。
    - 时间步 t：正弦频率嵌入 + 两层 MLP，逐块注入（GroupNorm 后相加）。
    - 全部 GroupNorm+SiLU：不依赖 batch 统计，小 batch/单样本推理安全。
    - cond（可选）：条件场（如 NMME 原始预报）在通道维与 r_t 拼接。
    - 无效格点的 NaN 会在卷积中扩散污染全场：forward 接收 valid_mask，
      进网前将无效格点填 0；损失必须由调用方只在有效格点上计算。

只训练本网络；step1frozen_resunet.py 的基线保持冻结，优化器不要接收它的参数。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """离散时间步 t → 固定维向量：多频率 sin/cos 拼接后经两层 MLP。"""

    def __init__(self, out_dim):
        super().__init__()
        # out_dim 须为偶数：sin/cos 各占一半
        if not isinstance(out_dim, int) or out_dim < 2 or out_dim % 2:
            raise ValueError("time_dim must be a positive even integer >= 2")
        self.out_dim = out_dim
        self.mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2), nn.SiLU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, t):
        # t: [B] 整数/浮点时间步 → temb: [B, out_dim]
        t = t.reshape(-1).float()
        half = self.out_dim // 2
        # 频率 10000^{-i/half}：低频分量刻画整体进度，高频分辨相邻步长
        exponent = torch.arange(half, device=t.device, dtype=torch.float32) / half
        args = t[:, None] * (1.0 / (10000.0 ** exponent))[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, 2*half]
        return self.mlp(emb)


class ResidualConvBlock(nn.Module):
    """conv→GN→SiLU（+时间嵌入）→conv→GN，残差相加后再激活（预激活风格）。"""

    def __init__(self, in_ch, out_ch, time_dim, time_film=False):
        super().__init__()
        groups = math.gcd(8, out_ch)  # 通道数整除组数：64/128/256/512 → 8 组
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        # 时间嵌入投影到本层通道数，逐通道加在特征上
        self.time_film = bool(time_film)
        self.time_proj = nn.Linear(time_dim, out_ch * (2 if self.time_film else 1))
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        # 通道数变化时用 1×1 卷积对齐残差
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x, temb):
        h = self.norm1(self.conv1(x))
        time = self.time_proj(temb)[:, :, None, None]
        if self.time_film:
            scale, shift = time.chunk(2, dim=1)
            h = self.act(h * (1.0 + scale) + shift)
        else:
            h = self.act(h) + time
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class Downsample(nn.Module):
    """stride-2 卷积：先补偶（右下侧）再降采样，H,W → ceil(H/2), ceil(W/2)。"""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))  # 只补右/下，与上采样裁剪方向对应
        return self.conv(x)


class SpatialAttention(nn.Module):
    """Multi-head self-attention at the bottleneck spatial resolution."""

    def __init__(self, channels, heads=4):
        super().__init__()
        heads = min(heads, channels)
        while channels % heads:
            heads -= 1
        self.heads = heads
        self.norm = nn.GroupNorm(math.gcd(8, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        batch, channels, height, width = x.shape
        dim = channels // self.heads
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.reshape(batch, self.heads, dim, -1).transpose(-2, -1)
        k = k.reshape(batch, self.heads, dim, -1)
        v = v.reshape(batch, self.heads, dim, -1).transpose(-2, -1)
        weights = torch.softmax(torch.matmul(q, k) / math.sqrt(dim), dim=-1)
        out = torch.matmul(weights, v).transpose(-2, -1).reshape(
            batch, channels, height, width)
        return x + self.proj(out)


class DenoiseUNet(nn.Module):
    """可用于 ε/v-prediction 的条件去噪 U-Net。

    Args:
        in_channels:   输入场通道数（缩放残差 r_t，通常为 1）
        out_channels:  输出通道数（ε 预测，与 in_channels 一致）
        base_channels: 编码器首级通道数（各级 ×1/×2/×4/×8）
        cond_channels: 条件场通道数；0 表示无条件输入
        time_dim:      时间步嵌入维度
    """

    def __init__(self, in_channels=1, out_channels=1, base_channels=64,
                 channel_mults=(1, 2, 4, 8), cond_channels=0, time_dim=256,
                 mask_condition=True, use_attention=False, time_film=False):
        super().__init__()
        if base_channels <= 0 or not channel_mults or any(m <= 0 for m in channel_mults):
            raise ValueError("base_channels and channel_mults must be positive")
        if in_channels <= 0 or out_channels <= 0 or cond_channels < 0:
            raise ValueError("Invalid channel counts")
        self.cond_channels = cond_channels
        # True=旧行为(条件在无效点置0)；False=bbox_context(环流保留整个 bbox，仅残差/损失限 EC)
        self.mask_condition = bool(mask_condition)
        self.use_attention = bool(use_attention)
        self.time_film = bool(time_film)
        dims = [base_channels * m for m in channel_mults]

        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        # 入口采用“早期融合”：forward 中会把带噪残差 r_t 与 cond 在通道维拼接，
        # 然后由这一套共享的 encoder/decoder 提取特征；这里没有为条件场单独设置 encoder。
        # 例如默认配置通常为 1 个 r_t 通道 + 10 个条件通道（8 个环流、
        # 1 个 ResUNet 基线、1 个有效区掩膜）。实际条件数由 checkpoint 的 cond_channels 决定。
        # 入口：r_t 与条件通道拼接后的 3×3 卷积
        self.stem = nn.Conv2d(in_channels + cond_channels, dims[0], 3, padding=1)

        # 编码路径：每级 残差块(升通道) + 下采样；下采样前的特征作跳连缓存
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        in_ch = dims[0]
        for out_ch in dims:
            self.down_blocks.append(ResidualConvBlock(in_ch, out_ch, time_dim, time_film))
            self.downsamples.append(Downsample(out_ch))
            in_ch = out_ch

        # 瓶颈：分辨率最低处的处理顺序固定为
        #   第一个残差块 -> （可选）空间多头自注意力 -> 第二个残差块。
        # 这里的 self-attention 作用于已融合的特征，而非显式地让残差查询条件场；
        # 后者需要额外的条件 encoder 和 cross-attention。
        self.mid1 = ResidualConvBlock(dims[-1], dims[-1], time_dim, time_film)
        self.mid_attention = (SpatialAttention(dims[-1]) if self.use_attention
                              else nn.Identity())
        self.mid2 = ResidualConvBlock(dims[-1], dims[-1], time_dim, time_film)

        # 解码路径：与跳连逆序；上采样拼接后 通道 (x_ch + skip_ch) → skip_ch
        self.up_blocks = nn.ModuleList()
        in_ch = dims[-1]
        for skip_ch in reversed(dims):
            self.up_blocks.append(ResidualConvBlock(
                in_ch + skip_ch, skip_ch, time_dim, time_film))
            in_ch = skip_ch

        # 出口：3×3 + 1×1 到目标通道；零初始化使初始输出≈0，训练更稳
        self.out = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], 3, padding=1), nn.SiLU(),
            nn.Conv2d(dims[0], out_channels, 1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, r_t, t, cond=None, valid_mask=None):
        """预测噪声。

        Args:
            r_t:       [B, in_channels, H, W] 加噪缩放残差（可能含 NaN）
            t:         [B] 整数时间步（0..T-1）
            cond:      [B, cond_channels, H, W] 条件场；cond_channels>0 时必填
            valid_mask:[B, H, W] bool；无效格点进网前填 0，阻断 NaN 传播
            （仅当 mask_condition=True 时先把条件场在无效点置 0；
              mask_condition=False 时条件保留全 bbox，r_t 仍按掩膜置 0）

        Returns:
            ε_pred: [B, out_channels, H, W]，与 r_t 同形状
        """
        if r_t.ndim != 4 or t.numel() != r_t.shape[0]:
            raise ValueError("Expected r_t [B,C,H,W] and one timestep per sample")
        if valid_mask is not None:
            if valid_mask.shape != (r_t.shape[0], *r_t.shape[-2:]):
                raise ValueError("valid_mask must be [B,H,W]")
            valid_mask = valid_mask.bool()
            # NaN × 0 = NaN，必须用 torch.where 显式替换，不能乘法置零
            r_t = torch.where(valid_mask[:, None], r_t, torch.zeros_like(r_t))
        # r_t 是待去噪对象；cond 包含基线预测及可选的环流、掩膜、坐标和时间元数据。
        # 二者以下方 cat 进行早期融合，之后共用同一条 U-Net 编码/解码路径。
        x = r_t
        if self.cond_channels:
            if cond is None:
                raise ValueError("cond_channels=%d，forward 需要传 cond" % self.cond_channels)
            if cond.shape[-2:] != r_t.shape[-2:]:
                raise ValueError("cond 空间形状 %s 与 r_t %s 不符"
                                 % (tuple(cond.shape[-2:]), tuple(r_t.shape[-2:])))
            if cond.shape[:2] != (r_t.shape[0], self.cond_channels):
                raise ValueError("cond batch/channel dimensions do not match the network")
            if valid_mask is not None and self.mask_condition:
                # 仅 zero_invalid 策略清零条件；bbox_context 保留 EC 外的环流上下文
                cond = torch.where(valid_mask[:, None], cond, torch.zeros_like(cond))
            # [B, 1, H, W] + [B, C_cond, H, W] -> [B, 1 + C_cond, H, W]
            x = torch.cat([x, cond], dim=1)

        temb = self.time_embed(t)  # [B, time_dim]

        # 编码：缓存每级下采样前的特征与形状
        skips = []
        x = self.stem(x)
        for block, down in zip(self.down_blocks, self.downsamples):
            x = block(x, temb)
            skips.append(x)
            x = down(x)

        # 瓶颈顺序：residual block -> optional self-attention -> residual block。
        # self.mid_attention 为 Identity 时（--no-attention），此处不改变特征。
        x = self.mid2(self.mid_attention(self.mid1(x, temb)), temb)

        # 解码：双线性 2× 上采样 → 按 skip 尺寸左上裁剪（还原补偶）→ 拼接 → 残差块
        for block, skip in zip(self.up_blocks, reversed(skips)):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = x[..., :skip.shape[-2], :skip.shape[-1]]
            x = torch.cat([x, skip], dim=1)
            x = block(x, temb)

        return self.out(x)


if __name__ == "__main__":
    # 自检：奇数分辨率任意进出同形状；参数量可接受
    torch.manual_seed(0)
    net = DenoiseUNet(in_channels=1, cond_channels=1)
    x = torch.randn(2, 1, 181, 360)
    c = torch.randn(2, 1, 181, 360)
    t = torch.randint(0, 1000, (2,))
    out = net(x, t, cond=c)
    print("输出形状：", tuple(out.shape))          # 期望 (2, 1, 181, 360)
    print("参数量：%.2fM" % (sum(p.numel() for p in net.parameters()) / 1e6))
