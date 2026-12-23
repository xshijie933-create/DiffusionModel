#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Created on 2021/7/19 11:17
@author: Tongxuan
@Email: tongxuan@tea.ac.cn

# 参考：
# arxiv 1505.04597
# arxiv 1801.05746，官方实现：https://github.com/ternaus/TernausNet
# https://blog.csdn.net/github_36923418/article/details/83273107
# pixelshuffle参考: arxiv 1609.05158

# ============================================================
# 本文件为 ResUnet 模型定义（Step0），供 Step4(训练)/Step5(测试) 导入使用：
# 1. 编码器(Encoder)：ResNet50 预训练模型的前几层（卷积+4个残差stage），
#    将输入(1通道,192*368)逐级降采样提取特征
# 2. 解码器(Decoder)：多个 DecoderBlock 逐步上采样，与编码器对应层
#    跳跃连接(cat)融合多尺度特征
# 3. 输出层(final)：与 code/V1/ResUnet/Step0 完全一致，固定输出为 35*61
#    中国区域；Step1 推理后再按 ChinaGrid 嵌回全球 181*360 网格供扩散流程使用
# 定稿参数：backbone=resnet34(下方backbone变量)，BN开启，
#           解码上采样使用pixelshuffle
# ============================================================
"""
import code
import torch
import torch.nn as nn
import torch.nn.functional as tnf
import torchvision.models as models


backbone = 'resnet34'

class DecoderBlock(nn.Module):
    """
    U-Net中的解码模块
    采用每个模块一个stride为1的3*3卷积加一个上采样层的形式
    上采样层可使用'deconv'、'pixelshuffle', 其中pixelshuffle必须要mid_channels=4*out_channles
    定稿采用pixelshuffle
    BN_enable控制是否存在BN，定稿设置为True
    """
    def __init__(self, in_channels, mid_channels, out_channels, upsample_mode='pixelshuffle', BN_enable=True):
        super().__init__()
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.out_channels = out_channels
        self.upsample_mode = upsample_mode
        self.BN_enable = BN_enable

        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=3, stride=1, padding=1,
                              bias=False)

        if self.BN_enable:
            self.norm1 = nn.BatchNorm2d(mid_channels)
        # self.relu1 = nn.ReLU(inplace=False)
        # self.relu2 = nn.ReLU(inplace=False)

        if self.upsample_mode == 'deconv':
            self.upsample = nn.ConvTranspose2d(in_channels=mid_channels, out_channels=out_channels,
                                               kernel_size=3, stride=2, padding=1, output_padding=1, bias=False)
        elif self.upsample_mode == 'pixelshuffle':
            self.upsample = nn.PixelShuffle(upscale_factor=2)
        if self.BN_enable:
            self.norm2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        if self.BN_enable:
            x = self.norm1(x)
        x = tnf.relu(x)
        x = self.upsample(x)
        if self.BN_enable:
            x = self.norm2(x)
        x = tnf.relu(x)
        return x


class Resnet50_Unet(nn.Module):
    """
    定稿使用resnet50作为backbone
    BN_enable控制是否存在BN，定稿设置为True
    """

    def __init__(self, inputchannel, outputchannel, BN_enable=True,
                 resnet_pretrain=False, target_shape=(35, 61)):
        super().__init__()
        self.BN_enable = BN_enable
        self.target_shape = tuple(int(value) for value in target_shape)
        if len(self.target_shape) != 2 or any(value <= 0 for value in self.target_shape):
            raise ValueError("target_shape must contain two positive dimensions")
        # encoder部分
        # 使用resnet34或50预定义模型，由于单通道入，因此自定义第一个conv层，同时去掉原fc层
        # 剩余网络各部分依次继承
        # 经过测试encoder取三层效果比四层更佳，因此降采样、升采样各取4次
        if backbone == 'resnet34':
            #resnet = models.resnet34(pretrained=resnet_pretrain)
            if hasattr(models, 'ResNet34_Weights'):
                weights = models.ResNet34_Weights.DEFAULT if resnet_pretrain else None
                resnet = models.resnet34(weights=weights)
            else:
                # Older torchvision uses pretrained; the architecture is unchanged.
                resnet = models.resnet34(pretrained=resnet_pretrain)
            filters = [64, 64, 128, 256, 512]
        elif backbone == 'resnet50':
            resnet = models.resnet50(pretrained=resnet_pretrain)
            filters = [64, 256, 512, 1024, 2048]
        elif backbone == 'resnet101':
            resnet = models.resnet101(pretrained=resnet_pretrain)
            filters = [64, 256, 512, 1024, 2048]
        elif backbone == 'resnet152':
            resnet = models.resnet152(pretrained=resnet_pretrain)
            filters = [64, 256, 512, 1024, 2048]

        self.firstconv = nn.Conv2d(in_channels=inputchannel, out_channels=64, kernel_size=3, stride=1, padding=(1,1),
                                   bias=False)  # 根据实际通道数修改
        # 以下各部分直接继承 ResNet 预训练结构的对应层
        self.firstbn = resnet.bn1
        self.firstrelu = tnf.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        # decoder部分
        self.center = DecoderBlock(in_channels=filters[4], mid_channels=filters[4] * 4, out_channels=filters[4],
                                   BN_enable=self.BN_enable)
        self.decoder0 = DecoderBlock(in_channels=filters[4] + filters[3], mid_channels=filters[3] * 4,
                                     out_channels=filters[3], BN_enable=self.BN_enable)
        self.decoder1 = DecoderBlock(in_channels=filters[3] + filters[2], mid_channels=filters[2] * 4,
                                     out_channels=filters[2], BN_enable=self.BN_enable)
        self.decoder2 = DecoderBlock(in_channels=filters[2] + filters[1], mid_channels=filters[1] * 4,
                                     out_channels=filters[1], BN_enable=self.BN_enable)
        # self.decoder3 = DecoderBlock(in_channels=filters[1] + filters[0], mid_channels=filters[0] * 4,
        #                              out_channels=filters[0], BN_enable=self.BN_enable)
        if self.BN_enable:
            self.final = nn.Sequential(
                nn.Conv2d(in_channels = filters[1], out_channels = 32, kernel_size= 3, padding=1),
                nn.BatchNorm2d(32) if BN_enable else nn.Identity(),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(self.target_shape),
                nn.Conv2d(in_channels =32, out_channels = outputchannel, kernel_size=1)  # 1x1 Conv to adjust the output channels
            )
        else:
            self.final = nn.Sequential(
                nn.Conv2d(in_channels = filters[1], out_channels = 32, kernel_size= 3, padding=1),
                nn.BatchNorm2d(32) if BN_enable else nn.Identity(),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(self.target_shape),
                nn.Conv2d(in_channels =32, out_channels = outputchannel, kernel_size=1)  # 1x1 Conv to adjust the output channels
            )

    def forward(self, x):
        # 编码器：stem + maxpool 后逐级残差下采样，缓存 e1~e4 供跳连
        x = self.firstconv(x)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x_ = self.firstmaxpool(x)
        e1 = self.encoder1(x_)  # h/w不变
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        # 解码器：center 上采样后，与编码器对应级 cat 跳连，逐级恢复分辨率
        center = self.center(e4)
        d1 = self.decoder0(torch.cat([center, e3], dim=1))
        d2 = self.decoder1(torch.cat([d1, e2], dim=1))
        d3 = self.decoder2(torch.cat([d2, e1], dim=1))

        # final 输出为 [B, target_h, target_w]（squeeze 掉通道维）
        return self.final(d3).squeeze(1)
