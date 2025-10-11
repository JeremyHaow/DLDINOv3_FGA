import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from typing import Optional
import torch.utils.model_zoo as model_zoo


# ResNet预训练权重URL
RESNET_URLS = {
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
}


class WSGM(nn.Module):
    """
    权重共享引导模块 (Weight-Shared Guidance Module)
    战略性地介入ViT处理流程，引导注意力集中于伪造特有的特征
    """
    def __init__(self, input_dim, bottleneck_dim, dropout_prob=0.5):
        super().__init__()
        # 瓶颈架构：压缩 -> 中间层 -> 扩展
        self.compression = nn.Linear(input_dim, bottleneck_dim)
        self.middle = nn.Linear(bottleneck_dim, bottleneck_dim)
        self.expansion = nn.Linear(bottleneck_dim, input_dim)
        
        # 激活函数和正则化
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        nn.init.normal_(self.compression.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.compression.bias, 0)
        nn.init.normal_(self.middle.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.middle.bias, 0)
        nn.init.normal_(self.expansion.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.expansion.bias, 0)
    
    def forward(self, x):
        """
        前向传播: WSGM(x) = Expansion(ReLU(Middle(ReLU(Compression(x)))))
        """
        # 压缩阶段
        compressed = self.compression(x)
        compressed = self.relu1(compressed)
        compressed = self.dropout1(compressed)
        
        # 中间处理
        middle = self.middle(compressed)
        middle = self.relu2(middle)
        middle = self.dropout2(middle)
        
        # 扩展阶段
        expanded = self.expansion(middle)
        
        return expanded


def conv3x3(in_planes, out_planes, stride=1):
    """3x3卷积"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1卷积"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class MultiScaleConv1D(nn.Module):
    """多尺度一维卷积模块"""
    def __init__(self, channels, kernel_sizes=[3, 5, 7]):
        super().__init__()
        self.convs = nn.ModuleList()
        for k in kernel_sizes:
            pad = k // 2
            self.convs.append(
                nn.Conv1d(channels, channels, kernel_size=k, padding=pad, groups=channels, bias=False)
            )
        
        self.fusion = nn.Conv1d(len(kernel_sizes) * channels, channels, kernel_size=1, groups=channels, bias=False)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        features = [conv(x) for conv in self.convs]
        fused = self.fusion(torch.cat(features, dim=1))
        return self.norm(fused)


class HEMA(nn.Module):
    """高效混合注意力模块 (Height-Width Efficient Mixed Attention)"""
    def __init__(self, channels, kernel_sizes=[3, 5, 7]):
        super().__init__()
        self.height_conv = MultiScaleConv1D(channels, kernel_sizes)
        self.width_conv = MultiScaleConv1D(channels, kernel_sizes)
        self.height_norm = nn.LayerNorm(channels)
        self.width_norm = nn.LayerNorm(channels)
        
    def forward(self, x):
        b, c, h, w = x.size()
        
        # 高度方向注意力
        x_h = torch.mean(x, dim=3, keepdim=True).view(b, c, h)
        attn_h = self.height_conv(x_h)
        attn_h = attn_h.transpose(1, 2)  # (b, h, c)
        attn_h = self.height_norm(attn_h)
        attn_h = attn_h.transpose(1, 2).view(b, c, h, 1)  # (b, c, h, 1)
        
        # 宽度方向注意力
        x_w = torch.mean(x, dim=2, keepdim=True).view(b, c, w)
        attn_w = self.width_conv(x_w)
        attn_w = attn_w.transpose(1, 2)  # (b, w, c)
        attn_w = self.width_norm(attn_w)
        attn_w = attn_w.transpose(1, 2).view(b, c, 1, w)  # (b, c, 1, w)
        
        # 应用注意力
        attn_h = torch.sigmoid(attn_h)
        attn_w = torch.sigmoid(attn_w)
        
        return x * attn_h * attn_w


class ResNetBlock(nn.Module):
    """ResNet瓶颈块"""
    expansion = 4
    
    def __init__(self, in_channels, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv1x1(in_channels, channels)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = conv3x3(channels, channels, stride)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = conv1x1(channels, channels * self.expansion)
        self.bn3 = nn.BatchNorm2d(channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        return self.relu(out)


class DWTExtractor(nn.Module):
    """DWT高频分量提取器"""
    def __init__(self, mode='symmetric', wave='bior1.3'):
        super().__init__()
        self.mode = mode
        self.wave = wave
        
    def forward(self, x):
        """提取DWT高频分量"""
        from pytorch_wavelets import DWTForward
        
        dwt = DWTForward(J=1, mode=self.mode, wave=self.wave).to(x.device)
        _, high_freq = dwt(x)
        
        # 选择对角高频分量并调整大小
        diagonal = high_freq[0][:, :, 2, :, :]  # shape: (B, C, H, W)
        resized = transforms.Resize([x.shape[-2], x.shape[-1]])(diagonal)
        
        return resized


class LaplaceExtractor(nn.Module):
    """Laplace 锐化特征提取器"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        laplacian_kernel = torch.tensor([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ], dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
        kernel = laplacian_kernel.repeat(x.shape[1], 1, 1, 1)
        return F.conv2d(x, kernel, padding=1, groups=x.shape[1])


class FusionBranch(nn.Module):
    """频域融合分支（DWT + Laplace，add 融合）"""
    def __init__(self, num_layers=[3, 4]):
        super().__init__()
        self.dwt_extractor = DWTExtractor()
        self.laplace_extractor = LaplaceExtractor()
        # 共享卷积：对 DWT 高频与 Laplace 锐化后的特征使用同一卷积以简化参数
        self.conv3x3 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.hema = HEMA(64)
        
        # ResNet层
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # 构建ResNet层
        self.in_channels = 64
        self.layer1 = self._make_layer(64, num_layers[0])
        self.layer2 = self._make_layer(128, num_layers[1], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
    def _make_layer(self, channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != channels * ResNetBlock.expansion:
            downsample = nn.Sequential(
                conv1x1(self.in_channels, channels * ResNetBlock.expansion, stride),
                nn.BatchNorm2d(channels * ResNetBlock.expansion),
            )
            
        layers = []
        layers.append(ResNetBlock(self.in_channels, channels, stride, downsample))
        self.in_channels = channels * ResNetBlock.expansion
        
        for _ in range(1, blocks):
            layers.append(ResNetBlock(self.in_channels, channels))
            
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """前向传播"""
        # DWT 高频与 Laplace 锐化两路特征
        dwt_input = self.dwt_extractor(x)
        laplace_input = self.laplace_extractor(x)
        dwt_feat = self.conv3x3(dwt_input)
        sharp_feat = self.conv3x3(laplace_input)

        # 分别进入 HEMA，再融合（add）
        dwt_feat = self.hema(dwt_feat)
        sharp_feat = self.hema(sharp_feat)
        features = dwt_feat + sharp_feat
        
        # ResNet处理
        features = self.bn1(features)
        features = self.relu(features)
        features = self.maxpool(features)
        features = self.layer1(features)
        features = self.layer2(features)
        
        # 全局平均池化
        features = self.avgpool(features)
        features = features.view(features.size(0), -1)  # 展平为 (B, 512)
        
        # 检查特征是否包含NaN
        if torch.isnan(features).any():
            print(f"[警告] 融合特征包含NaN值")
            features = torch.nan_to_num(features, nan=0.0)
        
        return features


class CLIPBranch(nn.Module):
    """CLIP分支网络（集成WSGM模块）"""
    def __init__(self, clip_model_name='ViT-L/14', normalize=True, 
                 enable_wsgm=True, wsgm_reduction_factor=4, wsgm_count=8,
                 use_projection=False, projection_dim=512):
        super().__init__()
        self.clip_model = None
        self.embed_dim = None
        self.effective_embed_dim = None  # 初始化为None
        self.normalize = normalize
        self.enable_wsgm = enable_wsgm
        self.wsgm_reduction_factor = wsgm_reduction_factor
        self.wsgm_count = wsgm_count
        self.use_projection = use_projection
        self.projection_dim = projection_dim
        self.projection_layer = None
        self._clip_device = None  # 记录CLIP当前所在设备，避免每步重复迁移
        
        # CLIP标准化参数
        self.register_buffer(
            'mean', 
            torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std', 
            torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        )
        
        # 加载CLIP模型
        self._load_clip_model(clip_model_name)
        
    def _load_clip_model(self, model_name):
        """加载CLIP模型（支持WSGM）"""
        try:
            # 使用带有WSGM的CLIP模型构建函数
            from models.clip.model import build_model as build_clip_model
            
            # 如果是模型名称，先下载权重
            if model_name in ['ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px', 'RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64']:
                from models.clip.clip import _download, _MODELS
                import os
                model_path = _download(_MODELS[model_name], os.path.expanduser("~/.cache/clip"))
                
                # 尝试加载为state_dict，如果是TorchScript则使用jit.load
                try:
                    state_dict = torch.jit.load(model_path, map_location='cpu')
                    # 检查是否是TorchScript模型
                    if hasattr(state_dict, 'state_dict'):
                        state_dict = state_dict.state_dict()
                    elif not isinstance(state_dict, dict):
                        # 如果是TorchScript模型，尝试直接使用
                        print(f"[信息] 检测到TorchScript模型，尝试直接使用")
                        self.clip_model = state_dict
                        # 统一使用FP32避免半精度数值不稳定
                        try:
                            self.clip_model = self.clip_model.to(dtype=torch.float32)
                        except Exception:
                            try:
                                self.clip_model.float()
                            except Exception:
                                pass
                        # 不强制eval，保持训练态以更新WSGM
                        self._infer_embed_dim()
                        self._setup_projection_layer()
                        return
                except Exception as e:
                    print(f"[警告] 权重加载失败: {e}")
                    raise
            else:
                # 假设是本地路径
                state_dict = torch.jit.load(model_name, map_location='cpu')
                if hasattr(state_dict, 'state_dict'):
                    state_dict = state_dict.state_dict()
            
            # 使用集成WSGM的build_model构建
            self.clip_model = build_clip_model(state_dict)
            # 统一使用FP32避免半精度数值不稳定
            try:
                self.clip_model = self.clip_model.to(dtype=torch.float32)
            except Exception:
                try:
                    self.clip_model.float()
                except Exception:
                    pass
            
            # 根据 enable_wsgm 控制 WSGM 的启用与训练
            params = []
            if not self.enable_wsgm:
                # 不启用WSGM：冻结全部CLIP参数，并使用评估模式
                for name, p in self.clip_model.named_parameters():
                    p.requires_grad = False
                try:
                    self.clip_model.eval()
                except Exception:
                    pass
            else:
                # 冻结除 WSGM 外的 CLIP 参数，仅 WSGM 可训练
                for name, p in self.clip_model.named_parameters():
                    if ("WSGM" in name and "visual" in name) or name == "fc.weight" or name == "fc.bias":
                        p.requires_grad = True
                        params.append(name)
                        print(f"[信息] 可训练参数: {name}")
                    else:
                        p.requires_grad = False
            
            # 不要设置为eval模式，因为我们需要WSGM的梯度
            # self.clip_model.eval()
            
            # 推断嵌入维度
            self._infer_embed_dim()
            
            # 创建可选的投影层
            self._setup_projection_layer()
            
        except Exception as e:
            print(f"[警告] 无法加载CLIP模型 '{model_name}': {e}")
            import traceback
            print(f"[调试] 详细错误信息: {traceback.format_exc()}")
            self.clip_model = None
            self.embed_dim = None
            self.effective_embed_dim = None
            
    def _infer_embed_dim(self):
        """推断CLIP嵌入维度"""
        if self.clip_model is None:
            return
            
        try:
            # 尝试不同方式获取嵌入维度
            if hasattr(self.clip_model, 'visual') and hasattr(self.clip_model.visual, 'proj'):
                if isinstance(self.clip_model.visual.proj, torch.nn.Parameter):
                    self.embed_dim = self.clip_model.visual.proj.shape[1]
            elif hasattr(self.clip_model, 'text_projection'):
                self.embed_dim = self.clip_model.text_projection.shape[1]
            else:
                self.embed_dim = None
                
        except Exception:
            self.embed_dim = None
            self.effective_embed_dim = None
    
    def _setup_projection_layer(self):
        """设置可选的投影层"""
        if self.use_projection and self.embed_dim is not None:
            self.projection_layer = nn.Sequential(
                nn.Linear(self.embed_dim, self.projection_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(self.projection_dim, self.projection_dim)
            )
            # 更新有效的嵌入维度
            self.effective_embed_dim = self.projection_dim
            print(f"[信息] 添加CLIP投影层: {self.embed_dim} → {self.projection_dim}")
        else:
            self.effective_embed_dim = self.embed_dim
            
    def forward(self, x):
        """前向传播"""
        if self.clip_model is None:
            return None
            
        # 确保CLIP模型在与输入相同的设备上，仅在需要时迁移一次
        try:
            input_device = x.device
            if self._clip_device != input_device:
                self.clip_model.to(device=input_device)
                self._clip_device = input_device
        except Exception:
            pass

        # 调整输入尺寸
        input_res = getattr(getattr(self.clip_model, 'visual', None), 'input_resolution', 224)
        if x.shape[-1] != input_res or x.shape[-2] != input_res:
            x = F.interpolate(x, size=(input_res, input_res), mode='bicubic', align_corners=False)
        
        # 在FP32中做稳健的预处理
        x = x.float()
        
        # 自动判断是否为0~255图像并缩放到0~1
        if self.normalize:
            try:
                x_max = float(x.max())
                x_min = float(x.min())
            except Exception:
                x_max, x_min = 1.0, 0.0
            if x_max > 1.5 and x_min >= 0.0:
                x = x / 255.0
        
        # 清理异常值并限制范围
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"[警告] CLIP输入包含NaN/Inf，已清理")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x = torch.clamp(x, 0.0, 1.0)
        
        # 标准化（在FP32中执行）
        if self.normalize:
            x = (x - self.mean.type_as(x)) / self.std.type_as(x)
        
        # 匹配模型参数dtype（此时应为FP32）
        try:
            param_dtype = next(self.clip_model.parameters()).dtype
            x = x.to(dtype=param_dtype)
        except StopIteration:
            pass
        
        # 提取特征（允许WSGM参数参与梯度计算）
        # 使用 channels_last 有利于卷积打补丁阶段；并在 AMP 下显式禁用 CLIP autocast，保持 FP32 稳定
        try:
            x = x.contiguous(memory_format=torch.channels_last)
        except Exception:
            pass
        if not self.enable_wsgm:
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=False):
                    features = self.clip_model.encode_image(x)
        else:
            with torch.cuda.amp.autocast(enabled=False):
                features = self.clip_model.encode_image(x)
        
        # 处理可能的tuple返回值
        if isinstance(features, tuple):
            features = features[0]  # 取第一个元素（CLIP特征）
        
        # 检查特征是否包含NaN
        if torch.isnan(features).any():
            print(f"[警告] CLIP特征包含NaN值")
            features = torch.nan_to_num(features, nan=0.0)
    
        # 应用可选的投影层
        if self.use_projection and self.projection_layer is not None:
            features = self.projection_layer(features)
            
        return features


class MLP(nn.Module):
    """
    多层感知机 (Multi-Layer Perceptron)
    用于特征变换和分类
    """
    def __init__(self, input_dim, hidden_dims, output_dim, 
                 activation='relu', dropout=0.1, use_norm=True):
        super().__init__()
        
        # 构建层维度列表
        if isinstance(hidden_dims, int):
            hidden_dims = [hidden_dims]
        
        dims = [input_dim] + hidden_dims + [output_dim]
        
        # 选择激活函数
        if activation.lower() == 'relu':
            act_fn = nn.ReLU
        elif activation.lower() == 'gelu':
            act_fn = nn.GELU
        elif activation.lower() == 'swish':
            act_fn = nn.SiLU
        else:
            act_fn = nn.ReLU
        
        # 构建网络层
        layers = []
        for i in range(len(dims) - 1):
            # 线性层
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            
            # 除了最后一层，都添加激活函数和正则化
            if i < len(dims) - 2:
                if use_norm:
                    layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(act_fn(inplace=True))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        
        self.net = nn.Sequential(*layers)
        
        # 权重初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.net(x)


class DualBranchClassifier(nn.Module):
    """双分支融合分类器（通道拼接 + MLP）"""
    def __init__(self, dwt_dim=512, clip_dim=512, num_classes=2, 
                 dropout=0.5, mlp_hidden_dims=[512, 256], activation='relu'):
        super().__init__()
        
        if clip_dim is not None:
            # 双分支模式：通道拼接 + MLP
            fusion_dim = dwt_dim + clip_dim
            self.classifier = MLP(
                input_dim=fusion_dim,
                hidden_dims=mlp_hidden_dims,
                output_dim=num_classes,
                activation=activation,
                dropout=dropout,
                use_norm=True
            )
            print(f"[信息] 双分支MLP分类器: {fusion_dim}维输入 → {mlp_hidden_dims} → {num_classes}类")
        else:
            # 单分支模式
            self.classifier = MLP(
                input_dim=dwt_dim,
                hidden_dims=mlp_hidden_dims,
                output_dim=num_classes,
                activation=activation,
                dropout=dropout,
                use_norm=True
            )
            print(f"[信息] 单分支MLP分类器: {dwt_dim}维输入 → {mlp_hidden_dims} → {num_classes}类")
            
    def forward(self, dwt_features, clip_features=None):
        """通道拼接特征并通过MLP分类"""
        if clip_features is not None:
            # 确保特征对齐
            clip_features = clip_features.to(device=dwt_features.device, dtype=dwt_features.dtype)
            # 通道拼接 (Concat)
            fused_features = torch.cat([dwt_features, clip_features], dim=1)
        else:
            fused_features = dwt_features
        
        # 通过MLP输出最终logits
        logits = self.classifier(fused_features)
        return logits


class DualBranchNet(nn.Module):
    """双分支网络主模型（集成WSGM + MLP分类器）"""
    def __init__(self, 
                 num_classes=2, 
                 clip_model_name='ViT-L/14',
                 use_clip=True,
                 dropout=0.5,
                 enable_wsgm=True,
                 wsgm_reduction_factor=4,
                 wsgm_count=8,
                 use_clip_projection=False,
                 clip_projection_dim=512,
                 mlp_hidden_dims=[512, 256],
                 mlp_activation='relu'):
        super().__init__()
        
        # 频域融合分支（DWT + Laplace）
        self.fusion_branch = FusionBranch()
        
        # CLIP分支（集成WSGM）
        if use_clip:
            self.clip_branch = CLIPBranch(
                clip_model_name=clip_model_name,
                enable_wsgm=enable_wsgm,
                wsgm_reduction_factor=wsgm_reduction_factor,
                wsgm_count=wsgm_count,
                use_projection=use_clip_projection,
                projection_dim=clip_projection_dim
            )
        else:
            self.clip_branch = None
        
        # MLP分类器
        clip_dim = self.clip_branch.effective_embed_dim if self.clip_branch else None
        self.classifier = DualBranchClassifier(
            dwt_dim=512, 
            clip_dim=clip_dim, 
            num_classes=num_classes,
            dropout=dropout,
            mlp_hidden_dims=mlp_hidden_dims,
            activation=mlp_activation
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
                
    def load_pretrained_fusion(self):
        """为融合分支加载ResNet预训练权重"""
        try:
            pretrained_dict = model_zoo.load_url(RESNET_URLS['resnet50'])
            model_dict = self.state_dict()
            
            # 过滤匹配的权重
            filtered_dict = {}
            for k, v in pretrained_dict.items():
                # 添加 fusion_branch 前缀匹配
                new_key = f'fusion_branch.{k}'
                if new_key in model_dict and model_dict[new_key].shape == v.shape:
                    filtered_dict[new_key] = v
                    
            model_dict.update(filtered_dict)
            self.load_state_dict(model_dict, strict=False)
            print(f"[信息] 为融合分支加载了 {len(filtered_dict)} 个预训练参数")
            
        except Exception as e:
            print(f"[警告] 加载预训练权重失败: {e}")
    
    def set_wsgm_training_mode(self, training=True):
        """设置WSGM模块的训练状态"""
        if self.clip_branch and self.clip_branch.clip_model:
            if hasattr(self.clip_branch.clip_model, 'visual'):
                visual = self.clip_branch.clip_model.visual
                if hasattr(visual, 'transformer'):
                    transformer = visual.transformer
                    # 设置WSGM模块的训练状态
                    for name, module in transformer.named_modules():
                        if 'WSGM' in name or isinstance(module, WSGM):
                            module.train(training)
                            for param in module.parameters():
                                param.requires_grad = training
    
    def get_wsgm_parameters(self):
        """获取WSGM参数用于优化器"""
        wsgm_params = []
        if self.clip_branch and self.clip_branch.clip_model:
            for name, param in self.clip_branch.clip_model.named_parameters():
                if 'WSGM' in name and param.requires_grad:
                    wsgm_params.append(param)
        return wsgm_params
    
    def forward(self, x):
        """前向传播"""
        # 融合分支特征提取
        fusion_features = self.fusion_branch(x)
        
        # CLIP分支特征提取
        clip_features = None
        if self.clip_branch is not None:
            clip_features = self.clip_branch(x)
            
        # 融合分类
        logits = self.classifier(fusion_features, clip_features)
        
        return logits


def create_DLCLIPNet(num_classes=2, 
                          clip_model='ViT-L/14',
                          use_clip=True,
                          pretrained=True,
                          dropout=0.5,
                          enable_wsgm=True,
                          wsgm_reduction_factor=4,
                          wsgm_count=8,
                          use_clip_projection=True,
                          clip_projection_dim=512,
                          mlp_hidden_dims=[512, 256],
                          mlp_activation='relu'):
    """创建双分支网络（集成WSGM）
    
    Args:
        num_classes: 分类数量
        clip_model: CLIP模型名称或路径
        use_clip: 是否使用CLIP分支
        pretrained: 是否为DWT分支加载预训练权重
        dropout: Dropout概率
        enable_wsgm: 是否启用WSGM模块
        wsgm_reduction_factor: WSGM瓶颈维度减少因子
        wsgm_count: WSGM模块数量
        use_clip_projection: 是否在CLIP分支后添加投影层
        clip_projection_dim: CLIP投影层输出维度
        mlp_hidden_dims: MLP分类器隐藏层维度列表
        mlp_activation: MLP激活函数 ('relu', 'gelu', 'swish')
    """
    model = DualBranchNet(
        num_classes=num_classes,
        clip_model_name=clip_model,
        use_clip=use_clip,
        dropout=dropout,
        enable_wsgm=enable_wsgm,
        wsgm_reduction_factor=wsgm_reduction_factor,
        wsgm_count=wsgm_count,
        use_clip_projection=use_clip_projection,
        clip_projection_dim=clip_projection_dim,
        mlp_hidden_dims=mlp_hidden_dims,
        mlp_activation=mlp_activation
    )
    
    if pretrained:
        model.load_pretrained_fusion()
        
    return model


# 便于使用的别名
def DLCLIPNet(**kwargs):
    """创建双分支网络的便捷函数"""
    return create_DLCLIPNet(**kwargs)
