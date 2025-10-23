import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from typing import Optional
import torch.utils.model_zoo as model_zoo
from models.dinov3.models.vision_transformer import FGA
from models.dinov3.models.vision_transformer import vit_large

# ResNet预训练权重URL
RESNET_URLS = {
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
}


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
            print(f"[WARNING] Fusion features contain NaN values")
            features = torch.nan_to_num(features, nan=0.0)
        
        return features


class DINOBranch(nn.Module):
    """DINOv3分支网络（使用本地可控ViT并内嵌FGA）"""
    def __init__(self, dino_model_path='pretrained/dinov3-vitl16-pretrain-lvd1689m', normalize=True,
                 use_projection=False, projection_dim=512,
                 # 内嵌FGA选项（在ViT blocks 内部）
                 use_fga_adapter: bool = True,
                 fga_reduction_factor: int = 4,
                 fga_dropout_prob: float = 0.5,
                 fga_count: int = 8,
                 img_size: int = 224,
                 patch_size: int = 16
                 ):
        super().__init__()
        self.dino_model = None
        self.embed_dim = None
        self.effective_embed_dim = None
        self.normalize = normalize
        self.use_projection = use_projection
        self.projection_dim = projection_dim
        self.projection_layer = None
        self._dino_device = None
        # 内嵌FGA配置
        self.use_fga_adapter = use_fga_adapter
        self.fga_reduction_factor = fga_reduction_factor
        self.fga_dropout_prob = fga_dropout_prob
        self.fga_count = fga_count

        self.img_size = img_size
        self.patch_size = patch_size

        # DINOv3标准化参数 (ImageNet标准)
        self.register_buffer(
            'mean', 
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std', 
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        
        # 构建并加载本地ViT（内嵌FGA）
        self._build_local_vit(dino_model_path)
        
    def _build_local_vit(self, model_path):
        """构建本地可控ViT并尝试加载预训练权重（若提供）。"""
        try:
            # 1) 固定使用 vit_large
            model = vit_large(patch_size=self.patch_size, img_size=self.img_size,
                              use_fga=self.use_fga_adapter,
                              fga_reduction_factor=self.fga_reduction_factor,
                              fga_dropout_prob=self.fga_dropout_prob,
                              fga_count=self.fga_count)

            # 2) 直接加载权重文件
            try:
                state_dict = torch.load(model_path, map_location='cpu')
                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                
                # 过滤/匹配键
                model_dict = model.state_dict()
                filtered = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
                model_dict.update(filtered)
                model.load_state_dict(model_dict, strict=False)
                print(f"[INFO] Loaded pretrained weights: {len(filtered)}/{len(model_dict)} parameters matched")
            except Exception as e:
                print(f"[WARNING] Failed to load weights: {e}, using random initialization")

            # 4) 冻结除FGA外的参数
            for name, p in model.named_parameters():
                p.requires_grad = False
            if getattr(model, 'fga_modules', None) is not None:
                for p in model.fga_modules.parameters():
                    p.requires_grad = True

            self.dino_model = model

            # 5) 嵌入维度与投影层
            self._infer_embed_dim()
            self._setup_projection_layer()
            print(f"[INFO] Using local ViT (large) + FGA: img={self.img_size}, patch={self.patch_size}")

        except Exception as e:
            print(f"[WARNING] Failed to build local ViT: {e}")
            import traceback
            print(f"[DEBUG] Detailed error info: {traceback.format_exc()}")
            self.dino_model = None
            self.embed_dim = None
            self.effective_embed_dim = None
            
    def _infer_embed_dim(self):
        """推断DINOv3嵌入维度"""
        if self.dino_model is None:
            return
            
        try:
            # 直接从本地ViT获取embed_dim属性
            if hasattr(self.dino_model, 'embed_dim'):
                self.embed_dim = self.dino_model.embed_dim
            elif hasattr(self.dino_model, 'num_features'):
                self.embed_dim = self.dino_model.num_features
            else:
                # 回退：通过前向传播推断维度
                with torch.no_grad():
                    dummy_input = torch.zeros(1, 3, self.img_size, self.img_size)
                    out_dict = self.dino_model.forward_features(dummy_input)
                    if isinstance(out_dict, dict) and 'x_norm_clstoken' in out_dict:
                        self.embed_dim = out_dict['x_norm_clstoken'].shape[-1]
                    else:
                        self.embed_dim = None
                
        except Exception as e:
            print(f"[WARNING] Failed to infer embed_dim: {e}")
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
            print(f"[INFO] Added DINOv3 projection layer: {self.embed_dim} → {self.projection_dim}")
        else:
            self.effective_embed_dim = self.embed_dim
            
    def forward(self, x):
        """前向传播"""
        if self.dino_model is None:
            return None
            
        # 确保模型设备一致
        try:
            input_device = x.device
            if self._dino_device != input_device:
                self.dino_model.to(device=input_device)
                self._dino_device = input_device
        except Exception:
            pass

        # 调整输入尺寸
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bicubic', align_corners=False)
        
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
            print(f"[WARNING] DINOv3 input contains NaN/Inf, cleaned")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x = torch.clamp(x, 0.0, 1.0)
        
        # 标准化（在FP32中执行）
        if self.normalize:
            x = (x - self.mean.type_as(x)) / self.std.type_as(x)
        
        # 匹配模型参数dtype
        try:
            param_dtype = next(self.dino_model.parameters()).dtype
            x = x.to(dtype=param_dtype)
        except StopIteration:
            pass
        
        # 提取特征（允许FGA梯度更新）
        with torch.amp.autocast('cuda', enabled=False):
            out_dict = self.dino_model.forward_features(x)
        if isinstance(out_dict, dict) and 'x_norm_clstoken' in out_dict:
            features = out_dict['x_norm_clstoken']
        else:
                raise RuntimeError('Local ViT did not return expected x_norm_clstoken')
        
        # 检查特征是否包含NaN
        if torch.isnan(features).any():
            print(f"[WARNING] DINOv3 features contain NaN values")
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
    """双分支融合分类器（支持加权融合 + MLP）"""
    def __init__(self, dwt_dim=512, dino_dim=512, num_classes=2, 
                 dropout=0.5, mlp_hidden_dims=[512, 256], activation='relu',
                 fusion_mode='concat', dwt_weight=0.5, dino_weight=0.5):
        """
        Args:
            dwt_dim: DWT分支特征维度
            dino_dim: DINO分支特征维度
            num_classes: 分类数量
            dropout: MLP dropout率
            mlp_hidden_dims: MLP隐藏层维度
            activation: 激活函数类型
            fusion_mode: 融合模式 ('concat', 'weighted_concat', 'add', 'weighted_add')
            dwt_weight: DWT分支权重 (用于weighted模式，应与dino_weight和为1)
            dino_weight: DINO分支权重 (用于weighted模式，应与dwt_weight和为1)
        """
        super().__init__()
        
        self.fusion_mode = fusion_mode
        self.dwt_weight = dwt_weight
        self.dino_weight = dino_weight
        
        # 权重检查和警告
        if fusion_mode in ['weighted_concat', 'weighted_add']:
            weight_sum = dwt_weight + dino_weight
            if abs(weight_sum - 1.0) > 1e-6:
                print(f"[WARNING] Weights sum to {weight_sum:.4f}, not 1.0! Consider normalizing.")
            print(f"[INFO] Feature weights - DWT: {self.dwt_weight:.4f}, DINO: {self.dino_weight:.4f} (sum={weight_sum:.4f})")
        
        if dino_dim is not None:
            # 双分支模式：根据融合方式确定输入维度
            if fusion_mode in ['concat', 'weighted_concat']:
                fusion_dim = dwt_dim + dino_dim
            elif fusion_mode in ['add', 'weighted_add']:
                assert dwt_dim == dino_dim, f"Add fusion requires same dimensions, got dwt={dwt_dim}, dino={dino_dim}"
                fusion_dim = dwt_dim
            else:
                raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
                
            self.classifier = MLP(
                input_dim=fusion_dim,
                hidden_dims=mlp_hidden_dims,
                output_dim=num_classes,
                activation=activation,
                dropout=dropout,
                use_norm=True
            )
            print(f"[INFO] Dual-branch MLP classifier: {fusion_mode} fusion, {fusion_dim}D input → {mlp_hidden_dims} → {num_classes} classes")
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
            print(f"[INFO] Single-branch MLP classifier: {dwt_dim}D input → {mlp_hidden_dims} → {num_classes} classes")
            
    def forward(self, dwt_features, dino_features=None):
        """融合特征并通过MLP分类"""
        if dino_features is not None:
            # 确保特征对齐
            dino_features = dino_features.to(device=dwt_features.device, dtype=dwt_features.dtype)
            
            # 根据融合模式处理特征
            if self.fusion_mode == 'concat':
                # 直接拼接
                fused_features = torch.cat([dwt_features, dino_features], dim=1)
            elif self.fusion_mode == 'weighted_concat':
                # 加权后拼接
                weighted_dwt = dwt_features * self.dwt_weight
                weighted_dino = dino_features * self.dino_weight
                fused_features = torch.cat([weighted_dwt, weighted_dino], dim=1)
            elif self.fusion_mode == 'add':
                # 直接相加
                fused_features = dwt_features + dino_features
            elif self.fusion_mode == 'weighted_add':
                # 加权相加
                fused_features = dwt_features * self.dwt_weight + dino_features * self.dino_weight
            else:
                raise ValueError(f"Unsupported fusion_mode: {self.fusion_mode}")
        else:
            fused_features = dwt_features
        
        # 通过MLP输出最终logits
        logits = self.classifier(fused_features)
        return logits


class DualBranchNet(nn.Module):
    """双分支网络主模型（DINOv3 + MLP分类器）"""
    def __init__(self, 
                 num_classes=2, 
                 dino_model_path='pretrained/dinov3-vitl16-pretrain-lvd1689m',
                 use_dino=True,
                 dropout=0.5,
                 use_dino_projection=False,
                 dino_projection_dim=512,
                 mlp_hidden_dims=[512, 256],
                 mlp_activation='relu',
                 # FGA adapter options to pass into DINOBranch
                 use_dino_fga_adapter: bool = False,
                 dino_fga_reduction_factor: int = 4,
                 dino_fga_dropout_prob: float = 0.0,
                 # Feature fusion options
                 fusion_mode: str = 'concat',
                 dwt_weight: float = 0.5,
                 dino_weight: float = 0.5):
        """
        Args:
            fusion_mode: 融合模式
                - 'concat': 直接拼接 [dwt_features, dino_features]
                - 'weighted_concat': 加权拼接 [dwt_features*w1, dino_features*w2]
                - 'add': 直接相加 dwt_features + dino_features (需要相同维度)
                - 'weighted_add': 加权相加 dwt_features*w1 + dino_features*w2
            dwt_weight: DWT分支的权重系数 (用于weighted模式，应与dino_weight和为1)
            dino_weight: DINO分支的权重系数 (用于weighted模式，应与dwt_weight和为1)
        """
        super().__init__()
        
        # 频域融合分支（DWT + Laplace）
        self.fusion_branch = FusionBranch()
        
        # DINOv3分支
        if use_dino:
            self.dino_branch = DINOBranch(
                dino_model_path=dino_model_path,
                use_projection=use_dino_projection,
                projection_dim=dino_projection_dim,
                use_fga_adapter=use_dino_fga_adapter,
                fga_reduction_factor=dino_fga_reduction_factor,
                fga_dropout_prob=dino_fga_dropout_prob
            )
        else:
            self.dino_branch = None
        
        # MLP分类器
        dino_dim = self.dino_branch.effective_embed_dim if self.dino_branch else None
        self.classifier = DualBranchClassifier(
            dwt_dim=512, 
            dino_dim=dino_dim,  # 统一使用dino_dim
            num_classes=num_classes,
            dropout=dropout,
            mlp_hidden_dims=mlp_hidden_dims,
            activation=mlp_activation,
            fusion_mode=fusion_mode,
            dwt_weight=dwt_weight,
            dino_weight=dino_weight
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
            print(f"[INFO] Loaded {len(filtered_dict)} pretrained parameters for fusion branch")
            
        except Exception as e:
            print(f"[WARNING] Failed to load pretrained weights: {e}")
    
    def get_dino_parameters(self):
        """获取DINOv3参数用于优化器（FGA模块与投影层）"""
        dino_params = []
        # 获取投影层参数
        if self.dino_branch and self.dino_branch.projection_layer is not None:
            for param in self.dino_branch.projection_layer.parameters():
                if param.requires_grad:
                    dino_params.append(param)
        # 获取内嵌FGA模块参数
        if self.dino_branch and self.dino_branch.dino_model is not None:
            if hasattr(self.dino_branch.dino_model, 'fga_modules') and self.dino_branch.dino_model.fga_modules is not None:
                for p in self.dino_branch.dino_model.fga_modules.parameters():
                    if p.requires_grad:
                        dino_params.append(p)
        return dino_params
    
    def forward(self, x):
        """前向传播"""
        # 融合分支特征提取
        fusion_features = self.fusion_branch(x)
        
        # DINOv3分支特征提取
        dino_features = None
        if self.dino_branch is not None:
            dino_features = self.dino_branch(x)
            
        # 融合分类
        logits = self.classifier(fusion_features, dino_features)
        
        return logits


def create_DLDINOv3Net(num_classes=2, 
                       dino_model_path='pretrained/dinov3-vitl16-pretrain-lvd1689m',
                       use_dino=True,
                       pretrained=True,
                       dropout=0.5,
                       use_dino_projection=True,
                       dino_projection_dim=512,
                       mlp_hidden_dims=[512, 256],
                       mlp_activation='relu',
                       # FGA adapter exposure
                       use_dino_fga_adapter=False,
                       dino_fga_reduction_factor=4,
                       dino_fga_dropout_prob=0.0,
                       # Feature fusion options
                       fusion_mode='concat',
                       dwt_weight=0.5,
                       dino_weight=0.5):
    """创建双分支网络（集成DINOv3）
    
    Args:
        num_classes: 分类数量
        dino_model_path: DINOv3模型路径
        use_dino: 是否使用DINOv3分支
        pretrained: 是否为DWT分支加载预训练权重
        dropout: Dropout概率
        use_dino_projection: 是否在DINOv3分支后添加投影层
        dino_projection_dim: DINOv3投影层输出维度
        mlp_hidden_dims: MLP分类器隐藏层维度列表
        mlp_activation: MLP激活函数 ('relu', 'gelu', 'swish')
        fusion_mode: 特征融合模式 ('concat', 'weighted_concat', 'add', 'weighted_add')
        dwt_weight: DWT特征权重 (用于weighted模式，应与dino_weight和为1，默认0.5)
        dino_weight: DINO特征权重 (用于weighted模式，应与dwt_weight和为1，默认0.5)
    """
    model = DualBranchNet(
        num_classes=num_classes,
        dino_model_path=dino_model_path,
        use_dino=use_dino,
        dropout=dropout,
        use_dino_projection=use_dino_projection,
        dino_projection_dim=dino_projection_dim,
        mlp_hidden_dims=mlp_hidden_dims,
        mlp_activation=mlp_activation,
        use_dino_fga_adapter=use_dino_fga_adapter,
        dino_fga_reduction_factor=dino_fga_reduction_factor,
        dino_fga_dropout_prob=dino_fga_dropout_prob,
        fusion_mode=fusion_mode,
        dwt_weight=dwt_weight,
        dino_weight=dino_weight
    )
    
    if pretrained:
        model.load_pretrained_fusion()
        
    return model


# 便于使用的别名
def DLDINOv3Net(**kwargs):
    """创建双分支网络的便捷函数"""
    return create_DLDINOv3Net(**kwargs)
