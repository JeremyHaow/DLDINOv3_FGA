import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from typing import Optional
import torch.utils.model_zoo as model_zoo
from models.clip.model_fga import FGA
from transformers import AutoModel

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
            print(f"[警告] 融合特征包含NaN值")
            features = torch.nan_to_num(features, nan=0.0)
        
        return features


class DINOBranch(nn.Module):
    """DINOv3分支网络"""
    def __init__(self, dino_model_path='pretrained/dinov3-vitl16-pretrain-lvd1689m', normalize=True, 
                 use_projection=False, projection_dim=512):
        super().__init__()
        self.dino_model = None
        self.embed_dim = None
        self.effective_embed_dim = None
        self.normalize = normalize
        self.use_projection = use_projection
        self.projection_dim = projection_dim
        self.projection_layer = None
        self._dino_device = None  # 记录DINOv3当前所在设备
        
        # DINOv3标准化参数 (ImageNet标准)
        self.register_buffer(
            'mean', 
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std', 
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        
        # 加载DINOv3模型
        self._load_dino_model(dino_model_path)
        
    def _load_dino_model(self, model_path):
        """加载DINOv3模型"""
        try:
            # 加载DINOv3模型
            self.dino_model = AutoModel.from_pretrained(model_path)
            
            # 冻结DINOv3参数
            for param in self.dino_model.parameters():
                param.requires_grad = False
            self.dino_model.eval()
            
            # 推断嵌入维度
            self._infer_embed_dim()
            
            # 创建可选的投影层
            self._setup_projection_layer()
            
            print(f"[信息] 成功加载DINOv3模型: {model_path}")
            
        except Exception as e:
            print(f"[警告] 无法加载DINOv3模型 '{model_path}': {e}")
            import traceback
            print(f"[调试] 详细错误信息: {traceback.format_exc()}")
            self.dino_model = None
            self.embed_dim = None
            self.effective_embed_dim = None
            
    def _infer_embed_dim(self):
        """推断DINOv3嵌入维度"""
        if self.dino_model is None:
            return
            
        try:
            # 从DINOv3配置中获取隐藏维度
            if hasattr(self.dino_model, 'config'):
                self.embed_dim = getattr(self.dino_model.config, 'hidden_size', None)
            else:
                # 回退：通过前向传播推断维度
                with torch.no_grad():
                    dummy_input = torch.zeros(1, 3, 224, 224)
                    outputs = self.dino_model(pixel_values=dummy_input)
                    if hasattr(outputs, 'last_hidden_state'):
                        self.embed_dim = outputs.last_hidden_state.shape[-1]
                    elif hasattr(outputs, 'pooler_output'):
                        self.embed_dim = outputs.pooler_output.shape[-1]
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
            print(f"[信息] 添加DINOv3投影层: {self.embed_dim} → {self.projection_dim}")
        else:
            self.effective_embed_dim = self.embed_dim
            
    def forward(self, x):
        """前向传播"""
        if self.dino_model is None:
            return None
            
        # 确保DINOv3模型在与输入相同的设备上
        try:
            input_device = x.device
            if self._dino_device != input_device:
                self.dino_model.to(device=input_device)
                self._dino_device = input_device
        except Exception:
            pass

        # 调整输入尺寸到224x224 (DINOv3标准输入尺寸)
        if x.shape[-1] != 224 or x.shape[-2] != 224:
            x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False)
        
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
            print(f"[警告] DINOv3输入包含NaN/Inf，已清理")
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
        
        # 提取特征（DINOv3模型已冻结）
        with torch.no_grad():
            # 使用新的 AMP 接口以避免 FutureWarning
            with torch.amp.autocast('cuda', enabled=False):
                outputs = self.dino_model(pixel_values=x)
        
        # 提取特征向量
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            features = outputs.pooler_output
        elif hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
            # 使用CLS token (第一个token)
            features = outputs.last_hidden_state[:, 0]
        else:
            raise RuntimeError('无法从DINOv3输出中提取特征')
        
        # 检查特征是否包含NaN
        if torch.isnan(features).any():
            print(f"[警告] DINOv3特征包含NaN值")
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
    def __init__(self, dwt_dim=512, dino_dim=512, num_classes=2, 
                 dropout=0.5, mlp_hidden_dims=[512, 256], activation='relu'):
        super().__init__()
        
        if dino_dim is not None:
            # 双分支模式：通道拼接 + MLP
            fusion_dim = dwt_dim + dino_dim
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
            
    def forward(self, dwt_features, dino_features=None):
        """通道拼接特征并通过MLP分类"""
        if dino_features is not None:
            # 确保特征对齐
            dino_features = dino_features.to(device=dwt_features.device, dtype=dwt_features.dtype)
            # 通道拼接 (Concat)
            fused_features = torch.cat([dwt_features, dino_features], dim=1)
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
                 mlp_activation='relu'):
        super().__init__()
        
        # 频域融合分支（DWT + Laplace）
        self.fusion_branch = FusionBranch()
        
        # DINOv3分支
        if use_dino:
            self.dino_branch = DINOBranch(
                dino_model_path=dino_model_path,
                use_projection=use_dino_projection,
                projection_dim=dino_projection_dim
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
    
    def get_dino_parameters(self):
        """获取DINOv3参数用于优化器（仅投影层）"""
        dino_params = []
        if self.dino_branch and self.dino_branch.projection_layer is not None:
            for param in self.dino_branch.projection_layer.parameters():
                if param.requires_grad:
                    dino_params.append(param)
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
                       mlp_activation='relu'):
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
    """
    model = DualBranchNet(
        num_classes=num_classes,
        dino_model_path=dino_model_path,
        use_dino=use_dino,
        dropout=dropout,
        use_dino_projection=use_dino_projection,
        dino_projection_dim=dino_projection_dim,
        mlp_hidden_dims=mlp_hidden_dims,
        mlp_activation=mlp_activation
    )
    
    if pretrained:
        model.load_pretrained_fusion()
        
    return model


# 便于使用的别名
def DLDINOv3Net(**kwargs):
    """创建双分支网络的便捷函数"""
    return create_DLDINOv3Net(**kwargs)
