import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv3Linear(nn.Module):
    """
    使用冻结的 DINOv3 作为视觉特征提取器（CLS/pooled），在其上训练一个线性分类头。

    Args:
        pretrained_path (str): 本地 DINOv3 目录（含 safetensors、config.json 等）。
        num_classes (int): 下游分类类别数。
        normalize_mean (tuple): 输入标准化均值（默认使用 DINOv3 的 ImageNet 均值）。
        normalize_std (tuple): 输入标准化方差（默认使用 DINOv3 的 ImageNet 方差）。
        image_size (int): 输入送入骨干的尺寸，若与骨干不一致会自动插值到骨干配置的尺寸。
    """

    def __init__(self,
                 pretrained_path: str,
                 num_classes: int = 2,
                 normalize_mean=(0.485, 0.456, 0.406),
                 normalize_std=(0.229, 0.224, 0.225),
                 image_size: int = 224):
        super().__init__()

        try:
            from transformers import AutoModel
        except Exception as e:
            raise RuntimeError("需要安装 transformers 来加载 DINOv3 预训练权重") from e

        # 加载 DINOv3 骨干并冻结
        backbone = AutoModel.from_pretrained(pretrained_path)
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # 读取隐层维度
        hidden_size = getattr(getattr(self.backbone, 'config', None), 'hidden_size', None)
        if hidden_size is None:
            # 回退：尝试推断 pooled 向量维度
            with torch.no_grad():
                dummy = torch.zeros(1, 3, image_size, image_size)
                pooled = self._extract_features(dummy)
            hidden_size = pooled.shape[-1]

        # 线性分类头（唯一可训练）
        self.head = nn.Linear(hidden_size, num_classes)

        # 归一化参数
        self.register_buffer('mean', torch.tensor(normalize_mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(normalize_std).view(1, 3, 1, 1))

        # 记录目标输入尺寸（以骨干配置为准，否则使用传入值）
        backbone_img_size = getattr(getattr(self.backbone, 'config', None), 'image_size', None)
        self.image_size = int(backbone_img_size) if backbone_img_size is not None else int(image_size)

    @torch.no_grad()
    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """通过 DINOv3 骨干提取全局特征（优先 pooled/CLS，回退为 patch 平均）。"""
        # 调整到骨干期望尺寸
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode='bicubic', align_corners=False)

        # transformers 默认输入是 NCHW、浮点 [0,1]，我们在外部已 ToTensor
        x = x.float()
        x = (x - self.mean.type_as(x)) / self.std.type_as(x)

        # 关闭 AMP，确保与冻结骨干的稳定性
        with torch.amp.autocast('cuda', enabled=False):
            outputs = self.backbone(pixel_values=x)

        # 优先使用 pooled 输出
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
            return pooled

        # 回退：从 last_hidden_state 取 CLS（通常 index 0），若无显式 CLS，则对 patch 做均值池化
        if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
            tokens = outputs.last_hidden_state  # (B, T, C)
            # 经验：DINOv3 ViT 含 1 个 CLS + 若干 register + patch；此处保守取第 0 个 token
            cls_token = tokens[:, 0]
            if cls_token is not None:
                return cls_token
            # 若没有，做 token 维度均值
            return tokens.mean(dim=1)

        raise RuntimeError('未能从 DINOv3 模型输出中提取特征（缺少 pooler_output/last_hidden_state）')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 冻结骨干，不追踪梯度
        with torch.no_grad():
            features = self._extract_features(x)
        logits = self.head(features)
        return logits


