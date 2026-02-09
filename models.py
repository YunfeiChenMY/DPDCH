import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import settings

class CrossModalAttention(nn.Module):
    def __init__(self, dim, reduction_ratio=4):
        super().__init__()
        self.dim = dim
        hidden_dim = max(dim // reduction_ratio, 32)
        
        self.attention_net = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, img_feat, txt_feat):
        img_txt_concat = torch.cat([img_feat, txt_feat], dim=-1)
        txt_img_concat = torch.cat([txt_feat, img_feat], dim=-1)
        
        img_attention = self.attention_net(img_txt_concat)
        txt_attention = self.attention_net(txt_img_concat)
        
        img_attended = img_feat * img_attention + img_feat * 0.1
        txt_attended = txt_feat * txt_attention + txt_feat * 0.1
        
        img_attended = self.norm(img_attended)
        txt_attended = self.norm(txt_attended)
        
        return img_attended, txt_attended

class LightweightMultiModalFusion(nn.Module):
    def __init__(self, img_dim, txt_dim, fusion_dim=256, reduction_ratio=4):
        super().__init__()
        self.img_align = nn.Linear(img_dim, fusion_dim, bias=False)
        self.txt_align = nn.Linear(txt_dim, fusion_dim, bias=False)
        self.cross_attention = CrossModalAttention(fusion_dim, reduction_ratio)
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_dim // 4, 2),
            nn.Softmax(dim=-1)
        )
        
        self.feature_enhancer = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.3)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, img_feat, txt_feat):
        img_aligned = self.img_align(img_feat)
        txt_aligned = self.txt_align(txt_feat)
        
        img_attended, txt_attended = self.cross_attention(img_aligned, txt_aligned)
        
        concat_feat = torch.cat([img_attended, txt_attended], dim=-1)
        fusion_weights = self.fusion_gate(concat_feat)
        
        w_img, w_txt = fusion_weights[:, 0:1], fusion_weights[:, 1:2]
        fused_img = w_img * img_attended + w_txt * txt_attended + img_aligned
        fused_txt = w_txt * txt_attended + w_img * img_attended + txt_aligned
        
        fused_img = self.feature_enhancer(fused_img)
        fused_txt = self.feature_enhancer(fused_txt)
        
        return fused_img, fused_txt

class EnhancedContrastiveLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-8
    
    def forward(self, img_feat, txt_feat, labels, temperature):
        img_norm = F.normalize(img_feat, p=2, dim=1, eps=self.eps)
        txt_norm = F.normalize(txt_feat, p=2, dim=1, eps=self.eps)
        
        sim_matrix = torch.mm(img_norm, txt_norm.t()) / temperature
        pos_mask = (sim_matrix > 0.7).float()
        
        exp_sim = torch.exp(sim_matrix)
        pos_sim = sim_matrix * pos_mask
        pos_count = torch.sum(pos_mask, dim=1, keepdim=True) + self.eps
        pos_loss = -torch.sum(pos_sim, dim=1) / pos_count.squeeze()
        
        neg_loss = torch.log(torch.sum(exp_sim, dim=1) + self.eps)
        
        return torch.mean(pos_loss + neg_loss)
class SmoothQuantizationLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, hash_codes, epoch=0, max_epochs=100):
        progress = min(epoch / max_epochs, 1.0)
        weight = 0.001 * (1 + progress * 9)
        
        quantization_loss = torch.mean(torch.pow(torch.abs(hash_codes) - 1.0, 2))
        bit_mean = torch.mean(hash_codes, dim=0)
        balance_loss = torch.mean(torch.pow(bit_mean, 2))
        
        return weight * (quantization_loss + 0.1 * balance_loss)

class ConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, img_hash, txt_hash):
        consistency = 1.0 - F.cosine_similarity(
            F.normalize(img_hash, dim=1),
            F.normalize(txt_hash, dim=1)
        ).mean()
        
        l2_consistency = F.mse_loss(img_hash, txt_hash)
        
        return consistency + 0.1 * l2_consistency

class SimplifiedMedicalHashNet(nn.Module):
    def __init__(self, code_len, img_feat_len, txt_feat_len, num_classes=8):
        super().__init__()
        self.code_len = code_len
        self.num_classes = num_classes
        
        base_dim = 256
        fusion_dim = 256
        
        self.img_feature_extractor = nn.Sequential(
            nn.Linear(img_feat_len, base_dim * 2),
            nn.BatchNorm1d(base_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(base_dim * 2, base_dim),
            nn.BatchNorm1d(base_dim),
            nn.ReLU(inplace=True)
        )
        
        self.txt_feature_extractor = nn.Sequential(
            nn.Linear(txt_feat_len, base_dim * 2),
            nn.BatchNorm1d(base_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(base_dim * 2, base_dim),
            nn.BatchNorm1d(base_dim),
            nn.ReLU(inplace=True)
        )
        
        self.fusion_module = LightweightMultiModalFusion(
            img_dim=base_dim,
            txt_dim=base_dim,
            fusion_dim=fusion_dim
        )
        
        self.img_hash_layer = nn.Sequential(
            nn.Linear(fusion_dim, code_len),
            nn.Tanh()
        )
        self.txt_hash_layer = nn.Sequential(
            nn.Linear(fusion_dim, code_len),
            nn.Tanh()
        )
        
        self.contrastive_loss_fn = EnhancedContrastiveLoss()
        self.quantization_loss_fn = SmoothQuantizationLoss()
        self.consistency_loss_fn = ConsistencyLoss()
        
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.temperature = nn.Parameter(torch.tensor(0.1))
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.3)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward_image(self, x, epoch=0):
        img_feat = self.img_feature_extractor(x)
        dummy_txt_feat = torch.zeros_like(img_feat)
        
        fused_img, _ = self.fusion_module(img_feat, dummy_txt_feat)
        
        hash_code = self.img_hash_layer(fused_img)
        hash_code = torch.tanh(self.alpha * hash_code)
        
        return img_feat, fused_img, hash_code
    
    def forward_text(self, x, epoch=0):
        txt_feat = self.txt_feature_extractor(x)
        dummy_img_feat = torch.zeros_like(txt_feat)
        
        _, fused_txt = self.fusion_module(dummy_img_feat, txt_feat)
        
        hash_code = self.txt_hash_layer(fused_txt)
        hash_code = torch.tanh(self.alpha * hash_code)
        
        return txt_feat, fused_txt, hash_code
    
    def forward(self, img_x=None, txt_x=None, epoch=0):
        results = {}
        
        if img_x is not None and txt_x is not None:
            img_feat = self.img_feature_extractor(img_x)
            txt_feat = self.txt_feature_extractor(txt_x)
            
            fused_img, fused_txt = self.fusion_module(img_feat, txt_feat)
            
            img_hash = self.img_hash_layer(fused_img)
            txt_hash = self.txt_hash_layer(fused_txt)
            
            img_hash = torch.tanh(self.alpha * img_hash)
            txt_hash = torch.tanh(self.alpha * txt_hash)
            
            results.update({
                'img_feat': img_feat,
                'txt_feat': txt_feat,
                'fused_img_feat': fused_img,
                'fused_txt_feat': fused_txt,
                'img_hash': img_hash,
                'txt_hash': txt_hash
            })
        
        elif img_x is not None:
            img_feat, fused_img, img_hash = self.forward_image(img_x, epoch)
            results.update({
                'img_feat': img_feat,
                'fused_img_feat': fused_img,
                'img_hash': img_hash
            })
        
        elif txt_x is not None:
            txt_feat, fused_txt, txt_hash = self.forward_text(txt_x, epoch)
            results.update({
                'txt_feat': txt_feat,
                'fused_txt_feat': fused_txt,
                'txt_hash': txt_hash
            })
        
        return results
    
    def compute_loss(self, img_x, txt_x, labels, epoch=0, max_epochs=100):
        results = self.forward(img_x, txt_x, epoch)
        
        img_hash = results['img_hash']
        txt_hash = results['txt_hash']
        fused_img_feat = results['fused_img_feat']
        fused_txt_feat = results['fused_txt_feat']
        
        progress = min(epoch / max_epochs, 1.0)
        w_contrastive = 0.5 + 0.3 * progress
        w_consistency = 0.3 + 0.2 * progress
        w_quantization = 0.01 * (1 + progress * 4)
        w_fusion = 0.2 + 0.3 * progress
        
        contrastive_loss = self.contrastive_loss_fn(
            fused_img_feat, fused_txt_feat, labels, temperature=1
        )
        
        quantization_loss = (
            self.quantization_loss_fn(img_hash, epoch, max_epochs) + 
            self.quantization_loss_fn(txt_hash, epoch, max_epochs)
        ) / 2
        
        consistency_loss = self.consistency_loss_fn(img_hash, txt_hash)
        fusion_loss = self.compute_fusion_loss(
            results['img_feat'], results['txt_feat'],
            fused_img_feat, fused_txt_feat
        )
        
        total_loss = (
            w_contrastive * contrastive_loss +
            w_consistency * consistency_loss +
            w_quantization * quantization_loss +
            w_fusion * fusion_loss
        )
        
        return {
            'total_loss': total_loss,
            'contrastive_loss': contrastive_loss,
            'consistency_loss': consistency_loss,
            'quantization_loss': quantization_loss,
            'fusion_loss': fusion_loss,
            'similarity_loss': contrastive_loss,
            'img_hash': img_hash,
            'txt_hash': txt_hash,
            'fused_img_feat': fused_img_feat,
            'fused_txt_feat': fused_txt_feat
        }
    
    def compute_fusion_loss(self, img_feat, txt_feat, fused_img, fused_txt):
        img_preserve_loss = F.mse_loss(fused_img, img_feat)
        txt_preserve_loss = F.mse_loss(fused_txt, txt_feat)
        preserve_loss = (img_preserve_loss + txt_preserve_loss) / 2
        
        img_norm = F.normalize(fused_img, dim=1)
        txt_norm = F.normalize(fused_txt, dim=1)
        similarity = torch.mm(img_norm, txt_norm.t())
        
        diagonal_loss = -torch.mean(torch.diag(similarity))
        
        img_diversity = -torch.mean(torch.std(fused_img, dim=0))
        txt_diversity = -torch.mean(torch.std(fused_txt, dim=0))
        diversity_loss = (img_diversity + txt_diversity) / 2
        
        return 0.4 * preserve_loss + 0.4 * diagonal_loss + 0.2 * diversity_loss
    
    def set_alpha(self, epoch):
        with torch.no_grad():
            self.alpha.clamp_(0.01, 1.0)


        
EnhancedMedicalHashNet = SimplifiedMedicalHashNet

       
class BreakthroughImgNet(nn.Module):
    def __init__(self, code_len, img_feat_len, **kwargs):
        super().__init__()
        self.core_network = SimplifiedMedicalHashNet(
            code_len=code_len,
            img_feat_len=img_feat_len,
            txt_feat_len=512,
            num_classes=getattr(settings, 'NUM_CLASSES', 8)
        )
        self.current_epoch = 0
    
    def forward(self, x):
        results = self.core_network.forward_image(x, self.current_epoch)
        return results[0], results[1], results[2]
    
    def set_alpha(self, epoch):
        self.current_epoch = epoch
        self.core_network.set_alpha(epoch)

class BreakthroughTxtNet(nn.Module):
    def __init__(self, code_len, txt_feat_len, **kwargs):
        super().__init__()
        self.core_network = SimplifiedMedicalHashNet(
            code_len=code_len,
            img_feat_len=1024,
            txt_feat_len=txt_feat_len,
            num_classes=getattr(settings, 'NUM_CLASSES', 8)
        )
        self.current_epoch = 0
    
    def forward(self, x):
        results = self.core_network.forward_text(x, self.current_epoch)
        return results[0], results[1], results[2]
    
    def set_alpha(self, epoch):
        self.current_epoch = epoch
        self.core_network.set_alpha(epoch)

        
ImgNet = BreakthroughImgNet
TxtNet = BreakthroughTxtNet
QuantizationLoss = SmoothQuantizationLoss
ContrastiveLoss = EnhancedContrastiveLoss