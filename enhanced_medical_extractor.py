import os
import traceback
import glob
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_MIRROR'] = 'https://hf-mirror.com'
os.environ['HUGGINGFACE_CO_MIRROR'] = 'https://hf-mirror.com'
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(os.getcwd(), 'hf_cache')
os.environ['HF_HOME'] = os.path.join(os.getcwd(), 'hf_cache')
os.environ['TRANSFORMERS_CACHE'] = os.path.join(os.getcwd(), 'hf_cache')
os.environ['HF_MIRROR_URL'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '0'

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
import numpy as np
from PIL import Image
from tqdm import tqdm
import pickle
import cv2
import math
import gc
from monai.networks.nets import DenseNet121, ResNet, EfficientNetBN
from monai.transforms import (
    Compose, LoadImage, EnsureChannelFirst, ScaleIntensity, 
    Resize, ToTensor, NormalizeIntensity
)
from monai.data import ITKReader, PILReader
import torchvision.transforms as transforms

                             
try:
    from transformers import AutoTokenizer, AutoModel
    from transformers import logging as transformers_logging
    transformers_logging.set_verbosity_error()
    TRANSFORMERS_AVAILABLE = True
    print("Transformers library loaded; BERT text encoder available.")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Transformers library not available; falling back to native CLIP text encoder.")

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv1(x_cat))
        return x * attention

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return x * self.sigmoid(out)

class DifferenceAwareBlock(nn.Module):
    def __init__(self, in_channels):
        super(DifferenceAwareBlock, self).__init__()
        self.channel_attention = ChannelAttention(in_channels)
        self.spatial_attention = SpatialAttention()
        
                
        self.diff_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels)
        )
        
    def forward(self, x):
               
        x_ca = self.channel_attention(x)
        
               
        x_sa = self.spatial_attention(x_ca)
        
              
        x_diff = self.diff_conv(x_sa)
        
              
        out = x + x_diff
        return out

class FeatureDecouplingEncoder(nn.Module):
    
    def __init__(self, model_name="densenet121", pretrained=True, feature_dim=1024):
        super().__init__()
        
        self.feature_dim = feature_dim
        
                        
        if model_name == "densenet121":
            self.backbone = DenseNet121(
                spatial_dims=2,
                in_channels=3,
                out_channels=1000,
                pretrained=pretrained
            )
            backbone_dim = 1024
        elif model_name == "resnet50":
            self.backbone = ResNet(
                block="bottleneck",
                layers=[3, 4, 6, 3],
                block_inplanes=[64, 128, 256, 512],
                spatial_dims=2,
                n_input_channels=3,
                num_classes=1000,
                pretrained=pretrained
            )
            backbone_dim = 2048
        elif model_name == "efficientnet":
            self.backbone = EfficientNetBN(
                model_name="efficientnet-b0",
                spatial_dims=2,
                in_channels=3,
                num_classes=1000,
                pretrained=pretrained
            )
            backbone_dim = 1280
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
               
        if hasattr(self.backbone, 'classifier'):
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            self.backbone.fc = nn.Identity()
        
                           
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            dummy_output = self.backbone(dummy_input)
            if len(dummy_output.shape) > 2:
                dummy_output = torch.mean(dummy_output, dim=list(range(2, len(dummy_output.shape))))
            actual_backbone_dim = dummy_output.shape[-1]
            print(f"Actual backbone output dimension: {actual_backbone_dim}")
        
                          
        self.difference_aware = DifferenceAwareBlock(actual_backbone_dim)
        
                            
        self.shared_projector = nn.Sequential(
            nn.Linear(actual_backbone_dim, feature_dim * 2),            
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim),           
            nn.LayerNorm(feature_dim)
        )
        
                            
        self.private_projector = nn.Sequential(
            nn.Linear(actual_backbone_dim, feature_dim * 2),            
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim),           
            nn.LayerNorm(feature_dim)
        )
        
                        
        self.fusion_projector = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim * 2),           
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim),           
            nn.LayerNorm(feature_dim)
        )
        
               
        self.transforms = Compose([
            LoadImage(image_only=True, reader="PILReader"),
            EnsureChannelFirst(),
            Resize(spatial_size=(224, 224), mode="bilinear"),
            ScaleIntensity(minv=0.0, maxv=1.0)
        ])
        
               
        self.pytorch_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def forward(self, x):
                  
        features = self.backbone(x)
        
                           
        if len(features.shape) > 2:
                               
            if len(features.shape) == 4:                
                features_2d = self.difference_aware(features)
                features = torch.mean(features_2d, dim=list(range(2, len(features_2d.shape))))
            else:
                features = torch.mean(features, dim=list(range(2, len(features.shape))))
        
              
        shared_features = self.shared_projector(features)                  
        private_features = self.private_projector(features)                  
        
              
        combined_features = torch.cat([shared_features, private_features], dim=-1)
        fused_features = self.fusion_projector(combined_features)
        
               
        shared_features = shared_features / shared_features.norm(dim=-1, keepdim=True)
        private_features = private_features / private_features.norm(dim=-1, keepdim=True)
        fused_features = fused_features / fused_features.norm(dim=-1, keepdim=True)
        
        return {
            'shared_features': shared_features,                         
            'private_features': private_features,                       
            'fused_features': fused_features,                       
            'raw_features': features                             
        }
    
    def preprocess_image(self, image_path):
        
        try:
            if not os.path.exists(image_path):
                print(f"File not found: {image_path}")
                return None
            
                                                           
            try:
                from PIL import Image as PILImage
                pil_image = PILImage.open(image_path).convert('RGB')
                image_tensor = self.pytorch_transforms(pil_image)
                
                if len(image_tensor.shape) == 3:
                    image_tensor = image_tensor.unsqueeze(0)
                
                return image_tensor.to(torch.float32)                
            except Exception as e:
                print(f"PyTorch preprocessing failed: {e}, trying alternate methods")
            
                      
            try:
                from PIL import Image as PILImage
                pil_image = PILImage.open(image_path).convert('RGB')
                pil_image = pil_image.resize((224, 224))
                
                image = np.array(pil_image, dtype=np.float32) / 255.0
                image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
                
                       
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                image_tensor = (image_tensor - mean) / std
                
                return image_tensor.to(torch.float32)
            except Exception as e:
                print(f"Manual preprocessing failed: {e}")
            
                                                
            try:
                image_tensor = self.transforms(image_path)
                
                                           
                if hasattr(image_tensor, 'meta'):
                    image_tensor = torch.Tensor(image_tensor)
                
                if isinstance(image_tensor, torch.Tensor):
                            
                    if len(image_tensor.shape) == 3 and image_tensor.shape[0] != 3:
                        if image_tensor.shape[0] == 1:
                            image_tensor = image_tensor.repeat(3, 1, 1)
                        elif image_tensor.shape[0] > 3:
                            image_tensor = image_tensor[:3, :, :]
                    
                               
                    if len(image_tensor.shape) == 3:
                        image_tensor = image_tensor.unsqueeze(0)
                    
                    return image_tensor.to(torch.float32)
            except Exception as e:
                print(f"MONAI preprocessing failed: {e}")
            
            print(f"All preprocessing methods failed: {image_path}")
            return None
            
        except Exception as e:
            print(f"Preprocessing error: {e}")
            return None

class ContrastiveLoss(nn.Module):
    
    def __init__(self, margin=1.0, temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        self.temperature = temperature
        
    def forward(self, shared_features, private_features, labels):
        
        batch_size = shared_features.size(0)
        
                                 
        shared_loss = self.contrastive_loss(shared_features, labels, minimize_distance=True)
        
                                    
        private_loss = self.contrastive_loss(private_features, labels, minimize_distance=False)
        
                               
        decoupling_loss = self.orthogonal_loss(shared_features, private_features)
        
        total_loss = shared_loss + private_loss + 0.1 * decoupling_loss
        
        return {
            'total_loss': total_loss,
            'shared_loss': shared_loss,
            'private_loss': private_loss,
            'decoupling_loss': decoupling_loss
        }
    
    def contrastive_loss(self, features, labels, minimize_distance=True):
        
        batch_size = features.size(0)
        
                 
        features_norm = F.normalize(features, dim=1)
        similarity_matrix = torch.mm(features_norm, features_norm.t()) / self.temperature
        
                
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.t()).float()
        
                          
        mask = mask - torch.eye(batch_size, device=mask.device)
        
        if minimize_distance:
                             
            positive_mask = mask
            negative_mask = 1 - mask - torch.eye(batch_size, device=mask.device)
            
                        
            positive_loss = -torch.log(torch.exp(similarity_matrix) / 
                                     (torch.exp(similarity_matrix) + 1e-8)).sum()
            
            return positive_loss / (positive_mask.sum() + 1e-8)
        else:
                               
            negative_mask = 1 - mask - torch.eye(batch_size, device=mask.device)
            
                         
            negative_loss = torch.log(1 + torch.exp(similarity_matrix)).sum()
            
            return negative_loss / (negative_mask.sum() + 1e-8)
    
    def orthogonal_loss(self, shared_features, private_features):
        
                        
        dot_product = torch.sum(shared_features * private_features, dim=1)
        
                      
        orthogonal_loss = torch.mean(dot_product ** 2)
        
        return orthogonal_loss

class HardSampleContrastiveLoss(nn.Module):
    
    def __init__(self, temperature=0.07, hard_ratio=0.3):
        super(HardSampleContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.hard_ratio = hard_ratio
        
    def forward(self, features, labels):
        batch_size = features.size(0)
        features_norm = F.normalize(features, dim=1)
        
                 
        similarity_matrix = torch.mm(features_norm, features_norm.t()) / self.temperature
        
                
        labels = labels.view(-1, 1)
        positive_mask = torch.eq(labels, labels.t()).float()
        negative_mask = 1 - positive_mask
        
               
        positive_mask = positive_mask - torch.eye(batch_size, device=positive_mask.device)
        negative_mask = negative_mask - torch.eye(batch_size, device=negative_mask.device)
        
                               
        negative_similarities = similarity_matrix * negative_mask
        hard_negative_threshold = torch.quantile(negative_similarities[negative_mask.bool()], 
                                                1 - self.hard_ratio)
        hard_negative_mask = (negative_similarities >= hard_negative_threshold) * negative_mask
        
                   
        hard_negative_loss = torch.log(1 + torch.exp(negative_similarities * hard_negative_mask)).sum()
        hard_negative_loss = hard_negative_loss / (hard_negative_mask.sum() + 1e-8)
        
        return hard_negative_loss

class BERTTextEncoder(nn.Module):
    
    def __init__(self, model_name="bert-base-uncased", feature_dim=512, device=None):
        super().__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library is required: pip install transformers")
        
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_dim = feature_dim
        
        bert_models = {
            "bert-base-uncased": "bert-base-uncased",
            "bert-large-uncased": "bert-large-uncased",
            "clinical-bert": "emilyalsentzer/Bio_ClinicalBERT",
            "bio-bert": "dmis-lab/biobert-base-cased-v1.1",
            "pubmed-bert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
        }
        
        actual_model_name = bert_models.get(model_name, model_name)
        print(f"Loading BERT model: {actual_model_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(actual_model_name)
            self.bert_model = AutoModel.from_pretrained(actual_model_name)
            
            self.bert_model = self.bert_model.to(self.device)
            self.bert_model.eval()
            
            bert_hidden_dim = self.bert_model.config.hidden_size
            
                       
            if bert_hidden_dim == feature_dim:
                                        
                self.feature_projector = nn.Identity()
            else:
                           
                self.feature_projector = nn.Sequential(
                    nn.Linear(bert_hidden_dim, feature_dim * 2),            
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(feature_dim * 2, feature_dim),          
                    nn.LayerNorm(feature_dim)
                ).to(self.device)
            
            print(f"BERT model loaded successfully: {actual_model_name}")
            print(f"  Model dimension: {bert_hidden_dim} -> {feature_dim}")
            
        except Exception as e:
            print(f"BERT model failed to load: {e}")
            raise
    
    def encode_text(self, texts):
        
        try:
            if isinstance(texts, str):
                texts = [texts]
            
            inputs = self.tokenizer(
                texts, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=512
            )
            
            try:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            except Exception as e:
                print(f"Device transfer error: {e}")
                inputs = {k: v for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.bert_model(**inputs)
                cls_embeddings = outputs.last_hidden_state[:, 0, :]
                projected_features = self.feature_projector(cls_embeddings)
                
                                                       
                if not isinstance(self.feature_projector, nn.Identity):
                    projected_features = projected_features / projected_features.norm(dim=-1, keepdim=True)
            
            return projected_features
            
        except Exception as e:
            print(f"BERT encoding error: {e}")
            return None

class EnhancedMedicalExtractor:
    
    def __init__(self, image_model="densenet121", text_model="clip", clip_model="ViT-B/32", 
                 bert_model="bert-base-uncased", enable_cross_modal=False, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.text_model_type = text_model.lower()
        self.enable_cross_modal = enable_cross_modal
        
                           
        self.image_encoder = FeatureDecouplingEncoder(
            model_name=image_model, 
            pretrained=True, 
            feature_dim=1024            
        ).to(self.device)
        self.image_encoder.eval()
        
                       
        if self.text_model_type == "bert" and TRANSFORMERS_AVAILABLE:
            print("Using Bio_ClinicalBERT text encoder: emilyalsentzer/Bio_ClinicalBERT")
            self.text_encoder = BERTTextEncoder(
                model_name="emilyalsentzer/Bio_ClinicalBERT",
                feature_dim=512,           
                device=self.device
            )
            self.bert_tokenizer = self.text_encoder.tokenizer
            print("Loaded Bio_ClinicalBERT text encoder: emilyalsentzer/Bio_ClinicalBERT")
        else:
            if self.text_model_type == "bert" and not TRANSFORMERS_AVAILABLE:
                print("Transformers library missing; falling back to CLIP text encoder")
            
            print(f"Using CLIP text encoder: {clip_model}")
            self.clip_model, _ = clip.load(clip_model, device=self.device)
            self.clip_model.eval()
            self.text_model_type = "clip"
            print(f"Loaded CLIP text encoder: {clip_model}")
        
              
        self.contrastive_loss = ContrastiveLoss()
        self.hard_sample_loss = HardSampleContrastiveLoss()
        
        print(f"Loaded enhanced MONAI {image_model} image encoder and Bio_ClinicalBERT text encoder")
        print("Supports difference enhancement and contrastive decoupling")
        print("Image feature dimension: 1024")
        print("Text feature dimension: 512 (Bio_ClinicalBERT)")
        if self.enable_cross_modal:
            print("Supports cross-modal fusion encoding (Bio_ClinicalBERT + attention)")
    
    def extract_image_features(self, image_path, return_all_features=False, return_tensor=False):
        
        try:
                   
            image_tensor = self.image_encoder.preprocess_image(image_path)
            if image_tensor is None:
                return None
            
                    
            if len(image_tensor.shape) != 4:
                print(f"Warning: incorrect image shape {image_tensor.shape}, expected (B,C,H,W)")
                return None
                
                      
            image_tensor = image_tensor.to(torch.float32)
            
                         
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            try:
                           
                image_tensor = image_tensor.to(self.device)
                
                      
                with torch.no_grad():
                    feature_dict = self.image_encoder(image_tensor)
                    
            except RuntimeError as e:
                if "CUDA out of memory" in str(e) or "out of memory" in str(e):
                    print("GPU out of memory; switching to CPU")
                             
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        gc.collect()          
                    
                              
                    image_tensor = image_tensor.cpu()
                    original_device = self.device
                    
                                
                    self.image_encoder.to('cpu')
                    
                    with torch.no_grad():
                        feature_dict = self.image_encoder(image_tensor)
                    
                            
                    self.image_encoder.to(original_device)
                    
                else:
                    print(f"Error while processing image: {e}")
                    return None
            except Exception as e:
                print(f"Image processing exception: {e}")
                return None
            finally:
                      
                del image_tensor
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            
            if return_tensor:
                                 
                return feature_dict['fused_features']
                
            elif return_all_features:
                              
                return {
                    'shared_features': feature_dict['shared_features'].cpu().numpy().flatten(),
                    'private_features': feature_dict['private_features'].cpu().numpy().flatten(),
                    'fused_features': feature_dict['fused_features'].cpu().numpy().flatten(),
                }
            else:
                                   
                return feature_dict['fused_features'].cpu().numpy().flatten()
                
        except Exception as e:
            print(f"Image feature extraction error {image_path}: {e}")
            traceback.print_exc()            
            return None
    
    def extract_text_features(self, text):
        
        try:
            if self.text_model_type == "bert":
                text_features = self.text_encoder.encode_text(text)
                if text_features is not None:
                    return text_features.cpu().numpy().flatten()
                else:
                    return None
            else:
                text_input = clip.tokenize([text]).to(self.device)
                
                with torch.no_grad():
                    text_features = self.clip_model.encode_text(text_input)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    
                                      
                    return text_features.cpu().numpy().flatten()
                    
        except Exception as e:
            print(f"Text feature extraction error '{text}': {e}")
            return None
    
    def compute_feature_similarity(self, features1, features2):
        
        if features1 is None or features2 is None:
            return None
        
                   
        if isinstance(features1, dict) and isinstance(features2, dict):
                                        
            f1 = features1.get('fused_features', features1.get('shared_features'))
            f2 = features2.get('fused_features', features2.get('shared_features'))
        else:
            f1, f2 = features1, features2
        
        if f1 is not None and f2 is not None:
            try:
                                                        
                if isinstance(f1, np.ndarray) and isinstance(f2, np.ndarray):
                         
                    f1_norm = f1 / (np.linalg.norm(f1) + 1e-8)
                    f2_norm = f2 / (np.linalg.norm(f2) + 1e-8)
                    
                                     
                    if f1.shape != f2.shape:
                                         
                        if len(f1) > len(f2):
                                        
                            ratio = len(f1) // len(f2)
                            f1_pooled = f1.reshape(-1, ratio).mean(axis=1)
                            similarity = np.dot(f1_pooled, f2_norm)
                        else:
                                        
                            ratio = len(f2) // len(f1)
                            f2_pooled = f2.reshape(-1, ratio).mean(axis=1)
                            similarity = np.dot(f1_norm, f2_pooled)
                    else:
                        similarity = np.dot(f1_norm, f2_norm)
                    
                    return similarity
                else:
                    return None
            except Exception as e:
                print(f"Similarity calculation error: {e}")
                return None
        
        return None
    
    def analyze_feature_differences(self, features1, features2):
        
        if not isinstance(features1, dict) or not isinstance(features2, dict):
            return None
        
        analysis = {}
        
                             
        if 'shared_features' in features1 and 'shared_features' in features2:
            shared_sim = self.compute_feature_similarity(
                features1['shared_features'], 
                features2['shared_features']
            )
            analysis['shared_similarity'] = shared_sim
        
                            
        if 'private_features' in features1 and 'private_features' in features2:
            private_sim = self.compute_feature_similarity(
                features1['private_features'], 
                features2['private_features']
            )
            analysis['private_similarity'] = private_sim
        
                       
        if 'fused_features' in features1 and 'fused_features' in features2:
            fused_sim = self.compute_feature_similarity(
                features1['fused_features'], 
                features2['fused_features']
            )
            analysis['fused_similarity'] = fused_sim
        
                  
        if 'shared_similarity' in analysis and 'private_similarity' in analysis:
            analysis['difference_enhancement'] = analysis['shared_similarity'] - analysis['private_similarity']
        
        return analysis

def load_excel_data(excel_path):
    
    try:
        df = pd.read_excel(excel_path)
        print(f"Loaded Excel file with columns: {df.columns.tolist()}")
        print(f"Total rows: {len(df)}")
        
                
        required_columns = ['Left-Fundus', 'Right-Fundus', 'unified_diagnosis']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"Warning: missing columns: {missing_columns}")
            print("Available columns:", df.columns.tolist())
        
        return df
    except Exception as e:
        print(f"Excel file load error: {e}")
        return None

def process_merged_fundus_dataset(image_root, excel_path, output_dir="medical_features", 
                                image_model="densenet121", text_model="clip", clip_model="ViT-B/32",
                                bert_model="emilyalsentzer/Bio_ClinicalBERT", enable_cross_modal=False,
                                batch_size=8):                   
    
    os.makedirs(output_dir, exist_ok=True)
    
              
    extractor = EnhancedMedicalExtractor(
        image_model=image_model, 
        text_model=text_model,
        clip_model=clip_model,
        bert_model=bert_model,
        enable_cross_modal=False                    
    )
    
               
    try:
        df = pd.read_excel(excel_path)
        print(f"Loaded Excel file with columns: {df.columns.tolist()}")
        print(f"Total rows: {len(df)}")
        
                                       
        if 'patient_id' in df.columns:
            id_column = 'patient_id'
        elif 'ID' in df.columns:
            id_column = 'ID'
        else:
            print("Warning: missing ID column; neither 'patient_id' nor 'ID' present")
            print("Available columns:", df.columns.tolist())
            return None
            
                    
        if 'unified_diagnosis' not in df.columns:
            print("Warning: missing 'unified_diagnosis' column")
            print("Available columns:", df.columns.tolist())
            return None
        
                     
        df[id_column] = df[id_column].astype(str)
        
                                    
        df['unified_diagnosis'] = df['unified_diagnosis'].fillna('')
        df['unified_diagnosis'] = df['unified_diagnosis'].astype(str)
        
    except Exception as e:
        print(f"Excel file load error: {e}")
        return None
    
              
    merged_image_dir = os.path.join(image_root, 'merged')
    if not os.path.exists(merged_image_dir):
        print(f"Warning: merged image directory not found: {merged_image_dir}")
        print(f"Attempting to use root directory: {image_root}")
        merged_image_dir = image_root
    
             
    features_data = {
        'merged_fundus_features': [],
        'text_features': [],
        'merged_fundus_paths': [],
        'patient_ids': [],
        'unified_diagnosis': [],
        'image_text_similarity': [],
        'valid_indices': []
    }
    
    error_counts = {
        'image_errors': 0,
        'text_errors': 0,
        'total_processed': 0,
        'not_found': 0
    }
    
    print("Processing merged fundus dataset...")
    print(f"Total samples: {len(df)}")
    print(f"Using '{id_column}' column as patient identifier")
    print("Image feature dimension: 1024")
    print("Text feature dimension: 512 (Bio_ClinicalBERT)")
    print(f"Batch size: {batch_size}")
    
                 
    for batch_start in range(0, len(df), batch_size):
        batch_end = min(batch_start + batch_size, len(df))
        batch_df = df.iloc[batch_start:batch_end]
        
        print(f"Processing batch {batch_start//batch_size + 1}/{(len(df) + batch_size - 1)//batch_size}")
        
        for idx, row in tqdm(batch_df.iterrows(), total=len(batch_df), desc="Batch processing"):
            error_counts['total_processed'] += 1
            
            patient_id = row[id_column]
            unified_diagnosis = row['unified_diagnosis']
            
                       
            image_filename = f"{patient_id}_merged.png"
            image_path = os.path.join(merged_image_dir, image_filename)
            
                      
            if not os.path.exists(image_path):
                error_counts['not_found'] += 1
                continue
                
                           
            image_features = None
            try:
                image_features = extractor.extract_image_features(image_path)
            except Exception as e:
                error_counts['image_errors'] += 1
                print(f"Image processing error {image_path}: {e}")
            
                          
            text_features = None
            if unified_diagnosis and unified_diagnosis.strip():
                try:
                    text_features = extractor.extract_text_features(unified_diagnosis)
                except Exception as e:
                    error_counts['text_errors'] += 1
                    print(f"Text processing error '{unified_diagnosis}': {e}")
            
                                   
            image_text_similarity = None
            
            if image_features is not None and text_features is not None:
                try:
                                
                    image_text_similarity = extractor.compute_feature_similarity(image_features, text_features)
                except Exception as e:
                    print(f"Cross-modal processing error: {e}")
                    import traceback
                    traceback.print_exc()
            
                    
            if image_features is not None:
                features_data['merged_fundus_features'].append(image_features)
                features_data['text_features'].append(text_features)
                features_data['merged_fundus_paths'].append(image_path)
                features_data['patient_ids'].append(patient_id)
                features_data['unified_diagnosis'].append(unified_diagnosis)
                features_data['image_text_similarity'].append(image_text_similarity)
                features_data['valid_indices'].append(idx)
        
              
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
                 
        success_rate = len(features_data['valid_indices']) / error_counts['total_processed'] * 100
        print(f"Batch completed, current success rate: {success_rate:.1f}%")
    
            
    features_file = os.path.join(output_dir, 'odir5k-features.pkl')
    with open(features_file, 'wb') as f:
        pickle.dump(features_data, f)
    print(f"All features saved to unified file: {features_file}")
    
                 
    if len(features_data['valid_indices']) > 0:
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import LinearSegmentedColormap
            
                        
            similarity_dir = os.path.join(output_dir, 'similarity_matrices')
            os.makedirs(similarity_dir, exist_ok=True)
            
                      
            similarities = np.array([s for s in features_data['image_text_similarity'] if s is not None])
            if len(similarities) > 0:
                          
                plt.figure(figsize=(10, 6))
                plt.hist(similarities, bins=20, color='skyblue', edgecolor='black')
                plt.title('Merged fundus image-text similarity distribution')
                plt.xlabel('Cosine similarity')
                plt.ylabel('Sample count')
                plt.grid(True, alpha=0.3)
                plt.savefig(os.path.join(similarity_dir, 'merged_text_similarity_hist.png'))
                plt.close()
        except Exception as e:
            print(f"Failed to save similarity matrix: {e}")
    
            
    print("\n" + "="*60)
    print("Merged fundus feature extraction summary")
    print("="*60)
    print(f"Total processed samples: {error_counts['total_processed']}")
    print(f"Valid samples: {len(features_data['valid_indices'])}")
    print(f"Success rate: {len(features_data['valid_indices'])/error_counts['total_processed']*100:.1f}%")
    print(f"Image errors: {error_counts['image_errors']}")
    print(f"Images not found: {error_counts['not_found']}")
    print(f"Text processing errors: {error_counts['text_errors']}")
    print(f"Image model used: {image_model} (feature dimension: 1024)")
    print(f"Text model used: {text_model.upper()} (feature dimension: 512)")
    print("Cross-modal similarity computation: enabled (dimension aligned)")
    print(f"Unified feature file (PKL): {features_file}")
    print("Feature types:")
    print("  - Image features: merged_fundus_features (1024 dims)")
    print("  - Text features: text_features (512 dims)")
    print("  - Image-text similarity: image_text_similarity")
    
                         
    save_merged_numpy_features(features_data, output_dir)
    print("All features saved as numpy arrays")
    
    return features_data

def save_merged_numpy_features(features_data, output_dir):
    
                        
    unified_features = {}
    
                       
    merged_features = [f for f in features_data['merged_fundus_features'] if f is not None]
    if merged_features:
        unified_features['image_features'] = np.array(merged_features)
        print(f"Merged fundus image features prepared with shape: {np.array(merged_features).shape}")
    
                  
    text_features = [f for f in features_data['text_features'] if f is not None]
    if text_features:
        unified_features['text_features'] = np.array(text_features)
        print(f"Text features prepared with shape: {np.array(text_features).shape}")
    
                 
    unified_features['patient_ids'] = features_data['patient_ids']
    unified_features['unified_diagnosis'] = features_data['unified_diagnosis']
    
                        
    unified_features_file = os.path.join(output_dir, 'odir5k-features.pkl')
    with open(unified_features_file, 'wb') as f:
        pickle.dump(unified_features, f)
    print(f"All features saved to unified file: {unified_features_file}")
    
                          
    if merged_features:
        merged_features_arr = np.array(merged_features)
        with open(os.path.join(output_dir, 'medical_merged_fundus_features.pkl'), 'wb') as f:
            pickle.dump(merged_features_arr, f)
        print(f"Image features saved with shape: {merged_features_arr.shape}")
    
    if text_features:
        text_features_arr = np.array(text_features)
        with open(os.path.join(output_dir, 'medical_text_features.pkl'), 'wb') as f:
            pickle.dump(text_features_arr, f)
        print(f"Text features saved with shape: {text_features_arr.shape}")

def load_merged_medical_features(features_file):
    
    try:
                 
        if features_file.endswith('.pkl'):
                             
            with open(features_file, 'rb') as f:
                features_data = pickle.load(f)
            print(f"Successfully loaded features from pickle file: {features_file}")
        elif features_file.endswith('.npy'):
                            
            features_data = np.load(features_file, allow_pickle=True).item()
            print(f"Successfully loaded features from numpy file: {features_file}")
        else:
            raise ValueError(f"Unsupported file format: {features_file}")
        
                
        key_counts = {
            'image_features': 0,
            'text_features': 0
        }
        
        for key in key_counts:
            if key in features_data:
                if isinstance(features_data[key], list):
                    key_counts[key] = len([x for x in features_data[key] if x is not None])
                elif isinstance(features_data[key], np.ndarray):
                    key_counts[key] = features_data[key].shape[0]
        
        print("Feature statistics:")
        print(f"  - Image features: {key_counts['image_features']}")
        print(f"  - Text features: {key_counts['text_features']}")
        
        return features_data
    
    except Exception as e:
        print(f"Feature loading failed: {e}")
        return None

def process_chestxray_dataset(image_root, excel_path, output_dir="medical_features", 
                            image_model="densenet121", text_model="clip", clip_model="ViT-B/32",
                            bert_model="bert-base-uncased", enable_cross_modal=False, batch_size=8):
    
    os.makedirs(output_dir, exist_ok=True)
    extractor = EnhancedMedicalExtractor(
        image_model=image_model, 
        text_model=text_model,
        clip_model=clip_model,
        bert_model=bert_model,
        enable_cross_modal=enable_cross_modal
    )
    try:
        df = pd.read_excel(excel_path)
        print(f"Loaded Excel file with columns: {df.columns.tolist()}")
        print(f"Total rows: {len(df)}")
        if 'filename' not in df.columns or 'merged' not in df.columns:
            print("Excel file missing 'filename' or 'merged' column")
            return None
        df['filename'] = df['filename'].astype(str)
        df['merged'] = df['merged'].fillna('').astype(str)
    except Exception as e:
        print(f"Excel file load error: {e}")
        return None
    features_data = {
        'image_features': [],
        'text_features': [],
        'joint_embeddings': [],
        'image_paths': [],
        'filenames': [],
        'merged_texts': [],
        'valid_indices': []
    }
    error_counts = {'image_errors': 0, 'text_errors': 0, 'total_processed': 0, 'not_found': 0}
    print("Processing Chest X-Rays dataset...")
    print(f"Total samples: {len(df)}")
    print(f"Batch size: {batch_size}")
    for batch_start in range(0, len(df), batch_size):
        batch_end = min(batch_start + batch_size, len(df))
        batch_df = df.iloc[batch_start:batch_end]
        print(f"Processing batch {batch_start//batch_size + 1}/{(len(df) + batch_size - 1)//batch_size}")
        for idx, row in tqdm(batch_df.iterrows(), total=len(batch_df), desc="Batch processing"):
            error_counts['total_processed'] += 1
            filename = row['filename']
            merged_text = row['merged']
            image_filename = filename.replace('.xml', '.png')
            image_path = os.path.join(image_root, image_filename)
            if not os.path.exists(image_path):
                error_counts['not_found'] += 1
                continue
            image_features = None
            try:
                image_features = extractor.extract_image_features(image_path)
            except Exception as e:
                error_counts['image_errors'] += 1
                print(f"Image processing error {image_path}: {e}")
            text_features = None
            if merged_text and merged_text.strip():
                try:
                    text_features = extractor.extract_text_features(merged_text)
                except Exception as e:
                    error_counts['text_errors'] += 1
                    print(f"Text processing error '{merged_text}': {e}")
            joint_embedding = None
            if image_features is not None and text_features is not None:
                try:
                    joint_embedding = np.concatenate([image_features, text_features])
                except Exception as e:
                    print(f"Joint embedding concatenation error: {e}")
            if image_features is not None:
                features_data['image_features'].append(image_features)
                features_data['text_features'].append(text_features)
                features_data['joint_embeddings'].append(joint_embedding)
                features_data['image_paths'].append(image_path)
                features_data['filenames'].append(filename)
                features_data['merged_texts'].append(merged_text)
                features_data['valid_indices'].append(idx)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        success_rate = len(features_data['valid_indices']) / error_counts['total_processed'] * 100
        print(f"Batch completed, current success rate: {success_rate:.1f}%")
    
                    
    features_file = os.path.join(output_dir, 'chestxray-clip-feature.pkl')
    with open(features_file, 'wb') as f:
        pickle.dump(features_data, f)
    print(f"All features saved to: {features_file}")

    print("\nChest X-Rays feature extraction summary:")
    print(f"Total processed samples: {error_counts['total_processed']}")
    print(f"Valid samples: {len(features_data['valid_indices'])}")
    print(f"Success rate: {len(features_data['valid_indices'])/error_counts['total_processed']*100:.1f}%")
    print(f"Image errors: {error_counts['image_errors']}")
    print(f"Images not found: {error_counts['not_found']}")
    print(f"Text processing errors: {error_counts['text_errors']}")
    print(f"Output feature file: {features_file}")
    print("Feature types:")
    print("  - Image features: image_features (768 dims)")
    print("  - Text features: text_features (768 dims)")
    print("  - Joint embeddings: joint_embeddings (1536 dims)")
    return features_data

def process_mimic_dataset(image_root, text_root, output_dir="medical_features", 
                         image_model="densenet121", text_model="bert", clip_model="ViT-B/32",
                         bert_model="emilyalsentzer/Bio_ClinicalBERT", enable_cross_modal=False, batch_size=8):
    
    os.makedirs(output_dir, exist_ok=True)
    
              
    extractor = EnhancedMedicalExtractor(
        image_model=image_model, 
        text_model=text_model,
        clip_model=clip_model,
        bert_model=bert_model,
        enable_cross_modal=enable_cross_modal
    )
    
              
    if not os.path.exists(image_root):
        print(f"Error: image directory not found: {image_root}")
        return None
    
    if not os.path.exists(text_root):
        print(f"Error: text directory not found: {text_root}")
        return None
    
              
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.dicom', '.dcm']
    image_files = set()
    for ext in image_extensions:
        image_files.update(glob.glob(os.path.join(image_root, f"*{ext}")))
        image_files.update(glob.glob(os.path.join(image_root, f"*{ext.upper()}")))
    image_files = list(image_files)
    print(f"Found {len(image_files)} image files")
    
             
    features_data = {
        'image_features': [],
        'text_features': [],
        'filenames': []
    }
    
    error_counts = {
        'image_errors': 0,
        'text_errors': 0,
        'text_not_found': 0,
        'total_processed': 0,
        'paired_successfully': 0
    }
    
    print("Processing MIMIC dataset...")
    print(f"Image directory: {image_root}")
    print(f"Text directory: {text_root}")
    print(f"Total image files: {len(image_files)}")
    print(f"Batch size: {batch_size}")
    print("Image feature dimension: 1024")
    print("Text feature dimension: 512")
    
                 
    for batch_start in range(0, len(image_files), batch_size):
        batch_end = min(batch_start + batch_size, len(image_files))
        batch_files = image_files[batch_start:batch_end]
        
        print(f"Processing batch {batch_start//batch_size + 1}/{(len(image_files) + batch_size - 1)//batch_size}")

        for idx, image_path in enumerate(tqdm(batch_files, desc="Batch processing")):
            error_counts['total_processed'] += 1
            
                         
            image_filename = os.path.basename(image_path)
            filename_without_ext = os.path.splitext(image_filename)[0]
            
                       
            text_path = os.path.join(text_root, f"{filename_without_ext}.txt")
            
            if not os.path.exists(text_path):
                error_counts['text_not_found'] += 1
                continue
            
                    
            text_content = None
            try:
                with open(text_path, 'r', encoding='utf-8') as f:
                    text_content = f.read().strip()
                
                               
                if not text_content:
                    try:
                        with open(text_path, 'r', encoding='latin-1') as f:
                            text_content = f.read().strip()
                    except:
                        pass
                        
            except Exception as e:
                print(f"Text file read error {text_path}: {e}")
                error_counts['text_errors'] += 1
                continue
            
            if not text_content:
                error_counts['text_errors'] += 1
                continue
            
                           
            image_features = None
            try:
                image_features = extractor.extract_image_features(image_path)
            except Exception as e:
                error_counts['image_errors'] += 1
                print(f"Image processing error {image_path}: {e}")
            
                          
            text_features = None
            try:
                text_features = extractor.extract_text_features(text_content)
            except Exception as e:
                error_counts['text_errors'] += 1
                print(f"Text processing error '{text_content[:50]}...': {e}")
            
                      
            image_text_similarity = None
            
            if image_features is not None and text_features is not None:
                try:
                                
                    image_text_similarity = extractor.compute_feature_similarity(image_features, text_features)
                    
                    error_counts['paired_successfully'] += 1
                    
                except Exception as e:
                    print(f"Cross-modal processing error: {e}")
            
                    
            if image_features is not None:
                features_data['image_features'].append(image_features)
                features_data['text_features'].append(text_features)
                features_data['filenames'].append(filename_without_ext)
        
              
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
                 
        success_rate = len(features_data['image_features']) / error_counts['total_processed'] * 100
        print(f"Batch completed, current success rate: {success_rate:.1f}%")
    
            
    features_file = os.path.join(output_dir, 'mimic-features.pkl')
    with open(features_file, 'wb') as f:
                                                     
        pickle.dump({
            'image_features': features_data['image_features'],
            'text_features': features_data['text_features'],
            'filenames': features_data['filenames']
        }, f)
    print(f"All features saved to: {features_file}")
    
                                       
    
            
    print("\n" + "="*60)
    print("MIMIC dataset feature extraction summary")
    print("="*60)
    print(f"Total image files: {len(image_files)}")
    print(f"Total processed samples: {error_counts['total_processed']}")
    print(f"Successfully paired samples: {error_counts['paired_successfully']}")
    print(f"Valid samples: {len(features_data['image_features'])}")
    print(f"Success rate: {len(features_data['image_features'])/error_counts['total_processed']*100:.1f}%")
    print(f"Image processing errors: {error_counts['image_errors']}")
    print(f"Text files not found: {error_counts['text_not_found']}")
    print(f"Text processing errors: {error_counts['text_errors']}")
    print(f"Image model used: {image_model} (feature dimension: 1024)")
    print("Text model used: Bio_ClinicalBERT (feature dimension: 512)")
    print(f"Output feature file: {features_file}")
    print("Feature types:")
    print("  - Image features: image_features (1024 dims)")
    print("  - Text features: text_features (512 dims, Bio_ClinicalBERT)")
    
                
    save_mimic_numpy_features(features_data, output_dir)
    print("All features saved as numpy arrays")
    
    return features_data

def save_mimic_numpy_features(features_data, output_dir):
    
                                                 
    image_features = [f for f in features_data['image_features'] if f is not None]
    text_features = [f for f in features_data['text_features'] if f is not None]
    filenames = features_data['filenames']
    unified_features = {
        'image_features': np.array(image_features),
        'text_features': np.array(text_features),
        'filenames': filenames
    }
    unified_features_file = os.path.join(output_dir, 'mimic-features.pkl')
    with open(unified_features_file, 'wb') as f:
        pickle.dump(unified_features, f)
    print(f"All features saved to unified file: {unified_features_file}")

if __name__ == "__main__":

    IMAGE_ROOT = r"./processed_fundus_images"
    EXCEL_PATH = r"./res-full.xlsx"
    OUTPUT_DIR = "medical_features"
    
          
    IMAGE_MODEL = "densenet121"                      
    TEXT_MODEL = "bert"           
    CLIP_MODEL = "ViT-B/32"
    BERT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"                    
    ENABLE_CROSS_MODAL = False                   
    BATCH_SIZE = 4                  
    
          
    if not os.path.exists(IMAGE_ROOT):
        print(f"Error: image directory does not exist: {IMAGE_ROOT}")
        exit(1)
    
    if not os.path.exists(os.path.join(IMAGE_ROOT, "merged")):
        print(f"Error: merged image directory does not exist: {os.path.join(IMAGE_ROOT, 'merged')}")
        print("Ensure the merged image directory exists: processed_fundus_images/merged")
        exit(1)
    
    if not os.path.exists(EXCEL_PATH):
        print(f"Error: Excel file does not exist: {EXCEL_PATH}")
        exit(1)
    
                 
    features_data = process_merged_fundus_dataset(
        IMAGE_ROOT, EXCEL_PATH, OUTPUT_DIR, 
        image_model=IMAGE_MODEL, 
        text_model=TEXT_MODEL,
        clip_model=CLIP_MODEL,
        bert_model=BERT_MODEL,
        enable_cross_modal=ENABLE_CROSS_MODAL,
        batch_size=BATCH_SIZE
    )
    
    print("\nMerged fundus feature extraction complete")
    print("Difference enhancement: attention focuses on fine-grained lesion variations")
    print("Feature decoupling: separates shared features (Fs) and private features (Fp)")
    print(f"Image features: {IMAGE_MODEL} (1024 dims)")
    print(f"Text features: {BERT_MODEL if TEXT_MODEL=='bert' else CLIP_MODEL} (512 dims)")
    print("Cross-modal computation: enabled with aligned dimensions")
    print(f"Data sources: {os.path.basename(EXCEL_PATH)} + {os.path.join(IMAGE_ROOT, 'merged')}")
    print("Use the following code to load features:")
    print("from enhanced_medical_extractor import load_merged_medical_features")
    print("features = load_merged_medical_features('medical_features/odir5k-features.pkl')")
    
                             
                                                              
                                                                                            
                                               
                                    
                                  
                                                                             
                                                                                
                                                                                  
         

    
                      
                                                                    
                                                                    
                                           
    
            
                                                       
                                    
                             
                                                                            
                                            
                               
    
                      
                                            
                            
                           
                           
                                  
                                
                                
                                
                                                
                               
       
    
                                   
                                         
                                           
                                            
                                              
                                    
                                                             
                             
                                                                                 
                                                                                            