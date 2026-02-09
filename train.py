                                                          
                  

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from metric import compress_medical, calculate_top_map
import datasets
import settings
from models import SimplifiedMedicalHashNet
import os.path as osp
import numpy as np
import math                              
import random
from tqdm import tqdm
import copy
from collections import deque


class EnhancedMedicalHashTrainer:
    """
    Enhanced medical cross-modal hashing trainer (stabilized build).

    Fixes:
    1. Corrected evaluate_with_simple_best_update return handling.
    2. Simplified BEST update policy: update on any AVG improvement.
    3. Evaluate every 15 epochs across 150 total epochs.
    """
    
    def __init__(self):
        self.logger = settings.logger
        
                
        self._set_random_seeds(42)
        torch.cuda.set_device(settings.GPU_ID)
        
               
        self._init_datasets()
        self._init_network()
        self._init_optimizer()
        
              
        self.best_map_i2t = 0.0
        self.best_map_t2i = 0.0
        self.best_avg_map = 0.0
        self.best_epoch = 0
        
                     
        self.fusion_quality_history = []
        self.fusion_threshold = 0.1
        
               
        self.map_history = []
        self.best_model_state = None
        self.consecutive_drops = 0
        self.max_drops = 4
        
                                               
                                                    
        self.stability_window = 6
        
                           
        self.current_stage = 0
        self.stage_names = ["Fusion Learning", "Feature Alignment", "Hash Optimization", "Fine-tuning"]
                            
        self.stage_epochs = [30, 40, 40, 40]          
        
        self.logger.info('Enhanced Medical Hash Trainer (fixed) initialized.')
        self.logger.info('Changes: 1) Fixed return value unpacking 2) Simple BEST update 3) Eval every 15 epochs 4) 150 total epochs')

    def _set_random_seeds(self, seed):
        """Set random seeds to ensure reproducibility."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _init_datasets(self):
        """Initialize datasets and corresponding loaders."""
        self.logger.info(f'Initializing {settings.DATASET} dataset...')
        
                   
        if settings.DATASET == "ODIR":
            self.train_dataset = datasets.ODIR(train=True, transform=datasets.transform)
            self.test_dataset = datasets.ODIR(train=False, database=False, transform=datasets.transform)
            self.database_dataset = datasets.ODIR(train=False, database=True, transform=datasets.transform)
        elif settings.DATASET == "Open-I":
            self.train_dataset = datasets.OpenI(train=True, transform=datasets.transform)
            self.test_dataset = datasets.OpenI(train=False, database=False, transform=datasets.transform)
            self.database_dataset = datasets.OpenI(train=False, database=True, transform=datasets.transform)
        elif settings.DATASET == "MIMIC":
            self.train_dataset = datasets.MIMIC(train=True, transform=datasets.transform)
            self.test_dataset = datasets.MIMIC(train=False, database=False, transform=datasets.transform)
            self.database_dataset = datasets.MIMIC(train=False, database=True, transform=datasets.transform)
        else:
                       
            raise ValueError(f"Unsupported dataset: {settings.DATASET}")

                     
        if not hasattr(self, 'train_dataset') or self.train_dataset is None:
            raise RuntimeError(f"Failed to create train_dataset for {settings.DATASET}")
        if not hasattr(self, 'test_dataset') or self.test_dataset is None:
            raise RuntimeError(f"Failed to create test_dataset for {settings.DATASET}")
        if not hasattr(self, 'database_dataset') or self.database_dataset is None:
            raise RuntimeError(f"Failed to create database_dataset for {settings.DATASET}")

                   
        self.train_loader = torch.utils.data.DataLoader(
            dataset=self.train_dataset, batch_size=settings.BATCH_SIZE,
            shuffle=True, num_workers=settings.NUM_WORKERS, drop_last=True, pin_memory=True
        )
        self.test_loader = torch.utils.data.DataLoader(
            dataset=self.test_dataset, batch_size=settings.BATCH_SIZE,
            shuffle=False, num_workers=settings.NUM_WORKERS, pin_memory=True
        )
        self.database_loader = torch.utils.data.DataLoader(
            dataset=self.database_dataset, batch_size=settings.BATCH_SIZE,
            shuffle=False, num_workers=settings.NUM_WORKERS, pin_memory=True
        )
        
        self.logger.info(f'Dataset loaded: Train={len(self.train_dataset)}, Test={len(self.test_dataset)}, DB={len(self.database_dataset)}')

    def _init_network(self):
        """Initialize the enhanced network."""
        txt_feat_len = datasets.txt_feat_len
        img_feat_len = datasets.img_feat_len if hasattr(datasets, 'img_feat_len') else 1024
        
                          
        self.network = SimplifiedMedicalHashNet(
            code_len=settings.CODE_LEN,
            img_feat_len=img_feat_len,
            txt_feat_len=txt_feat_len,
            num_classes=settings.NUM_CLASSES
        ).cuda()
        
                
        total_params = sum(p.numel() for p in self.network.parameters())
        
                   
        if hasattr(self.network, 'fusion_module'):
            fusion_params = sum(p.numel() for p in self.network.fusion_module.parameters())
            self.logger.info('EnhancedMedicalHashNet with fusion module initialized.')
            self.logger.info(f'  Total parameters: {total_params:,}')
            self.logger.info(f'  Fusion module parameters: {fusion_params:,} ({fusion_params/total_params*100:.1f}%)')
            self.has_fusion = True
        else:
            self.logger.info('Standard MedicalHashNet initialized.')
            self.logger.info(f'  Total parameters: {total_params:,}')
            self.has_fusion = False
        
        self.logger.info('  Enhanced loss functions: Contrastive + Consistency + Quantization')

    def _init_optimizer(self):
        """Initialize the optimizer with fusion-specific tuning."""
               
        base_lr = min(settings.LR_IMG, settings.LR_TXT)
        
                                    
        if self.has_fusion and hasattr(self.network, 'fusion_module'):
            fusion_params = list(self.network.fusion_module.parameters())
            fusion_param_ids = set(id(p) for p in fusion_params)
            other_params = [p for p in self.network.parameters() if id(p) not in fusion_param_ids]
            
                                
            self.stage_lrs = {
                'base': [base_lr * 1.2, base_lr * 1.0, base_lr * 0.7, base_lr * 0.4],
                'fusion': [base_lr * 1.5, base_lr * 1.2, base_lr * 0.8, base_lr * 0.5]
            }
            
                              
            self.optimizer = torch.optim.AdamW([
                {'params': other_params, 'lr': self.stage_lrs['base'][0], 'weight_decay': settings.WEIGHT_DECAY},
                {'params': fusion_params, 'lr': self.stage_lrs['fusion'][0], 'weight_decay': settings.WEIGHT_DECAY * 0.5}
            ], betas=(0.9, 0.999), eps=1e-8)
            
            self.logger.info('Enhanced optimizer with parameter groups:')
            self.logger.info(f'  Fusion module learning rates: {self.stage_lrs["fusion"]}')
            self.logger.info(f'  Other parameter learning rates: {self.stage_lrs["base"]}')
        else:
                   
            self.stage_lrs = [base_lr * 1.0, base_lr * 0.8, base_lr * 0.5, base_lr * 0.3]
            
            self.optimizer = torch.optim.AdamW(
                self.network.parameters(),
                lr=self.stage_lrs[0],
                weight_decay=settings.WEIGHT_DECAY,
                betas=(0.9, 0.999),
                eps=1e-8
            )
            
            self.logger.info(f'Standard optimizer with learning rates: {self.stage_lrs}')

    def _update_learning_rate_and_stage(self, epoch):
        """Update learning rates and stage to match the fusion schedule."""
                
        cumulative_epochs = np.cumsum([0] + self.stage_epochs)
        new_stage = self.current_stage
        
        for i, cum_epoch in enumerate(cumulative_epochs[1:]):
            if epoch < cum_epoch:
                new_stage = i
                break
        else:
            new_stage = len(self.stage_epochs) - 1
        
              
        if new_stage != self.current_stage:
            self.current_stage = new_stage
            
            if self.has_fusion and hasattr(self.optimizer, 'param_groups') and len(self.optimizer.param_groups) == 2:
                           
                target_lr_base = self.stage_lrs['base'][self.current_stage]
                target_lr_fusion = self.stage_lrs['fusion'][self.current_stage]
                
                      
                current_lr_base = self.optimizer.param_groups[0]['lr']
                current_lr_fusion = self.optimizer.param_groups[1]['lr']
                
                smooth_lr_base = 0.7 * current_lr_base + 0.3 * target_lr_base
                smooth_lr_fusion = 0.7 * current_lr_fusion + 0.3 * target_lr_fusion
                
                self.optimizer.param_groups[0]['lr'] = smooth_lr_base
                self.optimizer.param_groups[1]['lr'] = smooth_lr_fusion
                
                self.logger.info(f'Stage {self.current_stage+1}: {self.stage_names[self.current_stage]}')
                self.logger.info(f'  Base LR: {smooth_lr_base:.6f}, Fusion LR: {smooth_lr_fusion:.6f}')
            else:
                         
                target_lr = self.stage_lrs[self.current_stage]
                current_lr = self.optimizer.param_groups[0]['lr']
                smooth_lr = 0.7 * current_lr + 0.3 * target_lr
                
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = smooth_lr
                    
                self.logger.info(f'Stage {self.current_stage+1}: {self.stage_names[self.current_stage]} (LR: {smooth_lr:.6f})')

    def train_epoch(self, epoch):
        """Train a single epoch with enhanced fusion monitoring."""
        self.network.train()
        self._update_learning_rate_and_stage(epoch)
        
                                     
        if hasattr(self.network, 'set_alpha'):
            self.network.set_alpha(epoch)
        elif hasattr(self.network, 'alpha'):
                                     
            self.network.alpha = math.pow((1.0 * epoch + 1.0), 0.5)
        
        epoch_losses = {
            'total': 0.0, 'contrastive': 0.0, 'consistency': 0.0, 
            'quantization': 0.0, 'fusion': 0.0
        }
        fusion_quality_scores = []
        num_batches = 0
        
                             
        train_iter = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                 desc=f"Enhanced epoch {epoch+1}/200 - {self.stage_names[self.current_stage]}",
                         leave=False)
        
        for idx, (img, txt, labels, _) in train_iter:
            img = Variable(img.cuda())
            txt = Variable(txt.cuda()) 
            labels = Variable(labels.cuda())
            
            self.optimizer.zero_grad()
            
                                      
            loss_dict = self.network.compute_loss(img, txt, labels, epoch, 200)                          
            total_loss = loss_dict['total_loss']
            
                  
            total_loss.backward()
            
                  
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=settings.GRADIENT_CLIP_NORM)
            
            self.optimizer.step()
            
                  
            for key in epoch_losses:
                if key == 'total':
                    epoch_losses[key] += total_loss.item()
                else:
                    loss_name = f'{key}_loss'
                    if loss_name in loss_dict:
                        epoch_losses[key] += loss_dict[loss_name].item()
            
                               
            if self.has_fusion and 'fused_img_feat' in loss_dict and 'fused_txt_feat' in loss_dict:
                fusion_quality = self._evaluate_fusion_quality(
                    loss_dict['fused_img_feat'], loss_dict['fused_txt_feat']
                )
                fusion_quality_scores.append(fusion_quality)
            
            num_batches += 1
            
                   
            postfix = {
                'Loss': f'{total_loss.item():.6f}',
                'Fusion': f'{epoch_losses["fusion"]/num_batches:.6f}' if epoch_losses["fusion"] > 0 else 'N/A'
            }
            train_iter.set_postfix(postfix)
        
                
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
                  
        if fusion_quality_scores:
            avg_fusion_quality = np.mean(fusion_quality_scores)
            self.fusion_quality_history.append({
                'epoch': epoch,
                'quality': avg_fusion_quality
            })
            epoch_losses['fusion_quality'] = avg_fusion_quality
            
        return epoch_losses

    def _evaluate_fusion_quality(self, fused_img_feat, fused_txt_feat):
        """Evaluate the quality of fused representations."""
        with torch.no_grad():
                   
            img_norm = F.normalize(fused_img_feat, dim=1)
            txt_norm = F.normalize(fused_txt_feat, dim=1)
            
                            
            similarity = F.cosine_similarity(img_norm, txt_norm, dim=1)
            avg_similarity = torch.mean(similarity).item()
            
                           
            img_std = torch.std(fused_img_feat, dim=0).mean().item()
            txt_std = torch.std(fused_txt_feat, dim=0).mean().item()
            avg_diversity = (img_std + txt_std) / 2
            
                    
            quality_score = 0.7 * avg_similarity + 0.3 * min(avg_diversity, 1.0)
            
            return quality_score

    def evaluate_with_simple_best_update(self, epoch):
        """
        Stabilized evaluation aligned with the original DJSRH logic.

        Fixes:
        1. Returns two values: current_map and target_reached.
        2. AVG growth triggers updates without a threshold gate.
        3. Evaluation flow matches the original implementation.
        """
        self.logger.info('--------------------Evaluation: Calculate top MAP-------------------')
        
                                 
        self.network.eval().cuda()
        
                                  
        try:
            if settings.DATASET == "WIKI":
                                           
                from metric import compress_wiki
                re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_wiki(
                    self.database_loader, self.test_loader,
                    self.network, self.network,
                    self.database_dataset, self.test_dataset
                )
            elif settings.DATASET in ["MIRFlickr", "NUSWIDE"]:
                                                
                from metric import compress
                re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress(
                    self.database_loader, self.test_loader,
                    self.network, self.network,
                    self.database_dataset, self.test_dataset
                )
            else:
                                                              
                re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_medical(
                    self.database_loader, self.test_loader,
                    self.network, self.network,
                    self.database_dataset, self.test_dataset
                )
        except Exception as e:

            self.logger.info(f'Using compress_medical as fallback: {str(e)}')
            re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_medical(
                self.database_loader, self.test_loader,
                self.network, self.network,
                self.database_dataset, self.test_dataset
            )
        
                                                 
        topk = 50                 
        MAP_I2T = calculate_top_map(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=topk)
        MAP_T2I = calculate_top_map(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=topk)
        avg_MAP = (MAP_I2T + MAP_T2I) / 2
        
                        
        self.logger.info('MAP of Image to Text: %.3f, MAP of Text to Image: %.3f' % (MAP_I2T, MAP_T2I))
        self.logger.info('--------------------------------------------------------------------')
        
                            
        self.map_history.append({
            'epoch': epoch,
            'i2t': MAP_I2T,
            't2i': MAP_T2I,
            'avg': avg_MAP
        })
        
                              
        if self.has_fusion and self.fusion_quality_history:
            latest_fusion_quality = self.fusion_quality_history[-1]['quality']
            self.logger.info(f'Fusion quality: {latest_fusion_quality:.4f}')
            
                    
            if len(self.fusion_quality_history) >= 3:
                recent_qualities = [entry['quality'] for entry in self.fusion_quality_history[-3:]]
                quality_trend = np.mean(np.diff(recent_qualities))
                trend_status = "Improving" if quality_trend > 0.01 else "Declining" if quality_trend < -0.01 else "Stable"
                self.logger.info(f'Fusion trend: {trend_status} ({quality_trend:+.4f})')
        
               
        stability_metrics = self._calculate_stability_metrics()
        
        improved = False
        
                                                 
        if avg_MAP > self.best_avg_map:
                  
            improvement = avg_MAP - self.best_avg_map
            self.best_map_i2t = MAP_I2T
            self.best_map_t2i = MAP_T2I
            self.best_avg_map = avg_MAP
            self.best_epoch = epoch
            self.consecutive_drops = 0
            improved = True
            
                      
            self.best_model_state = copy.deepcopy(self.network.state_dict())
            self.logger.info(f'New best! Improvement: +{improvement:.4f} (simple update strategy)')
            
        elif avg_MAP < self.best_avg_map:
                  
            self.consecutive_drops += 1
            drop = self.best_avg_map - avg_MAP
            self.logger.info(f'Performance drop: -{drop:.4f} ({self.consecutive_drops}/{self.max_drops})')
            
                      
            if self.consecutive_drops >= self.max_drops:
                self.logger.info('Applying enhanced stability measures...')
                
                              
                if self.has_fusion and self.fusion_quality_history and self.fusion_quality_history[-1]['quality'] < 0.6:
                                    
                    if len(self.optimizer.param_groups) == 2:
                        self.optimizer.param_groups[1]['lr'] *= 0.5             
                        self.logger.info('Reduced fusion module learning rate')
                
                          
                if stability_metrics['stability_score'] < 0.7 and self.best_model_state is not None:
                    self.network.load_state_dict(self.best_model_state)
                    self.logger.info('Rolled back to best model state')
                
                self.consecutive_drops = 0
        else:
            self.logger.info('Performance stable (no change)')
        
                
        self.logger.info(
            f'Stability: Variance={stability_metrics["variance"]:.6f}, '
            f'Trend={stability_metrics["trend"]}, Score={stability_metrics["stability_score"]:.3f}'
        )

        self.logger.info('Best performance so far:')
        self.logger.info('MAP of Image to Text: %.3f, MAP of Text to Image: %.3f (Epoch %d)' % 
                        (self.best_map_i2t, self.best_map_t2i, self.best_epoch + 1))
        
                         
        target_reached = False
        if settings.DATASET == "ODIR" and hasattr(settings, 'TARGET_I2T_MAP'):
            target_reached = MAP_I2T >= settings.TARGET_I2T_MAP
        elif settings.DATASET == "Open-I" and hasattr(settings, 'TARGET_T2I_MAP'):
            target_reached = MAP_T2I >= settings.TARGET_T2I_MAP
        else:
                              
            target_reached = avg_MAP >= 0.7
        
                    
        return avg_MAP, target_reached

    def _calculate_stability_metrics(self):
        """Calculate stability metrics based on recent MAP values."""
        if len(self.map_history) < 3:
            return {'variance': 0.0, 'trend': 'neutral', 'stability_score': 1.0}
        
        recent_maps = [entry['avg'] for entry in self.map_history[-self.stability_window:]]
        
              
        variance = np.var(recent_maps) if len(recent_maps) > 1 else 0.0
        
              
        if len(recent_maps) >= 2:
            slope = (recent_maps[-1] - recent_maps[0]) / (len(recent_maps) - 1)
            if slope > 0.001:
                trend = 'improving'
            elif slope < -0.001:
                trend = 'declining'
            else:
                trend = 'stable'
        else:
            trend = 'neutral'
        
               
        stability_score = max(0.0, 1.0 - variance * 1000)
        
        return {
            'variance': variance,
            'trend': trend, 
            'stability_score': stability_score
        }

    def save_checkpoint(self, filename='best_fusion_model.pth'):
        """Save a checkpoint with network and optimizer state."""
        prefix = 'enhanced' if self.has_fusion else 'standard'
        ckp_path = osp.join(settings.MODEL_DIR, f'{prefix}_{settings.DATASET}_{filename}')
        
        if not osp.exists(settings.MODEL_DIR):
            os.makedirs(settings.MODEL_DIR)
        
        checkpoint = {
            'network': self.network.state_dict(),
            'best_model_state': self.best_model_state,
            'optimizer': self.optimizer.state_dict(),
            'best_map_i2t': self.best_map_i2t,
            'best_map_t2i': self.best_map_t2i,
            'best_avg_map': self.best_avg_map,
            'best_epoch': self.best_epoch,
            'map_history': self.map_history,
            'fusion_quality_history': self.fusion_quality_history,
            'current_stage': self.current_stage,
            'has_fusion': self.has_fusion,
            'config': {
                'CODE_LEN': settings.CODE_LEN,
                'NUM_CLASSES': settings.NUM_CLASSES,
                'DATASET': settings.DATASET,
                'HAS_FUSION_MODULE': self.has_fusion,
                'TOTAL_EPOCHS': 200,
                'EVAL_INTERVAL': 10
            }
        }
        
        torch.save(checkpoint, ckp_path)
        self.logger.info(f'Enhanced checkpoint saved: {ckp_path}')

    def train(self):
        """
        Stabilized training loop.

        Fixes:
        1. Corrected return value unpacking.
        2. Train for 200 epochs.
        3. Evaluate every 10 epochs.
        4. Simplified BEST update strategy.
        """
        network_type = "with Fusion Module" if self.has_fusion else "Standard"
        self.logger.info(f'Starting fixed training {network_type} for {settings.DATASET}.')
        self.logger.info('Fixes: Return value unpacking + Simple BEST update + Every 10 epochs eval + 200 total epochs')
        self.logger.info('Network: Enhanced MedicalHashNet')
        
                      
        total_epochs = 200
        target_reached = False
        
        for epoch in range(total_epochs):
                       
            epoch_losses = self.train_epoch(epoch)
            
                    
            stage_progress = f"Stage {self.current_stage+1}/4"
            self.logger.info(f'Epoch [{epoch+1}/{total_epochs}] - {stage_progress}:')
            self.logger.info(f'  Total loss: {epoch_losses["total"]:.6f}')
            self.logger.info(f'  Contrastive: {epoch_losses["contrastive"]:.6f}')
            self.logger.info(f'  Consistency: {epoch_losses["consistency"]:.6f}')
            self.logger.info(f'  Quantization: {epoch_losses["quantization"]:.6f}')
            self.logger.info(f'  Fusion: {epoch_losses["fusion"]:.6f}')
            
                    
            if 'fusion_quality' in epoch_losses:
                self.logger.info(f'  Fusion quality: {epoch_losses["fusion_quality"]:.4f}')
            
                   
            if len(self.optimizer.param_groups) == 2:
                base_lr = self.optimizer.param_groups[0]['lr']
                fusion_lr = self.optimizer.param_groups[1]['lr']
                self.logger.info(f'  Learning rate - Base: {base_lr:.6f}, Fusion: {fusion_lr:.6f}')
            else:
                lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(f'  Learning rate: {lr:.6f}')
            
                           
            should_evaluate = (epoch + 1) % 10 == 0
            
            if should_evaluate:
                                
                current_map, target_reached = self.evaluate_with_simple_best_update(epoch)
                
                      
                if target_reached and epoch > 80:                     
                    stability_metrics = self._calculate_stability_metrics()
                    fusion_stable = (not self.has_fusion or 
                                   (self.fusion_quality_history and 
                                    self.fusion_quality_history[-1]['quality'] > 0.7))
                    
                    if stability_metrics['stability_score'] > 0.8 and fusion_stable:
                        self.logger.info('Target achieved with excellent stability. Training completed early.')
                        break
            
                             
            if (epoch + 1) % 30 == 0:
                self.save_checkpoint(f'epoch_{epoch+1}.pth')
        
              
        self.save_checkpoint('final_model.pth')
        
                                  
        self.logger.info(f'Fixed training {network_type} completed.')
        self.logger.info('Final results:')
                            
        self.logger.info('Final Best MAP of Image to Text: %.3f, MAP of Text to Image: %.3f (Epoch %d)' % 
                        (self.best_map_i2t, self.best_map_t2i, self.best_epoch + 1))
        
                    
        if self.has_fusion and self.fusion_quality_history:
            qualities = [entry['quality'] for entry in self.fusion_quality_history]
            avg_quality = np.mean(qualities)
            max_quality = max(qualities)
            quality_improvement = qualities[-1] - qualities[0] if len(qualities) > 1 else 0
            
            self.logger.info('Fusion module analysis:')
            self.logger.info(f'  Average fusion quality: {avg_quality:.4f}')
            self.logger.info(f'  Best fusion quality: {max_quality:.4f}')
            self.logger.info(f'  Quality improvement: {quality_improvement:+.4f}')
        
                 
        if len(self.map_history) > 5:
            map_values = [entry['avg'] for entry in self.map_history]
            final_stability = self._calculate_stability_metrics()
            improvements = sum(1 for i in range(1, len(map_values)) 
                             if map_values[i] >= map_values[i-1])                        
            stability_rate = improvements / (len(map_values) - 1) * 100
            max_fluctuation = max(map_values) - min(map_values)
            
            self.logger.info('Fixed training stability report:')
            self.logger.info(f'  Stability rate: {stability_rate:.1f}% non-decreasing epochs')
            self.logger.info(f'  Final stability score: {final_stability["stability_score"]:.3f}/1.0')
            self.logger.info(f'  Max fluctuation: +/-{max_fluctuation:.4f}')
            self.logger.info(f'  Final variance: {final_stability["variance"]:.6f}')
            self.logger.info('  BEST update strategy: Simple (AVG > previous_best)')
            self.logger.info('  Evaluation frequency: Every 10 epochs')
            self.logger.info('  Return value fix: evaluate_with_simple_best_update now returns (avg_map, target_reached)')


def main():
    """Program entry point."""
    trainer = EnhancedMedicalHashTrainer()
    
    if settings.EVAL:
               
        prefix = 'enhanced' if trainer.has_fusion else 'standard'
        checkpoint_path = osp.join(settings.MODEL_DIR, f'{prefix}_{settings.DATASET}_best_fusion_model.pth')
        if osp.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path)
            trainer.network.load_state_dict(checkpoint['network'])
            trainer.best_map_i2t = checkpoint['best_map_i2t']
            trainer.best_map_t2i = checkpoint['best_map_t2i']
            trainer.best_avg_map = checkpoint['best_avg_map']
            trainer.logger.info(f'Loaded model: Best MAP={trainer.best_avg_map:.4f}')
            
                
            avg_map, target_reached = trainer.evaluate_with_simple_best_update(0)
        else:
            trainer.logger.error(f'No checkpoint found: {checkpoint_path}')
    else:
              
        trainer.train()


if __name__ == '__main__':
    main()