"""Metric utilities for medical cross-modal hashing experiments."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.autograd import Function, Variable
from torchvision import transforms



def compress(train_loader, test_loader, model_I, model_T, train_dataset, test_dataset):
    """Legacy compression helper kept for compatibility."""
    re_BI = list([])
    re_BT = list([])
    re_L = list([])
    for _, (data_I, data_T, _, _) in enumerate(train_loader):
        var_data_I = Variable(data_I.cuda())
        _,_,code_I = model_I(var_data_I)
        code_I = torch.sign(code_I)
        re_BI.extend(code_I.cpu().data.numpy())
        
        var_data_T = Variable(torch.FloatTensor(data_T.numpy()).cuda())
        _,_,code_T = model_T(var_data_T)
        code_T = torch.sign(code_T)
        re_BT.extend(code_T.cpu().data.numpy())

    qu_BI = list([])
    qu_BT = list([])
    qu_L = list([])
    for _, (data_I, data_T, _, _) in enumerate(test_loader):
        var_data_I = Variable(data_I.cuda())
        _,_,code_I = model_I(var_data_I)
        code_I = torch.sign(code_I)
        qu_BI.extend(code_I.cpu().data.numpy())
        
        var_data_T = Variable(torch.FloatTensor(data_T.numpy()).cuda())
        _,_,code_T = model_T(var_data_T)
        code_T = torch.sign(code_T)
        qu_BT.extend(code_T.cpu().data.numpy())

    re_BI = np.array(re_BI)
    re_BT = np.array(re_BT)
    re_L = train_dataset.train_labels

    qu_BI = np.array(qu_BI)
    qu_BT = np.array(qu_BT)
    qu_L = test_dataset.train_labels
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L


def compress_medical_enhanced(train_loader, test_loader, model_I, model_T, train_dataset, test_dataset):
    """Enhanced medical compression routine with fusion-aware support."""

    def extract_hash_codes_enhanced(data_loader, network, mode='database'):
        """Extract hash codes with fusion-aware logic."""
        hash_codes_I = []
        hash_codes_T = []
        labels_list = []
        fusion_qualities = []
        
        network.eval()
        with torch.no_grad():
            for batch_idx, (data_I, data_T, target, _) in enumerate(data_loader):
                var_data_I = Variable(data_I.cuda())
                var_data_T = Variable(data_T.cuda())
                
                                    
                if hasattr(network, 'fusion_module'):
                                        
                    results = network.forward(var_data_I, var_data_T)
                    
                    if 'img_hash' in results and 'txt_hash' in results:
                        hash_I = results['img_hash']
                        hash_T = results['txt_hash']
                        
                                  
                        if 'fused_img_feat' in results and 'fused_txt_feat' in results:
                            fused_img = results['fused_img_feat']
                            fused_txt = results['fused_txt_feat']
                            
                                    
                            fusion_sim = F.cosine_similarity(
                                F.normalize(fused_img, dim=1),
                                F.normalize(fused_txt, dim=1),
                                dim=1
                            ).mean().item()
                            fusion_qualities.append(fusion_sim)
                    else:
                                 
                        _, _, hash_I = network.forward_image(var_data_I)
                        _, _, hash_T = network.forward_text(var_data_T)
                        
                elif hasattr(network, 'forward_image') and hasattr(network, 'forward_text'):
                             
                    _, _, hash_I = network.forward_image(var_data_I)
                    _, _, hash_T = network.forward_text(var_data_T)
                    
                elif hasattr(network, 'core_network'):
                             
                    _, _, hash_I = network(var_data_I)
                    _, _, hash_T = network(var_data_T)
                    
                else:
                              
                    _, _, hash_I = network(var_data_I)
                    _, _, hash_T = network(var_data_T)
                
                                      
                hash_I_binary = torch.sign(hash_I + 1e-8)              
                hash_T_binary = torch.sign(hash_T + 1e-8)
                
                hash_codes_I.extend(hash_I_binary.cpu().data.numpy())
                hash_codes_T.extend(hash_T_binary.cpu().data.numpy())
                labels_list.extend(target.numpy())
        
                    
        hash_codes_I = np.array(hash_codes_I)
        hash_codes_T = np.array(hash_codes_T)
        labels_array = np.array(labels_list)
        
                
        if fusion_qualities:
            avg_fusion_quality = np.mean(fusion_qualities)
            print(f"Average fusion quality ({mode}): {avg_fusion_quality:.4f}")
        
                   
        img_balance = np.mean(np.abs(np.mean(hash_codes_I, axis=0)))
        txt_balance = np.mean(np.abs(np.mean(hash_codes_T, axis=0)))
        print(f"Hash balance ({mode}) - image: {img_balance:.4f}, text: {txt_balance:.4f}")
        
        return hash_codes_I, hash_codes_T, labels_array
    
                   
    print("Extracting database hash codes with fusion analysis...")
    re_BI, re_BT, re_L = extract_hash_codes_enhanced(train_loader, model_I, 'database')
    
                  
    print("Extracting query hash codes with fusion analysis...")
    qu_BI, qu_BT, qu_L = extract_hash_codes_enhanced(test_loader, model_I, 'query')
    
               
    print("Data consistency check:")
    print(f"  Database: Images={re_BI.shape}, Texts={re_BT.shape}, Labels={re_L.shape}")
    print(f"  Query: Images={qu_BI.shape}, Texts={qu_BT.shape}, Labels={qu_L.shape}")
    
               
    print("Hash code statistics:")
    print(f"  Database - image bits: {np.mean(re_BI == 1):.3f} positive, text bits: {np.mean(re_BT == 1):.3f} positive")
    print(f"  Query - image bits: {np.mean(qu_BI == 1):.3f} positive, text bits: {np.mean(qu_BT == 1):.3f} positive")
    
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L


def compress_medical(train_loader, test_loader, model_I, model_T, train_dataset, test_dataset):
    """Select the best medical compression routine based on model capabilities."""

    if hasattr(model_I, 'fusion_module') or hasattr(model_T, 'fusion_module'):
        print("Detected EnhancedMedicalHashNet - using fusion-aware extraction")
        return compress_medical_enhanced(train_loader, test_loader, model_I, model_T, train_dataset, test_dataset)
    else:
        print("Using standard medical hash extraction")
        return compress_medical_standard(train_loader, test_loader, model_I, model_T, train_dataset, test_dataset)


def compress_medical_standard(train_loader, test_loader, model_I, model_T, train_dataset, test_dataset):
    """Standard medical compression routine compatible with legacy models."""
    re_BI = list([])
    re_BT = list([])
    re_L = list([])
    
             
    for _, (data_I, data_T, target, _) in enumerate(train_loader):
        var_data_I = Variable(data_I.cuda())
        var_data_T = Variable(data_T.cuda())
        
                            
        if hasattr(model_I, 'forward_image') and hasattr(model_T, 'forward_text'):
                   
            _, _, code_I = model_I.forward_image(var_data_I)
            _, _, code_T = model_T.forward_text(var_data_T)
        elif hasattr(model_I, 'core_network'):
                   
            _, _, code_I = model_I(var_data_I)
            _, _, code_T = model_T(var_data_T)
        else:
                    
            _, _, code_I = model_I(var_data_I)
            _, _, code_T = model_T(var_data_T)
        
        code_I = torch.sign(code_I)
        code_T = torch.sign(code_T)
        
        re_BI.extend(code_I.cpu().data.numpy())
        re_BT.extend(code_T.cpu().data.numpy())
        re_L.extend(target.numpy())

            
    qu_BI = list([])
    qu_BT = list([])
    qu_L = list([])
    
    for _, (data_I, data_T, target, _) in enumerate(test_loader):
        var_data_I = Variable(data_I.cuda())
        var_data_T = Variable(data_T.cuda())
        
                            
        if hasattr(model_I, 'forward_image') and hasattr(model_T, 'forward_text'):
                   
            _, _, code_I = model_I.forward_image(var_data_I)
            _, _, code_T = model_T.forward_text(var_data_T)
        elif hasattr(model_I, 'core_network'):
                   
            _, _, code_I = model_I(var_data_I)
            _, _, code_T = model_T(var_data_T)
        else:
                    
            _, _, code_I = model_I(var_data_I)
            _, _, code_T = model_T(var_data_T)
        
        code_I = torch.sign(code_I)
        code_T = torch.sign(code_T)
        
        qu_BI.extend(code_I.cpu().data.numpy())
        qu_BT.extend(code_T.cpu().data.numpy())
        qu_L.extend(target.numpy())

    re_BI = np.array(re_BI)
    re_BT = np.array(re_BT)
    re_L = np.array(re_L)

    qu_BI = np.array(qu_BI)
    qu_BT = np.array(qu_BT)
    qu_L = np.array(qu_L)
    
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L


def calculate_hamming(B1, B2):
    """Compute the Hamming distance between one vector and a matrix."""
    leng = B2.shape[1]                          
    distH = 0.5 * (leng - np.dot(B1, B2.transpose()))
    return distH


def calculate_map(qu_B, re_B, qu_L, re_L):
    """Compute mean average precision (MAP) for cross-modal retrieval."""
    num_query = qu_L.shape[0]
    map = 0
    for iter in range(num_query):
        gnd = (np.dot(qu_L[iter, :], re_L.transpose()) > 0).astype(np.float32)
        tsum = np.sum(gnd)
        if tsum == 0:
            continue
        hamm = calculate_hamming(qu_B[iter, :], re_B)
        ind = np.argsort(hamm)
        gnd = gnd[ind]

        count = np.linspace(1, int(tsum), int(tsum))                                   
        tindex = np.asarray(np.where(gnd == 1)) + 1.0
        map_ = np.mean(count / (tindex))
        map = map + map_
    map = map / num_query
    return map


def calculate_top_map(qu_B, re_B, qu_L, re_L, topk):
    """Compute top-k MAP for cross-modal retrieval."""
    num_query = qu_L.shape[0]
    topkmap = 0
    for iter in range(num_query):
        gnd = (np.dot(qu_L[iter, :], re_L.transpose()) > 0).astype(np.float32)
        hamm = calculate_hamming(qu_B[iter, :], re_B)
        ind = np.argsort(hamm)
        gnd = gnd[ind]

        tgnd = gnd[0:topk]
        tsum = np.sum(tgnd)
        if tsum == 0:
            continue
        count = np.linspace(1, int(tsum), int(tsum))                       
        tindex = np.asarray(np.where(tgnd == 1)) + 1.0
        topkmap_ = np.mean(count / (tindex))
        topkmap = topkmap + topkmap_
    topkmap = topkmap / num_query
    return topkmap


def calculate_enhanced_metrics(qu_B, re_B, qu_L, re_L, topk=50):
    """Compute extended evaluation metrics for medical retrieval."""

    print("Calculating enhanced metrics...")
    
                
    map_standard = calculate_top_map(qu_B, re_B, qu_L, re_L, topk)
    
                   
    topk_values = [10, 20, 50, 100]
    map_results = {}
    
    for k in topk_values:
        if k <= re_B.shape[0]:               
            map_k = calculate_top_map(qu_B, re_B, qu_L, re_L, k)
            map_results[f'MAP@{k}'] = map_k
    
                
    def analyze_hash_quality(hash_codes, name):
        """Analyze hash code quality statistics."""
              
        bit_balance = np.abs(np.mean(hash_codes, axis=0))
        avg_balance = np.mean(bit_balance)
        
             
        bit_variance = np.var(hash_codes, axis=0)
        avg_variance = np.mean(bit_variance)
        
                
        num_samples = min(1000, hash_codes.shape[0])               
        sample_indices = np.random.choice(hash_codes.shape[0], num_samples, replace=False)
        sample_codes = hash_codes[sample_indices]
        
        hamming_distances = []
        for i in range(min(100, num_samples)):                  
            hamm_dist = calculate_hamming(sample_codes[i], sample_codes)
            hamming_distances.extend(hamm_dist)
        
        avg_hamming = np.mean(hamming_distances) if hamming_distances else 0
        
        print(f"  {name} hash quality:")
        print(f"    Bit Balance: {avg_balance:.4f} (closer to 0 is better)")
        print(f"    Bit Variance: {avg_variance:.4f}")
        print(f"    Avg Hamming Distance: {avg_hamming:.2f}")
        
        return {
            'bit_balance': avg_balance,
            'bit_variance': avg_variance,
            'avg_hamming': avg_hamming
        }
    
                   
    query_quality = analyze_hash_quality(qu_B, "Query")
    database_quality = analyze_hash_quality(re_B, "Database")
    
             
    print("Performance summary:")
    for metric, value in map_results.items():
        print(f"  {metric}: {value:.4f}")
    
            
    enhanced_results = {
        'standard_map': map_standard,
        'topk_maps': map_results,
        'query_hash_quality': query_quality,
        'database_hash_quality': database_quality
    }
    
    return map_standard, enhanced_results


def evaluate_fusion_effectiveness(model, test_loader, num_samples=500):
    """Evaluate fusion quality by comparing original and fused features."""
    if not hasattr(model, 'fusion_module'):
        print("Model does not have a fusion module; skipping fusion evaluation")
        return None

    print("Evaluating fusion module effectiveness...")
    
    model.eval()
    fusion_metrics = {
        'cross_modal_similarity': [],
        'feature_diversity': [],
        'information_preservation': []
    }
    
    sample_count = 0
    with torch.no_grad():
        for batch_idx, (data_I, data_T, target, _) in enumerate(test_loader):
            if sample_count >= num_samples:
                break
                
            var_data_I = Variable(data_I.cuda())
            var_data_T = Variable(data_T.cuda())
            
                    
            results = model.forward(var_data_I, var_data_T)
            
            if 'img_feat' in results and 'txt_feat' in results and\
               'fused_img_feat' in results and 'fused_txt_feat' in results:
                
                      
                orig_img = results['img_feat']
                orig_txt = results['txt_feat']
                
                      
                fused_img = results['fused_img_feat']
                fused_txt = results['fused_txt_feat']
                
                                              
                cross_sim = F.cosine_similarity(
                    F.normalize(fused_img, dim=1),
                    F.normalize(fused_txt, dim=1),
                    dim=1
                ).mean().item()
                fusion_metrics['cross_modal_similarity'].append(cross_sim)
                
                                  
                img_diversity = torch.std(fused_img, dim=0).mean().item()
                txt_diversity = torch.std(fused_txt, dim=0).mean().item()
                avg_diversity = (img_diversity + txt_diversity) / 2
                fusion_metrics['feature_diversity'].append(avg_diversity)
                
                                      
                img_preservation = F.cosine_similarity(
                    F.normalize(orig_img, dim=1),
                    F.normalize(fused_img, dim=1),
                    dim=1
                ).mean().item()
                txt_preservation = F.cosine_similarity(
                    F.normalize(orig_txt, dim=1),
                    F.normalize(fused_txt, dim=1),
                    dim=1
                ).mean().item()
                avg_preservation = (img_preservation + txt_preservation) / 2
                fusion_metrics['information_preservation'].append(avg_preservation)
                
                sample_count += data_I.size(0)
    
            
    if fusion_metrics['cross_modal_similarity']:
        avg_metrics = {
            'cross_modal_similarity': np.mean(fusion_metrics['cross_modal_similarity']),
            'feature_diversity': np.mean(fusion_metrics['feature_diversity']),
            'information_preservation': np.mean(fusion_metrics['information_preservation'])
        }
        
        print("Fusion module effectiveness:")
        print(f"  Cross-Modal Similarity: {avg_metrics['cross_modal_similarity']:.4f} (higher is better)")
        print(f"  Feature Diversity: {avg_metrics['feature_diversity']:.4f}")
        print(f"  Information Preservation: {avg_metrics['information_preservation']:.4f} (higher is better)")
        
              
        fusion_score = (
            0.4 * avg_metrics['cross_modal_similarity'] +
            0.3 * min(avg_metrics['feature_diversity'], 1.0) +
            0.3 * avg_metrics['information_preservation']
        )
        
        print(f"  Overall fusion score: {fusion_score:.4f}/1.0")
        
        return avg_metrics
    
    return None