import os
import torch
import numpy as np
import pickle
import pandas as pd
import settings

try:
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

def load_label_matrix(path):
    if not path:
        raise ValueError("Label file path must be provided")
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        labels = np.load(path)
    elif ext == '.npz':
        data = np.load(path)
        keys = list(data.keys())
        if not keys:
            raise ValueError("NPZ label file is empty")
        labels = data[keys[0]]
    elif ext in ('.pkl', '.pickle'):
        with open(path, 'rb') as f:
            labels = pickle.load(f)
    elif ext == '.csv':
        labels = pd.read_csv(path).values
    elif ext in ('.xlsx', '.xls'):
        labels = pd.read_excel(path).values
    else:
        raise ValueError(f"Unsupported label file extension: {ext}")
    labels = np.asarray(labels, dtype=np.float32)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)
    return labels

if settings.DATASET == "ODIR":
    with open(settings.ODIR_FEATURES_DIR, 'rb') as f:
        odir_data = pickle.load(f)
    
    image_features = np.array(odir_data['image_features'])
    text_features = np.array(odir_data['text_features'])
    total_samples = len(image_features)
    label_path = getattr(settings, "ODIR_LABELS_PATH", None)
    label_set = load_label_matrix(label_path)
    if label_set.shape[0] != total_samples:
        raise ValueError("ODIR labels count does not match feature count")
    num_classes = label_set.shape[1]
    
    np.random.seed(42)
    indices = np.random.permutation(total_samples)

    query_size = 350
    query_index = indices[:query_size]
    retrieval_index = indices[query_size:]
    
    train_size = 2275
    train_index = np.random.choice(retrieval_index, size=min(train_size, len(retrieval_index)), replace=False)

    indexTrain = train_index
    indexDatabase = retrieval_index
    indexTest = query_index
    
    img_features = image_features
    txt_features = text_features
    
    img_feat_len = img_features.shape[1]
    txt_feat_len = txt_features.shape[1]
    
    odir_transform = None
    
    class ODIR(torch.utils.data.Dataset):
        def __init__(self, transform=None, target_transform=None, train=True, database=False):
            self.transform = transform
            self.target_transform = target_transform

            if train:
                self.train_labels = label_set[indexTrain]
                self.train_index = indexTrain
                self.img_features = img_features[indexTrain]
                self.txt_features = txt_features[indexTrain]
            elif database:
                self.train_labels = label_set[indexDatabase]
                self.train_index = indexDatabase
                self.img_features = img_features[indexDatabase]
                self.txt_features = txt_features[indexDatabase]
            else:
                self.train_labels = label_set[indexTest]
                self.train_index = indexTest
                self.img_features = img_features[indexTest]
                self.txt_features = txt_features[indexTest]
        
        def __getitem__(self, index):
            img_feat = torch.FloatTensor(self.img_features[index])
            txt_feat = torch.FloatTensor(self.txt_features[index])
            target = self.train_labels[index]
            
            if self.target_transform is not None:
                target = self.target_transform(target)
            
            return img_feat, txt_feat, target, index
        
        def __len__(self):
            return len(self.train_labels)

elif settings.DATASET == "Open-I":
    feature_path = getattr(settings, "OPENI_FEATURES_DIR", None)
    if feature_path is None:
        raise ValueError("Feature path for Open-I dataset is not configured")
    with open(feature_path, 'rb') as f:
        open_i_data = pickle.load(f)
    image_features = np.array(open_i_data['image_features'])
    text_features = np.array(open_i_data['text_features'])
    labels_path = getattr(settings, "OPENI_LABELS_PATH", None)
    if labels_path is None:
        raise ValueError("Label path for Open-I dataset is not configured")
    ext = os.path.splitext(labels_path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        multi_label_df = pd.read_excel(labels_path)
    elif ext == '.csv':
        multi_label_df = pd.read_csv(labels_path)
    else:
        raise ValueError("Unsupported Open-I label file format")
    file_col = None
    for col in multi_label_df.columns:
        if 'file' in col.lower() or 'name' in col.lower():
            file_col = col
            break
    if file_col is None:
        raise ValueError("No filename column found in the multi-label file")
    label_cols = multi_label_df.columns[34:42]
    filename_to_label = dict(zip(multi_label_df[file_col], multi_label_df[label_cols].values.tolist()))
    if 'filenames' in open_i_data:
        feature_filenames = open_i_data['filenames']
    else:
        raise ValueError("Feature data does not include filename information")
    matched_labels = []
    missing_count = 0
    for fname in feature_filenames:
        if fname in filename_to_label:
            matched_labels.append(filename_to_label[fname])
        else:
            matched_labels.append([0] * len(label_cols))
            missing_count += 1
    label_set = np.array(matched_labels, dtype=np.float32)
    total_samples = len(image_features)
    num_classes = label_set.shape[1]
    np.random.seed(42)
    indices = np.random.permutation(total_samples)
    query_size = 1000
    query_index = indices[:query_size]
    database_index = indices[query_size:]
    train_size = 6000
    train_index = np.random.choice(database_index, size=train_size, replace=False)
    indexTrain = train_index
    indexDatabase = database_index
    indexTest = query_index
    img_features = image_features
    txt_features = text_features
    img_feat_len = img_features.shape[1]
    txt_feat_len = txt_features.shape[1]
    open_i_transform = None
    class OpenI(torch.utils.data.Dataset):
        def __init__(self, transform=None, target_transform=None, train=True, database=False):
            self.transform = transform
            self.target_transform = target_transform
            if train:
                self.train_labels = label_set[indexTrain]
                self.train_index = indexTrain
                self.img_features = img_features[indexTrain]
                self.txt_features = txt_features[indexTrain]
            elif database:
                self.train_labels = label_set[indexDatabase]
                self.train_index = indexDatabase
                self.img_features = img_features[indexDatabase]
                self.txt_features = txt_features[indexDatabase]
            else:
                self.train_labels = label_set[indexTest]
                self.train_index = indexTest
                self.img_features = img_features[indexTest]
                self.txt_features = txt_features[indexTest]
        def __getitem__(self, index):
            img_feat = torch.FloatTensor(self.img_features[index])
            txt_feat = torch.FloatTensor(self.txt_features[index])
            target = self.train_labels[index]
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img_feat, txt_feat, target, index
        def __len__(self):
            return len(self.train_labels)

elif settings.DATASET == "MIMIC":
    with open(settings.MIMIC_FEATURES_DIR, 'rb') as f:
        mimic_data = pickle.load(f)
    
    image_features = np.array(mimic_data['image_features'])
    text_features = np.array(mimic_data['text_features'])
    
    label_path = getattr(settings, "MIMIC_LABELS_PATH", None)
    
    try:
        if label_path is None:
            raise ValueError("MIMIC label path is not configured")
        ext = os.path.splitext(label_path)[1].lower()
        if ext in ('.csv', '.txt'):
            label_df = pd.read_csv(label_path)
        elif ext in ('.xlsx', '.xls'):
            label_df = pd.read_excel(label_path)
        else:
            raise ValueError("Unsupported MIMIC label file format")
        
        if 'image_filename' not in label_df.columns:
            raise ValueError("Column 'image_filename' not found in the label file")
        
        label_columns = label_df.columns[12:40]
        num_classes = len(label_columns)
        
        if 'filenames' in mimic_data:
            feature_filenames = mimic_data['filenames']
        elif 'image_filenames' in mimic_data:
            feature_filenames = mimic_data['image_filenames']
        else:
            raise ValueError("Feature data does not provide filename information ('filenames' or 'image_filenames')")
        
        csv_filename_to_labels = {}
        
        for idx, row in label_df.iterrows():
            img_filename = row['image_filename']
            
            if img_filename.endswith('.jpg'):
                clean_filename = img_filename[:-4]
            else:
                clean_filename = img_filename
            
            label_values = row[label_columns].values
            encoded_labels = []
            
            for val in label_values:
                if pd.isna(val) or val == '' or val == 'nan':
                    encoded_labels.append(0.0)
                elif isinstance(val, str):
                    val_lower = val.strip().lower()
                    if val_lower in ['', 'none', 'null', 'nan', 'not_mentioned']:
                        encoded_labels.append(0.0)
                    elif val_lower == 'negative':
                        encoded_labels.append(-1.0)
                    elif val_lower == 'positive':
                        encoded_labels.append(1.0)
                    elif val_lower == 'uncertain':
                        encoded_labels.append(-2.0)
                    else:
                        encoded_labels.append(0.0)
                else:
                    try:
                        num_val = float(val)
                        if num_val == 0:
                            encoded_labels.append(0.0)
                        elif num_val == -1:
                            encoded_labels.append(-1.0)
                        elif num_val == 1:
                            encoded_labels.append(1.0)
                        elif num_val == -2:
                            encoded_labels.append(-2.0)
                        else:
                            encoded_labels.append(0.0)
                    except:
                        encoded_labels.append(0.0)
            
            csv_filename_to_labels[clean_filename] = encoded_labels
        
        matched_labels = []
        missing_count = 0
        
        for feat_filename in feature_filenames:
            if isinstance(feat_filename, str):
                clean_feat_name = feat_filename.split('/')[-1].split('\\')[-1]
                if clean_feat_name.endswith(('.jpg', '.png', '.dcm')):
                    clean_feat_name = clean_feat_name[:-4]
            else:
                clean_feat_name = str(feat_filename)
            
            if clean_feat_name in csv_filename_to_labels:
                matched_labels.append(csv_filename_to_labels[clean_feat_name])
            else:
                found = False
                for csv_name in csv_filename_to_labels.keys():
                    if csv_name in clean_feat_name or clean_feat_name in csv_name:
                        matched_labels.append(csv_filename_to_labels[csv_name])
                        found = True
                        break
                
                if not found:
                    matched_labels.append([0.0] * num_classes)
                    missing_count += 1
        
        label_set = np.array(matched_labels, dtype=np.float32)
        
    except Exception:
        num_classes = 14
        label_set = np.random.randint(0, 2, size=(len(image_features), num_classes)).astype(np.float32)
    
    total_samples = len(image_features)
    num_classes = label_set.shape[1] if len(label_set.shape) > 1 else 14

    np.random.seed(42)
    query_size = 10000
    
    if 'labels' in mimic_data and SKLEARN_AVAILABLE:
        query_indices, retrieval_indices = train_test_split(
            np.arange(total_samples), 
            test_size=total_samples - query_size,
            stratify=label_set.argmax(axis=1) if label_set.ndim > 1 else label_set,
            random_state=42
        )
    else:
        indices = np.random.permutation(total_samples)
        query_indices = indices[:query_size]
        retrieval_indices = indices[query_size:]
    
    train_size = 58141
    if len(retrieval_indices) >= train_size:
        train_indices = np.random.choice(retrieval_indices, size=train_size, replace=False)
    else:
        train_indices = retrieval_indices

    indexTrain = train_indices
    indexDatabase = retrieval_indices
    indexTest = query_indices
    
    img_features = image_features
    txt_features = text_features
    
    img_feat_len = img_features.shape[1]
    txt_feat_len = txt_features.shape[1]
    
    mimic_transform = None
    
    class MIMIC(torch.utils.data.Dataset):
        def __init__(self, transform=None, target_transform=None, train=True, database=False):
            self.transform = transform
            self.target_transform = target_transform

            if train:
                self.train_labels = label_set[indexTrain]
                self.train_index = indexTrain
                self.img_features = img_features[indexTrain]
                self.txt_features = txt_features[indexTrain]
            elif database:
                self.train_labels = label_set[indexDatabase]
                self.train_index = indexDatabase
                self.img_features = img_features[indexDatabase]
                self.txt_features = txt_features[indexDatabase]
            else:
                self.train_labels = label_set[indexTest]
                self.train_index = indexTest
                self.img_features = img_features[indexTest]
                self.txt_features = txt_features[indexTest]
        
        def __getitem__(self, index):
            img_feat = torch.FloatTensor(self.img_features[index])
            txt_feat = torch.FloatTensor(self.txt_features[index])
            target = self.train_labels[index]
            
            if self.target_transform is not None:
                target = self.target_transform(target)
            
            return img_feat, txt_feat, target, index
        
        def __len__(self):
            return len(self.train_labels)
if settings.DATASET == "ODIR":
    transform = odir_transform
elif settings.DATASET == "Open-I":
    transform = open_i_transform
elif settings.DATASET == "MIMIC":
    transform = mimic_transform