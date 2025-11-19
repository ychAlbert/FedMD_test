import pickle
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import scipy.io as sio

# 引入 PyTorch 的 datasets 替代 TensorFlow/Keras
import torch
from torchvision import datasets
# 在 data_utils.py 文件末尾添加

def add_backdoor_trigger(X, trigger_size=4):
    """
    在图像右下角添加白色方块触发器
    X: numpy array, shape (N, H, W, C) or (N, H, W)
    """
    X_new = X.copy()
    # 假设数据已经在 0-1 之间（因为 load_CIFAR_data 做了标准化）
    # 如果是 (N, H, W, C)
    if X_new.ndim == 4:
        X_new[:, -trigger_size:, -trigger_size:, :] = 1.0
    # 如果是 (N, H, W)
    elif X_new.ndim == 3:
        X_new[:, -trigger_size:, -trigger_size:] = 1.0
    return X_new
def load_MNIST_data(standarized = False, verbose = False, data_root='./data'):
    # 使用 torchvision 下载并加载 MNIST
    # train=True 加载训练集，train=False 加载测试集
    train_set = datasets.MNIST(root=data_root, train=True, download=True)
    test_set = datasets.MNIST(root=data_root, train=False, download=True)
    
    # 提取数据并转换为 numpy
    # PyTorch MNIST data 已经是 (N, 28, 28) 的 uint8 tensor，直接转 numpy
    X_train = train_set.data.numpy()
    y_train = train_set.targets.numpy()
    
    X_test = test_set.data.numpy()
    y_test = test_set.targets.numpy()
    
    if standarized: 
        # 注意：这里转换为 float 进行计算
        X_train = X_train.astype(np.float32) / 255.0
        X_test = X_test.astype(np.float32) / 255.0
        mean_image = np.mean(X_train, axis=0)
        X_train -= mean_image
        X_test -= mean_image
    
    if verbose == True: 
        print("MNIST dataset ... ")
        print("X_train shape :", X_train.shape)
        print("X_test shape :", X_test.shape)
        print("y_train shape :", y_train.shape)
        print("y_test shape :", y_test.shape)
    
    return X_train, y_train, X_test, y_test


def load_EMNIST_data(file, verbose = False, standarized = False):
    """
    file should be the downloaded EMNIST file in .mat format.
    This function uses scipy and numpy, so it remains largely unchanged
    except for ensuring no TF dependencies.
    """    
    mat = sio.loadmat(file)
    data = mat["dataset"]
    
    writer_ids_train = data['train'][0,0]['writers'][0,0]
    writer_ids_train = np.squeeze(writer_ids_train)
    X_train = data['train'][0,0]['images'][0,0]
    X_train = X_train.reshape((X_train.shape[0], 28, 28), order = "F")
    y_train = data['train'][0,0]['labels'][0,0]
    y_train = np.squeeze(y_train)
    y_train -= 1 #y_train is zero-based
    
    writer_ids_test = data['test'][0,0]['writers'][0,0]
    writer_ids_test = np.squeeze(writer_ids_test)
    X_test = data['test'][0,0]['images'][0,0]
    X_test= X_test.reshape((X_test.shape[0], 28, 28), order = "F")
    y_test = data['test'][0,0]['labels'][0,0]
    y_test = np.squeeze(y_test)
    y_test -= 1 #y_test is zero-based

    if standarized: 
        X_train = X_train.astype(np.float32) / 255.0
        X_test = X_test.astype(np.float32) / 255.0
        mean_image = np.mean(X_train, axis=0)
        X_train -= mean_image
        X_test -= mean_image
    
    if verbose == True: 
        print("EMNIST-letter dataset ... ")
        print("X_train shape :", X_train.shape)
        print("X_test shape :", X_test.shape)
        print("y_train shape :", y_train.shape)
        print("y_test shape :", y_test.shape)
    
    return X_train, y_train, X_test, y_test, writer_ids_train, writer_ids_test


def load_CIFAR_data(data_type="CIFAR10", label_mode="fine",
                    standarized = False, verbose = False, data_root='./data'):    
    
    if data_type == "CIFAR10":
        train_set = datasets.CIFAR10(root=data_root, train=True, download=True)
        test_set = datasets.CIFAR10(root=data_root, train=False, download=True)
    elif data_type == "CIFAR100":
        # Torchvision 的 CIFAR100 默认下载的是 fine labels
        train_set = datasets.CIFAR100(root=data_root, train=True, download=True)
        test_set = datasets.CIFAR100(root=data_root, train=False, download=True)
        
        # 注意: PyTorch 的 CIFAR100 默认只加载 fine labels。
        # 如果必须使用 coarse labels (20个超类)，标准的 torchvision.datasets.CIFAR100 不直接暴露。
        # 原始代码中 Keras 提供了 label_mode 参数。
        # 这里我们默认加载 fine labels。如果确实需要 coarse labels，
        # 需要手动解析 meta 文件或使用自定义 Dataset，通常 fine labels 也是大部分情况所需的。
        if label_mode == "coarse":
            print("Warning: torchvision.datasets.CIFAR100 primarily supports fine labels.")
            print("Loading fine labels instead. If coarse labels are strictly required, custom mapping is needed.")
    else:
        print("Unknown Data type. Stopped!")
        return None
      
    # Torchvision CIFAR .data 属性本身就是 numpy 数组
    # 形状为 (N, 32, 32, 3) - [H, W, C]，这与 Keras 的 load_data 默认输出一致
    X_train = train_set.data
    y_train = np.array(train_set.targets)
    
    X_test = test_set.data
    y_test = np.array(test_set.targets)
    
    y_train = np.squeeze(y_train)
    y_test = np.squeeze(y_test)
    
    # substract mean and normalized to [-1/2,1/2] (or standard normal logic provided)
    if standarized: 
        X_train = X_train.astype(np.float32) / 255.0
        X_test = X_test.astype(np.float32) / 255.0
        mean_image = np.mean(X_train, axis=0)
        X_train -= mean_image
        X_test -= mean_image
        
    if verbose == True: 
        print("X_train shape :", X_train.shape)
        print("X_test shape :", X_test.shape)
        print("y_train shape :", y_train.shape)
        print("y_test shape :", y_test.shape)
    
    return X_train, y_train, X_test, y_test

def load_CIFAR_from_local(local_dir, data_type="CIFAR10", with_coarse_label = False, 
                          standarized = False, verbose = False):
    """
    This function loads from raw pickle files. It does NOT depend on TensorFlow.
    It uses standard Python pickle and Numpy. Kept mostly as is.
    """
    # Ensure directory path ends with separator
    if not local_dir.endswith(os.path.sep):
        local_dir += os.path.sep

    if data_type == "CIFAR10":
        X_train, y_train = [], [] 
        for i in range(1, 6, 1):
            file_name = os.path.join(local_dir + "data_batch_{0}".format(i))
            with open(file_name, 'rb') as fo:
                datadict = pickle.load(fo, encoding='bytes')
            
            X_tmp = datadict[b'data']
            y_tmp = datadict[b'labels']
            # Raw CIFAR is (N, 3, 32, 32). This transposes to (N, 32, 32, 3) which is standard for image processing
            X_tmp = X_tmp.reshape(10000, 3, 32, 32).transpose(0,2,3,1).astype("float")
            y_tmp = np.array(y_tmp)
            
            X_train.append(X_tmp)
            y_train.append(y_tmp)
        
        X_train = np.vstack(X_train)
        y_train = np.hstack(y_train)
        
        file_name = os.path.join(local_dir + "test_batch")
        with open(file_name, 'rb') as fo:
            datadict = pickle.load(fo, encoding='bytes')
            
            X_test = datadict[b'data']
            y_test = datadict[b'labels']
            X_test = X_test.reshape(10000, 3, 32, 32).transpose(0,2,3,1).astype("float")
            y_test = np.array(y_test)
            
            
    elif data_type == "CIFAR100":
        file_name = os.path.abspath(local_dir + "train")
        with open(file_name, 'rb') as fo:
            datadict = pickle.load(fo, encoding='bytes')
            X_train = datadict[b'data']
            if with_coarse_label:
                y_train = datadict[b'coarse_labels']
            else:
                y_train = datadict[b'fine_labels']
            X_train = X_train.reshape(50000, 3, 32, 32).transpose(0,2,3,1).astype("float")
            y_train = np.array(y_train)
        
        file_name = os.path.join(local_dir + "test")
        with open(file_name, 'rb') as fo:
            datadict = pickle.load(fo, encoding='bytes')
            X_test = datadict[b'data']
            if with_coarse_label:
                y_test = datadict[b'coarse_labels']
            else:
                y_test = datadict[b'fine_labels']
            X_test = X_test.reshape(10000, 3, 32, 32).transpose(0,2,3,1).astype("float")
            y_test = np.array(y_test)
        
    else:
        print("Unknown Data type. Stopped!")
        return None   
    
    if standarized: 
        X_train = X_train/255
        X_test = X_test/255
        mean_image = np.mean(X_train, axis=0)
        X_train -= mean_image
        X_test -= mean_image
    
    if verbose == True: 
        print("X_train shape :", X_train.shape)
        print("X_test shape :", X_test.shape)
        print("y_train shape :", y_train.shape)
        print("y_test shape :", y_test.shape)
        
    return X_train, y_train, X_test, y_test


def generate_partial_data(X, y, class_in_use = None, verbose = False):
    if class_in_use is None:
        idx = np.ones_like(y, dtype = bool)
    else:
        idx = [y == i for i in class_in_use]
        idx = np.any(idx, axis = 0)
    X_incomplete, y_incomplete = X[idx], y[idx]
    if verbose == True:
        print("X shape :", X_incomplete.shape)
        print("y shape :", y_incomplete.shape)
    return X_incomplete, y_incomplete


def generate_bal_private_data(X, y, N_parties = 10, classes_in_use = range(11), 
                              N_samples_per_class = 20, data_overlap = False):
    """
    Input: 
    -- N_parties : int, number of collaboraters in this activity;
    -- classes_in_use: array or generator, the classes of EMNIST-letters dataset 
    (0 <= y <= 25) to be used as private data; 
    -- N_sample_per_class: int, the number of private data points of each class for each party
    """
    priv_data = [None] * N_parties
    combined_idx = np.array([], dtype = np.int16)
    for cls in classes_in_use:
        idx = np.where(y == cls)[0]
        # Check if we have enough samples
        if len(idx) > 0:
            idx = np.random.choice(idx, N_samples_per_class * N_parties, 
                                   replace = data_overlap)
            combined_idx = np.r_[combined_idx, idx]
            for i in range(N_parties):           
                idx_tmp = idx[i * N_samples_per_class : (i + 1)*N_samples_per_class]
                if priv_data[i] is None:
                    tmp = {}
                    tmp["X"] = X[idx_tmp]
                    tmp["y"] = y[idx_tmp]
                    tmp["idx"] = idx_tmp
                    priv_data[i] = tmp
                else:
                    priv_data[i]['idx'] = np.r_[priv_data[i]["idx"], idx_tmp]
                    priv_data[i]["X"] = np.vstack([priv_data[i]["X"], X[idx_tmp]])
                    priv_data[i]["y"] = np.r_[priv_data[i]["y"], y[idx_tmp]]
                
    total_priv_data = {}
    total_priv_data["idx"] = combined_idx
    total_priv_data["X"] = X[combined_idx]
    total_priv_data["y"] = y[combined_idx]
    return priv_data, total_priv_data


def generate_alignment_data(X, y, N_alignment = 3000):
    
    # If N_alignment is larger than dataset or "all", return all
    if N_alignment == "all" or N_alignment >= X.shape[0]:
        alignment_data = {}
        alignment_data["idx"] = np.arange(y.shape[0])
        alignment_data["X"] = X
        alignment_data["y"] = y
        return alignment_data
        
    split = StratifiedShuffleSplit(n_splits=1, train_size= N_alignment)
    
    train_index = None
    for t_idx, _ in split.split(X, y):
        train_index = t_idx
        
    if train_index is not None:
        X_alignment = X[train_index]
        y_alignment = y[train_index]
        alignment_data = {}
        alignment_data["idx"] = train_index
        alignment_data["X"] = X_alignment
        alignment_data["y"] = y_alignment
        return alignment_data
    else:
        return None

def generate_EMNIST_writer_based_data(X, y, writer_info, N_priv_data_min = 30, 
                                      N_parties = 5, classes_in_use = range(6)):
    
    mask = [y == i for i in classes_in_use]
    mask = np.any(mask, axis = 0)
    
    df_tmp = pd.DataFrame({"writer_ids": writer_info, "is_in_use": mask})
    groupped = df_tmp[df_tmp["is_in_use"]].groupby("writer_ids")
    
    data_by_writer = {}
    writer_ids = []
    for wt_id, idx in groupped.groups.items():
        if len(idx) >= N_priv_data_min:  
            writer_ids.append(wt_id)
            data_by_writer[wt_id] = {"X": X[idx], "y": y[idx], 
                                     "idx": idx, "writer_id": wt_id}
            
    ids_to_use = np.random.choice(writer_ids, size = N_parties, replace = False)
    combined_idx = np.array([], dtype = np.int64)
    private_data = []
    for i in range(N_parties):
        id_tmp = ids_to_use[i]
        private_data.append(data_by_writer[id_tmp])
        combined_idx = np.r_[combined_idx, data_by_writer[id_tmp]["idx"]]
    
    total_priv_data = {}
    total_priv_data["idx"] = combined_idx
    total_priv_data["X"] = X[combined_idx]
    total_priv_data["y"] = y[combined_idx]
    return private_data, total_priv_data


def generate_imbal_CIFAR_private_data(X, y, y_super, classes_per_party, N_parties,
                                      samples_per_class=7):

    priv_data = [None] * N_parties
    combined_idxs = []
    count = 0
    for subcls_list in classes_per_party:
        idxs_per_party = []
        for c in subcls_list:
            idxs = np.flatnonzero(y == c)
            if len(idxs) >= samples_per_class:
                idxs = np.random.choice(idxs, samples_per_class, replace=False)
            idxs_per_party.append(idxs)
        idxs_per_party = np.hstack(idxs_per_party)
        combined_idxs.append(idxs_per_party)
        
        dict_to_add = {}
        dict_to_add["idx"] = idxs_per_party
        dict_to_add["X"] = X[idxs_per_party]
        dict_to_add["y"] = y_super[idxs_per_party]
        priv_data[count] = dict_to_add
        count += 1
    
    combined_idxs = np.hstack(combined_idxs)
    total_priv_data = {}
    total_priv_data["idx"] = combined_idxs
    total_priv_data["X"] = X[combined_idxs]
    total_priv_data["y"] = y_super[combined_idxs]
    return priv_data, total_priv_data