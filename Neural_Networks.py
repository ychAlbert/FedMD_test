import os
import errno
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 检查是否有GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class EarlyStopping:
    """PyTorch Early Stopping 辅助类"""
    def __init__(self, patience=3, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_acc = None
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_acc, model):
        if self.best_acc is None:
            self.best_acc = val_acc
            self.best_state = model.state_dict()
        elif val_acc < self.best_acc + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_acc = val_acc
            self.best_state = model.state_dict()
            self.counter = 0
    
    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)

def get_optimizer_with_l2(model, lr=1e-3, l2_decay=1e-3):
    """
    模拟 Keras 的 layer-specific 正则化。
    Keras 代码只在 Dense 层加了 l2(1e-3)。
    """
    fc_params = list(map(id, model.fc.parameters()))
    base_params = filter(lambda p: id(p) not in fc_params, model.parameters())
    
    optimizer = optim.Adam([
        {'params': base_params, 'weight_decay': 0.0},
        {'params': model.fc.parameters(), 'weight_decay': l2_decay}
    ], lr=lr)
    return optimizer

class BaseCNN(nn.Module):
    """基础 CNN 类，包含辅助函数"""
    def pad_same(self, x, kernel_size, stride):
        """模拟 TensorFlow/Keras 的 'same' padding"""
        ih, iw = x.size(2), x.size(3)
        kh, kw = kernel_size, kernel_size
        sh, sw = stride, stride
        
        oh = int(np.ceil(ih / sh))
        ow = int(np.ceil(iw / sw))
        
        pad_h = max((oh - 1) * sh + kh - ih, 0)
        pad_w = max((ow - 1) * sw + kw - iw, 0)
        
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
    
    def _parse_input_shape(self, input_shape):
        """智能解析 input_shape 是 (H,W,C) 还是 (C,H,W)"""
        if len(input_shape) == 2:
            # (H, W) -> 默认为灰度
            return 1, input_shape[0], input_shape[1]
        elif len(input_shape) == 3:
            s0, s1, s2 = input_shape
            # 启发式判断：Channel 通常很小 (1, 3)，而 H, W 通常 >= 28
            if s0 <= 4 and s1 > 4: 
                # 看起来是 (C, H, W)
                return s0, s1, s2
            else:
                # 看起来是 (H, W, C) - Keras默认
                return s2, s0, s1
        return 1, 28, 28 # Fallback

class CNN_3Layer_FC(BaseCNN):
    def __init__(self, n_classes, n1=128, n2=192, n3=256, dropout_rate=0.2, input_shape=(28,28)):
        super(CNN_3Layer_FC, self).__init__()
        self.input_shape = input_shape
        
        # 解析 Channel, Height, Width
        c, h, w = self._parse_input_shape(input_shape)

        # Layer 1
        self.conv1 = nn.Conv2d(c, n1, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(n1)
        self.drop1 = nn.Dropout(dropout_rate)
        self.pool1_kernel = 2
        self.pool1_stride = 1

        # Layer 2
        self.conv2 = nn.Conv2d(n1, n2, kernel_size=2, stride=2, padding=0)
        self.bn2 = nn.BatchNorm2d(n2)
        self.drop2 = nn.Dropout(dropout_rate)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)

        # Layer 3
        self.conv3 = nn.Conv2d(n2, n3, kernel_size=3, stride=2, padding=0)
        self.bn3 = nn.BatchNorm2d(n3)
        self.drop3 = nn.Dropout(dropout_rate)
        
        self._to_linear = None
        self._dummy_forward(c, h, w) # 传入解析后的尺寸

        # Output Layer
        self.fc = nn.Linear(self._to_linear, n_classes, bias=False)
        
    def _dummy_forward(self, c, h, w):
        # 使用解析后的 c, h, w 创建 dummy input
        dummy_input = torch.zeros(1, c, h, w)
        
        with torch.no_grad():
            # Block 1
            x = self.conv1(dummy_input)
            x = self.pad_same(x, self.pool1_kernel, self.pool1_stride)
            x = F.avg_pool2d(x, self.pool1_kernel, self.pool1_stride)
            
            # Block 2
            x = self.conv2(x)
            x = self.pool2(x)
            
            # Block 3
            x = self.conv3(x)
            
            self._to_linear = x.shape[1] * x.shape[2] * x.shape[3]

    def forward(self, x, return_softmax=True):
        # 动态调整输入 Tensor 的维度
        if x.ndim == 3: # (N, H, W)
            x = x.unsqueeze(1) # -> (N, 1, H, W)
        elif x.ndim == 4:
            # 如果是 (N, H, W, C) 格式 (C <= 4 且 H > 4)
            if x.shape[3] <= 4 and x.shape[1] > 4:
                 x = x.permute(0, 3, 1, 2)
        
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.drop1(x)
        x = self.pad_same(x, self.pool1_kernel, self.pool1_stride)
        x = F.avg_pool2d(x, self.pool1_kernel, self.pool1_stride)

        # Block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.drop2(x)
        x = self.pool2(x)

        # Block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.drop3(x)

        x = x.reshape(x.size(0), -1) # Flatten
        logits = self.fc(x)
        
        if return_softmax:
            return F.softmax(logits, dim=1)
        else:
            return logits

class CNN_2Layer_FC(BaseCNN):
    def __init__(self, n_classes, n1=128, n2=256, dropout_rate=0.2, input_shape=(28,28)):
        super(CNN_2Layer_FC, self).__init__()
        self.input_shape = input_shape
        
        c, h, w = self._parse_input_shape(input_shape)

        # Layer 1
        self.conv1 = nn.Conv2d(c, n1, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(n1)
        self.drop1 = nn.Dropout(dropout_rate)
        self.pool1_kernel = 2
        self.pool1_stride = 1

        # Layer 2
        self.conv2 = nn.Conv2d(n1, n2, kernel_size=3, stride=2, padding=0)
        self.bn2 = nn.BatchNorm2d(n2)
        self.drop2 = nn.Dropout(dropout_rate)
        
        self._to_linear = None
        self._dummy_forward(c, h, w)

        self.fc = nn.Linear(self._to_linear, n_classes, bias=False)

    def _dummy_forward(self, c, h, w):
        dummy_input = torch.zeros(1, c, h, w)
        
        with torch.no_grad():
            x = self.conv1(dummy_input)
            x = self.pad_same(x, self.pool1_kernel, self.pool1_stride)
            x = F.avg_pool2d(x, self.pool1_kernel, self.pool1_stride)
            x = self.conv2(x)
            self._to_linear = x.shape[1] * x.shape[2] * x.shape[3]

    def forward(self, x, return_softmax=True):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim == 4:
            if x.shape[3] <= 4 and x.shape[1] > 4:
                 x = x.permute(0, 3, 1, 2)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.drop1(x)
        x = self.pad_same(x, self.pool1_kernel, self.pool1_stride)
        x = F.avg_pool2d(x, self.pool1_kernel, self.pool1_stride)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.drop2(x)

        x = x.reshape(x.size(0), -1)
        logits = self.fc(x)
        
        if return_softmax:
            return F.softmax(logits, dim=1)
        else:
            return logits

# 工厂函数
def cnn_3layer_fc_model(n_classes, n1=128, n2=192, n3=256, dropout_rate=0.2, input_shape=(28,28)):
    model = CNN_3Layer_FC(n_classes, n1, n2, n3, dropout_rate, input_shape)
    return model.to(DEVICE)

def cnn_2layer_fc_model(n_classes, n1=128, n2=256, dropout_rate=0.2, input_shape=(28,28)):
    model = CNN_2Layer_FC(n_classes, n1, n2, dropout_rate, input_shape)
    return model.to(DEVICE)

def remove_last_layer(model, loss="mean_absolute_error"):
    return model

def train_models(models, X_train, y_train, X_test, y_test, 
                 save_dir="./", save_names=None,
                 early_stopping=True, min_delta=0.001, patience=3, 
                 batch_size=128, epochs=20, is_shuffle=True, verbose=1
                ):
    
    # 确保数据转换为 Tensor
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(DEVICE)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=is_shuffle)
    
    resulting_val_acc = []
    record_result = []
    
    for n, model in enumerate(models):
        print("Training model ", n)
        model = model.to(DEVICE)
        
        optimizer = get_optimizer_with_l2(model, lr=1e-3, l2_decay=1e-3)
        criterion = nn.CrossEntropyLoss()
        
        stopper = EarlyStopping(patience=patience, min_delta=min_delta)
        
        history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, targets in train_loader:
                optimizer.zero_grad()
                outputs = model(inputs, return_softmax=False)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
            
            epoch_loss = train_loss / len(train_loader)
            epoch_acc = correct / total
            
            # Validation
            model.eval()
            val_loss_val = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                outputs_val = model(X_test_t, return_softmax=False)
                loss_val = criterion(outputs_val, y_test_t)
                val_loss_val = loss_val.item()
                
                _, predicted_val = torch.max(outputs_val.data, 1)
                val_total = y_test_t.size(0)
                val_correct = (predicted_val == y_test_t).sum().item()
            
            val_acc = val_correct / val_total
            
            history["loss"].append(epoch_loss)
            history["accuracy"].append(epoch_acc)
            history["val_loss"].append(val_loss_val)
            history["val_accuracy"].append(val_acc)
            
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f} - acc: {epoch_acc:.4f} - val_loss: {val_loss_val:.4f} - val_acc: {val_acc:.4f}")
            
            if early_stopping:
                stopper(val_acc, model)
                if stopper.early_stop:
                    print("Early stopping")
                    break
        
        if early_stopping:
            stopper.restore(model)
        
        resulting_val_acc.append(history["val_accuracy"][-1])
        record_result.append({
            "train_acc": history["accuracy"], 
            "val_acc": history["val_accuracy"],
            "train_loss": history["loss"], 
            "val_loss": history["val_loss"]
        })
        
        # Save model
        if save_dir is not None:
            save_dir_path = os.path.abspath(save_dir)
            try:
                os.makedirs(save_dir_path)
            except OSError as e:
                if e.errno != errno.EEXIST:
                    raise    

            if save_names is None:
                file_name = os.path.join(save_dir_path, "model_{0}.pth".format(n))
            else:
                file_name = os.path.join(save_dir_path, save_names[n] + ".pth")
            
            torch.save(model.state_dict(), file_name)
            
    print("pre-train accuracy: ")
    print(resulting_val_acc)
        
    return record_result