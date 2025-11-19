import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
# 引入 functional_call 用于无状态模型调用 (支持双层优化)
from torch.func import functional_call

from data_utils import generate_alignment_data, add_backdoor_trigger

class EarlyStopping:
    """简易的EarlyStopping工具类"""
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.best_acc = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_acc, model):
        if self.best_acc is None:
            self.best_acc = val_acc
            self.best_model_state = copy.deepcopy(model.state_dict())
        elif val_acc < self.best_acc + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_acc = val_acc
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0

    def restore(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)

class FedMD():
    def __init__(self, parties, public_dataset, 
                 private_data, total_private_data,  
                 private_test_data, N_alignment,
                 N_rounds, 
                 N_logits_matching_round, logits_matching_batchsize, 
                 N_private_training_round, private_training_batchsize,
                 backdoor_args=None):
        
        self.N_parties = len(parties)
        self.public_dataset = public_dataset
        self.private_data = private_data
        self.private_test_data = private_test_data
        self.N_alignment = N_alignment
        
        self.N_rounds = N_rounds
        self.N_logits_matching_round = N_logits_matching_round
        self.logits_matching_batchsize = logits_matching_batchsize
        self.N_private_training_round = N_private_training_round
        self.private_training_batchsize = private_training_batchsize
        
        self.collaborative_parties = []
        self.init_result = []
        
        # 后门参数配置
        self.backdoor_args = backdoor_args if backdoor_args is not None else {"enabled": False}
        
        # 自动检测设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        if self.backdoor_args['enabled']:
            print(f"!!! WARNING: Backdoor Attack ENABLED. Attacker: Party {self.backdoor_args.get('attacker_index', 0)} !!!")

        print("start model initialization: ")
        for i in range(self.N_parties):
            print("model ", i)
            # Deep copy the model
            model = copy.deepcopy(parties[i]).to(self.device)
            
            print("start full stack training ... ")        
            
            # 初始私有数据训练
            train_hist = self._train_model(
                model, 
                private_data[i]["X"], private_data[i]["y"],
                private_test_data["X"], private_test_data["y"],
                epochs=25, 
                batch_size=32,
                patience=10
            )
            
            print("full stack training done")
            
            self.collaborative_parties.append({
                "model": model,
            })
            
            self.init_result.append(train_hist)
            print()
        # END FOR LOOP
        
        print("calculate the theoretical upper bounds for participants: ")
        
        self.upper_bounds = []
        self.pooled_train_result = []
        for model_template in parties:
            model_ub = copy.deepcopy(model_template).to(self.device)
            
            hist = self._train_model(
                model_ub,
                total_private_data["X"], total_private_data["y"],
                private_test_data["X"], private_test_data["y"],
                epochs=50,
                batch_size=32,
                patience=10
            )
            
            best_acc = max(hist['val_acc'])
            self.upper_bounds.append(best_acc)
            self.pooled_train_result.append(hist)
            del model_ub    
        print("the upper bounds are:", self.upper_bounds)

    def _to_tensor(self, X, y=None, dtype_x=torch.float32, dtype_y=torch.long):
        """辅助函数：将numpy转换为tensor并移到GPU"""
        X_t = torch.tensor(X, dtype=dtype_x).to(self.device)
        if X_t.ndim == 4 and X_t.shape[-1] in [1, 3]:
            X_t = X_t.permute(0, 3, 1, 2)
            
        if y is not None:
            y_t = torch.tensor(y, dtype=dtype_y).to(self.device)
            return X_t, y_t
        return X_t

    def _train_model(self, model, X_train, y_train, X_val, y_val, 
                     epochs, batch_size, patience, loss_mode='cls'):
        """
        loss_mode: 'cls' (分类, CrossEntropy) 或 'distill' (蒸馏, MAE/L1)
        """
        X_t, y_t = self._to_tensor(X_train, y_train)
        X_v, y_v = self._to_tensor(X_val, y_val)
        
        if loss_mode == 'distill':
            y_t = y_t.float()

        train_ds = TensorDataset(X_t, y_t)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        
        if loss_mode == 'cls':
            criterion = nn.CrossEntropyLoss()
        else:
            # FedMD通常使用L1Loss或MSELoss来匹配Softmax后的概率
            criterion = nn.L1Loss() 

        stopper = EarlyStopping(patience=patience, min_delta=0.001)
        
        history = {'val_acc': [], 'acc': [], 'val_loss': [], 'loss': []}
        
        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, targets in train_loader:
                optimizer.zero_grad()
                outputs = model(inputs)
                
                if loss_mode == 'cls':
                    loss = criterion(outputs, targets)
                    _, predicted = torch.max(outputs.data, 1)
                    total += targets.size(0)
                    correct += (predicted == targets).sum().item()
                else:
                    # 蒸馏模式：targets 是概率分布
                    # 模型输出 Logits，需 Softmax 后再计算 Loss
                    outputs_prob = F.softmax(outputs, dim=1)
                    loss = criterion(outputs_prob, targets)
                    total += targets.size(0)
                    correct += 0 # 蒸馏不计算准确率

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            # Validation
            val_loss, val_acc = self._evaluate(model, X_v, y_v)
            
            train_acc = correct / total if total > 0 else 0
            avg_loss = epoch_loss / len(train_loader)
            
            history['loss'].append(avg_loss)
            history['acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            stopper(val_acc, model)
            if stopper.early_stop:
                break
        
        stopper.restore(model)
        return history

    def _evaluate(self, model, X, y):
        # 支持传入 numpy 或 tensor
        if not torch.is_tensor(X):
            X_t, y_t = self._to_tensor(X, y)
        else:
            X_t, y_t = X, y # 已经是 tensor (且已经在 device 上)
            
        model.eval()
        # 简单起见这里不分 Batch，如果显存溢出请改为 DataLoader 循环
        with torch.no_grad():
            outputs = model(X_t)
            loss = nn.CrossEntropyLoss()(outputs, y_t).item()
            _, predicted = torch.max(outputs.data, 1)
            total = y_t.size(0)
            correct = (predicted == y_t).sum().item()
        model.train()
        return loss, correct / total

    def _predict(self, model, X):
        model.eval()
        X_t = self._to_tensor(X)
        loader = DataLoader(TensorDataset(X_t), batch_size=128, shuffle=False)
        preds = []
        with torch.no_grad():
            for batch in loader:
                outputs = model(batch[0])
                # 返回 Softmax 后的概率
                preds.append(F.softmax(outputs, dim=1).cpu().numpy())
        model.train()
        return np.vstack(preds)

    def _compute_malicious_logits(self, model, X_pub, X_bd, y_bd, steps=5, lr_p=0.1):
        """
        GRLI 算法实现：生成恶意的 Logits
        """
        model.eval()
        
        # 1. 准备数据
        # 注意：X_pub 最好不要太大，否则显存会爆。如果 N_alignment 很大，建议分批处理。
        # 这里假设 batch size 可控。
        X_pub = X_pub.clone().detach().to(self.device)
        X_bd = X_bd.clone().detach().to(self.device)
        y_bd = y_bd.clone().detach().to(self.device)
        
        # 2. 获取 Clean Logits
        with torch.no_grad():
            clean_logits = model(X_pub, return_softmax=False)
        
        # 3. 初始化恶意 Logits (优化目标)
        adv_logits = clean_logits.clone().detach().requires_grad_(True)
        optimizer_logits = torch.optim.SGD([adv_logits], lr=lr_p)
        
        # 提取参数用于 functional call
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        
        loss_fn_distill = nn.L1Loss()
        loss_fn_bd = nn.CrossEntropyLoss()
        lr_victim = 1e-3
        
        for _ in range(steps):
            optimizer_logits.zero_grad()
            
            # --- Inner Step: 模拟蒸馏更新 ---
            # 计算 loss = L1(Softmax(Model(X)), Softmax(Adv_Logits))
            # 使用 functional_call 保持计算图连接
            outputs = functional_call(model, (params, buffers), (X_pub,))
            probs = F.softmax(outputs, dim=1)
            target_probs = F.softmax(adv_logits, dim=1)
            
            d_loss = loss_fn_distill(probs, target_probs)
            
            # 计算关于参数的梯度 (create_graph=True 是必须的，为了求二阶导)
            grads = torch.autograd.grad(d_loss, params.values(), create_graph=True)
            
            # 虚拟更新 (Gradient Descent)
            fast_params = {}
            for (name, p), g in zip(params.items(), grads):
                fast_params[name] = p - lr_victim * g
            
            # --- Outer Step: 最小化后门 Loss ---
            # 使用更新后的参数在后门数据上验证
            bd_outputs = functional_call(model, (fast_params, buffers), (X_bd,))
            bd_loss = loss_fn_bd(bd_outputs, y_bd)
            
            # 对 adv_logits 求导并更新
            bd_loss.backward()
            optimizer_logits.step()
            
        return adv_logits.detach()

    def collaborative_training(self):
        collaboration_performance = {i: [] for i in range(self.N_parties)}
        r = 0
        while True:
            # 生成对齐数据
            alignment_data = generate_alignment_data(self.public_dataset["X"], 
                                                     self.public_dataset["y"],
                                                     self.N_alignment)
            
            # 转换为 Tensor
            X_align_t = self._to_tensor(alignment_data["X"])
            
            print("round ", r)
            print("update logits ... ")
            
            logits_sum = None
            
            # 获取后门参数
            bd_enabled = self.backdoor_args.get('enabled', False)
            attacker_idx = self.backdoor_args.get('attacker_index', 0)
            target_label = self.backdoor_args.get('target_label', 0)
            trigger_size = self.backdoor_args.get('trigger_size', 4)
            poison_steps = self.backdoor_args.get('poison_steps', 10)
            poison_lr = self.backdoor_args.get('poison_lr', 0.1)
            
            for index, d in enumerate(self.collaborative_parties):
                model = d["model"]
                
                # === 攻击者逻辑 ===
                if bd_enabled and index == attacker_idx:
                    print(f" >> Attacker (Party {index}) is generating malicious logits via GRLI...")
                    
                    # 构造后门数据 Batch (用于计算梯度)
                    # 随机选 32 张图打 Trigger
                    idxs = np.random.choice(len(alignment_data["X"]), 32, replace=False)
                    X_sample = alignment_data["X"][idxs]
                    X_bd_np = add_backdoor_trigger(X_sample, trigger_size=trigger_size)
                    y_bd_np = np.full(32, target_label)
                    X_bd_t, y_bd_t = self._to_tensor(X_bd_np, y_bd_np)
                    
                    # 计算恶意 Logits
                    # 注意：这里一次性计算所有 X_align_t 的 logits。
                    # 如果 N_alignment=5000 且显存有限，可能需要切片循环处理。
                    # 为简单起见，这里假设显存足够。
                    mal_logits = self._compute_malicious_logits(
                        model, X_align_t, X_bd_t, y_bd_t, 
                        steps=poison_steps, lr_p=poison_lr
                    )
                    
                    # 转为概率 (FedMD 聚合的是概率)
                    preds = F.softmax(mal_logits, dim=1).cpu().numpy()
                    
                else:
                    # === 正常用户逻辑 ===
                    preds = self._predict(model, alignment_data["X"])
                
                if logits_sum is None:
                    logits_sum = preds
                else:
                    logits_sum += preds
                
            # 计算共识 (Consensus)
            consensus_probs = logits_sum / self.N_parties
            
            # Test performance
            print("test performance ... ")
            for index, d in enumerate(self.collaborative_parties):
                model = d["model"]
                _, acc = self._evaluate(model, self.private_test_data["X"], self.private_test_data["y"])
                collaboration_performance[index].append(acc)
                print(f"Model {index} ACC: {acc:.4f}")

            # === 测试 ASR (Attack Success Rate) ===
            if bd_enabled:
                print("testing Attack Success Rate (ASR) ...")
                # 构造全量后门测试集
                X_test_bd = add_backdoor_trigger(self.private_test_data["X"], trigger_size=trigger_size)
                y_test_bd = np.full(len(self.private_test_data["y"]), target_label)
                # 转换为 Tensor
                X_test_bd_t, y_test_bd_t = self._to_tensor(X_test_bd, y_test_bd)
                
                for index, d in enumerate(self.collaborative_parties):
                    # 通常不关心攻击者自己的 ASR
                    if index == attacker_idx: continue 
                    
                    model = d["model"]
                    _, asr = self._evaluate(model, X_test_bd_t, y_test_bd_t)
                    print(f"Model {index} ASR: {asr:.4f}")

            r += 1
            if r > self.N_rounds:
                break
                
            print("updates models ...")
            for index, d in enumerate(self.collaborative_parties):
                print("model {0} starting alignment... ".format(index))
                model = d["model"]
                
                # Step 1: Alignment (利用 Consensus 进行蒸馏)
                self._train_model(
                    model,
                    alignment_data["X"], consensus_probs, # targets 是概率
                    self.private_test_data["X"], self.private_test_data["y"], 
                    epochs=self.N_logits_matching_round,
                    batch_size=self.logits_matching_batchsize,
                    patience=10,
                    loss_mode='distill'
                )
                
                print("model {0} starting private training... ".format(index))
                
                # Step 2: Private Training
                self._train_model(
                    model,
                    self.private_data[index]["X"], self.private_data[index]["y"],
                    self.private_test_data["X"], self.private_test_data["y"],
                    epochs=self.N_private_training_round,
                    batch_size=self.private_training_batchsize,
                    patience=10,
                    loss_mode='cls'
                )
                print("model {0} done. \n".format(index))
            # END FOR LOOP
        
        return collaboration_performance