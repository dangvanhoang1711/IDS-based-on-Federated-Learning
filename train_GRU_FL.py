import os
import gc
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, TensorDataset
from collections import OrderedDict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support # BỔ SUNG THƯ VIỆN

# --- FIX fragmentation CUDA ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# --- 1. CONFIG CHUNG ---
BASE_PATH = "/kaggle/input/datasets/odixe0502/data-for-10clients"
BASE1_PATH = "/kaggle/input/datasets/odixe0502/globaldata"
TEST_FILE = os.path.join(BASE1_PATH, "global_test_data.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Đang chạy trên Device: {DEVICE}")

NUM_CLIENTS = 10
NUM_ROUNDS = 10
TRAIN_BATCH_SIZE = 8192
EVAL_BATCH_SIZE = 1024 
LEARNING_RATE = 0.001
PRUNING_RATE = 0.2

# --- 2. KHỞI TẠO TỪ ĐIỂN NHÃN (LABEL ENCODER) TOÀN CỤC ---
print("🔍 Đang quét Test Set để đồng bộ hóa danh sách Label...")
df_test_labels = pd.read_csv(TEST_FILE, usecols=['Label'])
encoder = LabelEncoder()
encoder.fit(df_test_labels['Label'])
NUM_CLASSES = len(encoder.classes_)
del df_test_labels; gc.collect()
print(f"✅ Đã tìm thấy {NUM_CLASSES} classes: {encoder.classes_[:3]}... (hiển thị 3 cái đầu)")

# --- 3. LẤY INPUT_DIM TỪ 1 FILE BẤT KỲ ---
def get_client_file(client_id):
    return os.path.join(BASE_PATH, f"client_{client_id+1}_train.csv")

sample_file = get_client_file(0)
INPUT_DIM = pd.read_csv(sample_file, nrows=1).shape[1] - 1
print(f"📐 Kích thước Input Dim (Số đặc trưng): {INPUT_DIM}")

# --- 4. MODEL (GRU) ---
class GRUNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.gru = nn.GRU(input_dim, 128, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        out, _ = self.gru(x.unsqueeze(1))
        return self.fc(out[:, -1, :])

# --- 5. HÀM PRUNING & TÍNH SPARSITY CHUẨN ---
def apply_global_pruning(model, amount=0.2):
    print(f"✂️ Đang áp dụng Unstructured Pruning (Tỉ lệ cắt nhịp này: {amount*100:.2f}%)...")
    
    for i in range(model.gru.num_layers):
        prune.l1_unstructured(model.gru, name=f'weight_ih_l{i}', amount=amount)
        prune.l1_unstructured(model.gru, name=f'weight_hh_l{i}', amount=amount)
        prune.remove(model.gru, f'weight_ih_l{i}')
        prune.remove(model.gru, f'weight_hh_l{i}')
        
    prune.l1_unstructured(model.fc, name='weight', amount=amount)
    prune.remove(model.fc, 'weight')

    total_zeros, total_params = 0, 0
    for name, param in model.named_parameters():
        if 'weight' in name:
            total_zeros += torch.sum(param == 0).item()
            total_params += param.nelement()
            
    print(f"📉 Mức độ thưa thớt (Sparsity) CHÍNH XÁC hiện tại: {100 * total_zeros / total_params:.2f}%")
    return model

# --- 6. HÀM ĐÁNH GIÁ (TESTING) BỔ SUNG METRICS ---
def evaluate_server(model):
    model.eval()
    all_preds = []
    all_targets = []
    reader = pd.read_csv(TEST_FILE, chunksize=200000)

    with torch.no_grad():
        for chunk in reader:
            X = chunk.drop('Label', axis=1).values.astype(np.float32)
            y = encoder.transform(chunk['Label']).astype(np.int64)

            ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
            loader = DataLoader(ds, batch_size=EVAL_BATCH_SIZE, shuffle=False)

            for b_x, b_y in loader:
                b_x = b_x.to(DEVICE)
                with torch.amp.autocast('cuda'):
                    out = model(b_x)

                _, pred = torch.max(out, 1)
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(b_y.numpy()) # b_y vẫn ở CPU nên dùng thẳng .numpy()
                del b_x, out

            del X, y, ds, loader, chunk; gc.collect(); torch.cuda.empty_cache()

    # TÍNH TOÁN CÁC CHỈ SỐ
    acc = accuracy_score(all_targets, all_preds)
    
    # zero_division=0 để tránh cảnh báo log khi có class không xuất hiện
    pre_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro', zero_division=0)
    pre_wei, rec_wei, f1_wei, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted', zero_division=0)
    pre_mic, rec_mic, f1_mic, _ = precision_recall_fscore_support(all_targets, all_preds, average='micro', zero_division=0)

    return acc, (pre_mac, rec_mac, f1_mac), (pre_wei, rec_wei, f1_wei), (pre_mic, rec_mic, f1_mic)

# --- 7. VÒNG LẶP FEDERATED LEARNING ---
global_model = GRUNet(INPUT_DIM, NUM_CLASSES).to(DEVICE)

for r in range(1, NUM_ROUNDS + 1):
    print(f"\n📢 {'='*15} ROUND {r}/{NUM_ROUNDS} {'='*15}")
    local_params = []
    client_lens = []

    for cid in range(NUM_CLIENTS):
        client_file = get_client_file(cid)
        
        if not os.path.exists(client_file):
            print(f"⚠️ Không tìm thấy {client_file}. Bỏ qua...")
            continue
            
        print(f"📥 Đang nạp data cho [Client {cid}]...")
        df_client = pd.read_csv(client_file)
        
        X_cpu = df_client.drop('Label', axis=1).values.astype(np.float32)
        y_cpu = encoder.transform(df_client['Label']).astype(np.int64)
        client_lens.append(len(X_cpu))
        
        del df_client; gc.collect()

        print(f"  🔥 [Client {cid}] Bắt đầu Train ({len(X_cpu)} mẫu)...")
        ds = TensorDataset(torch.from_numpy(X_cpu), torch.from_numpy(y_cpu))
        loader = DataLoader(ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True)

        local_model = copy.deepcopy(global_model).to(DEVICE)
        local_model.gru.flatten_parameters()

        with torch.no_grad():
            zero_masks = {name: (param != 0).float() for name, param in local_model.named_parameters() if 'weight' in name}

        opt = optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
        crit = nn.CrossEntropyLoss()
        local_model.train()

        for step, (b_x, b_y) in enumerate(loader):
            b_x, b_y = b_x.to(DEVICE), b_y.to(DEVICE)
            opt.zero_grad()
            
            with torch.amp.autocast('cuda'):
                loss = crit(local_model(b_x), b_y)
                
            loss.backward()

            with torch.no_grad():
                for name, param in local_model.named_parameters():
                    if param.grad is not None and name in zero_masks:
                        param.grad *= zero_masks[name]

            opt.step()
            
            if step % 200 == 0:
                print(f"      - Batch {step} | Loss: {loss.item():.4f}")

            del b_x, b_y, loss

        local_params.append([v.cpu().detach().clone() for v in local_model.state_dict().values()])
        
        del X_cpu, y_cpu, ds, loader, local_model, zero_masks
        gc.collect()
        torch.cuda.empty_cache()

    print("☁️ Server đang tổng hợp (FedAvg)...")
    total_samples = sum(client_lens)
    avg_w = []
    
    for i in range(len(local_params[0])):
        layer_avg = sum(local_params[c][i] * (client_lens[c] / total_samples) for c in range(len(local_params)))
        avg_w.append(layer_avg)

    new_sd = OrderedDict({k: v for k, v in zip(global_model.state_dict().keys(), avg_w)})
    global_model.load_state_dict(new_sd)

    cumulative_pruning_rate = 1.0 - (1.0 - PRUNING_RATE)**r
    global_model = apply_global_pruning(global_model, amount=cumulative_pruning_rate)

    # --- ĐÁNH GIÁ & IN KẾT QUẢ THEO F1, PRECISION, RECALL ---
    print("📊 Đang test trên Server...")
    acc, macro, weighted, micro = evaluate_server(global_model)
    
    print(f"🎯 KẾT QUẢ ROUND {r}:")
    print(f"   - Accuracy : {acc*100:.2f}%")
    print(f"   - Macro    : Pre={macro[0]:.4f} | Rec={macro[1]:.4f} | F1={macro[2]:.4f}")
    print(f"   - Weighted : Pre={weighted[0]:.4f} | Rec={weighted[1]:.4f} | F1={weighted[2]:.4f}")
    print(f"   - Micro    : Pre={micro[0]:.4f} | Rec={micro[1]:.4f} | F1={micro[2]:.4f}")
    print("-" * 40)
    
    # LƯU CHECKPOINT RÕ RÀNG
    checkpoint_path = f"gru_fl_round_{r}_pruned.pth"
    torch.save(global_model.state_dict(), checkpoint_path)
    print(f"💾 Đã lưu checkpoint tại: {checkpoint_path}")

print("\n🔥 DONE - LIGHTWEIGHT FEDERATED LEARNING HOÀN TẤT!")