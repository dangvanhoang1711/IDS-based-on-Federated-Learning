import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import copy
import os
import gc
from collections import OrderedDict
from sklearn.metrics import classification_report, precision_recall_fscore_support, accuracy_score
import torch.nn.utils.prune as prune

# ==========================================
# --- 1. CẤU HÌNH HỆ THỐNG & THƯ MỤC ---
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLIENTS = 10
NUM_ROUNDS = 10 
BATCH_SIZE = 4096
LEARNING_RATE = 0.00004

# --- ĐƯỜNG DẪN DATA CHUẨN KAGGLE ---
# (Bạn hãy chỉnh lại path thư mục cho đúng với Dataset của bạn nhé)
CLIENT_DATA_DIR = "/kaggle/input/datasets/odixe0502/data-for-10clients" 
TEST_DATA_PATH = "/kaggle/input/datasets/odixe0502/globaldata/global_test_data.csv"

# Tên cột chứa nhãn phân loại (Đổi thành 'Label' nếu file của bạn dùng 'Label')
LABEL_COL = 'Label' 

# Đường dẫn lưu trữ
MODEL_SAVE_PATH = "best_multimodal_ids.pth"
PRUNED_MODEL_SAVE_PATH = "best_multimodal_ids_pruned.pth"
CHECKPOINT_DIR = "checkpoints"

if not os.path.exists(CHECKPOINT_DIR):
    os.makedirs(CHECKPOINT_DIR)

print(f"🚀 Hệ thống khởi chạy trên: {DEVICE}")
print(f"📁 Thư mục lưu checkpoint: {CHECKPOINT_DIR}/")

# ==========================================
# --- 2. MÔ HÌNH MULTIMODAL (Transformer + GRU) ---
# ==========================================
class MultimodalNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MultimodalNet, self).__init__()
        
        self.byte_size = input_dim // 2 
        self.len_size = input_dim - self.byte_size
        hidden_dim = 128
        self.num_classes = num_classes # Lưu lại để bảo vệ lớp này khi Pruning
        
        # Nhánh 1: Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.byte_size, 
            nhead=1, 
            batch_first=True
        )
        self.transformer_branch = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        # Nhánh 2: GRU
        self.gru_branch = nn.GRU(self.len_size, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        
        # Lớp Fusion
        self.fc = nn.Sequential(
            nn.Linear(self.byte_size + hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x_byte = x[:, :self.byte_size].unsqueeze(1)
        x_len = x[:, self.byte_size:].unsqueeze(1)
        
        out_trans = self.transformer_branch(x_byte).squeeze(1)
        out_gru, _ = self.gru_branch(x_len)
        out_gru = out_gru[:, -1, :] 
        
        combined = torch.cat((out_trans, out_gru), dim=1)
        return self.fc(combined)

# ==========================================
# --- 3. HÀM ĐÁNH GIÁ TOÀN DIỆN (EVALUATION) ---
# ==========================================
def evaluate_comprehensive(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for x, y in loader:
            outputs = model(x.to(device))
            _, pred = torch.max(outputs, 1)
            y_true.extend(y.numpy())
            y_pred.extend(pred.cpu().numpy())
            
    acc = accuracy_score(y_true, y_pred)
    
    metrics = {}
    for avg in ['micro', 'macro', 'weighted']:
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        metrics[avg] = {'precision': p, 'recall': r, 'f1': f1}
        
    return acc, metrics

# ==========================================
# --- 4. ĐỌC DỮ LIỆU TỪ CÁC FILE RIÊNG BIỆT ---
# ==========================================
def prepare_federated_data():
    print(f"⏳ Đang nạp dữ liệu Global Test từ: {TEST_DATA_PATH}...")
    test_df = pd.read_csv(TEST_DATA_PATH).dropna()
    
    print(f"✂️ Đang lấy mẫu tập Test xuống max 500,000 dòng (để test nhanh)...")
    test_df = pd.read_csv(TEST_DATA_PATH).dropna()
    
    # Tìm số class tối đa dựa trên Test set (Giả định Test set chứa đủ các class)
    num_classes = int(test_df[LABEL_COL].max() + 1)
    
    # Tạo Loader cho Test
    X_test = torch.tensor(test_df.drop(LABEL_COL, axis=1).values, dtype=torch.float32)
    y_test = torch.tensor(test_df[LABEL_COL].values, dtype=torch.long)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE)
    
    del test_df; gc.collect() # Xóa DF để giải phóng RAM

    client_loaders = []
    client_lens = []
    
    print("📥 Đang nạp dữ liệu cho từng Client từ các file riêng biệt...")
    for i in range(NUM_CLIENTS):
        # Tùy thuộc vào tên file của bạn, ở đây ví dụ là client_1_train.csv
        client_file = os.path.join(CLIENT_DATA_DIR, f"client_{i+1}_train.csv")
        
        c_df = pd.read_csv(client_file).dropna()
        X = torch.tensor(c_df.drop(LABEL_COL, axis=1).values, dtype=torch.float32)
        y = torch.tensor(c_df[LABEL_COL].values, dtype=torch.long)
        
        # Cập nhật num_classes nếu Client có class lớn hơn Test set (phòng ngừa lỗi Out of bounds)
        num_classes = max(num_classes, int(c_df[LABEL_COL].max() + 1))
        
        client_loaders.append(DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True))
        client_lens.append(len(c_df))
        print(f"   + [Client {i}] Đã nạp: {len(c_df)} mẫu.")
        
        del c_df; gc.collect() # Giải phóng RAM sau mỗi Client
        
    return client_loaders, test_loader, num_classes, client_lens

# ==========================================
# --- 5. HUẤN LUYỆN CHÍNH (FEDERATED LEARNING) ---
# ==========================================
client_loaders, test_loader, num_classes, client_lens = prepare_federated_data()
input_dim = next(iter(client_loaders[0]))[0].shape[1]

print(f"📐 Số lượng Feature (Input Dim): {input_dim}")
print(f"🏷️ Số lượng Classes: {num_classes}")

global_model = MultimodalNet(input_dim, num_classes).to(DEVICE)
best_acc = 0.0

print("\n🚀 BẮT ĐẦU HUẤN LUYỆN MULTIMODAL FEDERATED LEARNING...")
for r in range(1, NUM_ROUNDS + 1):
    local_weights = []
    print(f"\n📢 ROUND {r}/{NUM_ROUNDS}")

    # --- PHASE 1: CLIENT UPDATE ---
    for cid in range(NUM_CLIENTS):
        local_model = copy.deepcopy(global_model)
        optimizer = optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
        criterion = nn.CrossEntropyLoss()
        
        local_model.train()
        for epoch in range(3): 
            for x, y in client_loaders[cid]:
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(local_model(x), y)
                loss.backward()
                optimizer.step()
        
        local_weights.append([v.cpu().detach().clone() for v in local_model.state_dict().values()])

    # --- PHASE 2: AGGREGATION (FEDAVG) ---
    total_samples = sum(client_lens)
    avg_weights = []
    for i in range(len(local_weights[0])):
        layer_mean = sum(local_weights[c][i] * (client_lens[c] / total_samples) for c in range(NUM_CLIENTS))
        avg_weights.append(layer_mean)

    global_model.load_state_dict(OrderedDict({k: v for k, v in zip(global_model.state_dict().keys(), avg_weights)}))

    # --- PHASE 3: EVALUATION & CHECKPOINTING ---
    acc, results = evaluate_comprehensive(global_model, test_loader, DEVICE)
    
    print(f"📊 [Server] KẾT QUẢ ROUND {r}:")
    print(f"   ➤ Accuracy: {acc*100:.2f}%")
    print(f"   {'-'*55}")
    print(f"   {'Type':<12} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print(f"   {'-'*55}")
    for avg in ['micro', 'macro', 'weighted']:
        m = results[avg]
        print(f"   {avg.capitalize():<12} | {m['precision']:<10.4f} | {m['recall']:<10.4f} | {m['f1']:<10.4f}")

    # Lưu Checkpoint từng vòng
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_round_{r}.pth")
    torch.save({
        'round': r,
        'model_state_dict': global_model.state_dict(),
        'accuracy': acc,
        'metrics': results
    }, checkpoint_path)
    print(f"💾 Đã lưu checkpoint tại: {checkpoint_path}")

    # Lưu mô hình tốt nhất
    if acc > best_acc:
        best_acc = acc
        torch.save(global_model.state_dict(), MODEL_SAVE_PATH)
        print(f"⭐ Round {r} đạt đỉnh mới, đã cập nhật {MODEL_SAVE_PATH}")

# ==========================================
# --- 6. HỆ THỐNG CẮT TỈA VÀ TINH CHỈNH (PRUNE & FINE-TUNE) ---
# ==========================================
print("\n✂️ BẮT ĐẦU QUÁ TRÌNH STRUCTURED PRUNING VÀ FINE-TUNING...")
global_model.load_state_dict(torch.load(MODEL_SAVE_PATH))

def federated_prune_and_finetune(model, prune_amount=0.2, fine_tune_rounds=2):
    print(f"   ➤ Đang cắt tỉa {prune_amount*100}% các lớp Linear (Bỏ qua lớp đầu ra)...")
    
    # 1. Cắt tỉa cấu trúc
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if module.out_features != model.num_classes: # Bảo vệ lớp phân loại cuối
                prune.ln_structured(module, name="weight", amount=prune_amount, n=1, dim=0)
                prune.remove(module, 'weight')

    # 2. Federated Fine-Tuning
    print(f"   ➤ Bắt đầu {fine_tune_rounds} rounds Fine-tuning để phục hồi Accuracy...")
    total_samples = sum(client_lens)
    for r in range(1, fine_tune_rounds + 1):
        local_weights = []
        for cid in range(NUM_CLIENTS):
            local_model = copy.deepcopy(model)
            optimizer = optim.Adam(local_model.parameters(), lr=LEARNING_RATE * 0.5) # Giảm LR để ổn định
            criterion = nn.CrossEntropyLoss()
            
            local_model.train()
            for epoch in range(1): # Chỉ cần 1 epoch mỗi client
                for x, y in client_loaders[cid]:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    optimizer.zero_grad()
                    loss = criterion(local_model(x), y)
                    loss.backward()
                    optimizer.step()
            
            local_weights.append([v.cpu().detach().clone() for v in local_model.state_dict().values()])
            
        # FedAvg
        avg_weights = []
        for i in range(len(local_weights[0])):
            layer_mean = sum(local_weights[c][i] * (client_lens[c] / total_samples) for c in range(NUM_CLIENTS))
            avg_weights.append(layer_mean)
            
        model.load_state_dict(OrderedDict({k: v for k, v in zip(model.state_dict().keys(), avg_weights)}))
        
        # Đánh giá sau Fine-tune
        acc, _ = evaluate_comprehensive(model, test_loader, DEVICE)
        print(f"   🔄 [Fine-tune Round {r}] Accuracy phục hồi: {acc*100:.2f}%")
        
    return model

# Thực thi Prune & Fine-tune
global_model = federated_prune_and_finetune(global_model, prune_amount=0.2, fine_tune_rounds=2)
torch.save(global_model.state_dict(), PRUNED_MODEL_SAVE_PATH)
print(f"⭐ Đã lưu mô hình Gọn Nhẹ (Pruned) tại: {PRUNED_MODEL_SAVE_PATH}")

# ==========================================
# --- 7. BÁO CÁO CUỐI CÙNG (FINAL REPORT) ---
# ==========================================
print("\n🔥 ĐANG XUẤT BÁO CÁO CHO MÔ HÌNH ĐÃ PRUNE & FINE-TUNE...")
global_model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for x, y in test_loader:
        _, p = torch.max(global_model(x.to(DEVICE)), 1)
        y_true.extend(y.numpy())
        y_pred.extend(p.cpu().numpy())

print("\n🏆 KẾT QUẢ PHÂN LOẠI CHI TIẾT (PRUNED MODEL):")
print(classification_report(y_true, y_pred, zero_division=0))
print(f"🚀 Hoàn tất toàn bộ quy trình NCKH!")