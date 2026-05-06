import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, PowerTransformer, RobustScaler
import joblib
import gc
import os

# --- TÓM TẮT CÁC BƯỚC DATA PREPROCESSING ---
# 1. Data Cleaning để xử lý các giá trị inf thành NaN, điền khuyết bằng giá trị median
# 2. Label Encoding để chuyển đổi nhãn thành số nguyên
# 3. Robust Scaling thay vì Standard Scaling để giảm ảnh hưởng của outliers
# 4. Power Transformation (Yeo-Johnson) để đưa dữ liệu gần phân phối chuẩn hơn
# 5. Chia dữ liệu thành từng chunk nhỏ để xử lý mà không cháy RAM, sau đó ghi nối tiếp vào file CSV mới


# --- 1. CẤU HÌNH ---
TRAIN_PATH = '/kaggle/input/datasets/hoangdang1711/test-and-train/train_no_label.csv'
TEST_PATH = '/kaggle/input/datasets/hoangdang1711/test-and-train/test_no_label.csv'
TARGET = 'label_detailed'
CHUNK_SIZE = 1000000 # Xử lý mỗi lần 1 triệu dòng

# --- 2. HỌC THÔNG SỐ (FIT) TRÊN 2 TRIỆU DÒNG MẪU ---
print("--- 🧠 Đang học thông số chuẩn hóa (Fit)... ---")
temp_df = pd.read_csv(TRAIN_PATH, nrows=2000000)
temp_df.columns = temp_df.columns.str.strip().str.replace(' ', '_').str.replace('.', '_')

le = LabelEncoder()
le.fit(temp_df[TARGET].astype(str))

X_temp = temp_df.drop(columns=[TARGET])
X_temp.replace([np.inf, -np.inf], np.nan, inplace=True)
X_temp.fillna(X_temp.median(), inplace=True)

rs = RobustScaler(copy=False)
X_temp_rs = rs.fit_transform(X_temp)

pt = PowerTransformer(method='yeo-johnson', standardize=True, copy=False)
pt.fit(X_temp_rs)

del temp_df, X_temp, X_temp_rs
gc.collect()

# --- 3. HÀM XỬ LÝ VÀ GHI FILE (CHIA ĐỂ TRỊ) ---
def process_data(input_path, output_name):
    print(f"--- ⚙️ Đang xử lý: {input_path} ---")
    if os.path.exists(output_name): os.remove(output_name)
    
    first_chunk = True
    # Đọc file theo chunk để không cháy RAM
    for chunk in pd.read_csv(input_path, chunksize=CHUNK_SIZE, engine='c'):
        chunk.columns = chunk.columns.str.strip().str.replace(' ', '_').str.replace('.', '_')
        
        # Tách nhãn và đặc trưng
        y = le.transform(chunk[TARGET].astype(str)).astype(np.int8)
        X = chunk.drop(columns=[TARGET])
        
        # Xử lý giá trị lỗi
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.fillna(X.median(), inplace=True)
        
        # Transform (Dùng thông số đã học)
        # Ép kiểu float32 để tiết kiệm RAM, sau đó transform
        X_final = pt.transform(rs.transform(X)).astype(np.float32)
        
        # Tạo DataFrame kết quả
        res_df = pd.DataFrame(X_final, columns=rs.feature_names_in_)
        res_df[TARGET] = y
        
        # Ghi nối tiếp vào file CSV
        # float_format='%.4f' giúp giảm dung lượng file xuống 50%
        res_df.to_csv(output_name, mode='a', index=False, header=first_chunk, float_format='%.4f')
        
        first_chunk = False
        print(f"   ✅ Đã xong {CHUNK_SIZE} dòng...")
        
        # Giải phóng bộ nhớ ngay lập tức
        del chunk, X, X_final, res_df, y
        gc.collect()

# --- 4. THỰC THI ---
process_data(TRAIN_PATH, 'train_full_preprocess.csv')
process_data(TEST_PATH, 'test_full_preprocess.csv')

# Lưu các công cụ hỗ trợ
joblib.dump(rs, 'robust_scaler.joblib')
joblib.dump(pt, 'power_transformer.joblib')
joblib.dump(le, 'label_encoder.joblib')

print("\n🚀 THÀNH CÔNG RỰC RỠ!")
print(f"File Train: {os.path.getsize('train_full_preprocess.csv') / 1e9:.2f} GB")
print(f"File Test: {os.path.getsize('test_full_preprocess.csv') / 1e9:.2f} GB")