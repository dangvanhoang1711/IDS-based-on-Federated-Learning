import pandas as pd
import numpy as np
import tensorflow as tf
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dense, Concatenate, Flatten, Reshape, Dropout
from tensorflow.keras.utils import to_categorical
import gc

# 1. CẤU HÌNH & ĐỌC DỮ LIỆU
TRAIN_PATH = 'train_70_full.csv'  
TEST_PATH = 'test_30_full.csv'

def load_and_preprocess(path):
    df = pd.read_csv(path)
    X = df.drop(columns=['label_category', 'label_detailed'])
    y = df['label_detailed']
    
    # Giải phóng bộ nhớ df gốc
    del df
    gc.collect()
    return X, y

print("--- Đang tải dữ liệu ---")
X_train, y_train = load_and_preprocess(TRAIN_PATH)
X_test, y_test = load_and_preprocess(TEST_PATH)

# Mã hóa nhãn (Label Encoding)
encoder = LabelEncoder()
y_train_enc = encoder.fit_transform(y_train)
y_test_enc = encoder.transform(y_test)
num_classes = len(encoder.classes_)

print("Đang dọn dẹp giá trị vô cùng và NaN...")

# Thay thế giá trị vô cùng (inf) bằng NaN
X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

X_train.fillna(X_train.mean(), inplace=True)
X_test.fillna(X_test.mean(), inplace=True)

X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

# Chuẩn hóa dữ liệu (StandardScaler) 
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype('float32')
X_test = scaler.transform(X_test).astype('float32')

# NHÁNH XGBOOST: TRÍCH XUẤT ĐẶC TRƯNG (FEATURE SELECTION)
print("--- Đang chạy nhánh XGBoost để lọc đặc trưng ---")
#  ta lấy mẫu 10% dữ liệu để XGBoost học Feature Importance
sample_size = int(len(X_train) * 0.1)
xgb_selector = XGBClassifier(n_estimators=50, max_depth=5, tree_method='hist', device='cuda' if tf.config.list_physical_devices('GPU') else 'cpu')
xgb_selector.fit(X_train[:sample_size], y_train_enc[:sample_size])

# Lấy ra Top 20 đặc trưng quan trọng nhất theo sơ đồ (Threshold Selection)
importances = xgb_selector.feature_importances_
top_indices = np.argsort(importances)[-20:] 

# Trích xuất tập con đặc trưng (Feature Subset)
X_train_xgb = X_train[:, top_indices]
X_test_xgb = X_test[:, top_indices]

print(f"Đã chọn {len(top_indices)} đặc trưng quan trọng nhất từ XGBoost.")

# XÂY DỰNG MÔ HÌNH HYBRID (CNN + XGB_SUBSET -> LSTM)
print("--- Đang khởi tạo mô hình Hybrid ---")

# Đầu vào cho nhánh CNN (Toàn bộ đặc trưng)
input_cnn = Input(shape=(X_train.shape[1], 1), name='Input_CNN')
# Đầu vào cho nhánh XGBoost (Chỉ 20 đặc trưng quan trọng)
input_xgb = Input(shape=(len(top_indices),), name='Input_XGB')

# --- Nhánh CNN (Trích xuất không gian) ---
cnn = Conv1D(64, kernel_size=3, activation='relu')(input_cnn)
cnn = MaxPooling1D(pool_size=2)(cnn)
cnn = Flatten()(cnn)
cnn = Dense(32, activation='relu')(cnn)

# --- Hợp nhất (Feature Fusion) ---
# Gộp kết quả của CNN và các đặc trưng từ XGBoost lại
merged = Concatenate()([cnn, input_xgb])

# --- Nhánh LSTM (Ghi nhớ chuỗi/Thời gian) ---
# LSTM yêu cầu đầu vào 3D (batch, timesteps, features)
reshaped = Reshape((1, merged.shape[1]))(merged)
lstm = LSTM(50, return_sequences=False)(reshaped)
lstm = Dropout(0.2)(lstm)

# --- Tầng phân loại cuối cùng ---
output = Dense(num_classes, activation='softmax', name='Output')(lstm)

model = Model(inputs=[input_cnn, input_xgb], outputs=output)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.summary()

# 4. HUẤN LUYỆN MÔ HÌNH
# Reshape X cho CNN (batch, features, 1)
X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print("--- Bắt đầu huấn luyện mô hình Hybrid ---")
history = model.fit(
    [X_train_cnn, X_train_xgb], y_train_enc,
    epochs=5, 
    batch_size=1024, 
    validation_split=0.1,
    verbose=1
)

# ĐÁNH GIÁ KẾT QUẢ
from sklearn.metrics import classification_report

print("--- Đang đánh giá trên tập Test 30% ---")
y_pred = model.predict([X_test_cnn, X_test_xgb], batch_size=2048)
y_pred_classes = np.argmax(y_pred, axis=1)

print(classification_report(y_test_enc, y_pred_classes, target_names=encoder.classes_))

# Lưu mô hình
model.save('hybrid_ids_model.h5')
print("Đã lưu mô hình thành công!")