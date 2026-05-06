import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from scipy.cluster import hierarchy
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

def clean_dataset(df):
    X = df.drop(['label_category', 'label_detailed'], axis=1)
    y = df['label_detailed']
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)
    X = X.loc[:, X.nunique() > 1]
    return X.astype('float32'), y

def perform_hierarchical_selection(X, threshold=0.8):
    corr = spearmanr(X).correlation
    corr = np.nan_to_num(corr)
    corr_linkage = hierarchy.ward(corr)
    cluster_ids = hierarchy.fcluster(corr_linkage, threshold, criterion='distance')
    cluster_id_to_feature_ids = pd.Series(range(len(cluster_ids))).groupby(cluster_ids).first()
    selected_features = X.columns[cluster_id_to_feature_ids].tolist()
    
    plt.figure(figsize=(12, 8))
    hierarchy.dendrogram(corr_linkage, labels=X.columns, leaf_rotation=90)
    plt.axhline(y=threshold, color='r', linestyle='--')
    plt.title("Hierarchical Clustering Dendrogram")
    plt.tight_layout()
    plt.show()
    return selected_features

# --- BƯỚC NẠP DỮ LIỆU ---
df_train_raw = pd.read_csv('train_70_full.csv')
df_test_raw = pd.read_csv('test_30_full.csv')

# Lấy mẫu 20% từ mỗi file để giảm tải tài nguyên (giữ nguyên Stratified)
from sklearn.model_selection import train_test_split

# Lấy mẫu 20% cho tập train
df_train, _ = train_test_split(
    df_train_raw, 
    train_size=0.2, 
    stratify=df_train_raw['label_detailed'], 
    random_state=42
)

# Lấy mẫu 20% cho tập test
df_test, _ = train_test_split(
    df_test_raw, 
    train_size=0.2, 
    stratify=df_test_raw['label_detailed'], 
    random_state=42
)

# Tiền xử lý
X_train_pre, y_train_pre = clean_dataset(df_train)
X_test_pre, y_test_pre = clean_dataset(df_test)

# Lọc đặc trưng dựa trên tập Train
selected_cols = perform_hierarchical_selection(X_train_pre)
X_train = X_train_pre[selected_cols]
X_test = X_test_pre[selected_cols]

print(f"Số lượng đặc trưng được chọn: {len(selected_cols)}")

# Mã hóa nhãn
le = LabelEncoder()
y_train = le.fit_transform(y_train_pre)
y_test = le.transform(y_test_pre)

# Huấn luyện CatBoost
cat_model = CatBoostClassifier(
    iterations=500,
    learning_rate=0.1,
    depth=6,
    loss_function='MultiClass',
    verbose=100,
    random_seed=42,
    task_type='CPU'
)

cat_model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

# Đánh giá
y_pred = cat_model.predict(X_test)
print(f"\nAccuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion Matrix
plt.figure(figsize=(15, 12))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues')
plt.show()