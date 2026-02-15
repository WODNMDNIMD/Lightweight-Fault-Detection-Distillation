import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import os

# ================= 配置 =================
DATA_DIR = r"D:\shortessay\data\CWRU\Processed_Data"
# 自动搜索 CSV
SEARCH_DIRS = [r"D:\shortessay\output\feature_viz", r"D:\shortessay\data\CWRU\Processed_Data"]
POSSIBLE_NAMES = ["best_features_list.csv", "selected_features_list.csv", "selected_feature_names.csv"]
RESULT_DIR = r"D:\shortessay\output\experiments"

if not os.path.exists(RESULT_DIR): os.makedirs(RESULT_DIR)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False 

def find_csv_path():
    for d in SEARCH_DIRS:
        for name in POSSIBLE_NAMES:
            full_path = os.path.join(d, name)
            if os.path.exists(full_path): return full_path
    return None

def main():
    print("🚀 [实验二] 多级特征消融实验 (修复版)...")
    
    # 1. 加载数据
    try:
        X = np.load(os.path.join(DATA_DIR, "final_features_selected.npy"))
        y = np.load(os.path.join(DATA_DIR, "final_labels_selected.npy"))
        
        csv_path = find_csv_path()
        if csv_path is None:
            print("❌ 找不到特征名文件！")
            return
        
        feat_df = pd.read_csv(csv_path)
        # 统一列名
        if 'Feature_Name' in feat_df.columns: feat_names = feat_df['Feature_Name'].values
        elif 'Feature' in feat_df.columns: feat_names = feat_df['Feature'].values
        else: feat_names = feat_df.iloc[:, 0].values

        # 清洗数据
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        imputer = SimpleImputer(strategy='mean')
        X = imputer.fit_transform(X)
        # RF 不需要 StandardScaler，但保留也无害
        
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    # 2. 定义特征组 (Indices)
    time_keywords = ['Mean', 'Std', 'RMS', 'Skew', 'Kurt', 'Peak', 'Crest', 'Impulse', 'Shape', 'Margin']
    freq_keywords = ['FFT_', 'Centroid', 'RMS_Freq', 'Env_'] 
    
    idx_level1 = [] # Level 1: Time Only
    idx_level2 = [] # Level 2: Time + FFT (No WPT/TSTKS)
    idx_level3 = list(range(len(feat_names))) # Level 3: All (Ours)
    
    for i, name in enumerate(feat_names):
        # Level 1: 时域
        if any(k in name for k in time_keywords) and 'FFT' not in name:
            idx_level1.append(i)
            
        # Level 2: 时域 + 频域 (排除 WPT, TSTKS, Hjorth)
        is_basic = any(k in name for k in time_keywords) or any(k in name for k in freq_keywords)
        is_advanced = any(k in name for k in ['WPT_', 'Points', 'KS_', 'Hjorth', 'Complexity', 'ZeroCross', 'Mobility', 'Activity'])
        
        if is_basic and not is_advanced:
            idx_level2.append(i)
    
    # Level 2 包含 Level 1
    idx_level2 = list(set(idx_level1 + idx_level2))
    
    print("-" * 60)
    print(f"🔹 Level 1 (Time Domain):  {len(idx_level1)} features")
    print(f"🔹 Level 2 (Time + FFT):   {len(idx_level2)} features")
    print(f"🔸 Level 3 (Ours - Full):  {len(idx_level3)} features")
    print("-" * 60)
    
    # 兜底防止空列表
    if len(idx_level1) == 0: idx_level1 = list(range(min(10, len(feat_names))))
    if len(idx_level2) == 0: idx_level2 = list(range(min(30, len(feat_names))))

    # 3. 跑分 (RF)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    # 使用简单 Key 存储结果，避免 f-string 报错
    results_map = {}
    
    print("\n🏃‍♂️ Testing Level 1 (Time Only)...")
    s1 = cross_val_score(clf, X[:, idx_level1], y, cv=cv, n_jobs=-1)
    results_map['L1'] = np.mean(s1)
    
    print("🏃‍♂️ Testing Level 2 (Time + FFT)...")
    s2 = cross_val_score(clf, X[:, idx_level2], y, cv=cv, n_jobs=-1)
    results_map['L2'] = np.mean(s2)
    
    print("🏃‍♂️ Testing Level 3 (Ours)...")
    s3 = cross_val_score(clf, X[:, idx_level3], y, cv=cv, n_jobs=-1)
    results_map['L3'] = np.mean(s3)
    
    # 4. 打印结果 (这里不再会有 SyntaxError)
    print("\n" + "="*40)
    print(f"1️⃣ Level 1 Acc: {results_map['L1']*100:.2f}%")
    print(f"2️⃣ Level 2 Acc: {results_map['L2']*100:.2f}%")
    print(f"3️⃣ Level 3 Acc: {results_map['L3']*100:.2f}%")
    
    # 计算提升
    improvement = (results_map['L3'] - results_map['L2']) * 100
    print(f"📈 最终提升 (vs FFT): +{improvement:.2f}%")
    print("="*40)
    
    # 5. 画图
    plt.figure(figsize=(9, 6), dpi=120)
    
    # 绘图用的标签 (在这里加换行符没问题)
    labels = ['Time Domain\n(Basic)', 'Time + FFT\n(Traditional)', 'Proposed\n(Multi-Domain)']
    vals = [results_map['L1']*100, results_map['L2']*100, results_map['L3']*100]
    colors = ['#bdc3c7', '#95a5a6', '#e74c3c'] 
    
    bars = plt.bar(labels, vals, color=colors, width=0.5, edgecolor='black')
    
    # 动态Y轴
    plt.ylim(min(vals)-3, 100.5)
    plt.ylabel("Accuracy (%)", fontsize=12, fontweight='bold')
    plt.title("Stepwise Feature Contribution Analysis", fontsize=14, fontweight='bold')
    
    # 连线
    plt.plot(labels, vals, 'k--', marker='o', alpha=0.5)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                 f'{height:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
    save_path = os.path.join(RESULT_DIR, "stepwise_ablation.png")
    plt.savefig(save_path, bbox_inches='tight')
    print(f"✅ 阶梯对比图已保存: {save_path}")

if __name__ == '__main__':
    main()