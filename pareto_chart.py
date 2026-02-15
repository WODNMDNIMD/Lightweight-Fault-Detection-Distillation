import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import os

# ================= 数据准备 =================
data = {
    'Model': ['SVM', 'Random Forest', 'LightGBM', '1D-CNN', 'Wide MLP', 'Deep ResNet', 'Diamond (Ours)'],
    'Type': ['ML', 'ML', 'ML (SOTA)', 'DL', 'DL', 'DL', 'DL (Proposed)'],
    'Accuracy': [97.74, 99.02, 99.52, 97.74, 97.88, 97.55, 99.05],
    'Latency_ms': [0.4183, 15.7409, 1.191, 0.0165, 0.036, 0.0207, 0.0083],
}

df = pd.DataFrame(data)

# ================= 绘图配置 =================
# 设置中文字体 (防止中文乱码，如果不需要中文可去掉)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False 

plt.figure(figsize=(10, 7), dpi=150) 
sns.set_theme(style="whitegrid")

# 颜色与标记
colors = {'ML': '#3498db', 'ML (SOTA)': '#2980b9', 'DL': '#2ecc71', 'DL (Proposed)': '#e74c3c'}
markers = {'ML': 'o', 'ML (SOTA)': 's', 'DL': 'D', 'DL (Proposed)': '*'}

# ================= 绘制散点图 =================
ax = sns.scatterplot(
    data=df,
    x="Latency_ms", 
    y="Accuracy",
    hue="Type", style="Type",
    palette=colors, markers=markers,
    s=200, edgecolor='black', linewidth=1, alpha=0.9
)

# ================= 关键设置 =================
ax.set_xscale('log') # 对数坐标轴
plt.xlabel("Inference Latency (ms) [Log Scale]", fontsize=12, fontweight='bold')
plt.ylabel("Accuracy (%)", fontsize=12, fontweight='bold')
plt.ylim(97.0, 100.0) 

# ================= 添加标注 =================
for i in range(len(df)):
    model_name = df['Model'][i]
    x_pos = df['Latency_ms'][i]
    y_pos = df['Accuracy'][i]
    
    # 手动微调位置防止重叠
    xytext = (5, 5)
    ha = 'left'
    if model_name == '1D-CNN': xytext = (5, -15)
    elif model_name == 'Wide MLP': xytext = (5, -15)
    elif model_name == 'LightGBM': xytext = (-5, 5); ha = 'right'
    elif model_name == 'Diamond (Ours)': 
        xytext = (10, -5)
        model_name = "Diamond (Ours)\n[Optimal]"
        
    plt.annotate(model_name, (x_pos, y_pos), xytext=xytext, 
                 textcoords='offset points', ha=ha, fontsize=9, fontweight='bold')

# 绘制箭头
plt.annotate('Better (Faster & More Accurate)', 
             xy=(0.008, 99.8), xytext=(0.1, 98.5),
             arrowprops=dict(facecolor='gray', shrink=0.05, alpha=0.3),
             fontsize=10, color='gray')

plt.title("Accuracy vs. Latency Trade-off Comparison", fontsize=14, fontweight='bold', pad=20)
plt.legend(title='Model Type', loc='lower right', shadow=True)
plt.tight_layout()

# ================= 🔥 修复点：自动创建文件夹 =================
save_path = r"D:\shortessay\output\experiments\pareto_comparison.png"
# 如果文件夹不存在，自动创建
folder_path = os.path.dirname(save_path)
if not os.path.exists(folder_path):
    os.makedirs(folder_path)
    print(f"📂 已自动创建文件夹: {folder_path}")

plt.savefig(save_path, bbox_inches='tight')
print(f"✅ 高清对比图已保存至: {save_path}")