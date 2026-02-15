import numpy as np
import pandas as pd
from scipy import stats, signal
from scipy.stats import ks_2samp
from joblib import Parallel, delayed
from tqdm import tqdm
import os
import shutil
import warnings
import pywt 
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer # ⚠️ 唯一新增库：防止报错
import matplotlib.pyplot as plt

# =========================================================
# I. 全局配置
# =========================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False 
plt.switch_backend('Agg') 
warnings.filterwarnings('ignore', category=RuntimeWarning)

N_CORES = -1 
VISUALIZE_SAMPLES_RATE = 0.001 
SAMPLING_RATE = 12000 
RANDOM_STATE = 42

# =========================================================
# II. 特征提取器类 (FeatureExtractor) - 原汁原味
# =========================================================

class FeatureExtractor:
    def __init__(self, window_size, sampling_rate, visualization_dir):
        self.window_size = window_size
        self.sampling_rate = sampling_rate
        self.visualization_dir = visualization_dir
        self.tstks_viz_dir = os.path.join(visualization_dir, 'tstks_sliding_viz')
        
        # --- 滑动窗口 TSTKS 参数 ---
        self.sub_window_size = 256  
        self.step_size = 128        
        self.ks_threshold = 0.45    
        self.min_dist = 30          
        
        self._cleanup_old_viz()
        
        if not os.path.exists(self.tstks_viz_dir):
            os.makedirs(self.tstks_viz_dir)

    def _cleanup_old_viz(self):
        if os.path.exists(self.tstks_viz_dir):
            try: shutil.rmtree(self.tstks_viz_dir)
            except: pass
        os.makedirs(self.tstks_viz_dir)

    # --- 1. TSTKS 策略 III: 寻找最大 KS 差异点 ---
    def _tstks_strategy_iii_search(self, segment):
        n = len(segment)
        if n < 40: return -1, 0.0
        
        max_d = 0.0
        best_k = -1
        margin = 20
        search_range = range(margin, n - margin, 5) 
        
        for k in search_range:
            left_seq = segment[:k]
            right_seq = segment[k:]
            res = ks_2samp(left_seq, right_seq)
            d_statistic = res.statistic
            
            if d_statistic > max_d:
                max_d = d_statistic
                best_k = k
                
        return best_k, max_d

    # --- 2. 滑动窗口检测主逻辑 (含峰值对齐优化) ---
    def _detect_change_points_sliding(self, signal):
        detected_points = []
        detected_scores = [] 
        
        # 使用绝对值信号来辅助峰值对齐
        abs_signal = np.abs(signal)
        
        num_windows = (len(signal) - self.sub_window_size) // self.step_size + 1
        
        for i in range(num_windows):
            start_idx = i * self.step_size
            end_idx = start_idx + self.sub_window_size
            
            sub_segment = signal[start_idx:end_idx]
            
            # 1. 寻找统计突变点 (TSTKS)
            local_k, ks_score = self._tstks_strategy_iii_search(sub_segment)
            
            if local_k != -1 and ks_score > self.ks_threshold:
                global_idx = start_idx + local_k
                
                # 2. ⚠️ 峰值对齐优化
                search_radius = 30
                p_start = max(0, global_idx - search_radius)
                p_end = min(len(abs_signal), global_idx + search_radius)
                
                local_peak_idx = p_start + np.argmax(abs_signal[p_start:p_end])
                
                detected_points.append(local_peak_idx)
                detected_scores.append(ks_score)
        
        final_points, final_scores = self._filter_and_merge(detected_points, detected_scores)
        return final_points, final_scores

    def _filter_and_merge(self, points, scores):
        if not points: return [], []
        combined = sorted(zip(points, scores), key=lambda x: x[1], reverse=True)
        kept_points = []
        kept_scores = []
        
        for p, s in combined:
            is_close = False
            for kp in kept_points:
                if abs(p - kp) < self.min_dist:
                    is_close = True
                    break
            if not is_close:
                kept_points.append(p)
                kept_scores.append(s)
        
        if not kept_points: return [], []
        final_combined = sorted(zip(kept_points, kept_scores), key=lambda x: x[0])
        return zip(*final_combined)

    # --- 3. 提取特征 ---
    @staticmethod
    def _get_stats(data):
        if len(data) < 1: return [0] * 6
        std = np.std(data)
        skew = stats.skew(data) if std > 1e-9 else 0
        kurt = stats.kurtosis(data) if std > 1e-9 else 0
        return [np.mean(data), std, np.max(data), np.min(data), skew, kurt]

    def _extract_tstks_features_single(self, window, sample_index):
        # 1. 检测
        points, ks_scores = self._detect_change_points_sliding(window)
        
        # 2. 可视化
        if np.random.rand() < VISUALIZE_SAMPLES_RATE:
             self._visualize_sliding_detection(window, points, ks_scores, sample_index)

        tstks_features = []
        num_points = len(points)
        abs_window = np.abs(window)
        
        # A. 密度 (2)
        tstks_features.extend([num_points, num_points / self.window_size])
        
        # B. KS 强度 (6)
        if num_points > 0:
            tstks_features.extend(self._get_stats(np.array(ks_scores)))
        else:
            tstks_features.extend([0] * 6)
            
        # C. 物理幅度 (6)
        if num_points > 0:
            amplitudes = [abs_window[p] for p in points]
            tstks_features.extend(self._get_stats(np.array(amplitudes)))
        else:
            tstks_features.extend([0] * 6)
            
        # D. 周期 (6)
        if num_points > 1:
            distances = np.diff(points)
            tstks_features.extend(self._get_stats(distances))
        else:
            tstks_features.extend([0] * 6)

        return tstks_features # 20个

    # --- 4. WPT 能量特征 (4层 = 16特征) ---
    def _extract_wpt_features_single(self, window, decomposition_level=4, wavelet_name='db10'):
        expected_bands = 2**decomposition_level # 16
        if len(window) < 1: return np.zeros(expected_bands).tolist()
        try:
            wp = pywt.WaveletPacket(data=window, wavelet=wavelet_name, mode='symmetric', maxlevel=decomposition_level)
        except ValueError: return np.zeros(expected_bands).tolist()
        nodes = wp.get_level(decomposition_level, 'natural')
        band_energies = [np.sum(np.square(node.data)) for node in nodes]
        total_energy = np.sum(band_energies)
        if total_energy == 0: return np.zeros(expected_bands).tolist()
        
        if len(band_energies) < expected_bands:
             band_energies += [0] * (expected_bands - len(band_energies))
             
        return [e / total_energy for e in band_energies]

    # --- 5. TSF & FDF ---
    @staticmethod
    def _extract_time_domain_features_single(window):
        if len(window) < 1: return np.zeros(10).tolist()
        abs_window = np.abs(window)
        rms = np.sqrt(np.mean(window**2))
        if rms < 1e-8: return np.zeros(10).tolist()
        return [np.mean(window), np.std(window), rms, stats.skew(window), stats.kurtosis(window), 
                np.max(abs_window), np.max(abs_window) / rms, np.max(abs_window) / np.mean(abs_window), 
                rms / np.mean(abs_window), np.max(abs_window) / np.sqrt(np.mean(np.sqrt(abs_window)))]
    
    def _extract_frequency_domain_features_single(self, window):
        if len(window) < 1: return np.zeros(5).tolist()
        n, fs = len(window), self.sampling_rate
        fft_values = np.fft.fft(window)
        psd = np.abs(fft_values[:n // 2]) ** 2 / (n * fs)
        freqs = np.fft.fftfreq(n, 1/fs)[:n // 2]
        total_power = np.sum(psd)
        if total_power < 1e-8: return np.zeros(5).tolist()
        spectral_centroid = np.sum(freqs * psd) / total_power
        rms_freq = np.sqrt(np.sum(freqs**2 * psd) / total_power)
        spectral_variance = np.sqrt(np.sum((freqs - spectral_centroid)**2 * psd) / total_power)
        analytic_signal = signal.hilbert(window)
        amplitude_envelope = np.abs(analytic_signal)
        envelope_kurtosis = stats.kurtosis(amplitude_envelope) 
        fft_env = np.fft.fft(amplitude_envelope)
        psd_env = np.abs(fft_env[:n // 2]) ** 2 / (n * fs)
        envelope_peak_energy = np.max(psd_env) 
        return [spectral_centroid, rms_freq, spectral_variance, envelope_kurtosis, envelope_peak_energy]

    # --- 6. FFT 频谱特征 (Top-100) ---
    def _extract_fft_spectrum_features_single(self, window, top_n=100):
        if len(window) < 1: return np.zeros(top_n).tolist()
        fft_values = np.abs(np.fft.fft(window))
        positive_freqs = fft_values[:len(window)//2]
        if np.max(positive_freqs) > 1e-8:
            positive_freqs = positive_freqs / np.max(positive_freqs)
        if len(positive_freqs) >= top_n:
            spectrum_features = positive_freqs[:top_n]
        else:
            spectrum_features = np.pad(positive_freqs, (0, top_n - len(positive_freqs)))
        return spectrum_features.tolist()

    def _visualize_sliding_detection(self, window, points, scores, index):
        plt.figure(figsize=(12, 5))
        plt.plot(window, label='Signal', color='steelblue', linewidth=0.6)
        if scores:
            max_score = max(scores) if scores else 1.0
            for p, s in zip(points, scores):
                alpha = 0.3 + (s / max_score) * 0.7 
                plt.axvline(x=p, color='red', linestyle='--', alpha=alpha, linewidth=1.5)
                plt.text(p, np.max(window)*0.9, f'{s:.2f}', color='red', fontsize=8, rotation=90)
        plt.title(f'Sliding TSTKS Detection (Sample {index}, Points: {len(points)})')
        plt.xlabel('Index')
        plt.ylabel('Amplitude')
        plt.tight_layout()
        plt.savefig(os.path.join(self.tstks_viz_dir, f"sliding_tstks_{index}.png"))
        plt.close()

    def extract_and_fuse_features(self, windows):
        print(f"开始并行提取特征: TSTKS(20) + WPT(16) + TSF(10) + FDF(5) + FFT(100) = 151 维...")
        
        def _extract_combined(window, index):
            tstks = self._extract_tstks_features_single(window, index) # 20
            wpt = self._extract_wpt_features_single(window) # 16
            tsf = self._extract_time_domain_features_single(window) # 10
            fdf = self._extract_frequency_domain_features_single(window) # 5
            fft = self._extract_fft_spectrum_features_single(window) # 100
            return tstks + wpt + tsf + fdf + fft

        results = Parallel(n_jobs=N_CORES)(
            delayed(_extract_combined)(windows[i], i) 
            for i in tqdm(range(len(windows)), desc="提取特征")
        )
        
        # 🔥 关键修改：只加这一行，把 NaN/Inf 转为 0
        features = np.nan_to_num(np.array(results), nan=0.0, posinf=0.0, neginf=0.0)
        
        # 特征名称
        stat_suffixes = ['mean', 'std', 'max', 'min', 'skew', 'kurt']
        tstks_names = (['点数', '密度'] + [f'KS_{s}' for s in stat_suffixes] + [f'Amp_{s}' for s in stat_suffixes] + [f'Int_{s}' for s in stat_suffixes])
        wpt_names = [f'WPT_E{i+1}' for i in range(16)]
        tsf_names = ['均值', '标准差', 'RMS', '偏度', '峭度', '峰值', '峰值因子', '脉冲因子', '波形因子', '裕度因子']
        fdf_names = ['重心', 'RMS频', '带宽', '包络峭度', '包络能量']
        fft_names = [f'FFT_{i}' for i in range(100)]
        
        feature_names = tstks_names + wpt_names + tsf_names + fdf_names + fft_names
        
        print(f"\n特征提取完成。矩阵维度: {features.shape} (151 个特征)")
        return features, feature_names

# =========================================================
# III. 特征选择器 (FeatureSelector)
# =========================================================

class FeatureSelector:
    def __init__(self, output_viz_dir, random_state=RANDOM_STATE):
        self.random_state = random_state
        self.viz_dir = output_viz_dir
        try:
            self.model = XGBClassifier(
                n_estimators=100, use_label_encoder=False, eval_metric='mlogloss',
                random_state=random_state, device="cuda", tree_method="hist"
            )
            self.model.fit(np.array([[0]]), [0]) 
            print("✅ XGBoost GPU 加速已启用")
        except:
            print("⚠️ XGBoost GPU 初始化失败，回退到 CPU")
            self.model = XGBClassifier(
                n_estimators=100, use_label_encoder=False, eval_metric='mlogloss',
                random_state=random_state, n_jobs=N_CORES
            )

    def _normalize_features(self, features):
        scaler = StandardScaler()
        stds = features.std(axis=0)
        non_zero_std_cols = np.where(stds > 1e-8)[0]
        features_norm = np.zeros_like(features, dtype=float)
        if len(non_zero_std_cols) > 0:
            features_norm[:, non_zero_std_cols] = scaler.fit_transform(features[:, non_zero_std_cols])
        return features_norm

    def get_feature_ranking(self, features, labels, feature_names):
        # 🔥 关键修改：增加 Imputer 再次清洗，防止漏网之鱼
        imputer = SimpleImputer(strategy='mean')
        features = imputer.fit_transform(features)
        
        features_norm = self._normalize_features(features)
        X_train, X_val, y_train, y_val = train_test_split(
            features_norm, labels, test_size=0.3, random_state=self.random_state, stratify=labels
        )
        print("\n开始使用 XGBoost 评估特征重要性...")
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        importances = self.model.feature_importances_
        sorted_indices = np.argsort(importances)[::-1]
        
        feature_names_sorted = [feature_names[i] for i in sorted_indices]
        self._visualize_feature_importance(feature_names_sorted[:50], importances[sorted_indices][:50])
        return features_norm, feature_names_sorted, feature_names
    
    def select_top_k_features(self, features_norm, feature_names_sorted, k_select, original_names):
        name_to_index = {name: i for i, name in enumerate(original_names)}
        top_k_names = feature_names_sorted[:k_select]
        top_k_indices = [name_to_index[name] for name in top_k_names]
        print(f"\n最终选定 K={k_select} 个特征。")
        return features_norm[:, top_k_indices], top_k_names

    def _visualize_feature_importance(self, names, scores):
        plt.figure(figsize=(10, len(names) * 0.3 + 1))
        y_pos = np.arange(len(names))
        plt.barh(y_pos, scores, align='center', color='darkorange')
        plt.yticks(y_pos, names, fontsize=8)
        plt.gca().invert_yaxis()  
        plt.xlabel('XGBoost Feature Importance (Gain)')
        plt.title('Top 50 Feature Importance Ranking')
        save_path = os.path.join(self.viz_dir, 'xgboost_full_ranking.png')
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

# =========================================================
# IV. 迭代筛选 (10-Fold)
# =========================================================

def evaluate_feature_subset(X_subset, y, n_splits=10):
    model = SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_subset, y, cv=cv, scoring='accuracy', n_jobs=N_CORES)
    return np.mean(scores), np.std(scores)

def plot_selection_curve(results_df, output_dir):
    plt.figure(figsize=(12, 6))
    plt.plot(results_df['K_Features'], results_df['Mean_Accuracy'], 'b-o')
    plt.title('Iterative Feature Selection Curve')
    plt.xlabel('Number of Features (K)'); plt.ylabel('Accuracy')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'feature_selection_curve.png'))
    plt.close()

def iterative_feature_selection_evaluation(X_norm, y, all_feature_names, feature_names_sorted, output_viz_dir):
    results = []
    name_to_index = {name: i for i, name in enumerate(all_feature_names)}
    
    k_range_detailed = list(range(1, 51))
    k_range_coarse = list(range(55, len(feature_names_sorted) + 1, 5))
    k_values_to_test = k_range_detailed + k_range_coarse

    print(f"\n--- 启动迭代筛选 (10-Fold CV, Total {len(k_values_to_test)} steps) ---")
    
    for k in tqdm(k_values_to_test, desc="评估特征子集"):
        top_k_names = feature_names_sorted[:k]
        indices = [name_to_index[name] for name in top_k_names if name in name_to_index]
        if not indices: continue
        X_subset = X_norm[:, indices]
        mean_acc, std_acc = evaluate_feature_subset(X_subset, y, n_splits=10)
        results.append({'K_Features': k, 'Mean_Accuracy': mean_acc, 'Std_Accuracy': std_acc})
        
    results_df = pd.DataFrame(results).sort_values(by='Mean_Accuracy', ascending=False)
    plot_selection_curve(results_df.sort_values(by='K_Features'), output_viz_dir)
    return results_df

# =========================================================
# V. 主程序
# =========================================================

def main():
    PROCESSED_DATA_DIR = r"D:\shortessay\data\CWRU\Processed_Data"
    VISUALIZATION_OUTPUT_DIR = r"D:\shortessay\output\feature_viz"
    
    if not os.path.exists(VISUALIZATION_OUTPUT_DIR): os.makedirs(VISUALIZATION_OUTPUT_DIR)
    
    print("--- 启动特征工程流水线 (Sliding TSTKS + WPT4 + FFT100) ---")
    
    try:
        windows = np.load(os.path.join(PROCESSED_DATA_DIR, "cwru_all_windows.npy"))
        labels = np.load(os.path.join(PROCESSED_DATA_DIR, "cwru_all_labels.npy"))
    except FileNotFoundError:
        print("错误：未找到预处理数据文件。")
        return

    # 1. 提取
    extractor = FeatureExtractor(windows.shape[1], SAMPLING_RATE, VISUALIZATION_OUTPUT_DIR)
    features, feature_names = extractor.extract_and_fuse_features(windows)
    
    # 2. 排序
    selector = FeatureSelector(VISUALIZATION_OUTPUT_DIR)
    features_norm, feature_names_sorted, original_names = selector.get_feature_ranking(features, labels, feature_names)
    
    # 3. 筛选
    results_df = iterative_feature_selection_evaluation(features_norm, labels, original_names, feature_names_sorted, VISUALIZATION_OUTPUT_DIR)
    
    # 4. 结果
    best_k = int(results_df.iloc[0]['K_Features'])
    best_acc = results_df.iloc[0]['Mean_Accuracy']
    print(f"\n✨ 最佳特征数量 K={best_k}，平均准确率 {best_acc:.4f}")
    
    # 5. 保存特征矩阵
    features_final, best_feature_names = selector.select_top_k_features(features_norm, feature_names_sorted, best_k, original_names)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'final_features_selected.npy'), features_final)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'final_labels_selected.npy'), labels) 
    
    # --- 新增功能：打印并保存最佳特征名称列表 ---
    print(f"\n✅ 最终筛选出的 {best_k} 个最佳特征如下:")
    print("-" * 60)
    for i, name in enumerate(best_feature_names):
        print(f"{i+1:02d}. {name:<20}", end='\n' if (i+1) % 4 == 0 else '')
    if len(best_feature_names) % 4 != 0: print() 
    print("-" * 60)

    # 保存名称到 CSV
    selected_features_path = os.path.join(PROCESSED_DATA_DIR, 'selected_feature_names.csv')
    pd.DataFrame({
        'Rank': range(1, best_k + 1), 
        'Feature_Name': best_feature_names
    }).to_csv(selected_features_path, index=False, encoding='utf-8-sig')
    
    print(f"已将特征名称列表保存至: {selected_features_path}")
    print("最终特征矩阵已保存。")

if __name__ == '__main__':
    main()