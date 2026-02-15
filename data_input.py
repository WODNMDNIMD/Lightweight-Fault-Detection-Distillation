import os
import numpy as np
import torch
from scipy import signal, io
from tqdm import tqdm
import matplotlib.pyplot as plt
import warnings
import shutil

# 忽略 Scipy/Numpy 警告
warnings.filterwarnings('ignore', category=RuntimeWarning)
plt.switch_backend('Agg') 

# =========================================================
# I. 全局配置
# =========================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device for preprocessing: {DEVICE}")

CWRU_CONFIG = {
    'sampling_rate': 12000, 
    'window_size': 2048,   
    'overlap_ratio': 0.5,  
    'low_cut_freq': 500,   
    'high_cut_freq': 5000, 
    'filter_order': 3,     
}

# =========================================================
# II. CWRU 数据预处理器类 (10分类专用版)
# =========================================================

class CWRUDataProcessor:
    
    def __init__(self, raw_data_root, output_dir, config=CWRU_CONFIG, max_viz_files=3):
        self.raw_data_root = raw_data_root
        self.output_dir = output_dir
        self.fs = config['sampling_rate']
        self.window_size = config['window_size']
        self.overlap = int(self.window_size * config['overlap_ratio'])
        self.step = self.window_size - self.overlap
        self.low_cut = config['low_cut_freq']
        self.high_cut = config['high_cut_freq']
        self.order = config['filter_order']
        
        self.max_viz_files = max_viz_files
        self.viz_counter = 0
        self.viz_dir = os.path.join(output_dir, "preproc_viz")
        
        # 清理并重建可视化目录
        if os.path.exists(self.viz_dir):
            shutil.rmtree(self.viz_dir)
        os.makedirs(self.viz_dir)
            
        # ⚠️ 10分类标签映射 (关键配置)
        # 包含：正常(1) + 滚珠(3) + 内圈(3) + 外圈(3) = 10类
        self.label_map = {
            'Normal': 0, 'N0': 0, '97': 0, '98': 0, '99': 0, '100': 0,
            
            'B007': 1, '118': 1, '119': 1, '120': 1, '121': 1,
            'B014': 2, '185': 2, '186': 2, '187': 2, '188': 2,
            'B021': 3, '222': 3, '223': 3, '224': 3, '225': 3,
            
            'IR007': 4, '105': 4, '106': 4, '107': 4, '108': 4,
            'IR014': 5, '169': 5, '170': 5, '171': 5, '172': 5,
            'IR021': 6, '209': 6, '210': 6, '211': 6, '212': 6,
            
            'OR007': 7, '130': 7, '131': 7, '132': 7, '133': 7, '144': 7, # 包含不同位置的外圈
            'OR014': 8, '197': 8, '198': 8, '199': 8, '200': 8,
            'OR021': 9, '234': 9, '235': 9, '236': 9, '237': 9
        }

    # --- 数据加载 ---
    def _get_label_from_path(self, file_path):
        """通过文件名匹配标签，支持 CWRU 原始编号和描述性文件名"""
        filename = os.path.basename(file_path).upper()
        
        # 优先匹配特定字符串
        for key, label in self.label_map.items():
            # 简单的包含匹配
            if key.upper() in filename:
                return label
        return -1

    def _load_cwru_mat_file(self, file_path):
        try:
            mat_data = io.loadmat(file_path)
        except Exception: return None

        # 智能查找 DE (驱动端) 数据，其次 FE (风扇端)
        target_key = next((key for key in mat_data if '__' not in key and 'DE_TIME' in key.upper()), None)
        if not target_key:
            target_key = next((key for key in mat_data if '__' not in key and 'FE_TIME' in key.upper()), None)
        
        if target_key: return mat_data[target_key].flatten()
        return None

    # --- 信号处理 (禁用去噪) ---
    def _bandpass_filter_cpu(self, data_tensor):
        data_np = data_tensor.cpu().numpy()
        nyquist = 0.5 * self.fs
        low = self.low_cut / nyquist
        high = self.high_cut / nyquist
        
        if low >= high or high >= 1.0 or low <= 0.0: return data_tensor
             
        b, a = signal.butter(self.order, [low, high], btype='band')
        # copy() 修复 PyTorch 负步长问题
        filtered_np = signal.filtfilt(b, a, data_np).copy()
        
        filtered_tensor = torch.from_numpy(filtered_np).float().to(DEVICE)
        return filtered_tensor

    def _normalize_gpu(self, data_tensor):
        mean = torch.mean(data_tensor)
        std = torch.std(data_tensor)
        if std < 1e-8: return data_tensor
        return (data_tensor - mean) / std

    # --- 可视化 ---
    def _visualize_signal_processing(self, filename, original_data, filtered_data, final_window):
        if self.viz_counter >= self.max_viz_files: return

        plt.figure(figsize=(15, 12))
        N_plot = min(5000, len(original_data))
        t = np.arange(N_plot) / self.fs
        
        plt.subplot(3, 1, 1)
        plt.plot(t, original_data[:N_plot], label='Original', alpha=0.7)
        plt.plot(t, filtered_data[:N_plot], label='Filtered (No Denoise)', alpha=0.8, color='r')
        plt.title(f'{filename} - Signal Check')
        plt.legend()

        plt.subplot(3, 1, 2)
        N_fft = 2**int(np.log2(len(original_data)))
        freqs = np.fft.fftfreq(N_fft, 1/self.fs)
        plt.plot(freqs[:N_fft//2], np.abs(np.fft.fft(original_data[:N_fft]))[:N_fft//2])
        plt.axvspan(self.low_cut, self.high_cut, color='g', alpha=0.3)
        plt.title('Spectrum & Filter Band')
        plt.xlim(0, self.fs/2)
        
        plt.subplot(3, 1, 3)
        plt.plot(final_window, color='purple')
        plt.title('Final Segment (Normalized)')
        
        plt.tight_layout()
        save_path = os.path.join(self.viz_dir, f"preproc_viz_{self.viz_counter}_{filename.replace('.mat', '')}.png")
        plt.savefig(save_path)
        plt.close()
        self.viz_counter += 1

    # --- 核心处理逻辑 ---
    def process_file(self, file_path):
        label = self._get_label_from_path(file_path)
        if label == -1: return None 

        data = self._load_cwru_mat_file(file_path)
        # 数据长度必须大于窗口大小
        if data is None or len(data) < self.window_size: return None
        
        original_data_np = data.copy()
        data_tensor = torch.from_numpy(data).float().to(DEVICE)
        
        # ⚠️ 核心：直接使用原始数据，彻底禁用小波去噪
        denoised_tensor = data_tensor 
        
        # 滤波 + 归一化
        filtered_tensor = self._bandpass_filter_cpu(denoised_tensor)
        normalized_tensor = self._normalize_gpu(filtered_tensor)
        
        # 滑动窗口分段
        windows = normalized_tensor.unfold(0, self.window_size, self.step).permute(0, 1)
        
        # 可视化检查
        filename = os.path.basename(file_path)
        if self.viz_counter < self.max_viz_files:
            self._visualize_signal_processing(
                filename, 
                original_data_np, 
                filtered_tensor.cpu().numpy(), 
                windows[0].cpu().numpy()
            )
            
        labels = torch.full((windows.size(0),), label, dtype=torch.long, device=DEVICE)
        return windows.cpu().numpy(), labels.cpu().numpy()
        
    def run_preprocessing(self):
        """扫描并处理目录下所有匹配的 .mat 文件"""
        all_windows, all_labels = [], []
        
        # 递归获取所有 .mat 文件
        file_list = []
        for root, _, files in os.walk(self.raw_data_root):
            for f in files:
                if f.lower().endswith('.mat'):
                    file_list.append(os.path.join(root, f))
        
        if not file_list:
            print("❌ 未找到 .mat 文件，请检查路径！")
            return

        print(f"🔍 发现 {len(file_list)} 个文件，开始进行 10 分类预处理...")
        
        # 进度条处理
        for file_path in tqdm(file_list):
            result = self.process_file(file_path)
            if result:
                all_windows.append(result[0])
                all_labels.append(result[1])

        if not all_windows:
            print("❌ 未生成任何数据，请检查文件名是否符合 Label Map 规则。")
            return

        final_windows_np = np.concatenate(all_windows, axis=0)
        final_labels_np = np.concatenate(all_labels, axis=0)
        
        # 保存结果
        np.save(os.path.join(self.output_dir, "cwru_all_windows.npy"), final_windows_np)
        np.save(os.path.join(self.output_dir, "cwru_all_labels.npy"), final_labels_np)

        print("\n" + "="*50)
        print(f"✅ 预处理完成！")
        print(f"样本总数: {final_windows_np.shape[0]}")
        print(f"窗口大小: {self.window_size}")
        print(f"包含类别: {np.unique(final_labels_np)} (应为 0-9)")
        print("="*50)

if __name__ == '__main__':
    # ----------------------------------------------------
    # TODO: 请确认您的数据路径
    # ----------------------------------------------------
    CWRU_ROOT_DIR = r"D:\shortessay\data\CWRU" 
    PROCESSED_DATA_DIR = r"D:\shortessay\data\CWRU\Processed_Data"
    
    if not os.path.exists(PROCESSED_DATA_DIR):
        os.makedirs(PROCESSED_DATA_DIR)
        
    processor = CWRUDataProcessor(
        raw_data_root=CWRU_ROOT_DIR,
        output_dir=PROCESSED_DATA_DIR,
        config=CWRU_CONFIG,
        max_viz_files=5 # 可视化前5个文件看看
    )
    processor.run_preprocessing()