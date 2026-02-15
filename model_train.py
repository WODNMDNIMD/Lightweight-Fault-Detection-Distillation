import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import time

# =========================================================
# I. 全局配置 (优化版)
# =========================================================
RANDOM_STATE = 42
NUM_CLASSES = 4      # 根据您的 final_labels_selected.npy 确定 (通常为 4 或 10)
EPOCHS = 200         # 增加训练轮次，确保充分收敛
BATCH_SIZE = 64
TEMPERATURE = 6.0    # 提高温度，使软标签分布更平滑，易于模仿
ALPHA = 0.95         # 极其信任教师模型 (95% 权重给软标签)

# 确保结果可复现
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# =========================================================
# II. 知识蒸馏损失函数
# =========================================================
class KnowledgeDistillationLoss(tf.keras.losses.Loss):
    def __init__(self, temp, alpha, **kwargs):
        super().__init__(**kwargs)
        self.T = temp
        self.alpha = alpha
        self.hard_loss_fn = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
        self.soft_loss_fn = tf.keras.losses.KLDivergence()

    def call(self, y_true, y_pred):
        # y_true 拼接了 [硬标签(C维), 软标签(C维)]
        y_true_hard = y_true[:, :NUM_CLASSES]
        y_true_soft = y_true[:, NUM_CLASSES:]
        
        hard_loss = self.hard_loss_fn(y_true_hard, y_pred)
        
        # 软标签蒸馏 (使用温度 T 平滑)
        y_pred_soft = tf.nn.softmax(tf.math.log(y_pred + 1e-7) / self.T)
        y_true_soft_temp = tf.nn.softmax(tf.math.log(y_true_soft + 1e-7) / self.T)
        
        soft_loss = self.soft_loss_fn(y_true_soft_temp, y_pred_soft)
        
        # 联合损失: (1-alpha)*L_hard + alpha*(T^2)*L_soft
        return self.alpha * soft_loss * (self.T ** 2) + (1 - self.alpha) * hard_loss

# =========================================================
# III. 模型构建 (教师 CNN & 学生 DNN)
# =========================================================

def build_teacher_cnn(input_shape):
    """教师模型：处理原始信号的 1D-CNN (高性能天花板)"""
    inputs = Input(shape=input_shape)
    
    # 卷积层提取时域特征
    x = Conv1D(16, 64, strides=2, activation='relu', padding='same')(inputs)
    x = MaxPooling1D(2)(x)
    x = Conv1D(32, 32, strides=2, activation='relu', padding='same')(x)
    x = MaxPooling1D(2)(x)
    x = Conv1D(64, 16, strides=2, activation='relu', padding='same')(x)
    x = MaxPooling1D(2)(x)
    
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_student_dnn_optimized(input_dim):
    """
    升级版学生模型：更深、更宽的 DNN。
    虽然参数量比 CNN 少，但拟合能力足以吸收教师的知识。
    """
    model = Sequential([
        # 输入层 + 第一隐层 (宽)
        Dense(512, input_shape=(input_dim,), use_bias=False),
        BatchNormalization(), # 加速收敛，防止过拟合
        tf.keras.layers.Activation('relu'),
        Dropout(0.3),
        
        # 第二隐层
        Dense(256, use_bias=False),
        BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        Dropout(0.3),
        
        # 第三隐层
        Dense(128, activation='relu'),
        
        # 输出层
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # 使用较小的学习率进行精细微调
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), 
        loss=KnowledgeDistillationLoss(TEMPERATURE, ALPHA),
        metrics=['accuracy']
    )
    return model

# =========================================================
# IV. 主训练流程 (混合蒸馏)
# =========================================================

def run_hybrid_distillation(data_dir):
    print("--- 1. 加载数据 ---")
    # 原始信号 (给教师)
    raw_path = os.path.join(data_dir, "cwru_all_windows.npy")
    # 特征数据 (给学生)
    feat_path = os.path.join(data_dir, "final_features_selected.npy")
    # 标签 (用于对齐和验证)
    label_path = os.path.join(data_dir, "final_labels_selected.npy") 
    
    if not os.path.exists(feat_path) or not os.path.exists(label_path):
        print("错误：找不到特征文件或标签文件，请先运行特征提取脚本。")
        return

    X_raw = np.load(raw_path)
    X_feat = np.load(feat_path)
    y = np.load(label_path)
    
    # 确保数据对齐 (如果特征提取时进行了筛选，原始数据也要对应截断)
    if len(y) != len(X_raw):
        print(f"⚠️ 警告: 标签数({len(y)})与原始数据({len(X_raw)})不一致，正在截断原始数据以对齐...")
        X_raw = X_raw[:len(y)] 
    
    print(f"样本总数: {len(y)}")
    print(f"教师输入形状 (原始): {X_raw.shape}")
    print(f"学生输入形状 (特征): {X_feat.shape} (K={X_feat.shape[1]})")

    # 预处理
    # 1. 原始信号需增加通道维度 (N, 2048) -> (N, 2048, 1)
    X_raw = X_raw[..., np.newaxis]
    
    # 2. 特征数据标准化
    scaler = StandardScaler()
    X_feat = scaler.fit_transform(X_feat)
    
    # 3. 标签独热编码
    y_cat = to_categorical(y, num_classes=NUM_CLASSES)
    
    # 关键：使用相同的随机种子切分，保证教师和学生看到的是同一批样本
    indices = np.arange(len(y))
    idx_train, idx_test, y_train, y_test = train_test_split(indices, y_cat, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    
    # 切分数据
    X_raw_train, X_raw_test = X_raw[idx_train], X_raw[idx_test]
    X_feat_train, X_feat_test = X_feat[idx_train], X_feat[idx_test]
    
    print("\n--- 2. 训练教师模型 (1D-CNN, Input: Raw Signal) ---")
    teacher = build_teacher_cnn(input_shape=(X_raw.shape[1], 1))
    
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)
    
    t_start = time.time()
    teacher.fit(
        X_raw_train, y_train,
        validation_data=(X_raw_test, y_test),
        epochs=50, batch_size=BATCH_SIZE,
        callbacks=[early_stop], verbose=2
    )
    t_acc = teacher.evaluate(X_raw_test, y_test, verbose=0)[1]
    print(f"✅ 教师模型准确率 (天花板): {t_acc:.4f} (耗时 {time.time()-t_start:.1f}s)")
    
    print("\n--- 3. 生成软标签 (知识提取) ---")
    # 教师对训练集生成软标签
    soft_labels_train = teacher.predict(X_raw_train)
    # 教师对测试集生成软标签 (用于验证 KD loss)
    soft_labels_test = teacher.predict(X_raw_test)
    
    # 拼接硬标签和软标签作为学生的目标
    y_kd_train = np.concatenate([y_train, soft_labels_train], axis=1)
    y_kd_test = np.concatenate([y_test, soft_labels_test], axis=1)
    
    print("\n--- 4. 训练学生模型 (Optimized DNN, Input: Features) ---")
    # 使用升级后的学生模型
    student = build_student_dnn_optimized(input_dim=X_feat.shape[1])
    
    # 学习率衰减策略
    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
    
    s_start = time.time()
    student.fit(
        X_feat_train, y_kd_train,
        validation_data=(X_feat_test, y_kd_test),
        epochs=EPOCHS, 
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, lr_scheduler], 
        verbose=2
    )
    
    # 最终评估 (重新编译以计算纯准确率)
    student.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    s_loss, s_acc = student.evaluate(X_feat_test, y_test, verbose=0)
    
    print("\n=============================================")
    print(f"🎉 最终实验结果 (优化版)")
    print(f"教师模型 (Raw Signal): {t_acc:.4f}")
    print(f"学生模型 (Features):   {s_acc:.4f}")
    print(f"性能保留率: {s_acc/t_acc*100:.2f}%")
    print(f"学生训练耗时: {time.time()-s_start:.1f}s")
    print("=============================================")
    
    # 保存
    save_dir = os.path.join(data_dir, "..", "KD_Output")
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    
    student.save(os.path.join(save_dir, "final_student_optimized.h5"))
    print(f"最终学生模型已保存至: {save_dir}")

if __name__ == '__main__':
    # 请根据您的实际路径修改
    PROCESSED_DATA_DIR = r"D:\shortessay\data\CWRU\Processed_Data"
    
    run_hybrid_distillation(PROCESSED_DATA_DIR)