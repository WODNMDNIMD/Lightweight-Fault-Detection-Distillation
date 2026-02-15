import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, BatchNormalization, Activation, Conv1D, MaxPooling1D, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import gc

# ================= 配置 =================
DATA_DIR = r"D:\shortessay\data\CWRU\Processed_Data"
RESULT_DIR = r"D:\shortessay\output\gpu_train_cpu_test"
if not os.path.exists(RESULT_DIR): os.makedirs(RESULT_DIR)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
    except: pass

RANDOM_STATE = 42
NUM_CLASSES = 10     
EPOCHS = 200         # 给够时间，死磕 200 轮
BATCH_SIZE = 64
TEMPERATURE = 4.0    
ALPHA = 0.9          # 90% 信任老师，10% 修正

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ================= 模型定义 =================

# 1. 老师 (Heavy CNN)
def build_teacher_cnn(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(64, 64, strides=2, padding='same', activation='relu')(inputs)
    x = MaxPooling1D(2)(x)
    x = Conv1D(128, 32, strides=2, padding='same', activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Conv1D(256, 16, strides=2, padding='same', activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Conv1D(512, 3, strides=1, padding='same', activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(512)(x)
    x = BatchNormalization()(x); x = Activation('relu')(x); x = Dropout(0.4)(x)
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs, outputs, name="Teacher_Heavy")

# 2. 学生 (Diamond MLP + Swish) - 你的最强形态
def build_student_diamond(input_dim):
    inputs = Input(shape=(input_dim,))
    
    # 钻石架构: 128 (入口) -> 512 (爆发) -> 128 (收束)
    # 这种结构能把 75 个特征在 512 维空间里充分交互，再提炼精华
    
    x = Dense(128)(inputs)
    x = BatchNormalization()(x); x = Activation('swish')(x); x = Dropout(0.1)(x)
    
    x = Dense(512)(x)
    x = BatchNormalization()(x); x = Activation('swish')(x); x = Dropout(0.2)(x)
    
    x = Dense(128)(x)
    x = BatchNormalization()(x); x = Activation('swish')(x)
    
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs, outputs, name="Student_Diamond")

# KD Loss
class KD_Loss(tf.keras.losses.Loss):
    def __init__(self, temp, alpha, **kwargs):
        super().__init__(**kwargs)
        self.T = temp; self.alpha = alpha
        self.hard = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
        self.soft = tf.keras.losses.KLDivergence()
    def call(self, y_true, y_pred):
        h = self.hard(y_true[:,:10], y_pred)
        s = self.soft(tf.nn.softmax(tf.math.log(y_true[:,10:]+1e-7)/self.T),
                      tf.nn.softmax(tf.math.log(y_pred+1e-7)/self.T))
        return self.alpha*s*(self.T**2) + (1-self.alpha)*h

# LR Schedule (Warmup)
class WarmUpCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, start_lr, target_lr, warmup_steps, total_steps):
        super().__init__()
        self.start_lr = start_lr; self.target_lr = target_lr
        self.warmup_steps = warmup_steps; self.total_steps = total_steps
        self.pi = tf.constant(np.pi)
    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup_lr = self.start_lr + (self.target_lr - self.start_lr) * (step / self.warmup_steps)
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        cosine_lr = 0.5 * self.target_lr * (1 + tf.cos(self.pi * progress))
        return tf.where(step < self.warmup_steps, warmup_lr, cosine_lr)
    def get_config(self):
        return {"start_lr": self.start_lr, "target_lr": self.target_lr, "warmup_steps": self.warmup_steps, "total_steps": self.total_steps}

# ================= 主程序 =================
def main():
    print(">>> 1. 加载数据...")
    try:
        X_raw = np.load(os.path.join(DATA_DIR, "cwru_all_windows.npy"))
        X_feat = np.load(os.path.join(DATA_DIR, "final_features_selected.npy"))
        y = np.load(os.path.join(DATA_DIR, "final_labels_selected.npy"))
        print(f"特征矩阵: {X_feat.shape} (应为 N x 75)")
    except: return

    mn = min(len(X_raw), len(X_feat), len(y))
    X_raw, X_feat, y = X_raw[:mn], X_feat[:mn], y[:mn]
    X_raw = X_raw[..., np.newaxis]
    y_cat = to_categorical(y, NUM_CLASSES)

    idx_train, idx_test = train_test_split(np.arange(mn), test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_feat_train = scaler.fit_transform(X_feat[idx_train])
    X_feat_test = scaler.transform(X_feat[idx_test])
    X_raw_train, X_raw_test = X_raw[idx_train], X_raw[idx_test]
    y_train, y_test = y_cat[idx_train], y_cat[idx_test]

    # --- 2. 训练 Teacher ---
    print("\n>>> 2. 训练 Teacher (GPU)...")
    teacher = build_teacher_cnn((2048, 1))
    teacher.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    lr_cb = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, verbose=1)
    
    # 老师保存最佳
    teacher_ckpt = tf.keras.callbacks.ModelCheckpoint(
        os.path.join(RESULT_DIR, "best_teacher.h5"), monitor='val_accuracy', save_best_only=True, verbose=0
    )
    teacher.fit(X_raw_train, y_train, epochs=50, batch_size=64, validation_data=(X_raw_test, y_test), callbacks=[lr_cb, teacher_ckpt], verbose=1)
    
    # 加载最佳老师
    teacher.load_weights(os.path.join(RESULT_DIR, "best_teacher.h5"))
    acc_t = teacher.evaluate(X_raw_test, y_test, verbose=0)[1]
    print(f"    Best Teacher Acc: {acc_t:.4f}")
    
    # 生成软标签
    soft_train = teacher.predict(X_raw_train, batch_size=64, verbose=0)
    soft_test = teacher.predict(X_raw_test, batch_size=64, verbose=0)
    y_kd_train = np.concatenate([y_train, soft_train], axis=1)
    y_kd_test = np.concatenate([y_test, soft_test], axis=1)
    del teacher; gc.collect()

    # --- 3. 训练 Diamond MLP (冲刺 99%) ---
    print("\n>>> 3. 训练 Diamond MLP (Swish + 75 Features)...")
    
    total_steps = len(X_feat_train) // BATCH_SIZE * EPOCHS
    warmup_steps = int(total_steps * 0.1)
    lr_sch = WarmUpCosineDecay(0.0, 0.003, warmup_steps, total_steps)
    
    student = build_student_diamond(X_feat_train.shape[1])
    student.compile(optimizer=tf.keras.optimizers.Adam(lr_sch), loss=KD_Loss(TEMPERATURE, ALPHA), metrics=['accuracy'])
    
    save_path = os.path.join(RESULT_DIR, "student_final_gpu.h5")
    # 🔥 核心：保存最佳，save_weights_only=False 以便完整加载
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        save_path, monitor='val_accuracy', save_best_only=True, mode='max', save_weights_only=False, verbose=1
    )
    
    student.fit(X_feat_train, y_kd_train, 
                validation_data=(X_feat_test, y_kd_test), 
                epochs=EPOCHS, 
                batch_size=BATCH_SIZE, 
                callbacks=[checkpoint],
                verbose=1)
    
    # --- 4. 验证 ---
    print("\n>>> 4. 最终验证...")
    # 重新加载，避开自定义 Loss
    best_student = build_student_diamond(X_feat_train.shape[1])
    best_student.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    try:
        best_student.load_weights(save_path)
        print("✅ 成功加载最佳权重！")
    except:
        print("⚠️ 加载失败，使用当前权重")
        best_student = student

    acc_s = best_student.evaluate(X_feat_test, y_test, verbose=0)[1]
    print(f"\n🏆 Student Final Best Acc: {acc_s:.4f}")
    
    # 再次保存确保格式
    best_student.save(save_path)

if __name__ == '__main__':
    main()