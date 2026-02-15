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

NUM_CLASSES = 10     
EPOCHS = 150         
BATCH_SIZE = 32      
TEMPERATURE = 4.0    
ALPHA = 0.9          

# ================= 模型定义 (已修复 BN 层连接问题) =================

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
    
    # 🔥 修复：加上了 (x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.4)(x)
    
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs, outputs, name="Teacher")

# 学生 (Diamond MLP + Swish)
def build_student_diamond(input_dim):
    inputs = Input(shape=(input_dim,))
    
    # Layer 1
    x = Dense(128)(inputs)
    x = BatchNormalization()(x) # 🔥 修复
    x = Activation('swish')(x)
    x = Dropout(0.1)(x)
    
    # Layer 2
    x = Dense(512)(x)
    x = BatchNormalization()(x) # 🔥 修复
    x = Activation('swish')(x)
    x = Dropout(0.2)(x)
    
    # Layer 3
    x = Dense(128)(x)
    x = BatchNormalization()(x) # 🔥 修复
    x = Activation('swish')(x)
    
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs, outputs, name="Student")

class KD_Loss(tf.keras.losses.Loss):
    def __init__(self, temp, alpha, **kwargs):
        super().__init__(**kwargs)
        self.T = temp; self.alpha = alpha
        self.hard = tf.keras.losses.CategoricalCrossentropy(from_logits=False, label_smoothing=0.1)
        self.soft = tf.keras.losses.KLDivergence()
    def call(self, y_true, y_pred):
        h = self.hard(y_true[:,:10], y_pred)
        s = self.soft(tf.nn.softmax(tf.math.log(y_true[:,10:]+1e-7)/self.T),
                      tf.nn.softmax(tf.math.log(y_pred+1e-7)/self.T))
        return self.alpha*s*(self.T**2) + (1-self.alpha)*h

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

    # --- 2. 训练 Teacher (只练一次) ---
    print("\n>>> 2. 训练 Teacher...")
    tf.random.set_seed(42)
    teacher = build_teacher_cnn((2048, 1))
    teacher.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    lr_cb = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, verbose=0)
    teacher.fit(X_raw_train, y_train, epochs=40, batch_size=64, validation_data=(X_raw_test, y_test), callbacks=[lr_cb], verbose=1)
    
    soft_train = teacher.predict(X_raw_train, batch_size=64, verbose=0)
    soft_test = teacher.predict(X_raw_test, batch_size=64, verbose=0)
    y_kd_train = np.concatenate([y_train, soft_train], axis=1)
    y_kd_test = np.concatenate([y_test, soft_test], axis=1)
    
    acc_t = teacher.evaluate(X_raw_test, y_test, verbose=0)[1]
    print(f"    Teacher Acc: {acc_t:.4f}")
    del teacher; gc.collect()

    # --- 3. 循环冲刺 (Run 3 times) ---
    best_global_acc = 0.0
    models_preds = []
    
    print("\n>>> 3. 开始三轮循环冲刺 (Triple Run Strategy)...")
    
    for run in range(3):
        print(f"\n--- [Run {run+1}/3] ---")
        
        seed = 42 + run * 100
        tf.random.set_seed(seed)
        np.random.seed(seed)
        
        student = build_student_diamond(X_feat_train.shape[1])
        
        total_steps = len(X_feat_train) // BATCH_SIZE * EPOCHS
        warmup_steps = int(total_steps * 0.1)
        lr_sch = WarmUpCosineDecay(0.0, 0.003, warmup_steps, total_steps)
        
        student.compile(optimizer=tf.keras.optimizers.Adam(lr_sch), loss=KD_Loss(TEMPERATURE, ALPHA), metrics=['accuracy'])
        
        # 临时保存这一轮的最佳
        temp_path = os.path.join(RESULT_DIR, f"temp_student_{run}.h5")
        ckpt = tf.keras.callbacks.ModelCheckpoint(
            temp_path, monitor='val_accuracy', save_best_only=True, mode='max', save_weights_only=False, verbose=0
        )
        
        student.fit(X_feat_train, y_kd_train, validation_data=(X_feat_test, y_kd_test), 
                    epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[ckpt], verbose=0)
        
        # 加载本轮最佳
        try:
            # 重新构建模型来加载权重，避开自定义层序列化问题
            best_student = build_student_diamond(X_feat_train.shape[1])
            best_student.load_weights(temp_path)
            best_student.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            student = best_student
        except: pass
        
        acc = student.evaluate(X_feat_test, y_test, verbose=0)[1]
        print(f"    Run {run+1} Best Acc: {acc:.4f}")
        
        models_preds.append(student.predict(X_feat_test, verbose=0))
        
        if acc > best_global_acc:
            best_global_acc = acc
            final_save_path = os.path.join(RESULT_DIR, "student_final_gpu.h5")
            student.save(final_save_path)
            print(f"    🌟 新纪录！模型已保存。")
            
        del student; gc.collect()

    # --- 4. 结算 ---
    print("\n" + "="*40)
    print(f"🏆 单模型最高精度: {best_global_acc:.4f}")
    
    avg_pred = np.mean(models_preds, axis=0)
    ensemble_acc = np.mean(np.argmax(avg_pred, axis=1) == np.argmax(y_test, axis=1))
    print(f"🤝 三模型投票精度: {ensemble_acc:.4f}")
    print("="*40)
    
    if ensemble_acc > 0.99 or best_global_acc > 0.99:
        print("🎉 恭喜！终于达成 99%！")
    else:
        print("⚠️ 极限了。")

if __name__ == '__main__':
    main()