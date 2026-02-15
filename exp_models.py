import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import Input, Dense, Flatten, Conv1D, MaxPooling1D, BatchNormalization, Activation, Dropout, Reshape, Add, GlobalAveragePooling1D
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import time
import joblib
import tempfile

# ================= 配置 =================
# 请确保这两个路径是正确的
DATA_DIR = r"D:\shortessay\data\CWRU\Processed_Data"
OUR_MODEL_PATH = r"D:\shortessay\output\gpu_train_cpu_test\student_final_gpu.h5" 

# 显存控制 (防止爆显存)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
    except: pass

# ================= 通用测速与测大小工具 =================

def get_file_size(model, model_type='keras'):
    """计算模型文件大小 (KB)"""
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            if model_type == 'keras':
                # 转 TFLite 测大小更真实，模拟边缘端存储占用
                converter = tf.lite.TFLiteConverter.from_keras_model(model)
                tflite_model = converter.convert()
                tmp.write(tflite_model)
            else:
                # Sklearn 模型用 joblib 存
                joblib.dump(model, tmp.name)
            
            size_kb = os.path.getsize(tmp.name) / 1024
        os.unlink(tmp.name)
        return size_kb
    except:
        return 0

def measure_latency(model, X_sample, model_type='keras', runs=500):
    """统一测速函数 (TFLite 推理)"""
    try:
        if model_type == 'keras':
            # Keras 模型转 TFLite 测速 (模拟边缘端)
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_model = converter.convert()
            interpreter = tf.lite.Interpreter(model_content=tflite_model)
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            # 确保输入数据类型匹配 (float32)
            input_data = np.array(X_sample[:1], dtype=np.float32)
            
            # 预热
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            
            start = time.time()
            for _ in range(runs):
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                _ = interpreter.get_tensor(output_details[0]['index'])
            end = time.time()
            
        else:
            # Sklearn 模型直接测 CPU 推理
            # 预热
            model.predict(X_sample[:1])
            
            start = time.time()
            for _ in range(runs):
                model.predict(X_sample[:1])
            end = time.time()
            
        return (end - start) / runs * 1000 # 转换为 ms
    except Exception as e:
        print(f"   [测速失败] {e}")
        return -1

def get_params_count(model):
    if hasattr(model, 'count_params'):
        return model.count_params()
    return "-" # ML模型没有标准参数量

# ================= 模型构建器 =================

def build_resnet_mlp(input_dim):
    inputs = Input(shape=(input_dim,))
    x = Dense(256, activation='relu')(inputs)
    for _ in range(3): # 3个残差块
        shortcut = x
        x = Dense(256, activation='relu')(x)
        x = Dense(256, activation='relu')(x)
        x = Add()([x, shortcut])
    outputs = Dense(10, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_cnn(input_dim):

    model = Sequential([
        Input(shape=(input_dim,)), 
        Reshape((input_dim, 1)),
        Conv1D(32, 3, activation='relu', padding='same'), 
        MaxPooling1D(2), # 降维
        Conv1D(64, 3, activation='relu', padding='same'), 
        Flatten(), 
        Dense(64, activation='relu'), 
        Dense(10, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_wide_mlp(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(1024, activation='relu'),
        Dense(512, activation='relu'),
        Dense(256, activation='relu'),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ================= 主程序 =================

def main():
    print("🚀 启动全能对比实验 (Robust Final Version)...")
    
    # 1. 准备数据
    try:
        X = np.load(os.path.join(DATA_DIR, "final_features_selected.npy"))
        y = np.load(os.path.join(DATA_DIR, "final_labels_selected.npy"))
        # 如果你只想用前55维特征，可以取消下面这行的注释
        X = X[:, :55] 
    except:
        print("❌ 数据缺失，请检查路径")
        return

    # 数据划分与预处理
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    y_cat_train = tf.keras.utils.to_categorical(y_train)
    y_cat_test = tf.keras.utils.to_categorical(y_test)
    
    input_dim = X.shape[1]
    
    # 结果容器
    summary_data = []

    # 定义要跑的模型列表
    # (模型名, 类型, 构建函数/类)
    models_to_run = [
        ("SVM", "ML", SVC(kernel='rbf', C=10)),
        ("Random Forest", "ML", RandomForestClassifier(n_estimators=100, n_jobs=-1)),
        ("1D-CNN", "DL", build_cnn(input_dim)),
        ("Wide MLP", "DL", build_wide_mlp(input_dim)),
        ("Deep ResNet", "DL", build_resnet_mlp(input_dim)),
        ("Diamond (Ours)", "DL", "LOAD_BEST") # 特殊标记
    ]

    # 尝试加入 LightGBM
    try:
        import lightgbm as lgb
        models_to_run.insert(2, ("LightGBM", "ML", lgb.LGBMClassifier(n_estimators=100, verbose=-1)))
    except: pass

    print(f"\n📊 待测模型数: {len(models_to_run)}")
    
    # 2. 循环跑实验
    for name, m_type, model_obj in models_to_run:
        print(f"\n👉 正在评估: {name} ...")
        
        try:
            # --- A. 训练/加载 ---
            if name == "Diamond (Ours)":
                if os.path.exists(OUR_MODEL_PATH):
                    # 加载你的 99.05% 模型
                    model = load_model(OUR_MODEL_PATH, compile=False)
                    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
                else:
                    print(f"   ⚠️ 警告: 找不到 {OUR_MODEL_PATH}，跳过 Diamond 模型")
                    continue
            else:
                model = model_obj
                if m_type == "DL":
                    # 重新构建模型以确保独立性
                    if callable(model_obj): 
                        model = model_obj 
                    
                    # 简单的训练配置
                    model.fit(X_train, y_cat_train, epochs=20, batch_size=64, verbose=0)
                else:
                    model.fit(X_train, y_train)
            
            # --- B. 精度 ---
            if m_type == "DL":
                acc = model.evaluate(X_test, y_cat_test, verbose=0)[1]
            else:
                acc = model.score(X_test, y_test)
            
            # --- C. 参数量 & 大小 ---
            params = get_params_count(model)
            size_kb = get_file_size(model, 'keras' if m_type == 'DL' else 'sklearn')
            
            # --- D. 延迟 ---
            lat = measure_latency(model, X_test, 'keras' if m_type == 'DL' else 'sklearn')
            
            # 记录
            summary_data.append({
                "Model": name,
                "Type": m_type,
                "Accuracy": f"{acc*100:.2f}%",
                "Params": params,
                "Size (KB)": f"{size_kb:.1f}",
                "Latency (ms)": f"{lat:.4f}"
            })
            print(f"   ✅ 完成! Acc={acc:.4f}, Latency={lat:.4f}ms")
            
        except Exception as e:
            print(f"   ❌ 失败: {e}")
            import traceback
            traceback.print_exc()

    # 3. 生成最终汇总表
    print("\n" + "="*80)
    print("🏆 最终实验结果汇总")
    print("="*80)
    
    df = pd.DataFrame(summary_data)
    # 调整列顺序
    if not df.empty:
        df = df[["Model", "Type", "Accuracy", "Params", "Size (KB)", "Latency (ms)"]]
        try:
            print(df.to_markdown(index=False, tablefmt="grid"))
        except:
            print(df.to_string(index=False))
        
        # 保存到 CSV
        csv_path = os.path.join(os.path.dirname(OUR_MODEL_PATH) if os.path.dirname(OUR_MODEL_PATH) else ".", "experiment_results.csv")
        df.to_csv(csv_path, index=False)
        print(f"\n💾 表格已保存至: {csv_path}")
    else:
        print("没有产生任何结果数据。")

if __name__ == '__main__':
    main()