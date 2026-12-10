# data_creation.py
import pandas as pd
import numpy as np
import os

# 确保文件夹存在
os.makedirs('data/train', exist_ok=True)
os.makedirs('data/test', exist_ok=True)

def generate_dataset(num_samples, num_features, add_noise=False):
    """生成模拟的温度数据集"""
    np.random.seed(42)
    # 生成天数索引作为特征
    days = np.arange(num_samples)
    # 模拟每日基础温度（正弦波模拟四季变化）
    base_temp = 15 + 10 * np.sin(2 * np.pi * days / 365)
    
    # 添加一些其他特征（如湿度）
    humidity = np.random.normal(60, 10, num_samples)
    
    # 模拟目标温度
    temperature = base_temp + np.random.normal(0, 2, num_samples)
    
    if add_noise:
        # 注入异常值/噪声（模拟极端天气）
        noise_indices = np.random.choice(num_samples, size=int(num_samples*0.05), replace=False)
        temperature[noise_indices] += np.random.choice([-15, 15], size=len(noise_indices))

    df = pd.DataFrame({
        'day_index': days,
        'humidity': humidity,
        'temperature': temperature
    })
    return df

# 生成训练集（3个文件）
for i in range(1, 4):
    df_train = generate_dataset(num_samples=365, num_features=2, add_noise=True)
    df_train.to_csv(f'data/train/train_{i}.csv', index=False)

# 生成测试集（2个文件）
for i in range(1, 3):
    df_test = generate_dataset(num_samples=100, num_features=2, add_noise=False)
    df_test.to_csv(f'data/test/test_{i}.csv', index=False)

print("数据生成完毕！已保存到 data/train 和 data/test 目录。")
