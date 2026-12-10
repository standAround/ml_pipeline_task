# model_preprocessing.py
import pandas as pd
import numpy as np
import os
import glob
from sklearn.preprocessing import StandardScaler

# 创建存放预处理后数据的文件夹
os.makedirs('data/train_scaled', exist_ok=True)
os.makedirs('data/test_scaled', exist_ok=True)

# 1. 读取所有训练数据并合并（用于拟合Scaler）
train_files = glob.glob('data/train/*.csv')
train_df = pd.concat([pd.read_csv(f) for f in train_files], ignore_index=True)

# 2. 提取特征并拟合StandardScaler
features = ['day_index', 'humidity']
scaler = StandardScaler()
scaler.fit(train_df[features])

# 3. 处理并保存训练集
for f in train_files:
    df = pd.read_csv(f)
    df[features] = scaler.transform(df[features])
    filename = os.path.basename(f)
    df.to_csv(f'data/train_scaled/{filename}', index=False)

# 4. 处理并保存测试集（使用训练集拟合的scaler）
test_files = glob.glob('data/test/*.csv')
for f in test_files:
    df = pd.read_csv(f)
    df[features] = scaler.transform(df[features])
    filename = os.path.basename(f)
    df.to_csv(f'data/test_scaled/{filename}', index=False)

print("数据预处理完毕！标准化后的数据已保存到 data/train_scaled 和 data/test_scaled 目录。")
