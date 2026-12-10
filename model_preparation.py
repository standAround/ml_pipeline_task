# model_preparation.py
import pandas as pd
import glob
from sklearn.linear_model import LinearRegression
import joblib
import os

# 确保存放模型的文件夹存在
os.makedirs('models', exist_ok=True)

# 读取所有预处理后的训练数据
train_files = glob.glob('data/train_scaled/*.csv')
train_df = pd.concat([pd.read_csv(f) for f in train_files], ignore_index=True)

# 定义特征和目标变量
X_train = train_df[['day_index', 'humidity']]
y_train = train_df['temperature']

# 创建并训练模型（这里使用简单的线性回归）
model = LinearRegression()
model.fit(X_train, y_train)

# 将训练好的模型保存到本地
joblib.dump(model, 'models/temperature_model.pkl')
print("模型训练完毕并已保存至 models/temperature_model.pkl")
