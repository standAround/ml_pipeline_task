# model_testing.py
import pandas as pd
import glob
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 加载刚才训练好的模型
model = joblib.load('models/temperature_model.pkl')

# 读取预处理后的测试数据
test_files = glob.glob('data/test_scaled/*.csv')

total_mse = 0
total_mae = 0

# 遍历每一个测试文件进行预测和评估
for f in test_files:
    test_df = pd.read_csv(f)
    X_test = test_df[['day_index', 'humidity']]
    y_test = test_df['temperature']
    
    # 进行预测
    predictions = model.predict(X_test)
    
    # 计算评估指标（均方误差 MSE 和 平均绝对误差 MAE）
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    
    print(f"文件 {f} - MSE: {mse:.2f}, MAE: {mae:.2f}")
    total_mse += mse
    total_mae += mae

print(f"总体平均 MSE: {total_mse/len(test_files):.2f}")
print(f"总体平均 MAE: {total_mae/len(test_files):.2f}")
print("模型测试完毕！")
