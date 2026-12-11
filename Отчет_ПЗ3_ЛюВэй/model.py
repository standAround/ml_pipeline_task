import sys
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# 1. 加载数据并训练逻辑回归模型
iris = load_iris()
X, y = iris.data, iris.target
model = LogisticRegression(max_iter=200)
model.fit(X, y)
print("模型训练完成！")

# 2. 接收命令行输入并预测
if len(sys.argv) > 1:
    input_str = sys.argv[1]
    features = [float(x) for x in input_str.split(',')]
    features_array = np.array(features).reshape(1, -1)
    prediction = model.predict(features_array)
    print(f"输入特征: {features}")
    print(f"预测的鸢尾花类别: {prediction}")
else:
    test_sample = np.array([[5.1, 3.5, 1.4, 0.2]])
    prediction = model.predict(test_sample)
    print(f"默认测试样本预测类别: {prediction}")
