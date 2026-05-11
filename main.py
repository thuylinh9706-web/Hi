import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# ===== 1. Dữ liệu =====
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 5, 4, 5])

# ===== 2. Train model =====
model = LinearRegression()
model.fit(X, y)

# ===== 3. Dự đoán =====
y_pred = model.predict(X)

# ===== 4. Đánh giá =====
mse = mean_squared_error(y, y_pred)

print("Hệ số góc:", model.coef_)
print("Sai số MSE:", mse)

# ===== 5. Vẽ biểu đồ =====
plt.scatter(X, y)
plt.plot(X, y_pred)
plt.title("Linear Regression Demo")
plt.xlabel("X")
plt.ylabel("y")
plt.show()
