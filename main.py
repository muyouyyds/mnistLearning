import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.models import Sequential

# 1. 加载mnist数据集
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# 2. 构建模型
model = Sequential([
    Flatten(input_shape=(28,28)),
    Dense(256, activation='relu'),
    Dense(10, activation='softmax')
])

# 3. 编译模型
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. 训练模型
model.fit(x_train, y_train, epochs=9, validation_split=0.1)

# 5. 测试模型
test_loss, test_acc = model.evaluate(x_test, y_test)
print("测试集准确率:", test_acc)

# 6. 可视化随机预测
idx = np.random.randint(0, x_test.shape[0])
img = x_test[idx]
plt.imshow(img, cmap='gray')
plt.show()
pred = model.predict(img.reshape(1,28,28))
print("预测数字:", np.argmax(pred))
print("真实数字:", y_test[idx])

model.save("mnist_model.h5")
