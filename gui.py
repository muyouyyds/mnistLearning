import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import os
import sys
from tensorflow.keras.models import load_model
import tkinter.messagebox as mb

# ---------- 模型路径处理（核心修改） ----------
def get_resource_path(relative_path):
    """获取资源绝对路径，兼容开发环境和打包后的exe环境"""
    if hasattr(sys, '_MEIPASS'):
        # PyInstaller 打包后的临时目录
        return os.path.join(sys._MEIPASS, relative_path)
    # 开发环境当前目录
    return os.path.join(os.path.abspath("."), relative_path)

MODEL_PATH = get_resource_path("mnist_model.h5")

# 检查模型是否存在
if not os.path.exists(MODEL_PATH):
    mb.showerror("错误", f"模型文件找不到: {MODEL_PATH}")
    sys.exit(1)

# ---------- 配置 ----------
CANVAS_SIZE = 400
IMG_SIZE = 28

# ---------- 加载模型 ----------
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    mb.showerror("模型加载失败", str(e))
    sys.exit(1)

# ---------- Tkinter GUI (完全保持原样) ----------
class DigitRecognizer:
    def __init__(self, master):
        self.master = master
        master.title("手写数字识别")
        master.configure(bg="#1e1e1e")

        # Canvas
        self.canvas = tk.Canvas(master, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="#2d2d2d")
        self.canvas.pack(pady=10)

        # 结果标签
        self.label = tk.Label(master, text="预测结果:", font=("Microsoft YaHei", 16), bg="#1e1e1e", fg="white")
        self.label.pack(pady=5)

        # 按钮
        self.clear_button = tk.Button(master, text="清空", command=self.clear_canvas,
                                      width=10, height=2, font=("Microsoft YaHei", 14),
                                      bg="#0e639c", fg="white", activebackground="#1177bb")
        self.clear_button.pack(side=tk.LEFT, padx=20, pady=10)

        self.predict_button = tk.Button(master, text="预测", command=self.predict_digit,
                                        width=10, height=2, font=("Microsoft YaHei", 14),
                                        bg="#0e639c", fg="white", activebackground="#1177bb")
        self.predict_button.pack(side=tk.RIGHT, padx=20, pady=10)

        # 初始化绘图
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 'white')
        self.draw = ImageDraw.Draw(self.image)

        # 鼠标绘制事件
        self.canvas.bind("<B1-Motion>", self.paint)

    # -------- 绘图点状笔画 --------
    def paint(self, event):
        x1, y1 = event.x - 8, event.y - 8
        x2, y2 = event.x + 8, event.y + 8
        self.canvas.create_oval(x1, y1, x2, y2, fill='black', width=0)
        self.draw.ellipse([x1, y1, x2, y2], fill='black')

    # -------- 清空画布 --------
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.label.config(text="预测结果:")

    # -------- 预处理手写数字 --------
    def preprocess_digit(self):
        img = self.image.copy()
        img = ImageOps.invert(img)
        img_np = np.array(img)

        coords = np.column_stack(np.where(img_np > 0))
        if len(coords) == 0:
            return np.zeros((IMG_SIZE, IMG_SIZE))

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        cropped = img_np[y_min:y_max + 1, x_min:x_max + 1]

        h, w = cropped.shape
        scale = 20 / max(h, w)
        resized = Image.fromarray(cropped).resize((int(w * scale), int(h * scale)))

        new_img = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
        paste_x = (IMG_SIZE - resized.width) // 2
        paste_y = (IMG_SIZE - resized.height) // 2
        new_img.paste(resized, (paste_x, paste_y))

        return np.array(new_img) / 255.0

    # -------- 预测 --------
    def predict_digit(self):
        try:
            img_array = self.preprocess_digit().reshape(1, IMG_SIZE, IMG_SIZE)
            pred = model.predict(img_array)
            digit = np.argmax(pred)
            confidence = float(pred[0][digit]) * 100
            self.label.config(text=f"预测结果: {digit}   可信度: {confidence:.2f}%")
        except Exception as e:
            mb.showerror("预测失败", str(e))

# ---------- 启动 ----------
if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizer(root)
    root.mainloop()