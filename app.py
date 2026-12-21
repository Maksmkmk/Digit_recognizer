import os
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from tensorflow import keras
from tensorflow.keras import layers

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.keras")

CANVAS_SIZE = 280      # Квадрат
BRUSH = 20             # Кисть
UPDATE_MS = 50         # Частота обновления

# Параметры графика цфир
CHART_W, CHART_H = 340, 280
BAR_X = 40
BAR_MAX = 220



def train_model():

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32")[..., np.newaxis] / 255
    x_test = x_test.astype("float32")[..., np.newaxis] / 255

    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(x_train, y_train, epochs=4, batch_size=128, verbose=2)

    _, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Точность на тесте: {acc * 100:.2f}%")

    model.save(MODEL_PATH)
    return model


def get_model():
    if os.path.exists(MODEL_PATH):
        try:
            return keras.models.load_model(MODEL_PATH)
        except Exception as e:
            print("Не удалось загрузить модель:", e)
    return train_model()

# Центрирование и масштабирование
def preprocess(img):
    arr = np.array(img)
    if arr.max() == 0:
        return None

    # Обрезка
    ys, xs = np.where(arr > 0)
    digit = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    # Масштабирование
    w, h = digit.size
    scale = 20 / max(w, h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    digit = digit.resize(new_size, Image.LANCZOS)

    # Центрирование
    img28 = Image.new("L", (28, 28), 0)
    img28.paste(digit, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))

    a = np.array(img28, dtype="float32")
    total = a.sum()
    if total == 0:
        return None
    cy = (a.sum(axis=1) * np.arange(28)).sum() / total
    cx = (a.sum(axis=0) * np.arange(28)).sum() / total
    a = np.roll(a, shift=(round(14 - cy), round(14 - cx)), axis=(0, 1))

    img28 = Image.fromarray(a.astype("uint8"))

    x = (a / 255).reshape(1, 28, 28, 1)
    return img28, x


# Граф интерфейс
class App:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.last_x = None
        self.last_y = None
        self.update_scheduled = False   # запланировано ли уже обновление графика

        root.title("Распознаватель рукописных цифр")
        root.resizable(False, False)

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.pil_draw = ImageDraw.Draw(self.image)

        # Холст и кнопки
        left = tk.Frame(root, padx=10, pady=10)
        left.grid(row=0, column=0)

        tk.Label(left, text="Нарисуйте цифру мышкой", font=("Arial", 12)).pack()

        self.canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", cursor="cross",
                                highlightthickness=2, highlightbackground="gray")
        self.canvas.pack(pady=5)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        tk.Button(left, text="Очистить", font=("Arial", 11),
                  command=self.clear).pack(pady=5)

        # входные данные для нейросети
        tk.Label(left, text="Так видит нейросеть (28×28):").pack()
        self.preview = tk.Label(left, bg="black")
        self.preview.pack(pady=5)
        self.show_preview(Image.new("L", (28, 28), 0))

        # График
        right = tk.Frame(root, padx=10, pady=10)
        right.grid(row=0, column=1)

        self.result_label = tk.Label(right, text="Результат: —", font=("Arial", 18, "bold"))
        self.result_label.pack()

        tk.Label(right, text="Вероятность для каждой цифры:").pack()

        self.chart = tk.Canvas(right, width=CHART_W, height=CHART_H,
                               bg="white", highlightthickness=1,
                               highlightbackground="gray")
        self.chart.pack(pady=5)
        self.draw_chart(None)

    # Рисование
    def paint(self, event):
        x, y = event.x, event.y
        r = BRUSH / 2

        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.pil_draw.ellipse((x - r, y - r, x + r, y + r), fill=255)

        if self.last_x is not None:
            self.canvas.create_line(self.last_x, self.last_y, x, y,
                                    width=BRUSH, fill="white", capstyle=tk.ROUND)
            self.pil_draw.line((self.last_x, self.last_y, x, y), fill=255, width=BRUSH)

        self.last_x, self.last_y = x, y

        if not self.update_scheduled:
            self.update_scheduled = True
            self.root.after(UPDATE_MS, self.scheduled_recognize)

    def scheduled_recognize(self):
        self.update_scheduled = False
        self.recognize()

    def on_release(self, event):
        self.last_x = self.last_y = None
        self.recognize()

    def clear(self):
        self.canvas.delete("all")
        self.pil_draw.rectangle((0, 0, CANVAS_SIZE, CANVAS_SIZE), fill=0)
        self.last_x = self.last_y = None
        self.result_label.config(text="Результат: —")
        self.show_preview(Image.new("L", (28, 28), 0))
        self.draw_chart(None)

    # Распознавание
    def recognize(self):
        prepared = preprocess(self.image)
        if prepared is None:
            return
        img28, x = prepared
        self.show_preview(img28)

        probs = self.model(x, training=False).numpy()[0]   # 10 вероятностей
        best = int(np.argmax(probs))
        self.result_label.config(text=f"Результат: {best}  ({probs[best] * 100:.1f}%)")
        self.draw_chart(probs)

    # Отображение
    def show_preview(self, img28):
        big = img28.resize((112, 112), Image.NEAREST)
        self.preview_photo = ImageTk.PhotoImage(big)
        self.preview.config(image=self.preview_photo)

    def draw_chart(self, probs):
        self.chart.delete("all")
        best = int(np.argmax(probs)) if probs is not None else None

        for digit in range(10):
            p = float(probs[digit]) if probs is not None else 0.0
            y = 15 + digit * 26

            self.chart.create_text(20, y + 10, text=str(digit), font=("Arial", 13, "bold"))

            self.chart.create_rectangle(BAR_X, y, BAR_X + BAR_MAX, y + 20, fill="#eeeeee", outline="")
            color = "#2e9e44" if digit == best else "#4a86e8"
            if p > 0:
                self.chart.create_rectangle(BAR_X, y, BAR_X + BAR_MAX * p, y + 20, fill=color, outline="")
            self.chart.create_text(BAR_X + BAR_MAX + 8, y + 10, anchor="w", text=f"{p * 100:.1f}%", font=("Arial", 11))


def main():
    model = get_model()
    root = tk.Tk()
    App(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()