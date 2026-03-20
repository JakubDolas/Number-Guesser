import tkinter as tk
import numpy as np
import json
import os
import time

class DrawingApp:
    def __init__(self, root, grid_w=5, grid_h=7, cell_size=60):
        self.root = root
        self.root.title("System Rozpoznawania Cyfr")
        
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.cell_size = cell_size
        self.data = np.zeros((grid_h, grid_w), dtype=np.float32)

        self.save_mode = tk.StringVar(value="dane")

        self.weights = self.load_weights()

        self.canvas = tk.Canvas(root, width=grid_w * cell_size, height=grid_h * cell_size, bg="white")
        self.canvas.pack(pady=10, padx=10)
        
        self.rects = {} 
        for r in range(grid_h):
            for c in range(grid_w):
                x1, y1 = c * cell_size, r * cell_size
                x2, y2 = x1 + cell_size, y1 + cell_size
                rect = self.canvas.create_rectangle(x1, y1, x2, y2, fill="white", outline="grey")
                self.rects[(r, c)] = rect

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        ctrl_frame = tk.Frame(root)
        ctrl_frame.pack(pady=5)

        tk.Button(ctrl_frame, text="Wyczyść", command=self.clear_canvas, width=10).grid(row=0, column=0, padx=5)
        tk.Button(ctrl_frame, text="Zapisz Dane", command=self.save_sample, width=10, bg="lightgreen").grid(row=0, column=1, padx=5)

        mode_frame = tk.LabelFrame(root, text="Tryb zapisu danych")
        mode_frame.pack(pady=5, padx=10, fill="x")
        tk.Radiobutton(mode_frame, text="Treningowy (folder 'dane')", variable=self.save_mode, value="dane").pack(side=tk.LEFT)
        tk.Radiobutton(mode_frame, text="Walidacyjny (folder 'walidacja')", variable=self.save_mode, value="walidacja").pack(side=tk.LEFT)

        self.result_label = tk.Label(root, text="Wynik: ---", font=("Arial", 20), fg="darkgreen")
        self.result_label.pack(pady=10)
        
        self.status_label = tk.Label(root, text="Model: " + ("Gotowy" if self.weights else "Brak wag!"))
        self.status_label.pack()

    def load_weights(self):
        if os.path.exists("weights.json"):
            with open("weights.json", "r") as f:
                data = json.load(f)
                return {int(k): np.array(v) for k, v in data.items()}
        return None

    def paint(self, event):
        c = event.x // self.cell_size
        r = event.y // self.cell_size
        if 0 <= c < self.grid_w and 0 <= r < self.grid_h:
            self.canvas.itemconfig(self.rects[(r, c)], fill="black")
            self.data[r, c] = 1.0 
            self.predict()

    def save_sample(self):
        label = input("Podaj cyfrę dla tego wzoru (0-9): ")
        if not label.isdigit(): return

        base_folder = self.save_mode.get()
        target_dir = f"{base_folder}/{label}"
        
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)

        filename = f"{target_dir}/pixels_{int(time.time()*1000)}.json"
        with open(filename, 'w') as f:
            json.dump(self.data.flatten().tolist(), f)
        
        print(f"Zapisano w {filename}")
        self.clear_canvas()

    def predict(self):
        if not self.weights: return
        input_vec = np.append(self.data.flatten(), 1.0)
        
        results = []
        for digit, w in self.weights.items():
            score = np.dot(input_vec, w)
            if score > 0:
                results.append((digit, score))
        
        results.sort(key=lambda x: x[1], reverse=True)
        
        if results:
            self.result_label.config(text="Wynik: " + ", ".join([str(r[0]) for r in results]))
        else:
            self.result_label.config(text="Wynik: ?")

    def clear_canvas(self):
        for rect in self.rects.values():
            self.canvas.itemconfig(rect, fill="white")
        self.data.fill(0)
        self.result_label.config(text="Wynik: ---")

if __name__ == "__main__":
    root = tk.Tk()
    app = DrawingApp(root)
    root.mainloop()