import argparse
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

from data import IMG_EXTENSIONS
from predict import Predictor

PREVIEW_SIZE = (560, 440)


class App(tk.Tk):
    def __init__(self, model_path=None):
        super().__init__()
        self.title("Rozpoznawanie pojazdów ze zdjęć")
        self.geometry("1180x800")
        self.minsize(980, 680)
        self.predictor = None
        self.image = None
        self.image_path = None
        self.photo = None
        self.show_cam = tk.BooleanVar(value=False)
        self.top_k = tk.IntVar(value=5)
        self.folder_results = {}
        self._build()
        if model_path and Path(model_path).is_file():
            self.load_model(model_path)

    def _build(self):
        style = ttk.Style(self)
        style.configure("Result.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Info.TLabel", font=("Segoe UI", 10))

        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="Wczytaj model…", command=self.ask_model).pack(side="left", padx=4)
        ttk.Button(bar, text="Wczytaj zdjęcie…", command=self.ask_image).pack(side="left", padx=4)
        ttk.Button(bar, text="Rozpoznaj folder…", command=self.ask_folder).pack(side="left", padx=4)
        ttk.Checkbutton(bar, text="Mapa uwagi (Grad-CAM)", variable=self.show_cam, command=self.refresh).pack(side="left", padx=12)
        ttk.Label(bar, text="Top-k:").pack(side="left")
        ttk.Spinbox(bar, from_=1, to=10, width=4, textvariable=self.top_k, command=self.refresh).pack(side="left", padx=4)
        self.model_info = ttk.Label(bar, text="Brak modelu", style="Info.TLabel")
        self.model_info.pack(side="right", padx=4)

        main = ttk.PanedWindow(self, orient="vertical")
        main.pack(fill="both", expand=True, padx=8)

        top = ttk.Frame(main)
        main.add(top, weight=3)

        left = ttk.LabelFrame(top, text="Zdjęcie", padding=6)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Label(left, text="Wczytaj zdjęcie pojazdu", background="#20242a", foreground="#c8ccd2", width=70)
        self.canvas.pack(fill="both", expand=True)

        right = ttk.LabelFrame(top, text="Wynik rozpoznania", padding=6)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.result = ttk.Label(right, text="—", style="Result.TLabel")
        self.result.pack(anchor="w")
        self.confidence = ttk.Label(right, text="", style="Info.TLabel")
        self.confidence.pack(anchor="w", pady=(0, 6))
        self.fig = Figure(figsize=(5, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.chart = FigureCanvasTkAgg(self.fig, master=right)
        self.chart.get_tk_widget().pack(fill="both", expand=True)
        self._draw_chart([])

        bottom = ttk.LabelFrame(main, text="Wyniki dla folderu", padding=6)
        main.add(bottom, weight=1)
        cols = ("plik", "klasa", "pewnosc")
        self.tree = ttk.Treeview(bottom, columns=cols, show="headings", height=6)
        for c, title, w in zip(cols, ("Plik", "Rozpoznana klasa", "Pewność"), (520, 260, 100)):
            self.tree.heading(c, text=title)
            self.tree.column(c, width=w, anchor="w" if c != "pewnosc" else "e")
        scroll = ttk.Scrollbar(bottom, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        side = ttk.Frame(bottom, padding=(8, 0))
        side.pack(side="left", fill="y")
        self.summary = ttk.Label(side, text="", style="Info.TLabel", justify="left")
        self.summary.pack(anchor="n")
        ttk.Button(side, text="Eksport CSV…", command=self.export_csv).pack(anchor="n", pady=6)

        self.status = ttk.Label(self, text="Gotowy", relief="sunken", anchor="w", padding=(6, 2))
        self.status.pack(fill="x", side="bottom")

    def set_status(self, text):
        self.status.config(text=text)
        self.update_idletasks()

    def ask_model(self):
        path = filedialog.askopenfilename(title="Wybierz model", filetypes=[("Model PyTorch", "*.pt *.pth"), ("Wszystkie", "*.*")])
        if path:
            self.load_model(path)

    def load_model(self, path):
        try:
            self.set_status(f"Wczytywanie modelu {path}…")
            self.predictor = Predictor(path)
        except Exception as e:
            messagebox.showerror("Błąd", f"Nie udało się wczytać modelu:\n{e}")
            self.set_status("Błąd wczytywania modelu")
            return
        m = self.predictor.metrics
        acc = f"  |  acc test: {m['test_acc']:.1%}" if "test_acc" in m else ""
        self.model_info.config(text=f"{Path(path).name}  |  {self.predictor.model_name}  |  klas: {len(self.predictor.classes)}{acc}")
        self.set_status(f"Model wczytany ({self.predictor.device})")
        self.refresh()

    def ask_image(self):
        path = filedialog.askopenfilename(title="Wybierz zdjęcie", filetypes=[("Obrazy", " ".join(f"*{e}" for e in IMG_EXTENSIONS)), ("Wszystkie", "*.*")])
        if path:
            self.open_image(path)

    def open_image(self, path):
        try:
            with Image.open(path) as im:
                self.image = im.convert("RGB")
        except Exception as e:
            messagebox.showerror("Błąd", f"Nie można otworzyć pliku:\n{e}")
            return
        self.image_path = path
        self.refresh()

    def refresh(self):
        if self.image is None:
            return
        shown = self.image
        if self.predictor is None:
            self.result.config(text="Wczytaj model")
            self.confidence.config(text="")
            self._draw_chart([])
        else:
            try:
                res = self.predictor.predict(self.image, int(self.top_k.get()))
            except Exception as e:
                messagebox.showerror("Błąd", f"Błąd predykcji:\n{e}")
                return
            cls, p = res[0]
            self.result.config(text=cls)
            self.confidence.config(text=f"Pewność: {p:.1%}" + ("   (niska pewność)" if p < 0.5 else ""))
            self._draw_chart(res)
            if self.show_cam.get():
                shown = self.predictor.gradcam(self.image, cls)
        self._show(shown)
        self.set_status(Path(self.image_path).name if self.image_path else "")

    def _show(self, image):
        w = max(self.canvas.winfo_width(), PREVIEW_SIZE[0])
        h = max(self.canvas.winfo_height(), PREVIEW_SIZE[1])
        img = image.copy()
        img.thumbnail((w - 10, h - 10), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.config(image=self.photo, text="")

    def _draw_chart(self, results):
        self.ax.clear()
        if results:
            names = [c for c, _ in results][::-1]
            vals = [p for _, p in results][::-1]
            colors = ["#9aa5b1"] * (len(vals) - 1) + ["#2f7ed8"]
            bars = self.ax.barh(names, vals, color=colors)
            for b, v in zip(bars, vals):
                self.ax.text(min(v + 0.02, 0.9), b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center", fontsize=9)
        self.ax.set_xlim(0, 1)
        self.ax.set_xlabel("Prawdopodobieństwo")
        self.ax.set_title("Najbardziej prawdopodobne klasy", fontsize=10)
        self.ax.grid(axis="x", alpha=0.3)
        self.fig.tight_layout()
        self.chart.draw()

    def ask_folder(self):
        if self.predictor is None:
            messagebox.showwarning("Brak modelu", "Najpierw wczytaj model.")
            return
        folder = filedialog.askdirectory(title="Wybierz folder ze zdjęciami")
        if folder:
            files = sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in IMG_EXTENSIONS)
            if not files:
                messagebox.showinfo("Brak zdjęć", "W folderze nie znaleziono zdjęć.")
                return
            self.tree.delete(*self.tree.get_children())
            self.folder_results.clear()
            threading.Thread(target=self._run_folder, args=(files,), daemon=True).start()

    def _run_folder(self, files):
        for i, f in enumerate(files, 1):
            try:
                with Image.open(f) as im:
                    cls, p = self.predictor.predict(im, 1)[0]
            except Exception:
                cls, p = "BŁĄD", 0.0
            self.after(0, self._add_row, f, cls, p, i, len(files))
        self.after(0, self._folder_done)

    def _add_row(self, f, cls, p, i, n):
        iid = self.tree.insert("", "end", values=(str(f), cls, f"{p:.1%}"))
        self.folder_results[iid] = (f, cls, p)
        self.set_status(f"Rozpoznawanie {i}/{n}…")

    def _folder_done(self):
        counts = {}
        for _, cls, _ in self.folder_results.values():
            counts[cls] = counts.get(cls, 0) + 1
        lines = [f"Zdjęć: {len(self.folder_results)}"] + [f"{c}: {n}" for c, n in sorted(counts.items(), key=lambda x: -x[1])[:10]]
        self.summary.config(text="\n".join(lines))
        self.set_status("Zakończono rozpoznawanie folderu")

    def on_select(self, _):
        sel = self.tree.selection()
        if sel and sel[0] in self.folder_results:
            self.open_image(self.folder_results[sel[0]][0])

    def export_csv(self):
        if not self.folder_results:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("plik;klasa;pewnosc\n")
                for f, cls, p in self.folder_results.values():
                    fh.write(f"{f};{cls};{p:.4f}\n")
            self.set_status(f"Zapisano {path}")


def main():
    p = argparse.ArgumentParser(description="GUI rozpoznawania pojazdów")
    p.add_argument("--model", default="models/best.pt")
    args = p.parse_args()
    App(args.model).mainloop()


if __name__ == "__main__":
    main()
