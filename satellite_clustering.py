# ============================================================
# КЛАСТЕРИЗАЦІЯ СУПУТНИКОВИХ ЗНІМКІВ
# Тема 9 — Курсова робота
# Алгоритми: K-means, ISODATA, ACO (Мурашиний алгоритм)
# ============================================================

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.gridspec import GridSpec
import threading
import time
import os
from datetime import datetime
from collections import deque

# ── PIL для завантаження зображень ────────────────────────────
try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# ── Стиль matplotlib ─────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0a0f1a',
    'axes.facecolor':   '#0f1724',
    'axes.edgecolor':   '#1e2d40',
    'axes.labelcolor':  '#7a9bb5',
    'axes.titlecolor':  '#c8dff0',
    'xtick.color':      '#7a9bb5',
    'ytick.color':      '#7a9bb5',
    'grid.color':       '#162030',
    'grid.linewidth':   0.7,
    'lines.linewidth':  2,
    'legend.facecolor': '#0f1724',
    'legend.edgecolor': '#1e2d40',
    'legend.labelcolor':'#c8dff0',
    'font.family':      'monospace',
})

# ── Кольори UI ────────────────────────────────────────────────
BG_MAIN  = '#0a0f1a'
BG_PANEL = '#0f1724'
BG_CARD  = '#131e2e'
BORDER   = '#1e2d40'
FG_MAIN  = '#c8dff0'
FG_DIM   = '#7a9bb5'
ACCENT   = '#00b4d8'
GREEN    = '#06d6a0'
RED      = '#ef476f'
YELLOW   = '#ffd166'
ORANGE   = '#f4a261'
PURPLE   = '#9b72cf'
WHITE    = '#e8f4f8'

# ── Палітра кластерів ──────────────────────────────────────────
CLUSTER_COLORS = [
    '#00b4d8', '#06d6a0', '#ef476f', '#ffd166', '#9b72cf',
    '#f4a261', '#4cc9f0', '#a8dadc', '#e9c46a', '#e76f51',
    '#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
]

# ── Назви класів для супутникових знімків ─────────────────────
LAND_CLASSES = [
    'Ліс', 'Сільгоспугіддя', 'Водойми', 'Міська забудова',
    'Відкритий грунт', 'Болота', 'Пустеля', 'Сніг/Лід',
    'Степ', 'Промислові зони', 'Дороги', 'Хмарність',
]


# ============================================================
# 1. ГЕНЕРАЦІЯ СИНТЕТИЧНИХ СУПУТНИКОВИХ ДАНИХ
# ============================================================

def generate_satellite_image(width=128, height=128, n_classes=6, seed=42):
    """
    Генерує синтетичний багатоспектральний супутниковий знімок.
    Канали: Red, Green, Blue, NIR (Near Infrared)
    """
    rng = np.random.default_rng(seed)

    # Базові параметри для кожного класу (R, G, B, NIR) у діапазоні 0-255
    class_params = {
        'Ліс':             {'mean': [40, 100, 40, 200],  'std': [10, 20, 10, 25]},
        'Сільгоспугіддя':  {'mean': [80, 130, 60, 160],  'std': [15, 20, 15, 30]},
        'Водойми':         {'mean': [30, 60,  130, 20],  'std': [10, 15, 20, 10]},
        'Міська забудова': {'mean': [150, 140, 140, 110],'std': [25, 25, 25, 20]},
        'Відкритий грунт': {'mean': [130, 110, 90, 90],  'std': [20, 20, 15, 20]},
        'Болота':          {'mean': [60, 90,  80, 130],  'std': [15, 20, 15, 25]},
        'Пустеля':         {'mean': [200, 180, 140, 70], 'std': [20, 20, 20, 15]},
        'Сніг/Лід':        {'mean': [230, 230, 240, 220],'std': [15, 15, 10, 15]},
    }

    selected = list(class_params.keys())[:n_classes]
    image = np.zeros((height, width, 4), dtype=np.float32)
    labels_true = np.zeros((height, width), dtype=np.int32)

    # Генерація регіонів через випадкові "плями" (Voronoi-подібна структура)
    n_seeds = n_classes * 3
    seed_points = rng.integers(0, [width, height], size=(n_seeds, 2))
    seed_classes = rng.integers(0, n_classes, size=n_seeds)

    for y in range(height):
        for x in range(width):
            dists = np.sqrt((seed_points[:, 0] - x)**2 + (seed_points[:, 1] - y)**2)
            nearest = np.argmin(dists)
            cls_idx = seed_classes[nearest]
            cls_name = selected[cls_idx]
            p = class_params[cls_name]
            pixel = rng.normal(p['mean'], p['std']).clip(0, 255)
            image[y, x] = pixel
            labels_true[y, x] = cls_idx

    return image.astype(np.float32), labels_true, selected


def image_to_pixels(image):
    """Перетворює зображення HxWx4 у масив пікселів (H*W)x4"""
    h, w, c = image.shape
    return image.reshape(-1, c)


def load_image_from_file(filepath, target_size=(96, 96)):
    """
    Завантажує зображення з файлу та конвертує у 4-канальний формат (R, G, B, NIR).
    NIR синтезується як зворотна яскравість (емуляція для RGB фото).
    Повертає: image (H×W×4 float32), labels_true=None, classes=[]
    """
    if not PIL_AVAILABLE:
        raise RuntimeError(
            "Бібліотека Pillow не встановлена.\n"
            "Встановіть: pip install pillow"
        )

    img = PILImage.open(filepath).convert('RGB')
    img = img.resize(target_size, PILImage.LANCZOS)
    arr = np.array(img, dtype=np.float32)  # H×W×3

    # Синтетичний NIR канал: інвертована яскравість (vegetation index proxy)
    # Зелені пікселі → високий NIR; сірі/сині → низький NIR
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    nir = np.clip(255 - (0.3*r + 0.59*g + 0.11*b) + (g - r) * 1.2, 0, 255)

    image4 = np.stack([r, g, b, nir], axis=2).astype(np.float32)
    return image4, None, []


# ============================================================
# 2. АЛГОРИТМИ КЛАСТЕРИЗАЦІЇ
# ============================================================

class KMeans:
    """K-Means кластеризація з логуванням ітерацій"""

    def __init__(self, k=6, max_iter=100, tol=1e-4):
        self.k        = k
        self.max_iter = max_iter
        self.tol      = tol
        self.centroids    = None
        self.labels_      = None
        self.inertia_hist = []
        self.n_iter_      = 0

    def fit(self, X, callback=None, stop_flag=None):
        n, d = X.shape
        rng  = np.random.default_rng(42)

        # K-Means++ ініціалізація (векторизована)
        idx = rng.integers(0, n)
        centroids = [X[idx]]
        for _ in range(self.k - 1):
            C = np.array(centroids)
            dists = np.min(np.linalg.norm(X[:, None] - C[None], axis=2)**2, axis=1)
            probs = dists / (dists.sum() + 1e-12)
            idx = rng.choice(n, p=probs)
            centroids.append(X[idx])
        self.centroids = np.array(centroids)

        for it in range(self.max_iter):
            dists  = np.linalg.norm(X[:, None] - self.centroids[None], axis=2)
            labels = np.argmin(dists, axis=1)

            new_centroids = np.array([
                X[labels == k].mean(axis=0) if (labels == k).any() else self.centroids[k]
                for k in range(self.k)
            ])

            inertia = float(np.sum((X - new_centroids[labels])**2))
            self.inertia_hist.append(inertia)

            shift = np.linalg.norm(new_centroids - self.centroids)
            self.centroids = new_centroids
            self.n_iter_   = it + 1

            if callback:
                callback(it + 1, labels.reshape(-1), inertia, self.centroids.copy())

            if stop_flag and stop_flag[0]:
                break
            if shift < self.tol:
                break

        self.labels_ = labels
        return self


class ISODATA:
    """
    ISODATA (Iterative Self-Organizing Data Analysis Technique).
    Розширення K-Means з операціями: split, merge, delete.
    """

    def __init__(self, k_init=4, k_min=2, k_max=10,
                 max_iter=50, theta_n=10, theta_s=0.08,
                 theta_c=0.20, L=2, I=3):
        self.k_init   = k_init
        self.k_min    = k_min
        self.k_max    = k_max
        self.max_iter = max_iter
        self.theta_n  = theta_n
        self.theta_s  = theta_s
        self.theta_c  = theta_c
        self.L        = L
        self.I        = I

        self.centroids    = None
        self.labels_      = None
        self.k_history    = []
        self.inertia_hist = []
        self.n_iter_      = 0
        self.log          = []

    def fit(self, X, callback=None, stop_flag=None):
        n, d = X.shape
        rng  = np.random.default_rng(42)

        idx = rng.integers(0, n)
        centroids = [X[idx].copy()]
        for _ in range(self.k_init - 1):
            C  = np.array(centroids)
            ds = np.min(np.linalg.norm(X[:, None] - C[None], axis=2)**2, axis=1)
            total = ds.sum()
            if total == 0:
                break
            pr = ds / total
            centroids.append(X[rng.choice(n, p=pr)].copy())
        self.centroids = np.array(centroids, dtype=np.float64)

        labels = np.zeros(n, dtype=np.int32)

        for it in range(self.max_iter):

            # ── 1. Призначення ──────────────────────────────────
            dists  = np.linalg.norm(X[:, None] - self.centroids[None], axis=2)
            labels = np.argmin(dists, axis=1)

            # ── 2. Видалення малих кластерів ────────────────────
            K = len(self.centroids)
            counts = np.array([(labels == k).sum() for k in range(K)])
            keep_mask = counts >= self.theta_n

            if keep_mask.sum() < self.k_min:
                top_idx   = np.argsort(counts)[::-1][:self.k_min]
                keep_mask = np.zeros(K, dtype=bool)
                keep_mask[top_idx] = True

            if not keep_mask.all():
                removed = int((~keep_mask).sum())
                self.log.append(f"It.{it+1}: Removed {removed} small clusters")
                self.centroids = self.centroids[keep_mask]
                dists  = np.linalg.norm(X[:, None] - self.centroids[None], axis=2)
                labels = np.argmin(dists, axis=1)

            # ── 3. Оновлення центрів ────────────────────────────
            K = len(self.centroids)
            new_c = np.array([
                X[labels == k].mean(axis=0) if (labels == k).any() else self.centroids[k]
                for k in range(K)
            ], dtype=np.float64)
            self.centroids = new_c

            inertia = float(sum(
                np.sum((X[labels == k] - self.centroids[k])**2)
                for k in range(K) if (labels == k).any()
            ))
            self.inertia_hist.append(inertia)
            self.k_history.append(K)

            # ── 4. Split — на парних ітераціях ─────────────────
            do_split = (it % (self.I * 2) < self.I) and K < self.k_max
            if do_split:
                k_idx = 0
                while k_idx < len(self.centroids) and len(self.centroids) < self.k_max:
                    pts = X[labels == k_idx]
                    if len(pts) >= 2:
                        std = pts.std(axis=0)
                        if std.max() > self.theta_s:
                            axis_max = int(std.argmax())
                            delta    = np.zeros(d, dtype=np.float64)
                            delta[axis_max] = std[axis_max] * 0.5
                            c_orig   = self.centroids[k_idx].copy()
                            c1 = np.clip(c_orig + delta, 0, 1)
                            c2 = np.clip(c_orig - delta, 0, 1)
                            self.centroids = np.vstack([
                                np.delete(self.centroids, k_idx, axis=0), c1, c2
                            ])
                            self.log.append(
                                f"It.{it+1}: Split k={k_idx} std={std.max():.3f}")
                            dists  = np.linalg.norm(X[:, None] - self.centroids[None], axis=2)
                            labels = np.argmin(dists, axis=1)
                            continue
                    k_idx += 1

            # ── 5. Merge — на непарних ітераціях ───────────────
            do_merge = (it % self.I == 0) and len(self.centroids) > self.k_min
            if do_merge:
                K = len(self.centroids)
                pair_dists = []
                for i in range(K):
                    for j in range(i + 1, K):
                        d_ = float(np.linalg.norm(self.centroids[i] - self.centroids[j]))
                        pair_dists.append((d_, i, j))
                pair_dists.sort()

                merged  = set()
                removes = []
                new_cents = list(self.centroids.copy())
                cnt = 0

                for d_, i, j in pair_dists:
                    if cnt >= self.L:
                        break
                    if d_ >= self.theta_c:
                        break
                    if i in merged or j in merged:
                        continue
                    if len(self.centroids) - len(removes) <= self.k_min:
                        break
                    wi = int((labels == i).sum())
                    wj = int((labels == j).sum())
                    total = wi + wj
                    if total == 0:
                        continue
                    new_cents[i] = (wi * self.centroids[i] +
                                    wj * self.centroids[j]) / total
                    removes.append(j)
                    merged |= {i, j}
                    cnt += 1
                    self.log.append(
                        f"It.{it+1}: Merge k={i}+{j} d={d_:.3f}")

                if removes:
                    keep_idx = [x for x in range(len(new_cents))
                                if x not in removes]
                    self.centroids = np.array([new_cents[x] for x in keep_idx],
                                              dtype=np.float64)
                    dists  = np.linalg.norm(X[:, None] - self.centroids[None], axis=2)
                    labels = np.argmin(dists, axis=1)

            self.n_iter_ = it + 1
            if callback:
                callback(it + 1, labels.copy(), inertia,
                         self.centroids.copy(), len(self.centroids))
            if stop_flag and stop_flag[0]:
                break

        self.labels_ = labels
        return self


class ACOClustering:
    """
    Мурашиний алгоритм кластеризації (ACO-based).
    """

    def __init__(self, k=6, n_ants=30, max_iter=40,
                 alpha=1.0, beta=2.0, rho=0.3, q=100.0):
        self.k        = k
        self.n_ants   = n_ants
        self.max_iter = max_iter
        self.alpha    = alpha
        self.beta     = beta
        self.rho      = rho
        self.q        = q

        self.centroids    = None
        self.labels_      = None
        self.inertia_hist = []
        self.pheromone_hist = []
        self.n_iter_      = 0
        self.best_inertia = np.inf
        self.best_labels  = None

    def fit(self, X, callback=None, stop_flag=None):
        n, d = X.shape
        rng  = np.random.default_rng(42)

        idx = rng.integers(0, n)
        centroids = [X[idx]]
        for _ in range(self.k - 1):
            C  = np.array(centroids)
            ds = np.min(np.linalg.norm(X[:, None] - C[None], axis=2)**2, axis=1)
            pr = ds / (ds.sum() + 1e-12)
            centroids.append(X[rng.choice(n, p=pr)])
        centroids = np.array(centroids, dtype=np.float64)

        pheromone = np.ones((n, self.k), dtype=np.float64)

        for it in range(self.max_iter):
            all_labels = np.zeros((self.n_ants, n), dtype=np.int32)

            for ant in range(self.n_ants):
                dists = np.linalg.norm(X[:, None] - centroids[None], axis=2)
                heuristic = 1.0 / (dists + 1e-9)

                attractiveness = (pheromone ** self.alpha) * (heuristic ** self.beta)
                attractiveness_sum = attractiveness.sum(axis=1, keepdims=True)
                probs = attractiveness / attractiveness_sum

                cum_probs = np.cumsum(probs, axis=1)
                rand_vals = rng.random((n, 1))
                labels_ant = (rand_vals > cum_probs).sum(axis=1).clip(0, self.k - 1)
                all_labels[ant] = labels_ant

                for kk in range(self.k):
                    pts = X[labels_ant == kk]
                    if len(pts) > 0:
                        centroids[kk] = pts.mean(axis=0)

            pheromone *= (1 - self.rho)

            best_ant_inertias = []
            for ant in range(self.n_ants):
                lb = all_labels[ant]
                inertia_ant = float(np.sum((X - centroids[lb])**2))
                best_ant_inertias.append(inertia_ant)
                deposit = self.q / (inertia_ant + 1e-9) * 0.01
                np.add.at(pheromone, (np.arange(n), lb), deposit)

            best_ant_idx = np.argmin(best_ant_inertias)
            best_inertia_it = best_ant_inertias[best_ant_idx]
            self.inertia_hist.append(best_inertia_it)
            self.pheromone_hist.append(pheromone.mean())

            if best_inertia_it < self.best_inertia:
                self.best_inertia = best_inertia_it
                self.best_labels  = all_labels[best_ant_idx].copy()

            self.n_iter_ = it + 1
            if callback:
                callback(it + 1, self.best_labels, best_inertia_it,
                         centroids.copy())
            if stop_flag and stop_flag[0]:
                break

        self.labels_    = self.best_labels
        self.centroids  = centroids
        return self


# ============================================================
# 3. МЕТРИКИ ЯКОСТІ КЛАСТЕРИЗАЦІЇ
# ============================================================

def silhouette_sample(X, labels, sample_size=500):
    """Спрощений розрахунок силуетного коефіцієнта на підвибірці"""
    rng = np.random.default_rng(42)
    n = len(X)
    idx = rng.choice(n, min(sample_size, n), replace=False)
    Xs, Ls = X[idx], labels[idx]
    unique = np.unique(Ls)
    if len(unique) < 2:
        return 0.0
    scores = []
    for i, xi in enumerate(Xs):
        ki = Ls[i]
        same  = Xs[Ls == ki]
        a = np.mean(np.linalg.norm(same - xi, axis=1)) if len(same) > 1 else 0
        b_vals = []
        for kj in unique:
            if kj == ki:
                continue
            other = Xs[Ls == kj]
            if len(other) > 0:
                b_vals.append(np.mean(np.linalg.norm(other - xi, axis=1)))
        b = min(b_vals) if b_vals else 0
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0)
    return float(np.mean(scores))


def davies_bouldin(X, labels, centroids):
    """Davies-Bouldin індекс (менше = краще)"""
    k = len(centroids)
    unique = np.unique(labels)
    scatter = {}
    for ki in unique:
        pts = X[labels == ki]
        if len(pts) == 0:
            scatter[ki] = 0
        else:
            scatter[ki] = np.mean(np.linalg.norm(pts - centroids[ki], axis=1))

    db = 0.0
    for i in unique:
        max_r = 0
        for j in unique:
            if i == j:
                continue
            sep = np.linalg.norm(centroids[i] - centroids[j])
            if sep > 0:
                r = (scatter[i] + scatter[j]) / sep
                max_r = max(max_r, r)
        db += max_r
    return db / len(unique) if len(unique) > 0 else 0


# ============================================================
# 4. ГОЛОВНИЙ GUI
# ============================================================

class SatelliteClusteringApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Кластеризація супутникових знімків")
        self.root.geometry("1500x920")
        self.root.configure(bg=BG_MAIN)
        self.root.minsize(1200, 750)

        self._closed   = False
        self._after_id = None
        self._lock     = threading.Lock()
        self._running  = False
        self._paused   = False
        self._stop_flag = [False]
        self._saved_model = None

        # Режим джерела даних
        self._image_mode = 'synthetic'   # 'synthetic' або 'file'
        self._loaded_filepath = None

        # Дані
        self.image       = None
        self.pixels      = None
        self.labels_true = None
        self.classes     = None
        self.result_labels = None
        self.result_cents  = None
        self.algorithm     = None

        self.progress_data = {
            'iter': 0, 'max_iter': 100,
            'inertia_hist': [], 'k_hist': [],
            'labels': None, 'centroids': None,
            'pheromone_hist': [],
        }

        self._generate_data()
        self._build_ui()
        self._schedule_refresh()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── генерація синтетики ───────────────────────────────────
    def _generate_data(self, seed=42):
        n_classes = int(getattr(self, '_n_classes_var', None) and
                        self._n_classes_var.get() or 6)
        self.image, self.labels_true, self.classes = generate_satellite_image(
            width=96, height=96, n_classes=n_classes, seed=seed
        )
        self.pixels = image_to_pixels(self.image)
        self.pixels_norm = (self.pixels - self.pixels.min(axis=0)) / \
                           (self.pixels.max(axis=0) - self.pixels.min(axis=0) + 1e-9)
        self.result_labels = None
        self.result_cents  = None
        self._image_mode   = 'synthetic'

    # ── Завантаження реального фото ───────────────────────────
    def _load_image_file(self):
        """Відкриває діалог вибору файлу та завантажує зображення"""
        if not PIL_AVAILABLE:
            messagebox.showerror(
                "Pillow не встановлено",
                "Для завантаження зображень потрібна бібліотека Pillow.\n\n"
                "Встановіть командою:\n  pip install pillow\n\nАбо:\n  pip3 install pillow"
            )
            return

        filetypes = [
            ("Зображення", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
            ("JPEG", "*.jpg *.jpeg"),
            ("PNG",  "*.png"),
            ("TIFF", "*.tif *.tiff"),
            ("Всі файли", "*.*"),
        ]
        filepath = filedialog.askopenfilename(
            title="Оберіть зображення для кластеризації",
            filetypes=filetypes
        )
        if not filepath:
            return

        try:
            image4, _, _ = load_image_from_file(filepath, target_size=(96, 96))
            self.image       = image4
            self.labels_true = None
            self.classes     = []
            self.pixels      = image_to_pixels(self.image)
            self.pixels_norm = (self.pixels - self.pixels.min(axis=0)) / \
                               (self.pixels.max(axis=0) - self.pixels.min(axis=0) + 1e-9)
            self.result_labels = None
            self.result_cents  = None
            self._image_mode   = 'file'
            self._loaded_filepath = filepath

            fname = os.path.basename(filepath)

            # Оновлення UI
            self._draw_original()

            # Очищаємо еталонну розмітку (її немає для реального фото)
            self.ax_true.cla()
            self.ax_true.set_title('Еталонна розмітка\n(недоступна для реального фото)',
                                   fontsize=8, color=FG_DIM)
            self.ax_true.text(0.5, 0.5, 'N/A', ha='center', va='center',
                              fontsize=20, color=FG_DIM, transform=self.ax_true.transAxes)
            self.ax_true.axis('off')

            # Очищаємо результат попередньої кластеризації
            self.ax_cluster.cla()
            self.ax_cluster.set_title('Результат кластеризації', fontsize=9, color=FG_MAIN)
            self.ax_cluster.axis('off')

            self.canvas_main.draw_idle()
            self.status_lbl.config(
                text=f"Завантажено: {fname} (96×96, 4 канали)",
                fg=GREEN
            )

            # Інформаційне вікно про NIR
            messagebox.showinfo(
                "Зображення завантажено",
                f"Файл: {fname}\n"
                f"Розмір приведено до 96×96 пікселів.\n\n"
                f"Канали:\n"
                f"  • R, G, B — з оригінального зображення\n"
                f"  • NIR — синтезовано (обернена яскравість + зелений індекс)\n\n"
                f"Примітка: еталонна розмітка для реального фото недоступна."
            )

        except Exception as e:
            messagebox.showerror("Помилка завантаження", f"Не вдалося завантажити файл:\n{e}")

    # ── UI ────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg='#060d18', height=56)
        hdr.pack(fill='x')
        hdr.pack_propagate(False)
        tk.Label(hdr, text="🛰  SATELLITE CLUSTERING AGENT",
                 font=('Courier', 17, 'bold'), fg=ACCENT, bg='#060d18').pack(side='left', padx=20, pady=10)

        self.status_lbl = tk.Label(hdr, text="Готовий до роботи",
                                   font=('Courier', 10), fg=GREEN, bg='#060d18')
        self.status_lbl.pack(side='right', padx=20)

        # Notebook
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Dark.TNotebook',     background=BG_MAIN, borderwidth=0)
        style.configure('Dark.TNotebook.Tab', background=BG_CARD, foreground=FG_DIM,
                        font=('Courier', 10, 'bold'), padding=[14, 6])
        style.map('Dark.TNotebook.Tab',
                  background=[('selected', BG_PANEL)],
                  foreground=[('selected', ACCENT)])

        nb = ttk.Notebook(self.root, style='Dark.TNotebook')
        nb.pack(fill='both', expand=True, padx=6, pady=4)

        tab_main    = tk.Frame(nb, bg=BG_MAIN)
        tab_compare = tk.Frame(nb, bg=BG_MAIN)
        tab_metrics = tk.Frame(nb, bg=BG_MAIN)
        tab_report  = tk.Frame(nb, bg=BG_MAIN)

        nb.add(tab_main,    text="  🛰 Кластеризація  ")
        nb.add(tab_compare, text="  🔬 Порівняння алгоритмів  ")
        nb.add(tab_metrics, text="  📊 Метрики  ")
        nb.add(tab_report,  text="  📋 Звіт  ")

        self._build_tab_main(tab_main)
        self._build_tab_compare(tab_compare)
        self._build_tab_metrics(tab_metrics)
        self._build_tab_report(tab_report)

        # Footer
        ft = tk.Frame(self.root, bg='#060d18', height=26)
        ft.pack(fill='x', side='bottom')
        ft.pack_propagate(False)
        tk.Label(ft, text="© 2026  |  Кластеризація супутникових знімків (K-means, ISODATA, ACO)  |  Курсова робота, Тема 9",
                 font=('Courier', 8), fg=FG_DIM, bg='#060d18').pack(pady=5)

    # ── ВКЛАДКА 1: Головна ────────────────────────────────────
    def _build_tab_main(self, parent):
        left = tk.Frame(parent, bg=BG_MAIN, width=290)
        left.pack(side='left', fill='y', padx=(6, 4), pady=4)
        left.pack_propagate(False)

        right = tk.Frame(parent, bg=BG_MAIN)
        right.pack(side='left', fill='both', expand=True, padx=(0, 6), pady=4)

        # ── Параметри ──
        params = self._card(left, "⚙  ПАРАМЕТРИ")
        params.pack(fill='x', pady=(0, 5))

        tk.Label(params, text="Алгоритм:", font=('Courier', 9), fg=FG_DIM, bg=BG_CARD).pack(anchor='w')
        self.algo_var = tk.StringVar(value='K-Means')
        for algo in ('K-Means', 'ISODATA', 'ACO'):
            tk.Radiobutton(params, text=algo, variable=self.algo_var, value=algo,
                           font=('Courier', 9, 'bold'), fg=ACCENT, bg=BG_CARD,
                           selectcolor=BG_MAIN, activebackground=BG_CARD,
                           activeforeground=ACCENT).pack(anchor='w', padx=8)

        tk.Frame(params, bg=BORDER, height=1).pack(fill='x', pady=4)

        self._param_rows = {}
        param_defs = [
            ("K (кластери)",           'k',         '6'),
            ("Макс. ітерацій",         'max_iter',  '60'),
            ("Поріг збіжності",        'tol',       '0.001'),
            ("ACO: мурах",             'n_ants',    '20'),
            ("ACO: альфа (феромон)",   'alpha',     '1.0'),
            ("ACO: бета (евристика)",  'beta',      '2.0'),
            ("ACO: ро (випар.)",       'rho',       '0.3'),
            ("ISODATA: theta_n",       'theta_n',   '10'),
            ("ISODATA: theta_s (0-1)", 'theta_s',   '0.08'),
            ("ISODATA: theta_c (0-1)", 'theta_c',   '0.20'),
        ]
        for label, key, default in param_defs:
            row = tk.Frame(params, bg=BG_CARD)
            row.pack(fill='x', pady=1)
            tk.Label(row, text=label, font=('Courier', 8), fg=FG_DIM,
                     bg=BG_CARD, width=22, anchor='w').pack(side='left', padx=2)
            e = tk.Entry(row, font=('Courier', 9), bg=BG_MAIN, fg=YELLOW,
                         insertbackground=FG_MAIN, relief='flat', width=8)
            e.insert(0, default)
            e.pack(side='right', padx=2)
            self._param_rows[key] = e

        # ── Дані ──
        data_card = self._card(left, "🌍  ЗНІМОК")
        data_card.pack(fill='x', pady=(0, 5))

        tk.Label(data_card, text="Розмір: 96×96 пікселів\nКанали: R, G, B, NIR",
                 font=('Courier', 8), fg=FG_DIM, bg=BG_CARD).pack(anchor='w')

        # Вибір кількості класів (тільки для синтетики)
        self._n_classes_var = tk.IntVar(value=6)
        tk.Label(data_card, text="Синтетичних класів:", font=('Courier', 8), fg=FG_DIM, bg=BG_CARD).pack(anchor='w', pady=(4,0))
        cls_frame = tk.Frame(data_card, bg=BG_CARD)
        cls_frame.pack(fill='x')
        for v in (4, 5, 6, 7, 8):
            tk.Radiobutton(cls_frame, text=str(v), variable=self._n_classes_var, value=v,
                           font=('Courier', 9), fg=FG_DIM, bg=BG_CARD,
                           selectcolor=BG_MAIN).pack(side='left', padx=3)

        self._btn(data_card, "🔄 Новий синтетичний знімок", PURPLE, self._new_image).pack(fill='x', pady=2)

        # ── КНОПКА ЗАВАНТАЖЕННЯ ФОТО ──
        tk.Frame(data_card, bg=BORDER, height=1).pack(fill='x', pady=4)
        tk.Label(data_card, text="або завантажте власне фото:",
                 font=('Courier', 8), fg=FG_DIM, bg=BG_CARD).pack(anchor='w')

        load_btn = self._btn(data_card, "📂 Завантажити фото (JPG/PNG/TIFF)", ORANGE, self._load_image_file)
        load_btn.pack(fill='x', pady=2)

        self.file_lbl = tk.Label(data_card, text="(файл не вибрано)",
                                 font=('Courier', 7), fg=FG_DIM, bg=BG_CARD,
                                 wraplength=240, anchor='w')
        self.file_lbl.pack(anchor='w')

        # ── Керування ──
        ctrl = self._card(left, "🎛  КЕРУВАННЯ")
        ctrl.pack(fill='x', pady=(0, 5))
        self.btn_run = self._btn(ctrl, "▶  ЗАПУСТИТИ", GREEN, self._run_clustering)
        self.btn_run.pack(fill='x', pady=3)
        self.btn_stop_ = self._btn(ctrl, "⏸  ЗУПИНИТИ", ORANGE, self._stop_clustering, state='disabled')
        self.btn_stop_.pack(fill='x', pady=3)
        self.btn_resume = self._btn(ctrl, "▶▶ ПРОДОВЖИТИ", ACCENT, self._resume_clustering, state='disabled')
        self.btn_resume.pack(fill='x', pady=3)
        self.btn_reset = self._btn(ctrl, "↺  СКИНУТИ", PURPLE, self._reset_clustering)
        self.btn_reset.pack(fill='x', pady=3)

        self.progress_var = tk.DoubleVar(value=0)
        prog_style = ttk.Style()
        prog_style.configure('Green.Horizontal.TProgressbar',
                             troughcolor=BG_MAIN, background=GREEN, thickness=8)
        self.progress_bar = ttk.Progressbar(ctrl, variable=self.progress_var,
                                             maximum=100,
                                             style='Green.Horizontal.TProgressbar')
        self.progress_bar.pack(fill='x', pady=3)
        self.iter_lbl = tk.Label(ctrl, text="Ітерація: —", font=('Courier', 8),
                                  fg=FG_DIM, bg=BG_CARD)
        self.iter_lbl.pack(anchor='w')

        # ── Результати ──
        res = self._card(left, "📊  РЕЗУЛЬТАТИ")
        res.pack(fill='both', expand=True)
        self.res_vars = {}
        rows_res = [
            ("Алгоритм",       'algo',   ACCENT),
            ("K (фін.)",       'k_fin',  YELLOW),
            ("Ітерацій",       'niters', FG_MAIN),
            ("Інерція",        'inertia',RED),
            ("Силует",         'sil',    GREEN),
            ("Davies-Bouldin", 'db',     ORANGE),
            ("Час (с)",        'time',   WHITE),
        ]
        for label, key, color in rows_res:
            row = tk.Frame(res, bg=BG_CARD)
            row.pack(fill='x', pady=1)
            tk.Label(row, text=label, font=('Courier', 9), fg=FG_DIM,
                     bg=BG_CARD, width=16, anchor='w').pack(side='left', padx=4)
            v = tk.StringVar(value="—")
            self.res_vars[key] = v
            tk.Label(row, textvariable=v, font=('Courier', 10, 'bold'),
                     fg=color, bg=BG_CARD).pack(side='right', padx=6)

        # ── Графіки ──
        self._build_main_graphs(right)

    def _build_main_graphs(self, parent):
        self.fig_main = plt.figure(figsize=(12, 8), facecolor=BG_MAIN)
        gs = GridSpec(2, 3, figure=self.fig_main,
                      hspace=0.45, wspace=0.35,
                      left=0.05, right=0.97, top=0.93, bottom=0.08)

        self.ax_orig      = self.fig_main.add_subplot(gs[0, 0])
        self.ax_cluster   = self.fig_main.add_subplot(gs[0, 1])
        self.ax_true      = self.fig_main.add_subplot(gs[0, 2])
        self.ax_conv      = self.fig_main.add_subplot(gs[1, 0])
        self.ax_scatter   = self.fig_main.add_subplot(gs[1, 1])
        self.ax_extra     = self.fig_main.add_subplot(gs[1, 2])

        for ax in (self.ax_orig, self.ax_cluster, self.ax_true):
            ax.axis('off')

        self.ax_orig.set_title('Оригінальний знімок (RGB)', fontsize=9, color=FG_MAIN)
        self.ax_cluster.set_title('Результат кластеризації', fontsize=9, color=FG_MAIN)
        self.ax_true.set_title('Еталонна розмітка', fontsize=9, color=FG_MAIN)
        self.ax_conv.set_title('Збіжність (інерція)', fontsize=9, color=FG_MAIN)
        self.ax_conv.set_xlabel('Ітерація', fontsize=8)
        self.ax_conv.grid(True, alpha=0.2)
        self.ax_scatter.set_title('Розподіл пікселів (R vs NIR)', fontsize=9, color=FG_MAIN)
        self.ax_scatter.grid(True, alpha=0.2)
        self.ax_extra.set_title('Кількість кластерів / феромон', fontsize=9, color=FG_MAIN)
        self.ax_extra.grid(True, alpha=0.2)

        self._draw_original()
        self._draw_true_labels()

        self.canvas_main = FigureCanvasTkAgg(self.fig_main, master=parent)
        self.canvas_main.get_tk_widget().pack(fill='both', expand=True)
        self.canvas_main.draw()

    def _draw_original(self):
        if self.image is None:
            return
        rgb = self.image[:, :, :3].astype(np.uint8).clip(0, 255)
        self.ax_orig.cla()
        self.ax_orig.imshow(rgb)
        title = 'Оригінальний знімок (RGB)'
        if self._image_mode == 'file' and self._loaded_filepath:
            fname = os.path.basename(self._loaded_filepath)
            # Скорочуємо якщо довге ім'я
            if len(fname) > 22:
                fname = fname[:19] + '...'
            title = f'Фото: {fname}'
        self.ax_orig.set_title(title, fontsize=9, color=FG_MAIN)
        self.ax_orig.axis('off')

    def _draw_true_labels(self):
        if self.labels_true is None:
            # Реальне фото — немає еталону
            self.ax_true.cla()
            self.ax_true.set_title('Еталонна розмітка\n(немає для реального фото)',
                                   fontsize=8, color=FG_DIM)
            self.ax_true.text(0.5, 0.5, 'N/A', ha='center', va='center',
                              fontsize=20, color=FG_DIM, transform=self.ax_true.transAxes)
            self.ax_true.axis('off')
            return
        self.ax_true.cla()
        cmap = mcolors.ListedColormap(CLUSTER_COLORS[:len(self.classes)])
        self.ax_true.imshow(self.labels_true, cmap=cmap,
                            vmin=0, vmax=len(self.classes) - 1)
        self.ax_true.set_title('Еталонна розмітка', fontsize=9, color=FG_MAIN)
        self.ax_true.axis('off')

    def _draw_cluster_result(self):
        if self.result_labels is None:
            return
        h, w = self.image.shape[:2]
        lbl_img = self.result_labels.reshape(h, w)
        k = len(np.unique(self.result_labels))
        cmap = mcolors.ListedColormap(CLUSTER_COLORS[:k])
        self.ax_cluster.cla()
        self.ax_cluster.imshow(lbl_img, cmap=cmap, vmin=0, vmax=k - 1)
        self.ax_cluster.set_title(
            f'Кластеризація: {self.algo_var.get()} (K={k})', fontsize=9, color=FG_MAIN)
        self.ax_cluster.axis('off')

    def _draw_convergence(self):
        inertia = self.progress_data.get('inertia_hist', [])
        if not inertia:
            return
        self.ax_conv.cla()
        self.ax_conv.set_title('Збіжність (інерція)', fontsize=9, color=FG_MAIN)
        self.ax_conv.grid(True, alpha=0.2)
        xs = list(range(1, len(inertia) + 1))
        self.ax_conv.plot(xs, inertia, color=ACCENT, lw=2)
        self.ax_conv.fill_between(xs, inertia, alpha=0.15, color=ACCENT)
        self.ax_conv.set_xlabel('Ітерація', fontsize=8)
        self.ax_conv.tick_params(labelsize=7)

    def _draw_scatter(self):
        if self.result_labels is None or self.pixels is None:
            return
        self.ax_scatter.cla()
        self.ax_scatter.set_title('Розподіл пікселів (R vs NIR)', fontsize=9, color=FG_MAIN)
        self.ax_scatter.grid(True, alpha=0.2)

        n = len(self.pixels)
        idx = np.random.default_rng(0).choice(n, min(1500, n), replace=False)
        Xs = self.pixels[idx]
        Ls = self.result_labels[idx]

        unique_ks = np.unique(Ls)
        for k in unique_ks:
            mask = Ls == k
            color = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
            cls_name = LAND_CLASSES[k % len(LAND_CLASSES)]
            self.ax_scatter.scatter(Xs[mask, 0], Xs[mask, 3], s=3,
                                    color=color, alpha=0.5, label=cls_name)
        self.ax_scatter.legend(fontsize=6, markerscale=3, loc='upper right')
        self.ax_scatter.set_xlabel('Red', fontsize=8)
        self.ax_scatter.set_ylabel('NIR', fontsize=8)
        self.ax_scatter.tick_params(labelsize=7)

    def _draw_extra(self):
        algo = self.algo_var.get()
        self.ax_extra.cla()
        self.ax_extra.grid(True, alpha=0.2)
        self.ax_extra.tick_params(labelsize=7)

        k_hist   = self.progress_data.get('k_hist', [])
        ph_hist  = self.progress_data.get('pheromone_hist', [])

        if algo == 'ISODATA' and k_hist:
            xs = list(range(1, len(k_hist) + 1))
            self.ax_extra.step(xs, k_hist, color=YELLOW, lw=2, where='mid')
            self.ax_extra.set_title('Кількість кластерів (ISODATA)', fontsize=9, color=FG_MAIN)
            self.ax_extra.set_xlabel('Ітерація', fontsize=8)
            self.ax_extra.set_ylabel('K', fontsize=8)
        elif algo == 'ACO' and ph_hist:
            xs = list(range(1, len(ph_hist) + 1))
            self.ax_extra.plot(xs, ph_hist, color=PURPLE, lw=2)
            self.ax_extra.fill_between(xs, ph_hist, alpha=0.15, color=PURPLE)
            self.ax_extra.set_title('Середній рівень феромону (ACO)', fontsize=9, color=FG_MAIN)
            self.ax_extra.set_xlabel('Ітерація', fontsize=8)
        elif self.result_labels is not None:
            unique, counts = np.unique(self.result_labels, return_counts=True)
            colors = [CLUSTER_COLORS[k % len(CLUSTER_COLORS)] for k in unique]
            labels_names = [LAND_CLASSES[k % len(LAND_CLASSES)] for k in unique]
            bars = self.ax_extra.bar(range(len(unique)), counts, color=colors, alpha=0.85)
            self.ax_extra.set_xticks(range(len(unique)))
            self.ax_extra.set_xticklabels(labels_names, rotation=30, ha='right', fontsize=6)
            self.ax_extra.set_title('Розмір кластерів (пікселів)', fontsize=9, color=FG_MAIN)
            for bar, cnt in zip(bars, counts):
                self.ax_extra.text(bar.get_x() + bar.get_width() / 2,
                                   bar.get_height() + 5, str(cnt),
                                   ha='center', va='bottom', fontsize=6, color=FG_DIM)

    # ── ВКЛАДКА 2: Порівняння ─────────────────────────────────
    def _build_tab_compare(self, parent):
        top = tk.Frame(parent, bg=BG_MAIN)
        top.pack(fill='x', padx=8, pady=6)
        self._btn(top, "⚡ Порівняти всі алгоритми", ACCENT,
                  self._run_comparison).pack(side='left', padx=4)
        self.compare_status = tk.Label(top, text="Натисніть 'Порівняти' для запуску",
                                       font=('Courier', 9), fg=FG_DIM, bg=BG_MAIN)
        self.compare_status.pack(side='left', padx=12)

        self.fig_cmp = plt.figure(figsize=(13, 8), facecolor=BG_MAIN)
        gs = GridSpec(2, 3, figure=self.fig_cmp,
                      hspace=0.5, wspace=0.35,
                      left=0.06, right=0.97, top=0.92, bottom=0.1)

        self.ax_cmp_km  = self.fig_cmp.add_subplot(gs[0, 0])
        self.ax_cmp_iso = self.fig_cmp.add_subplot(gs[0, 1])
        self.ax_cmp_aco = self.fig_cmp.add_subplot(gs[0, 2])
        self.ax_cmp_conv = self.fig_cmp.add_subplot(gs[1, 0:2])
        self.ax_cmp_bar  = self.fig_cmp.add_subplot(gs[1, 2])

        for ax, t in ((self.ax_cmp_km,  'K-Means'),
                      (self.ax_cmp_iso, 'ISODATA'),
                      (self.ax_cmp_aco, 'ACO')):
            ax.set_title(t, fontsize=9, color=FG_MAIN)
            ax.axis('off')

        self.ax_cmp_conv.set_title('Збіжність інерції — всі алгоритми', fontsize=9, color=FG_MAIN)
        self.ax_cmp_conv.grid(True, alpha=0.2)
        self.ax_cmp_bar.set_title('Порівняння метрик', fontsize=9, color=FG_MAIN)
        self.ax_cmp_bar.grid(True, alpha=0.2)

        self.canvas_cmp = FigureCanvasTkAgg(self.fig_cmp, master=parent)
        self.canvas_cmp.get_tk_widget().pack(fill='both', expand=True, padx=6, pady=4)
        self.canvas_cmp.draw()

    # ── ВКЛАДКА 3: Метрики ────────────────────────────────────
    def _build_tab_metrics(self, parent):
        top = tk.Frame(parent, bg=BG_MAIN)
        top.pack(fill='x', padx=8, pady=6)
        self._btn(top, "🔄 Оновити метрики", ACCENT, self._update_metrics).pack(side='left', padx=4)

        self.fig_met = plt.figure(figsize=(12, 6), facecolor=BG_MAIN)
        gs = GridSpec(1, 3, figure=self.fig_met,
                      hspace=0.4, wspace=0.4,
                      left=0.07, right=0.97, top=0.88, bottom=0.15)

        self.ax_met_pie   = self.fig_met.add_subplot(gs[0, 0])
        self.ax_met_hist  = self.fig_met.add_subplot(gs[0, 1])
        self.ax_met_radar = self.fig_met.add_subplot(gs[0, 2])

        self.ax_met_pie.set_title('Частка класів (%)', fontsize=9, color=FG_MAIN)
        self.ax_met_hist.set_title('Гістограма каналів', fontsize=9, color=FG_MAIN)
        self.ax_met_hist.grid(True, alpha=0.2)
        self.ax_met_radar.set_title('Спектральні профілі кластерів', fontsize=9, color=FG_MAIN)
        self.ax_met_radar.grid(True, alpha=0.2)

        self.canvas_met = FigureCanvasTkAgg(self.fig_met, master=parent)
        self.canvas_met.get_tk_widget().pack(fill='both', expand=True, padx=6, pady=4)

        tbl_frame = tk.Frame(parent, bg=BG_MAIN)
        tbl_frame.pack(fill='x', padx=8, pady=4)

        style = ttk.Style()
        style.configure('Met.Treeview',
                        background=BG_CARD, foreground=FG_MAIN,
                        fieldbackground=BG_CARD, font=('Courier', 9), rowheight=24)
        style.configure('Met.Treeview.Heading',
                        background=BG_PANEL, foreground=ACCENT,
                        font=('Courier', 9, 'bold'))
        style.map('Met.Treeview', background=[('selected', '#1e3a5f')])

        cols = ('Кластер', 'Клас', 'Пікселів', '%', 'Серед. R', 'Серед. G', 'Серед. B', 'Серед. NIR')
        self.met_tree = ttk.Treeview(tbl_frame, columns=cols, show='headings',
                                     style='Met.Treeview', height=8)
        widths = [70, 160, 80, 60, 80, 80, 80, 90]
        for col, w in zip(cols, widths):
            self.met_tree.heading(col, text=col)
            self.met_tree.column(col, width=w, anchor='center')
        self.met_tree.pack(fill='x')
        self.canvas_met.draw()

    # ── ВКЛАДКА 4: Звіт ──────────────────────────────────────
    def _build_tab_report(self, parent):
        top = tk.Frame(parent, bg=BG_MAIN)
        top.pack(fill='x', padx=8, pady=6)
        self._btn(top, "🔄 Оновити звіт", ACCENT, self._update_report).pack(side='left', padx=4)
        self._btn(top, "💾 Зберегти звіт", YELLOW, self._save_report).pack(side='left', padx=4)

        self.report_text = scrolledtext.ScrolledText(
            parent, font=('Courier', 10), bg='#060d18', fg=FG_MAIN,
            relief='flat', insertbackground=FG_MAIN)
        self.report_text.pack(fill='both', expand=True, padx=8, pady=4)
        self.report_text.tag_config('header', foreground=ACCENT, font=('Courier', 11, 'bold'))
        self.report_text.tag_config('good',   foreground=GREEN)
        self.report_text.tag_config('warn',   foreground=YELLOW)
        self.report_text.tag_config('bad',    foreground=RED)
        self.report_text.tag_config('dim',    foreground=FG_DIM)
        self._update_report()

    # ── Логіка запуску ────────────────────────────────────────
    def _get_params(self):
        def gf(key, default):
            try:
                return float(self._param_rows[key].get())
            except:
                return default
        def gi(key, default):
            try:
                return int(float(self._param_rows[key].get()))
            except:
                return default
        return {
            'k':        gi('k', 6),
            'max_iter': gi('max_iter', 60),
            'tol':      gf('tol', 0.001),
            'n_ants':   gi('n_ants', 20),
            'alpha':    gf('alpha', 1.0),
            'beta':     gf('beta', 2.0),
            'rho':      gf('rho', 0.3),
            'theta_n':  gi('theta_n', 10),
            'theta_s':  gf('theta_s', 0.08),
            'theta_c':  gf('theta_c', 0.20),
        }

    def _run_clustering(self):
        if self._running:
            return

        # ── Попередження для ACO з великою кількістю мурах ──
        p = self._get_params()
        if self.algo_var.get() == 'ACO' and p['n_ants'] > 30:
            proceed = messagebox.askyesno(
                "Увага — ACO може бути повільним",
                f"Вибрано {p['n_ants']} мурах для 9216 пікселів.\n"
                f"Рекомендована кількість: ≤ 25.\n\n"
                f"Продовжити все одно?"
            )
            if not proceed:
                return

        self._running = True
        self._paused  = False
        self._stop_flag[0] = False
        self._saved_model  = None
        self.btn_run.config(state='disabled')
        self.btn_stop_.config(state='normal')
        self.btn_resume.config(state='disabled')
        self.btn_reset.config(state='normal')
        self.progress_data = {
            'iter': 0, 'max_iter': 1,
            'inertia_hist': [], 'k_hist': [],
            'labels': None, 'centroids': None,
            'pheromone_hist': [],
        }
        self.progress_var.set(0)
        self.status_lbl.config(text="Обчислення...", fg=YELLOW)
        threading.Thread(target=self._clustering_thread, daemon=True).start()

    def _clustering_thread(self):
        t0 = time.time()
        p  = self._get_params()
        X  = self.pixels_norm
        algo = self.algo_var.get()

        def cb_km(it, labels, inertia, centroids):
            with self._lock:
                self.progress_data['iter'] = it
                self.progress_data['inertia_hist'].append(inertia)
                self.progress_data['labels'] = labels.copy()
                self.progress_data['centroids'] = centroids.copy()

        def cb_iso(it, labels, inertia, centroids, k_cur):
            with self._lock:
                self.progress_data['iter'] = it
                self.progress_data['inertia_hist'].append(inertia)
                self.progress_data['k_hist'].append(k_cur)
                self.progress_data['labels'] = labels.copy()
                self.progress_data['centroids'] = centroids.copy()

        def cb_aco(it, labels, inertia, centroids):
            with self._lock:
                self.progress_data['iter'] = it
                self.progress_data['inertia_hist'].append(inertia)
                self.progress_data['labels'] = labels.copy() if labels is not None else None
                self.progress_data['centroids'] = centroids.copy()

        try:
            if algo == 'K-Means':
                self.progress_data['max_iter'] = p['max_iter']
                model = KMeans(k=p['k'], max_iter=p['max_iter'], tol=p['tol'])
                model.fit(X, callback=cb_km, stop_flag=self._stop_flag)

            elif algo == 'ISODATA':
                self.progress_data['max_iter'] = p['max_iter']
                # ВИПРАВЛЕННЯ: k_init = max(2, k-2) але не менше 2
                k_init = max(2, p['k'] - 2)
                model = ISODATA(
                    k_init=k_init, k_min=2, k_max=p['k'] + 4,
                    max_iter=p['max_iter'],
                    theta_n=p['theta_n'], theta_s=p['theta_s'], theta_c=p['theta_c']
                )
                model.fit(X, callback=cb_iso, stop_flag=self._stop_flag)

            else:  # ACO
                self.progress_data['max_iter'] = p['max_iter']
                model = ACOClustering(
                    k=p['k'], n_ants=p['n_ants'], max_iter=p['max_iter'],
                    alpha=p['alpha'], beta=p['beta'], rho=p['rho']
                )
                model.fit(X, callback=cb_aco, stop_flag=self._stop_flag)
                with self._lock:
                    self.progress_data['pheromone_hist'] = model.pheromone_hist.copy()

            elapsed = time.time() - t0
            self._saved_model = model

            labels = model.labels_
            centroids = model.centroids
            k_fin = len(np.unique(labels))

            self.root.after(0, lambda: self.status_lbl.config(
                text='Розрахунок метрик...', fg=YELLOW))

            sil = silhouette_sample(X, labels)
            db  = davies_bouldin(X, labels, centroids)
            inertia_fin = model.inertia_hist[-1] if model.inertia_hist else 0

            with self._lock:
                self.result_labels = labels
                self.result_cents  = centroids
                self._last_model   = model
                self._last_elapsed = elapsed
                self._last_metrics = {
                    'k_fin': k_fin,
                    'niters': model.n_iter_,
                    'inertia': inertia_fin,
                    'sil': sil,
                    'db': db,
                    'time': elapsed,
                    'algo': algo,
                }

            self.root.after(0, self._on_clustering_done)

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Помилка", str(e)))
            self.root.after(0, self._reset_buttons)

    def _on_clustering_done(self):
        m = self._last_metrics
        self.res_vars['algo'].set(m['algo'])
        self.res_vars['k_fin'].set(str(m['k_fin']))
        self.res_vars['niters'].set(str(m['niters']))
        self.res_vars['inertia'].set(f"{m['inertia']:.1f}")
        self.res_vars['sil'].set(f"{m['sil']:.4f}")
        self.res_vars['db'].set(f"{m['db']:.4f}")
        self.res_vars['time'].set(f"{m['time']:.2f}")

        self._draw_cluster_result()
        self._draw_convergence()
        self._draw_scatter()
        self._draw_extra()
        self.canvas_main.draw_idle()

        self._update_metrics()
        self._update_report()

        stopped_early = self._stop_flag[0]
        if stopped_early:
            self.status_lbl.config(
                text=f"Зупинено на іт.{m['niters']}  |  K={m['k_fin']}  |  Силует={m['sil']:.3f}",
                fg=ORANGE)
        else:
            self.status_lbl.config(
                text=f"Готово! K={m['k_fin']}  |  Силует={m['sil']:.3f}  |  {m['time']:.1f}с",
                fg=GREEN)
        self._reset_buttons()
        self._running = False

    def _reset_buttons(self):
        self.btn_run.config(state='normal')
        self.btn_stop_.config(state='disabled')
        has_partial = (self._saved_model is not None and self._stop_flag[0])
        self.btn_resume.config(state='normal' if has_partial else 'disabled')
        self.btn_reset.config(state='normal')
        self._running = False

    def _stop_clustering(self):
        self._stop_flag[0] = True
        self.status_lbl.config(text="Зупинка після поточної ітерації...", fg=ORANGE)
        self.btn_stop_.config(state='disabled')

    def _resume_clustering(self):
        if self._running or self._saved_model is None:
            return
        model = self._saved_model
        p = self._get_params()
        algo = self.algo_var.get()

        extra_iters = max(10, p['max_iter'] // 2)
        model.max_iter = model.n_iter_ + extra_iters

        self._running = True
        self._paused  = False
        self._stop_flag[0] = False
        self.btn_run.config(state='disabled')
        self.btn_stop_.config(state='normal')
        self.btn_resume.config(state='disabled')
        self.progress_data['max_iter'] = model.max_iter
        self.status_lbl.config(text=f"Продовження з іт.{model.n_iter_}...", fg=ACCENT)

        def run_resume():
            t0 = time.time()
            X  = self.pixels_norm

            def cb(it, labels, inertia, *args):
                with self._lock:
                    self.progress_data['iter'] = it
                    self.progress_data['inertia_hist'].append(inertia)
                    if labels is not None:
                        self.progress_data['labels'] = labels.copy()
                    if len(args) >= 2:
                        self.progress_data['k_hist'].append(args[1])

            try:
                model.fit(X, callback=cb, stop_flag=self._stop_flag)
                elapsed = time.time() - t0
                sil = silhouette_sample(X, model.labels_)
                db  = davies_bouldin(X, model.labels_, model.centroids)
                with self._lock:
                    self.result_labels = model.labels_
                    self.result_cents  = model.centroids
                    self._saved_model  = model
                    k_fin = len(np.unique(model.labels_))
                    self._last_metrics = {
                        'k_fin': k_fin, 'niters': model.n_iter_,
                        'inertia': model.inertia_hist[-1] if model.inertia_hist else 0,
                        'sil': sil, 'db': db, 'time': elapsed, 'algo': algo,
                    }
                self.root.after(0, self._on_clustering_done)
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Помилка", str(e)))
                self.root.after(0, self._reset_buttons)

        threading.Thread(target=run_resume, daemon=True).start()

    def _reset_clustering(self):
        if self._running:
            self._stop_flag[0] = True
            time.sleep(0.05)
        self._saved_model   = None
        self._stop_flag[0]  = False
        self._running       = False
        self._paused        = False
        self.result_labels  = None
        self.result_cents   = None
        self.progress_data  = {
            'iter': 0, 'max_iter': 1,
            'inertia_hist': [], 'k_hist': [],
            'labels': None, 'centroids': None,
            'pheromone_hist': [],
        }
        self.progress_var.set(0)
        self.iter_lbl.config(text="Ітерація: —")
        for v in self.res_vars.values():
            v.set("—")
        self.ax_cluster.cla()
        self.ax_conv.cla()
        self.ax_scatter.cla()
        self.ax_extra.cla()
        self.ax_cluster.set_title('Результат кластеризації', fontsize=9, color=FG_MAIN)
        self.ax_cluster.axis('off')
        self.ax_conv.set_title('Збіжність (інерція)', fontsize=9, color=FG_MAIN)
        self.ax_conv.grid(True, alpha=0.2)
        self.ax_scatter.set_title('Розподіл пікселів (R vs NIR)', fontsize=9, color=FG_MAIN)
        self.ax_scatter.grid(True, alpha=0.2)
        self.ax_extra.set_title('Кількість кластерів / феромон', fontsize=9, color=FG_MAIN)
        self.ax_extra.grid(True, alpha=0.2)
        self.canvas_main.draw_idle()
        self.btn_run.config(state='normal')
        self.btn_stop_.config(state='disabled')
        self.btn_resume.config(state='disabled')
        self.btn_reset.config(state='normal')
        self.status_lbl.config(text="Скинуто. Готовий до нового запуску.", fg=FG_DIM)

    def _schedule_refresh(self):
        if self._closed:
            return
        try:
            if self._running:
                with self._lock:
                    it   = self.progress_data.get('iter', 0)
                    mit  = self.progress_data.get('max_iter', 1)
                    k_hist = list(self.progress_data.get('k_hist', []))
                    inertia = list(self.progress_data.get('inertia_hist', []))

                pct = min(100, it / max(mit, 1) * 100)
                self.progress_var.set(pct)

                # ── Оновлений iter_lbl з K для ISODATA ──
                algo = self.algo_var.get()
                if algo == 'ISODATA' and k_hist:
                    self.iter_lbl.config(
                        text=f"Ітерація: {it} / {mit}  |  K={k_hist[-1]}")
                else:
                    self.iter_lbl.config(text=f"Ітерація: {it} / {mit}")

                # Живе оновлення графіка збіжності
                if len(inertia) >= 2:
                    self.ax_conv.cla()
                    self.ax_conv.set_title('Збіжність (інерція)', fontsize=9, color=FG_MAIN)
                    self.ax_conv.grid(True, alpha=0.2)
                    xs = list(range(1, len(inertia) + 1))
                    self.ax_conv.plot(xs, inertia, color=ACCENT, lw=2)
                    self.ax_conv.tick_params(labelsize=7)
                    self.canvas_main.draw_idle()

            self._after_id = self.root.after(800, self._schedule_refresh)
        except tk.TclError:
            pass

    # ── Порівняння ────────────────────────────────────────────
    def _run_comparison(self):
        self.compare_status.config(text="Обчислення... (~30–60с)", fg=YELLOW)
        threading.Thread(target=self._compare_thread, daemon=True).start()

    def _compare_thread(self):
        X = self.pixels_norm
        results = {}

        k_val = self._get_params()['k']
        k_init_iso = max(2, k_val - 2)

        for name, cls_, kwargs in [
            ('K-Means', KMeans,      dict(k=k_val, max_iter=50, tol=0.001)),
            ('ISODATA', ISODATA,     dict(k_init=k_init_iso, k_min=2,
                                         k_max=k_val + 4, max_iter=40,
                                         theta_n=10, theta_s=0.08, theta_c=0.20)),
            ('ACO',     ACOClustering, dict(k=k_val, n_ants=20, max_iter=30,
                                           alpha=1.0, beta=2.0, rho=0.3)),
        ]:
            t0 = time.time()
            m  = cls_(**kwargs)
            m.fit(X)
            elapsed = time.time() - t0
            sil = silhouette_sample(X, m.labels_)
            db  = davies_bouldin(X, m.labels_, m.centroids)
            results[name] = {
                'labels':    m.labels_,
                'centroids': m.centroids,
                'inertia':   m.inertia_hist,
                'sil':       sil,
                'db':        db,
                'time':      elapsed,
                'k':         len(np.unique(m.labels_)),
            }

        self.root.after(0, self._draw_comparison, results)

    def _draw_comparison(self, results):
        h, w = self.image.shape[:2]
        axes_map = {
            'K-Means': self.ax_cmp_km,
            'ISODATA': self.ax_cmp_iso,
            'ACO':     self.ax_cmp_aco,
        }
        colors_map = {'K-Means': ACCENT, 'ISODATA': GREEN, 'ACO': PURPLE}

        for name, res in results.items():
            ax = axes_map[name]
            ax.cla()
            lbl_img = res['labels'].reshape(h, w)
            k = res['k']
            cmap = mcolors.ListedColormap(CLUSTER_COLORS[:k])
            ax.imshow(lbl_img, cmap=cmap, vmin=0, vmax=k-1)
            ax.set_title(
                f"{name} | K={k} | Sil={res['sil']:.3f} | {res['time']:.1f}с",
                fontsize=8, color=FG_MAIN)
            ax.axis('off')

        self.ax_cmp_conv.cla()
        self.ax_cmp_conv.set_title('Збіжність інерції — всі алгоритми', fontsize=9, color=FG_MAIN)
        self.ax_cmp_conv.grid(True, alpha=0.2)
        for name, res in results.items():
            inh = res['inertia']
            if inh:
                xs = list(range(1, len(inh)+1))
                self.ax_cmp_conv.plot(xs, inh, color=colors_map[name], lw=2, label=name)
        self.ax_cmp_conv.legend(fontsize=8)
        self.ax_cmp_conv.tick_params(labelsize=7)

        self.ax_cmp_bar.cla()
        self.ax_cmp_bar.set_title('Порівняння метрик (нормалізовані)', fontsize=9, color=FG_MAIN)
        self.ax_cmp_bar.grid(True, alpha=0.2)

        names = list(results.keys())
        sils  = [results[n]['sil'] for n in names]
        dbs   = [1 / (results[n]['db'] + 0.01) for n in names]
        max_db_inv = max(dbs) if dbs else 1
        dbs_norm = [x / max_db_inv for x in dbs]

        x = np.arange(len(names))
        w_ = 0.35
        self.ax_cmp_bar.bar(x - w_/2, sils, w_, label='Силует (↑)',
                            color=[colors_map[n] for n in names], alpha=0.85)
        self.ax_cmp_bar.bar(x + w_/2, dbs_norm, w_, label='1/DB норм (↑)',
                            color=[colors_map[n] for n in names], alpha=0.45)
        self.ax_cmp_bar.set_xticks(x)
        self.ax_cmp_bar.set_xticklabels(names, fontsize=9)
        self.ax_cmp_bar.legend(fontsize=7)
        self.ax_cmp_bar.tick_params(labelsize=7)

        self.canvas_cmp.draw_idle()
        self.compare_status.config(
            text=f"Готово! K-Means={results['K-Means']['sil']:.3f}  "
                 f"ISODATA={results['ISODATA']['sil']:.3f}  "
                 f"ACO={results['ACO']['sil']:.3f}", fg=GREEN)

    # ── Метрики ───────────────────────────────────────────────
    def _update_metrics(self):
        if self.result_labels is None:
            return

        self.ax_met_pie.cla()
        unique, counts = np.unique(self.result_labels, return_counts=True)
        k = len(unique)
        colors_pie = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in unique]
        labels_pie  = [LAND_CLASSES[i % len(LAND_CLASSES)] for i in unique]
        self.ax_met_pie.pie(counts, labels=labels_pie, colors=colors_pie,
                            autopct='%1.1f%%', pctdistance=0.8,
                            textprops={'color': FG_MAIN, 'fontsize': 7})
        self.ax_met_pie.set_title('Частка класів (%)', fontsize=9, color=FG_MAIN)

        self.ax_met_hist.cla()
        channel_names = ['Red', 'Green', 'Blue', 'NIR']
        channel_colors = [RED, GREEN, ACCENT, PURPLE]
        for ci, (cn, cc) in enumerate(zip(channel_names, channel_colors)):
            vals = self.pixels[:, ci]
            self.ax_met_hist.hist(vals, bins=50, alpha=0.5, color=cc, label=cn, density=True)
        self.ax_met_hist.set_title('Гістограма каналів', fontsize=9, color=FG_MAIN)
        self.ax_met_hist.legend(fontsize=7)
        self.ax_met_hist.grid(True, alpha=0.2)
        self.ax_met_hist.tick_params(labelsize=7)

        self.ax_met_radar.cla()
        self.ax_met_radar.set_title('Спектральні профілі кластерів', fontsize=9, color=FG_MAIN)
        channel_names = ['R', 'G', 'B', 'NIR']
        xs = list(range(4))
        for ki in unique:
            mask = self.result_labels == ki
            mean_profile = self.pixels[mask].mean(axis=0)
            color = CLUSTER_COLORS[ki % len(CLUSTER_COLORS)]
            cls_name = LAND_CLASSES[ki % len(LAND_CLASSES)]
            self.ax_met_radar.plot(xs, mean_profile, color=color, lw=2,
                                   marker='o', ms=5, label=cls_name)
        self.ax_met_radar.set_xticks(xs)
        self.ax_met_radar.set_xticklabels(channel_names, fontsize=9)
        self.ax_met_radar.legend(fontsize=6, loc='upper left')
        self.ax_met_radar.grid(True, alpha=0.2)
        self.ax_met_radar.tick_params(labelsize=7)

        self.canvas_met.draw_idle()

        for row in self.met_tree.get_children():
            self.met_tree.delete(row)
        total = len(self.result_labels)
        for ki in unique:
            mask   = self.result_labels == ki
            cnt    = mask.sum()
            pct    = cnt / total * 100
            means  = self.pixels[mask].mean(axis=0)
            cls_name = LAND_CLASSES[ki % len(LAND_CLASSES)]
            self.met_tree.insert('', 'end', values=(
                ki, cls_name, cnt, f"{pct:.1f}",
                f"{means[0]:.1f}", f"{means[1]:.1f}",
                f"{means[2]:.1f}", f"{means[3]:.1f}",
            ))

    # ── Звіт ─────────────────────────────────────────────────
    def _update_report(self):
        self.report_text.config(state='normal')
        self.report_text.delete('1.0', 'end')
        now = datetime.now().strftime("%d.%m.%Y %H:%M")

        def ins(text, tag=''):
            self.report_text.insert('end', text, tag)

        ins(f"{'='*68}\n", 'dim')
        ins(f"  ЗВІТ КЛАСТЕРИЗАЦІЇ СУПУТНИКОВИХ ЗНІМКІВ\n", 'header')
        ins(f"  Сформовано: {now}\n", 'dim')
        ins(f"{'='*68}\n\n", 'dim')

        ins("ВХІДНІ ДАНІ\n", 'header')
        ins(f"  Розмір знімка:     96 x 96 пікселів (9 216 пікселів)\n")
        ins(f"  Кількість каналів: 4 (Red, Green, Blue, NIR)\n")

        if self._image_mode == 'file' and self._loaded_filepath:
            ins(f"  Джерело:           Завантажений файл\n")
            ins(f"  Файл:              {os.path.basename(self._loaded_filepath)}\n")
            ins(f"  NIR канал:         Синтезований (обернена яскравість)\n")
        else:
            ins(f"  Джерело:           Синтетичний знімок\n")
            ins(f"  Еталонних класів:  {len(self.classes) if self.classes else '—'}\n")
            ins(f"  Класи: {', '.join(self.classes) if self.classes else '—'}\n")
        ins("\n")

        if self.result_labels is not None and hasattr(self, '_last_metrics'):
            m = self._last_metrics
            ins("РЕЗУЛЬТАТИ КЛАСТЕРИЗАЦІЇ\n", 'header')
            ins(f"  Алгоритм:         {m['algo']}\n")
            ins(f"  Фінальне K:       {m['k_fin']}\n")
            ins(f"  Ітерацій:         {m['niters']}\n")
            ins(f"  Інерція:          {m['inertia']:.2f}\n")

            sil = m['sil']
            sil_tag = 'good' if sil > 0.5 else ('warn' if sil > 0.25 else 'bad')
            ins(f"  Силуетний коеф.:  {sil:.4f}   ", sil_tag)
            ins(f"({'Добре' if sil>0.5 else 'Задовільно' if sil>0.25 else 'Погано'})\n", sil_tag)

            db = m['db']
            db_tag = 'good' if db < 1.0 else ('warn' if db < 2.0 else 'bad')
            ins(f"  Davies-Bouldin:   {db:.4f}   ", db_tag)
            ins(f"({'Добре' if db<1.0 else 'Задовільно' if db<2.0 else 'Погано'})\n", db_tag)

            ins(f"  Час виконання:    {m['time']:.2f} с\n\n")

            ins("АНАЛІЗ КЛАСТЕРІВ\n", 'header')
            unique, counts = np.unique(self.result_labels, return_counts=True)
            total = len(self.result_labels)
            for ki, cnt in zip(unique, counts):
                pct = cnt / total * 100
                cls_name = LAND_CLASSES[ki % len(LAND_CLASSES)]
                means = self.pixels[self.result_labels == ki].mean(axis=0)
                ins(f"\n  Кластер {ki}: {cls_name}\n", 'good' if ki % 2 == 0 else 'warn')
                ins(f"    Пікселів: {cnt} ({pct:.1f}%)\n", 'dim')
                ins(f"    Середні значення: R={means[0]:.1f}  G={means[1]:.1f}  "
                    f"B={means[2]:.1f}  NIR={means[3]:.1f}\n", 'dim')

            ins(f"\n{'='*68}\n", 'dim')
            ins("АЛГОРИТМІЧНИЙ АНАЛІЗ\n", 'header')

            algo = m['algo']
            if algo == 'K-Means':
                ins("  K-Means — швидкий і простий алгоритм.\n")
                ins("  + Швидка збіжність, детермінований результат\n", 'good')
                ins("  + Ефективний для сферичних, рівномірних кластерів\n", 'good')
                ins("  - Чутливий до початкової ініціалізації\n", 'warn')
                ins("  - Потребує заздалегідь заданого K\n", 'warn')
                ins("  - Погано обробляє некруглі кластери\n", 'bad')
            elif algo == 'ISODATA':
                ins("  ISODATA — розширений K-Means зі split/merge операціями.\n")
                ins("  + Автоматично визначає кількість кластерів\n", 'good')
                ins("  + Обробляє кластери різного розміру\n", 'good')
                ins("  + Видаляє малозначущі кластери\n", 'good')
                ins("  - Складніше налаштування параметрів\n", 'warn')
                ins("  - Повільніший за K-Means\n", 'warn')
            else:
                ins("  ACO (Мурашиний алгоритм) — метаевристичний підхід.\n")
                ins("  + Не застрягає в локальних мінімумах\n", 'good')
                ins("  + Адаптивний пошук через феромонну матрицю\n", 'good')
                ins("  - Повільніший, стохастичний\n", 'warn')
                ins("  - Потребує балансування параметрів (alpha, beta, rho)\n", 'warn')

        else:
            ins("\n  Запустіть кластеризацію для отримання результатів.\n\n", 'dim')

        ins(f"\n{'='*68}\n", 'dim')
        ins("  ЗАСТОСУВАННЯ\n", 'header')
        ins("  Кластеризація супутникових знімків використовується у:\n")
        ins("  • Картографуванні рослинного покриву та типів ґрунту\n")
        ins("  • Моніторингу змін землекористування\n")
        ins("  • Виявленні вирубок лісів та пожеж\n")
        ins("  • Аналізі врожайності та сільгоспугідь\n")
        ins("  • Управлінні водними ресурсами\n")
        ins(f"{'='*68}\n", 'dim')

        self.report_text.config(state='disabled')

    def _save_report(self):
        self._update_report()
        content = self.report_text.get('1.0', 'end')
        fname = f"satellite_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"
        try:
            save_path = filedialog.asksaveasfilename(
                title="Зберегти звіт",
                initialfile=fname,
                defaultextension=".txt",
                filetypes=[("Текстовий файл", "*.txt"), ("Всі файли", "*.*")]
            )
            if save_path:
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                messagebox.showinfo("Збережено", f"Звіт збережено:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося зберегти:\n{e}")

    def _new_image(self):
        n_classes = self._n_classes_var.get()
        seed = int(time.time()) % 10000
        self.image, self.labels_true, self.classes = generate_satellite_image(
            width=96, height=96, n_classes=n_classes, seed=seed
        )
        self.pixels = image_to_pixels(self.image)
        self.pixels_norm = (self.pixels - self.pixels.min(axis=0)) / \
                           (self.pixels.max(axis=0) - self.pixels.min(axis=0) + 1e-9)
        self.result_labels = None
        self._image_mode = 'synthetic'
        self._loaded_filepath = None
        self._draw_original()
        self._draw_true_labels()
        self.ax_cluster.cla()
        self.ax_cluster.set_title('Результат кластеризації', fontsize=9, color=FG_MAIN)
        self.ax_cluster.axis('off')
        self.canvas_main.draw_idle()
        self.status_lbl.config(text=f"Новий синтетичний знімок (seed={seed}, K={n_classes})", fg=ACCENT)

    # ── Закриття ──────────────────────────────────────────────
    def _on_close(self):
        self._closed  = True
        self._running = False
        if self._after_id:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
        self.root.destroy()

    # ── Helpers ───────────────────────────────────────────────
    @staticmethod
    def _card(parent, title):
        return tk.LabelFrame(parent, text=title, font=('Courier', 9, 'bold'),
                             fg=ACCENT, bg=BG_CARD, bd=1, relief='flat',
                             labelanchor='nw', padx=6, pady=4)

    @staticmethod
    def _btn(parent, text, color, cmd, state='normal'):
        return tk.Button(parent, text=text, command=cmd,
                         font=('Courier', 9, 'bold'),
                         bg=color, fg=BG_MAIN, activebackground=color,
                         relief='flat', bd=0, padx=8, pady=6,
                         cursor='hand2', state=state)


# ============================================================
# 5. ТОЧКА ВХОДУ
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app  = SatelliteClusteringApp(root)
    root.mainloop()