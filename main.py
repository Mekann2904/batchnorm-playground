# /Users/mekann/github/batchnorm-playground/main.py
# バッチ正規化のステップをアニメ表示するMatplotlibスクリプト。
# クリックでStep1-4を切り替え、学習用の動的なデモを提供する。
# 関連ファイル: demo.ipynb, requirements.txt, README.md

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import FancyArrowPatch
from matplotlib.animation import FuncAnimation
from matplotlib import font_manager as fm

# ----------------------------
# 日本語フォントは最初に一回だけ探す（キャッシュ）
# ----------------------------
_JP_FONT_CHOSEN = None

def setup_japanese_font_once():
    """
    Matplotlibのフォント候補を一度だけ探索し、最初に見つかったものを採用して固定する。
    """
    global _JP_FONT_CHOSEN
    if _JP_FONT_CHOSEN is not None:
        return _JP_FONT_CHOSEN

    mpl.rcParams["axes.unicode_minus"] = False

    candidates = [
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
        "Yu Gothic",
        "YuGothic",
        "Noto Sans CJK JP",
        "IPAexGothic",
        "IPAGothic",
        "TakaoGothic",
        "Meiryo",
        "MS Gothic",
    ]

    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            _JP_FONT_CHOSEN = name
            break

    if _JP_FONT_CHOSEN is None:
        _JP_FONT_CHOSEN = "DejaVu Sans"

    mpl.rcParams["font.family"] = [_JP_FONT_CHOSEN, "DejaVu Sans"]
    return _JP_FONT_CHOSEN


def make_non_gaussian_x(m=900, seed=0):
    rng = np.random.default_rng(seed)
    n1 = int(m * 0.65)
    n2 = int(m * 0.30)
    n3 = m - n1 - n2
    x1 = rng.normal(loc=-1.0, scale=0.6, size=n1)
    x2 = rng.normal(loc= 1.3, scale=0.9, size=n2)
    x3 = rng.normal(loc= 0.0, scale=3.0, size=n3)  # 外れ値寄り
    x = np.concatenate([x1, x2, x3])
    rng.shuffle(x)
    return x


def hist_density(arr, edges):
    h, _ = np.histogram(arr, bins=edges, density=True)
    return h


def set_span_rect(patch, x0, x1):
    x_left = float(min(x0, x1))
    width = float(abs(x1 - x0)) if abs(x1 - x0) > 0 else 1e-9
    patch.set_x(x_left)
    patch.set_width(width)


def smoothstep(t):
    # 0..1 を滑らかに（見た目が自然）
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class BatchNormMinimalDemo:
    """
    - Step1..4ボタンでステージ切替
    - 切替はアニメーションで補間（ヒスト、平均線、±1σ帯、参照線、矢印）
    - ボタンを小さく
    """
    def __init__(self, x, gamma=1.6, beta=2.0, bins=90, frames=28, interval=18):
        self.x = x
        self.gamma = float(gamma)
        self.beta = float(beta)

        self.frames = int(frames)
        self.interval = int(interval)

        # BN（バッチ統計）
        self.mu = float(np.mean(x))
        self.var = float(np.mean((x - self.mu) ** 2))
        self.std = float(np.sqrt(self.var + 1e-12))

        self.xhat = (x - self.mu) / self.std
        self.z = self.gamma * self.xhat
        self.y = self.z + self.beta

        # 共通bin
        self.edges = np.linspace(-12.0, 12.0, bins + 1)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2.0

        self.hx = hist_density(self.x, self.edges)
        self.hxhat = hist_density(self.xhat, self.edges)
        self.hz = hist_density(self.z, self.edges)
        self.hy = hist_density(self.y, self.edges)

        # y軸は固定（アニメ時の見え方安定）
        ymax = float(max(np.max(self.hx), np.max(self.hxhat), np.max(self.hz), np.max(self.hy)))
        self.ymax = ymax * 1.15

        # 図
        self.fig, self.ax = plt.subplots(figsize=(11, 6))
        self.fig.subplots_adjust(bottom=0.24, top=0.90)

        self.ax.set_xlim(-12.0, 12.0)
        self.ax.set_ylim(0.0, self.ymax)
        self.ax.set_xlabel("value")
        self.ax.set_ylabel("density")

        # 主線 + 参照線
        (self.line_main,) = self.ax.plot(self.centers, self.hx, lw=1.8)
        (self.line_ref,) = self.ax.plot(self.centers, self.hx, alpha=0.0, linestyle="--", lw=1.2)

        # 平均線と±1σ帯
        self.v_mean = self.ax.axvline(0.0, lw=1.2)
        self.band = self.ax.axvspan(-1.0, 1.0, alpha=0.10)

        # Step4用矢印
        self.arrow = FancyArrowPatch(
            (0.0, 0.92), (0.0, 0.92),
            transform=self.ax.get_xaxis_transform(),
            arrowstyle="<->",
            mutation_scale=12,
            linewidth=1.0,
            alpha=0.0,
        )
        self.ax.add_patch(self.arrow)

        # テキスト
        self.t_explain = self.fig.text(0.02, 0.93, "", fontsize=11, va="top")
        self.t_stats = self.fig.text(0.02, 0.155, "", fontsize=11, va="top")

        # ボタン（小さく）
        self._init_buttons()

        # アニメ管理
        self._anim = None
        self._transition = None  # (src_state, dst_state)

        # 初期表示
        self.stage = 1
        self._apply_state(self._get_stage_state(1))
        self._update_text(self._get_stage_state(1))

    def _init_buttons(self):
        # 以前より小さく：w,hを縮小、ラベルも小さく
        y, h, w, gap, x0 = 0.06, 0.050, 0.072, 0.012, 0.02

        def add_btn(label, x):
            axb = self.fig.add_axes([x, y, w, h])
            btn = Button(axb, label)
            btn.label.set_fontsize(9)
            return btn

        self.b1 = add_btn("Step1", x0 + 0 * (w + gap))
        self.b2 = add_btn("Step2", x0 + 1 * (w + gap))
        self.b3 = add_btn("Step3", x0 + 2 * (w + gap))
        self.b4 = add_btn("Step4", x0 + 3 * (w + gap))

        self.b1.on_clicked(lambda _e: self._animate_to_stage(1))
        self.b2.on_clicked(lambda _e: self._animate_to_stage(2))
        self.b3.on_clicked(lambda _e: self._animate_to_stage(3))
        self.b4.on_clicked(lambda _e: self._animate_to_stage(4))

    def _stats(self, arr):
        m = float(np.mean(arr))
        sd = float(np.sqrt(np.mean((arr - m) ** 2) + 1e-12))
        return m, sd

    def _get_stage_state(self, s):
        """
        描画に必要な“状態”を返す。
        state:
          main_y, ref_y, ref_alpha,
          mean, sd,
          explain,
          arrow_alpha, arrow_x0, arrow_x1
        """
        s = int(s)

        if s == 1:
            main = self.hx
            ref = self.hx
            ref_alpha = 0.0
            explain = "Step1: 入力 x"
            mean, sd = self._stats(self.x)
            arrow_alpha = 0.0
            arrow_x0 = mean
            arrow_x1 = mean

        elif s == 2:
            main = self.hxhat
            ref = self.hxhat
            ref_alpha = 0.0
            explain = "Step2: 正規化 xhat=(x-μ)/σ（平均0・標準偏差1）"
            mean, sd = self._stats(self.xhat)
            arrow_alpha = 0.0
            arrow_x0 = mean
            arrow_x1 = mean

        elif s == 3:
            main = self.hz
            ref = self.hxhat
            ref_alpha = 0.25
            explain = f"Step3: スケール z=γ·xhat（γ={self.gamma:.2f}）"
            mean, sd = self._stats(self.z)
            arrow_alpha = 0.0
            arrow_x0 = mean
            arrow_x1 = mean

        else:
            main = self.hy
            ref = self.hz
            ref_alpha = 0.25
            explain = f"Step4: シフト y=z+β（β={self.beta:.2f}）"
            mean, sd = self._stats(self.y)
            mz, _ = self._stats(self.z)
            my, _ = self._stats(self.y)
            arrow_alpha = 0.75
            arrow_x0 = mz
            arrow_x1 = my

        return {
            "main": np.asarray(main, dtype=float),
            "ref":  np.asarray(ref, dtype=float),
            "ref_alpha": float(ref_alpha),
            "mean": float(mean),
            "sd": float(sd),
            "explain": str(explain),
            "arrow_alpha": float(arrow_alpha),
            "arrow_x0": float(arrow_x0),
            "arrow_x1": float(arrow_x1),
        }

    def _apply_state(self, st):
        # 線
        self.line_main.set_ydata(st["main"])
        self.line_ref.set_ydata(st["ref"])
        self.line_ref.set_alpha(st["ref_alpha"])

        # 平均線と帯
        self.v_mean.set_xdata([st["mean"], st["mean"]])
        set_span_rect(self.band, st["mean"] - st["sd"], st["mean"] + st["sd"])

        # 矢印
        self.arrow.set_positions((st["arrow_x0"], 0.92), (st["arrow_x1"], 0.92))
        self.arrow.set_alpha(st["arrow_alpha"])

    def _update_text(self, st):
        self.t_explain.set_text(st["explain"])
        self.t_stats.set_text(
            f"現在表示: mean={st['mean']:+.2f}, std={st['sd']:.2f}   |   "
            f"BN統計: μ={self.mu:+.2f}, σ={self.std:.2f}   |   "
            f"γ={self.gamma:.2f}, β={self.beta:+.2f}"
        )

    def _stop_anim_if_running(self):
        if self._anim is not None:
            try:
                self._anim.event_source.stop()
            except Exception:
                pass
            self._anim = None

    def _animate_to_stage(self, target_stage):
        target_stage = int(target_stage)
        if target_stage == self.stage and self._anim is None:
            return

        self._stop_anim_if_running()

        src = self._get_stage_state(self.stage)
        dst = self._get_stage_state(target_stage)
        self._transition = (src, dst, target_stage)

        def update(frame_i):
            src, dst, tstage = self._transition
            t = smoothstep(frame_i / max(1, self.frames))

            # 補間
            main = (1 - t) * src["main"] + t * dst["main"]
            ref  = (1 - t) * src["ref"]  + t * dst["ref"]
            ref_alpha = (1 - t) * src["ref_alpha"] + t * dst["ref_alpha"]
            mean = (1 - t) * src["mean"] + t * dst["mean"]
            sd   = (1 - t) * src["sd"]   + t * dst["sd"]

            arrow_alpha = (1 - t) * src["arrow_alpha"] + t * dst["arrow_alpha"]
            arrow_x0 = (1 - t) * src["arrow_x0"] + t * dst["arrow_x0"]
            arrow_x1 = (1 - t) * src["arrow_x1"] + t * dst["arrow_x1"]

            st = {
                "main": main, "ref": ref, "ref_alpha": ref_alpha,
                "mean": mean, "sd": sd,
                "explain": dst["explain"],  # 表示は行先の説明に固定
                "arrow_alpha": arrow_alpha, "arrow_x0": arrow_x0, "arrow_x1": arrow_x1,
            }

            self._apply_state(st)
            self._update_text(st)

            if frame_i >= self.frames:
                # 終了時に状態を確定
                self.stage = tstage
                self._apply_state(dst)
                self._update_text(dst)

            return (self.line_main, self.line_ref, self.v_mean, self.band, self.arrow)

        self._anim = FuncAnimation(
            self.fig,
            update,
            frames=self.frames + 1,
            interval=self.interval,
            blit=False,
            repeat=False,
        )
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


if __name__ == "__main__":
    chosen = setup_japanese_font_once()
    # 必要なら確認用に出す（不要なら消してよい）
    print(f"[font] chosen = {chosen}")

    x = make_non_gaussian_x(m=900, seed=0)
    demo = BatchNormMinimalDemo(x, gamma=1.6, beta=2.0, bins=90, frames=28, interval=18)
    demo.show()
