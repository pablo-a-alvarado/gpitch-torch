"""Data and initialisation helpers, ported from ``gpitch.methods``,
``gpitch.init_models`` and ``gpitch.window_overlap`` (Python 3, no TensorFlow)."""
import re

import numpy as np
from scipy import signal


# pitch -------------------------------------------------------------------
def midi2freq(midi):
    return 2.0 ** ((np.asarray(midi) - 69.0) / 12.0) * 440.0


def freq2midi(freq):
    return 69.0 + 12.0 * np.log2(np.asarray(freq) / 440.0)


def find_ideal_f0(filenames):
    """F0 from MIDI numbers in file names such as ``..._M60_...wav``."""
    out = []
    for name in filenames:
        match = re.search(r"M(\d{2,3})", name)
        if match and 21 <= int(match.group(1)) <= 108:
            out.append(float(midi2freq(int(match.group(1)))))
    return out


# audio -------------------------------------------------------------------
def read_audio(fname, frames=-1, start=0, scaled=False):
    """Read a wav file as mono. Returns x (N, 1) in seconds, y (N, 1), fs."""
    import soundfile
    y, fs = soundfile.read(fname, frames=frames, start=start)
    y = np.asarray(y, dtype=float)
    if y.ndim == 2:
        y = y.mean(1)
    y = y.reshape(-1, 1)
    if scaled and np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    x = np.arange(y.size).reshape(-1, 1) / fs
    return x, y, fs


# initialisation ------------------------------------------------------------
def init_liv(x, y, num_sources=1, win_size=9, thres=0.0025, dec=1):
    """Inducing inputs at the peaks and valleys (extrema) of the signal.

    Extrema whose local energy is below ``thres`` (relative to the max) are
    dropped. Returns ``([z_act, z_com], u)`` where z_act and z_com are lists
    with one (M, 1) array per source and u are the signal values there.
    """
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    win1 = signal.windows.hann(min(1600, y.size))
    energy = signal.convolve(np.abs(y), win1, mode="same") / win1.sum()
    energy /= np.max(energy)
    win2 = signal.windows.hann(win_size)
    y_smooth = signal.convolve(y, win2, mode="same") / win2.sum()
    idx = np.where(np.diff(np.sign(np.gradient(y_smooth))))[0]
    idx = idx[energy[idx] > thres][::dec]
    z = x[idx].reshape(-1, 1)
    u = y[idx].reshape(-1, 1)
    return [[z.copy() for _ in range(num_sources)], [z.copy() for _ in range(num_sources)]], u


def init_cparam(y, fs, maxh, ideal_f0, scaled=True, win_size=10, thres=0.1, min_dis=0.8):
    """Frequencies and energies of the main partials, from peaks of the spectrum.

    Returns [frequencies, energies, F, S, thres], like GPitch. Uses
    ``scipy.signal.find_peaks`` instead of ``peakutils``.
    """
    y = np.asarray(y).reshape(-1)
    n = y.size
    S = 2.0 / n * np.abs(np.fft.fft(y)[: n // 2])
    F = np.linspace(0, fs / 2.0, n // 2)
    slog = np.log(S + 1e-300)
    slog = slog + np.abs(np.min(slog))
    slog /= np.max(slog)
    thres = thres * np.max(slog)
    min_dist = max(1, int(min_dis * np.argmin(np.abs(F - ideal_f0))))
    idx, _ = signal.find_peaks(slog, height=thres, distance=min_dist)
    f_star, s_star = F[idx], S[idx]
    keep = f_star >= 0.75 * ideal_f0          # drop peaks well below the f0
    f_star, s_star = f_star[keep], s_star[keep]
    order = np.argsort(s_star)[::-1][:maxh]  # strongest partials
    freq, var = f_star[order], s_star[order]
    if scaled and var.sum() > 0:
        var = var / var.sum()
    order = np.argsort(freq)
    return [freq[order], var[order], F, S, thres]


# windowing -----------------------------------------------------------------
def windowed(x, y, ws):
    """Split into windows of odd size ``ws`` with 50% overlap."""
    hop = (ws - 1) // 2
    nw = (np.asarray(x).size - ws) // hop + 1
    xs = [np.asarray(x)[i * hop: i * hop + ws].reshape(-1, 1).copy() for i in range(nw)]
    ys = [np.asarray(y)[i * hop: i * hop + ws].reshape(-1, 1).copy() for i in range(nw)]
    return xs, ys


def merged_mean(ylist, ws, n=None):
    """Overlap-add windowed estimates back into one signal (Hann cross-fade)."""
    hop = (ws - 1) // 2
    nw = len(ylist)
    n = hop * (nw - 1) + ws if n is None else n
    out = np.zeros((n, 1))
    for i, yi in enumerate(ylist):
        win = signal.windows.hann(ws, sym=True).reshape(-1, 1)
        if i == 0:
            win[:hop] = 1.0
        if i == nw - 1:
            win[-hop:] = 1.0
        out[i * hop: i * hop + ws] += yi.reshape(-1, 1) * win
    return out


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))
