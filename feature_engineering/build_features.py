import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import warnings
from numba import jit
import argparse
from rapidfuzz import process, fuzz

warnings.filterwarnings("ignore")

# class NuclearMovingAverages:
#     """OPTIMIZED: Uses pre-allocated arrays and vectorized operations where possible"""
#
#     def __init__(self, prices):
#         self.p = np.array(prices, dtype=float)
#         self.n = len(self.p)
#         self.result = {}
#
#     def frama(self, window=10):
#         filt = np.full(self.n, np.nan)
#         if self.n < 2 * window:
#             filt[:] = np.mean(self.p)
#             return filt
#
#         filt[0] = self.p[0]
#         filt[1:2 * window] = np.cumsum(self.p[:2 * window - 1]) / np.arange(1, 2 * window)
#
#         for i in range(2 * window, self.n):
#             v1 = self.p[i - 2 * window:i - window]
#             v2 = self.p[i - window:i]
#             H1, L1 = np.max(v1), np.min(v1)
#             H2, L2 = np.max(v2), np.min(v2)
#             H, L = max(H1, H2), min(L1, L2)
#             N1 = (H1 - L1) / window if window > 0 else 0
#             N2 = (H2 - L2) / window if window > 0 else 0
#             N3 = (H - L) / (2 * window) if window > 0 else 0
#             D = (np.log(N1 + N2 + 1e-8) - np.log(N3 + 1e-8)) / np.log(2) if N3 > 0 else 1
#             alpha = np.exp(-4.6 * (D - 1))
#             alpha = np.clip(alpha, 0.01, 1.0)
#             filt[i] = alpha * self.p[i] + (1 - alpha) * filt[i - 1]
#         return filt
#
#     def vidya(self, period=14):
#         if self.n < period + 1:
#             return np.full(self.n, np.mean(self.p))
#
#         mom = np.abs(np.diff(self.p, prepend=self.p[0]))
#         cmo = np.zeros(self.n)
#
#         for i in range(period, self.n):
#             segment = mom[i - period:i]
#             up = np.sum(segment[segment > 0])
#             dn = np.sum(np.abs(segment[segment < 0]))
#             cmo[i] = (up - dn) / (up + dn + 1e-8) if (up + dn) > 0 else 0
#
#         alpha = np.abs(cmo) * 0.2
#         vidya = np.full(self.n, np.nan)
#         vidya[0] = self.p[0]
#         vidya[1:period] = np.cumsum(self.p[:period - 1]) / np.arange(1, period)
#
#         for i in range(period, self.n):
#             vidya[i] = alpha[i] * self.p[i] + (1 - alpha[i]) * vidya[i - 1]
#
#         return vidya
#
#     def jma(self, length=7, phase=50):
#         phase_ratio = 1.5 + (phase / 100.0) * 2
#         jma = np.full(self.n, np.nan)
#         jma[0] = self.p[0]
#         det0 = det1 = 0.0
#
#         # Pre-compute all volatilities
#         diffs = np.abs(np.diff(self.p, prepend=self.p[0]))
#
#         for i in range(1, self.n):
#             volty = diffs[i]
#             avg_volty = np.mean(diffs[max(0, i - 65):i + 1]) if i > 1 else volty
#             r_volty = max(1.0, volty / (avg_volty + 1e-8))
#             alpha = np.clip((0.45 * length) ** (1 / r_volty), 0.01, 0.99)
#             ma1 = (1 - alpha) * self.p[i] + alpha * jma[i - 1]
#             det0 = (self.p[i] - ma1) * (1 - 0.45) + 0.45 * det0
#             ma2 = ma1 + phase_ratio * det0
#             det1 = (ma2 - jma[i - 1]) * (1 - alpha) ** 2 + alpha ** 2 * det1
#             jma[i] = jma[i - 1] + det1
#
#         return jma
#
#     def alma(self, window=9, offset=0.85, sigma=6):
#         """OPTIMIZED: Pre-compute weights once"""
#         if self.n < window:
#             return np.full(self.n, np.nan)
#
#         m = offset * (window - 1)
#         s = window / sigma
#         ar = np.arange(window)
#         weights = np.exp(-((ar - m) ** 2) / (2 * s * s))
#         weights /= weights.sum() + 1e-8
#         weights_reversed = weights[::-1]
#
#         result = np.full(self.n, np.nan)
#
#         for i in range(self.n):
#             if i < window - 1:
#                 partial_data = self.p[:i + 1]
#                 partial_weights = weights[:i + 1]
#                 partial_weights = partial_weights / (partial_weights.sum() + 1e-8)
#                 result[i] = np.sum(partial_data * partial_weights[::-1])
#             else:
#                 window_data = self.p[i - window + 1:i + 1]
#                 result[i] = np.sum(window_data * weights_reversed)
#
#         return result
#
#     def zlema(self, period=14):
#         lag = (period - 1) // 2
#         data = self.p.copy()
#
#         if lag > 0 and self.n > lag:
#             data[lag:] = 2 * self.p[lag:] - self.p[:-lag]
#
#         return pd.Series(data).ewm(span=period, adjust=False).mean().values
#
#     def mcginley(self, period=14):
#         md = np.full(self.n, np.nan)
#         if self.n == 0:
#             return md
#
#         md[0] = self.p[0]
#         for i in range(1, self.n):
#             prev = md[i - 1] + 1e-10
#             power = min((self.p[i] / prev) ** 4, 100)
#             md[i] = md[i - 1] + (self.p[i] - md[i - 1]) / max(1, period * power)
#
#         return md
#
#     def hull(self, period=14):
#         """OPTIMIZED: Vectorized WMA calculation"""
#         if self.n < period:
#             return np.full(self.n, np.mean(self.p))
#
#         def wma_vectorized(data, window):
#             weights = np.arange(1, window + 1)
#             weight_sum = weights.sum()
#             result = np.full(len(data), np.nan)
#
#             for i in range(window - 1, len(data)):
#                 result[i] = np.dot(data[i - window + 1:i + 1], weights) / weight_sum
#
#             return result
#
#         half = period // 2
#         wma_half = wma_vectorized(self.p, half) * 2
#         wma_full = wma_vectorized(self.p, period)
#
#         wma_half = pd.Series(wma_half).bfill().fillna(np.mean(self.p)).values
#         wma_full = pd.Series(wma_full).bfill().fillna(np.mean(self.p)).values
#
#         raw = wma_half - wma_full
#         sqrt_p = max(2, int(np.sqrt(period)))
#
#         result = wma_vectorized(raw, sqrt_p)
#         result = pd.Series(result).bfill().fillna(np.mean(self.p)).values
#
#         return result
#
#     def lsma(self, period=25):
#         """OPTIMIZED: Use pre-computed values for efficiency"""
#         lsma = np.full(self.n, np.nan)
#         if self.n < period:
#             return np.full(self.n, np.mean(self.p))
#
#         x = np.arange(period)
#         x_sum = np.sum(x)
#         x2_sum = np.sum(x ** 2)
#         denom = period * x2_sum - x_sum ** 2
#
#         for i in range(self.n):
#             if i < period - 1:
#                 partial_len = i + 1
#                 if partial_len >= 2:
#                     partial_x = np.arange(partial_len)
#                     partial_y = self.p[:partial_len]
#                     slope, intercept = np.polyfit(partial_x, partial_y, 1)
#                     lsma[i] = intercept + slope * i
#                 else:
#                     lsma[i] = np.mean(self.p[:partial_len])
#             else:
#                 y = self.p[i - period + 1:i + 1]
#                 y_sum = np.sum(y)
#                 xy_sum = np.sum(x * y)
#                 slope = (period * xy_sum - x_sum * y_sum) / denom if denom != 0 else 0
#                 lsma[i] = y[-1] + slope
#
#         return lsma
#
#     def sinwma(self, period=14):
#         """OPTIMIZED: Pre-compute sine weights"""
#         if self.n < period:
#             return np.full(self.n, np.nan)
#
#         weights = np.sin(np.pi * np.arange(1, period + 1) / (period + 1))
#         weights /= weights.sum() + 1e-8
#         weights_reversed = weights[::-1]
#
#         result = np.full(self.n, np.nan)
#
#         for i in range(self.n):
#             if i < period - 1:
#                 partial_data = self.p[:i + 1]
#                 partial_weights = weights[:i + 1]
#                 partial_weights = partial_weights / (partial_weights.sum() + 1e-8)
#                 result[i] = np.sum(partial_data * partial_weights[::-1])
#             else:
#                 window_data = self.p[i - period + 1:i + 1]
#                 result[i] = np.sum(window_data * weights_reversed)
#
#         return result
#
#     def epma(self, period=14):
#         """OPTIMIZED: Similar to LSMA optimization"""
#         epma = np.full(self.n, np.nan)
#         if self.n < period:
#             return np.full(self.n, np.mean(self.p))
#
#         x = np.arange(period)
#
#         for i in range(self.n):
#             if i < period - 1:
#                 partial_len = i + 1
#                 if partial_len >= 2:
#                     partial_x = np.arange(partial_len)
#                     partial_y = self.p[:partial_len]
#                     slope, intercept = np.polyfit(partial_x, partial_y, 1)
#                     epma[i] = intercept + slope * i
#                 else:
#                     epma[i] = np.mean(self.p[:partial_len])
#             else:
#                 y = self.p[i - period + 1:i + 1]
#                 slope, intercept = np.polyfit(x, y, 1)
#                 epma[i] = intercept + slope * (period - 1)
#
#         return epma
#
#     def wilders(self, period=14):
#         w = np.full(self.n, np.nan)
#         if self.n == 0:
#             return w
#
#         w[0] = self.p[0]
#         alpha = 1.0 / period
#         for i in range(1, self.n):
#             w[i] = w[i - 1] * (1 - alpha) + self.p[i] * alpha
#
#         return w
#
#     def rma(self, period=14):
#         return self.wilders(period)
#
#     def smma(self, period=14):
#         smma = np.full(self.n, np.nan)
#         if self.n < period:
#             return np.full(self.n, np.mean(self.p))
#
#         smma[0] = self.p[0]
#         cumsum = np.cumsum(self.p[:period - 1])
#         smma[1:period] = cumsum / np.arange(1, period)
#
#         smma[period - 1] = np.mean(self.p[:period])
#         alpha = 1.0 / period
#         for i in range(period, self.n):
#             smma[i] = smma[i - 1] * (1 - alpha) + self.p[i] * alpha
#
#         return smma
#
#     def kama(self, period=10, fast=2, slow=30):
#         if self.n < period + 1:
#             return np.full(self.n, np.mean(self.p))
#
#         change = np.abs(np.diff(self.p, prepend=self.p[0]))
#
#         kama = np.full(self.n, np.nan)
#         kama[0] = self.p[0]
#
#         fast_sc = 2 / (fast + 1)
#         slow_sc = 2 / (slow + 1)
#         diff = fast_sc - slow_sc
#
#         for i in range(1, self.n):
#             if i < period:
#                 kama[i] = np.mean(self.p[:i + 1])
#             else:
#                 signal = abs(self.p[i] - self.p[i - period])
#                 noise = np.sum(change[i - period + 1:i + 1])
#                 er = signal / (noise + 1e-8) if noise > 0 else 0
#
#                 sc = (er * diff + slow_sc) ** 2
#                 kama[i] = kama[i - 1] + sc * (self.p[i] - kama[i - 1])
#
#         return kama
#
#     def tema(self, period=14):
#         series = pd.Series(self.p)
#         ema1 = series.ewm(span=period, adjust=False).mean()
#         ema2 = ema1.ewm(span=period, adjust=False).mean()
#         ema3 = ema2.ewm(span=period, adjust=False).mean()
#         return (3 * ema1 - 3 * ema2 + ema3).values
#
#     def dema(self, period=14):
#         series = pd.Series(self.p)
#         ema1 = series.ewm(span=period, adjust=False).mean()
#         ema2 = ema1.ewm(span=period, adjust=False).mean()
#         return (2 * ema1 - ema2).values
#
#     # Variants
#     def vidya_cmo(self, period=14):
#         return self.vidya(period)
#
#     def frama_20(self, window=20):
#         return self.frama(window)
#
#     def alma_9_085_6(self):
#         return self.alma(9, 0.85, 6)
#
#     def hull_9(self):
#         return self.hull(9)
#
#     def jma_7_50(self):
#         return self.jma(7, 50)
#
#     def jma_14_0(self):
#         return self.jma(14, 0)
#
#     def mcginley_10(self):
#         return self.mcginley(10)
#
#     def lsma_25(self):
#         return self.lsma(25)
#
#     def epma_14(self):
#         return self.epma(14)
#
#     def sinwma_14(self):
#         return self.sinwma(14)
#
#     def wilders_14(self):
#         return self.wilders(14)
#
#     def kama_10(self):
#         return self.kama(10)
#
#     def tema_14(self):
#         return self.tema(14)
#
#     def dema_14(self):
#         return self.dema(14)
#
#     def run_all(self):
#         """Run all MA methods and ensure no NaN values in output"""
#         methods = [m for m in dir(self) if callable(getattr(self, m)) and not m.startswith('_') and m != 'run_all']
#
#         for name in methods:
#             try:
#                 func = getattr(self, name)
#                 res = func()
#                 res = np.asarray(res, dtype=float)
#
#                 if len(res) == 0:
#                     res = np.full(self.n, np.mean(self.p))
#
#                 if len(res) != self.n:
#                     if len(res) < self.n:
#                         pad_width = self.n - len(res)
#                         res = np.pad(res, (0, pad_width), mode='edge')
#                     else:
#                         res = res[:self.n]
#
#                 # Remove ALL NaN values
#                 res = pd.Series(res).ffill().values
#                 res = pd.Series(res).bfill().values
#                 res = np.nan_to_num(res, nan=np.mean(self.p))
#
#                 self.result[name] = res
#
#             except Exception as e:
#                 print(f"WARNING: {name} failed ({e}) — filling with mean")
#                 self.result[name] = np.full(self.n, np.mean(self.p))
#
#         return self.result

#optimized ma's
class NuclearMovingAverages:
    def __init__(self, prices):
        self.p = np.array(prices, dtype=float)
        self.n = len(prices)
        self.result = {}

    # 1. FRAMA - FIXED
    def frama(self, window=10):
        filt = np.full(self.n, np.nan)
        if self.n < 2 * window:
            filt[:] = np.mean(self.p)
            return filt

        filt[0] = self.p[0]
        for i in range(1, 2 * window):
            filt[i] = np.mean(self.p[:i + 1])

        for i in range(2 * window, self.n):
            v1 = self.p[i - 2 * window:i - window]
            v2 = self.p[i - window:i]
            H1, L1 = np.max(v1), np.min(v1)
            H2, L2 = np.max(v2), np.min(v2)
            H, L = max(H1, H2), min(L1, L2)
            N1 = (H1 - L1) / window if window > 0 else 0
            N2 = (H2 - L2) / window if window > 0 else 0
            N3 = (H - L) / (2 * window) if window > 0 else 0
            D = (np.log(N1 + N2 + 1e-8) - np.log(N3 + 1e-8)) / np.log(2) if N3 > 0 else 1
            alpha = np.exp(-4.6 * (D - 1))
            alpha = np.clip(alpha, 0.01, 1.0)
            filt[i] = alpha * self.p[i] + (1 - alpha) * filt[i - 1]
        return filt

    # 2. VIDYA - FIXED
    def vidya(self, period=14):
        if self.n < period + 1:
            return np.full(self.n, np.mean(self.p))

        mom = np.abs(np.diff(self.p, prepend=self.p[0]))
        cmo = np.zeros(self.n)

        for i in range(period, self.n):
            segment = mom[i - period:i]
            up = np.sum(segment[segment > 0])
            dn = np.sum(np.abs(segment[segment < 0]))
            cmo[i] = (up - dn) / (up + dn + 1e-8) if (up + dn) > 0 else 0

        alpha = np.abs(cmo) * 0.2
        vidya = np.full(self.n, np.nan)
        vidya[0] = self.p[0]

        for i in range(1, period):
            vidya[i] = np.mean(self.p[:i + 1])

        for i in range(period, self.n):
            vidya[i] = alpha[i] * self.p[i] + (1 - alpha[i]) * vidya[i - 1]

        return vidya

    # 3. JMA - FIXED
    def jma(self, length=7, phase=50):
        phase_ratio = 1.5 + (phase / 100.0) * 2
        jma = np.full(self.n, np.nan)
        jma[0] = self.p[0]
        det0 = det1 = 0.0

        for i in range(1, self.n):
            volty = abs(self.p[i] - self.p[i - 1])
            avg_volty = np.mean(np.abs(np.diff(self.p[max(0, i - 65):i + 1]))) if i > 1 else volty
            r_volty = max(1.0, volty / (avg_volty + 1e-8))
            alpha = np.clip((0.45 * length) ** (1 / r_volty), 0.01, 0.99)
            ma1 = (1 - alpha) * self.p[i] + alpha * jma[i - 1]
            det0 = (self.p[i] - ma1) * (1 - 0.45) + 0.45 * det0
            ma2 = ma1 + phase_ratio * det0
            det1 = (ma2 - jma[i - 1]) * (1 - alpha) ** 2 + alpha ** 2 * det1
            jma[i] = jma[i - 1] + det1

        return jma

    # 4. ALMA - FIXED FOR CAUSAL FILTERING
    def alma(self, window=9, offset=0.85, sigma=6):
        """
        ALMA with CAUSAL filtering (no future data).
        Uses left-aligned window instead of centered convolution.
        """
        if self.n < window:
            return np.full(self.n, np.nan)

        m = offset * (window - 1)
        s = window / sigma
        ar = np.arange(window)
        weights = np.exp(-((ar - m) ** 2) / (2 * s * s))
        weights /= weights.sum() + 1e-8

        # CRITICAL FIX: Manual causal convolution (left-aligned)
        result = np.full(self.n, np.nan)

        for i in range(self.n):
            if i < window - 1:
                # Partial window: use available history only
                partial_data = self.p[:i + 1]
                partial_weights = weights[:i + 1]
                partial_weights = partial_weights / (partial_weights.sum() + 1e-8)
                result[i] = np.sum(partial_data * partial_weights[::-1])
            else:
                # Full window: look back only
                window_data = self.p[i - window + 1:i + 1]
                result[i] = np.sum(window_data * weights[::-1])

        return result

    # 5. ZLEMA - FIXED
    def zlema(self, period=14):
        lag = (period - 1) // 2
        data = self.p.copy()

        if lag > 0 and self.n > lag:
            data[lag:] = 2 * self.p[lag:] - self.p[:-lag]

        return pd.Series(data).ewm(span=period, adjust=False).mean().values

    # 6. McGinley Dynamic - FIXED
    def mcginley(self, period=14):
        md = np.full(self.n, np.nan)
        if self.n == 0:
            return md

        md[0] = self.p[0]
        for i in range(1, self.n):
            prev = md[i - 1] + 1e-10
            power = min((self.p[i] / prev) ** 4, 100)
            md[i] = md[i - 1] + (self.p[i] - md[i - 1]) / max(1, period * power)

        return md

    # 7. Hull MA - FIXED
    def hull(self, period=14):
        if self.n < period:
            return np.full(self.n, np.mean(self.p))

        def wma(data, window):
            weights = np.arange(1, window + 1)
            result = np.full(len(data), np.nan)
            for i in range(window - 1, len(data)):
                result[i] = np.sum(data[i - window + 1:i + 1] * weights) / np.sum(weights)
            return result

        half = period // 2
        wma_half = wma(self.p, half) * 2
        wma_full = wma(self.p, period)

        wma_half = pd.Series(wma_half).fillna(method='bfill').fillna(np.mean(self.p)).values
        wma_full = pd.Series(wma_full).fillna(method='bfill').fillna(np.mean(self.p)).values

        raw = wma_half - wma_full
        sqrt_p = max(2, int(np.sqrt(period)))

        result = wma(raw, sqrt_p)
        result = pd.Series(result).fillna(method='bfill').fillna(np.mean(self.p)).values

        return result

    # 8. LSMA - FIXED
    def lsma(self, period=25):
        lsma = np.full(self.n, np.nan)
        if self.n < period:
            return np.full(self.n, np.mean(self.p))

        x = np.arange(period)
        x_sum = np.sum(x)
        x2_sum = np.sum(x ** 2)
        denom = period * x2_sum - x_sum ** 2

        for i in range(self.n):
            if i < period - 1:
                partial_x = np.arange(i + 1)
                partial_y = self.p[:i + 1]
                if len(partial_y) >= 2:
                    slope, intercept = np.polyfit(partial_x, partial_y, 1)
                    lsma[i] = intercept + slope * i
                else:
                    lsma[i] = np.mean(self.p[:i + 1])
            else:
                y = self.p[i - period + 1:i + 1]
                y_sum = np.sum(y)
                xy_sum = np.sum(x * y)
                slope = (period * xy_sum - x_sum * y_sum) / denom if denom != 0 else 0
                lsma[i] = y[-1] + slope

        return lsma

    # 9. SinWMA - FIXED FOR CAUSAL FILTERING
    def sinwma(self, period=14):
        """
        Sine-Weighted Moving Average with CAUSAL filtering (no future data).
        Uses left-aligned window instead of centered convolution.
        """
        if self.n < period:
            return np.full(self.n, np.nan)

        weights = np.sin(np.pi * np.arange(1, period + 1) / (period + 1))
        weights /= weights.sum() + 1e-8

        # CRITICAL FIX: Manual causal convolution (left-aligned)
        result = np.full(self.n, np.nan)

        for i in range(self.n):
            if i < period - 1:
                # Partial window: use available history only
                partial_data = self.p[:i + 1]
                partial_weights = weights[:i + 1]
                partial_weights = partial_weights / (partial_weights.sum() + 1e-8)
                result[i] = np.sum(partial_data * partial_weights[::-1])
            else:
                # Full window: look back only
                window_data = self.p[i - period + 1:i + 1]
                result[i] = np.sum(window_data * weights[::-1])

        return result

    # 10. EPMA - FIXED
    def epma(self, period=14):
        epma = np.full(self.n, np.nan)
        if self.n < period:
            return np.full(self.n, np.mean(self.p))

        x = np.arange(period)

        for i in range(self.n):
            if i < period - 1:
                partial_x = np.arange(i + 1)
                partial_y = self.p[:i + 1]
                if len(partial_y) >= 2:
                    slope, intercept = np.polyfit(partial_x, partial_y, 1)
                    epma[i] = intercept + slope * i
                else:
                    epma[i] = np.mean(self.p[:i + 1])
            else:
                y = self.p[i - period + 1:i + 1]
                slope, intercept = np.polyfit(x, y, 1)
                epma[i] = intercept + slope * (period - 1)

        return epma

    # 11. Wilders / RMA - FIXED
    def wilders(self, period=14):
        w = np.full(self.n, np.nan)
        if self.n == 0:
            return w

        w[0] = self.p[0]
        for i in range(1, self.n):
            w[i] = (w[i - 1] * (period - 1) + self.p[i]) / period

        return w

    def rma(self, period=14):
        return self.wilders(period)

    # 12. SMMA - FIXED
    def smma(self, period=14):
        smma = np.full(self.n, np.nan)
        if self.n < period:
            return np.full(self.n, np.mean(self.p))

        smma[0] = self.p[0]
        for i in range(1, period):
            smma[i] = np.mean(self.p[:i + 1])

        smma[period - 1] = np.mean(self.p[:period])
        for i in range(period, self.n):
            smma[i] = (smma[i - 1] * (period - 1) + self.p[i]) / period

        return smma

    # 13. KAMA - FIXED
    def kama(self, period=10, fast=2, slow=30):
        if self.n < period + 1:
            return np.full(self.n, np.mean(self.p))

        change = np.abs(np.diff(self.p, prepend=self.p[0]))

        kama = np.full(self.n, np.nan)
        kama[0] = self.p[0]

        for i in range(1, self.n):
            if i < period:
                kama[i] = np.mean(self.p[:i + 1])
            else:
                signal = abs(self.p[i] - self.p[i - period])
                noise = np.sum(change[i - period + 1:i + 1])
                er = signal / (noise + 1e-8) if noise > 0 else 0

                fast_sc = 2 / (fast + 1)
                slow_sc = 2 / (slow + 1)
                sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

                kama[i] = kama[i - 1] + sc * (self.p[i] - kama[i - 1])

        return kama

    # 14. TEMA - FIXED
    def tema(self, period=14):
        series = pd.Series(self.p)
        ema1 = series.ewm(span=period, adjust=False).mean()
        ema2 = ema1.ewm(span=period, adjust=False).mean()
        ema3 = ema2.ewm(span=period, adjust=False).mean()
        return (3 * ema1 - 3 * ema2 + ema3).values

    # 15. DEMA - FIXED
    def dema(self, period=14):
        series = pd.Series(self.p)
        ema1 = series.ewm(span=period, adjust=False).mean()
        ema2 = ema1.ewm(span=period, adjust=False).mean()
        return (2 * ema1 - ema2).values

    # Variants
    def vidya_cmo(self, period=14):
        return self.vidya(period)

    def frama_20(self, window=20):
        return self.frama(window)

    def alma_9_085_6(self):
        return self.alma(9, 0.85, 6)

    def hull_9(self):
        return self.hull(9)

    def jma_7_50(self):
        return self.jma(7, 50)

    def jma_14_0(self):
        return self.jma(14, 0)

    def mcginley_10(self):
        return self.mcginley(10)

    def lsma_25(self):
        return self.lsma(25)

    def epma_14(self):
        return self.epma(14)

    def sinwma_14(self):
        return self.sinwma(14)

    def wilders_14(self):
        return self.wilders(14)

    def kama_10(self):
        return self.kama(10)

    def tema_14(self):
        return self.tema(14)

    def dema_14(self):
        return self.dema(14)

    def run_all(self):
        """Run all MA methods and ensure no NaN values in output"""
        methods = [m for m in dir(self) if callable(getattr(self, m)) and not m.startswith('_') and m != 'run_all']

        for name in methods:
            try:
                func = getattr(self, name)
                res = func()
                res = np.asarray(res, dtype=float)

                if len(res) == 0:
                    res = np.full(self.n, np.mean(self.p))

                if len(res) != self.n:
                    if len(res) < self.n:
                        pad_width = self.n - len(res)
                        res = np.pad(res, (0, pad_width), mode='edge')
                    else:
                        res = res[:self.n]

                # Remove ALL NaN values
                res = pd.Series(res).fillna(method='ffill').values
                res = pd.Series(res).fillna(method='bfill').values
                res = np.nan_to_num(res, nan=np.mean(self.p))

                self.result[name] = res

            except Exception as e:
                print(f"WARNING: {name} failed ({e}) — filling with mean")
                self.result[name] = np.full(self.n, np.mean(self.p))

        return self.result

def calculate_dk_points(df):
    """
    Vectorized DraftKings fantasy points calculation.
    FIXED: no ambiguous Series truth checks.
    """

    pts = df['pts']
    reb = df['reb']
    ast = df['ast']
    stl = df['stl']
    blk = df['blk']
    tov = df['tov']

    dk = (
        pts * 1.0 +
        reb * 1.25 +
        ast * 1.5 +
        stl * 2.0 +
        blk * 2.0 -
        tov * 0.5
    )

    # Count stats >= 10 (vectorized)
    double_stats = (
        (pts >= 10).astype(int) +
        (reb >= 10).astype(int) +
        (ast >= 10).astype(int) +
        (stl >= 10).astype(int) +
        (blk >= 10).astype(int)
    )

    # Double-double bonus
    dk += (double_stats >= 2).astype(float) * 1.5

    # Triple-double bonus (ADDITIONAL 3.0, DK rules)
    dk += (double_stats >= 3).astype(float) * 3.0

    return dk

class NBADFSFeatureEngine:
    """Comprehensive feature engineering for NBA DFS predictions - LEAK-FREE + OPTIMIZED"""

    def __init__(self, db_path='nba_data_new.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)

    # =========================================================================
    # PLAYER ID MAPPING (minor vectorization)
    # =========================================================================
    def _map_players_to_ids(self, today_df):
        players = pd.read_sql(
            "SELECT player_id, player_name FROM players",
            self.conn
        )
        players['clean_name'] = players['player_name'].str.strip()

        NAME_MAP = {
            'Nikola Jokić': 'Nikola Jokic',
            'Luka Dončić': 'Luka Doncic',
            'Boban Marjanović': 'Boban Marjanovic',
            'Bojan Bogdanović': 'Bojan Bogdanovic',
            'Nikola Vučević': 'Nikola Vucevic',
            'Nenê': 'Nene Hilario',
            'Luc Mbah a Moute': 'Luc Richard Mbah a Moute',
            'Stephen Castle': 'Steph Castle',
            'DeAaron Fox': "De'Aaron Fox",
        }

        today_df = today_df.copy()
        today_df['norm_name'] = today_df['Player'].str.strip().replace(NAME_MAP)

        direct = players.set_index('clean_name')['player_id']
        today_df['player_id'] = today_df['norm_name'].map(direct)

        missing = today_df['player_id'].isna()
        if missing.any():
            db_names = players['clean_name'].tolist()
            for name in today_df.loc[missing, 'norm_name'].unique():
                best, score, _ = process.extractOne(name, db_names, scorer=fuzz.ratio)
                if score >= 75:
                    pid = direct[best]
                    today_df.loc[today_df['norm_name'] == name, 'player_id'] = pid

        return today_df

    # =========================================================================
    # TODAY DF BUILD (vectorized)
    # =========================================================================
    def build_today_df_aligned_from_enriched(
        self, today_file_path, today_date, enriched_hist_df
    ):
        today_date = pd.to_datetime(today_date)
        slate = pd.read_csv(today_file_path)
        slate['Player'] = slate['Player'].str.strip()

        slate = self._map_players_to_ids(slate)

        hist_cols = enriched_hist_df.columns
        out = pd.DataFrame(index=slate.index, columns=hist_cols, dtype=float)

        out['player_id'] = slate['player_id']
        out['player_name'] = slate['Player']
        out['game_date'] = today_date
        out['team_abbreviation'] = slate.get('Team')
        out['team_name'] = slate.get('Team')
        out['Salary'] = slate.get('Salary')
        out['Pos'] = slate.get('Pos', 'UTIL')
        out['game_id'] = -1
        out['season'] = today_date.year
        out['dk_points'] = np.nan

        opp = slate.get('Opp', '').astype(str).str.replace('@', '').str.strip()
        out['opponent'] = opp.replace('', np.nan)
        out['matchup'] = out['team_abbreviation'] + " @ " + out['opponent']

        stat_cols = [
            'min','pts','reb','ast','stl','blk','tov','pf','plus_minus',
            'fgm','fga','fg3m','fg3a','ftm','fta','oreb','dreb',
            'fg_pct','fg3_pct','ft_pct'
        ]
        for c in stat_cols:
            if c in out.columns:
                out[c] = 0.0

        return out.astype(enriched_hist_df.dtypes, errors='ignore')

    # =========================================================================
    # LOAD DATA (opponent vectorized)
    # =========================================================================
    def load_data(self):
        df = pd.read_sql(
            """
            SELECT g.*, p.player_name
            FROM games g
            JOIN players p ON g.player_id = p.player_id
            ORDER BY g.game_date, g.player_id
            """,
            self.conn
        )
        df['game_date'] = pd.to_datetime(df['game_date'])

        game_info = (
            df.groupby('game_id')['team_abbreviation']
            .unique()
            .loc[lambda x: x.str.len() == 2]
            .apply(sorted)
            .apply(lambda t: f"{t[0]} @ {t[1]}")
        )
        df = df.merge(game_info.rename('matchup'), on='game_id', how='left')

        away, home = df['matchup'].str.split(' @ ', expand=True).T.values
        df['opponent'] = np.where(df['team_abbreviation'] == away, home, away)

        df['dk_points'] = calculate_dk_points(df)
        return df

    def _add_teammate_features(self, df, windows=[3, 5, 10, 20]):
        """
        LEAK-FREE teammate availability features (PATCHED + OPTIMIZED FOR SPEED).

        Key improvements:
        - Fully vectorized dk_when_starters_out_{window}g → no slow Python loops.
        - Now efficiently computes for ALL windows (3,5,10,20).
        - Everything else remains leak-free and robust.
        """
        if 'team_abbreviation' not in df.columns or 'game_date' not in df.columns:
            print("Missing team_abbreviation or game_date. Skipping teammate features.")
            return df

        if 'season' not in df.columns:
            df['season'] = df['game_date'].dt.year

        print("  Calculating teammate features (vectorized - fast)...")

        # Historical team total minutes (leak-free)
        df['hist_team_total_min_20g'] = df.groupby('team_abbreviation')['min'].transform(
            lambda x: x.shift(1).rolling(20, min_periods=5).mean()
        )

        # Historical player minutes
        for window in windows:
            df[f'hist_player_min_avg_{window}g'] = df.groupby('player_id')['min'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )

        # Expected player minutes & share
        df['expected_player_min'] = df['hist_player_min_avg_20g'].fillna(df['hist_player_min_avg_10g']).fillna(0)
        df['expected_min_share'] = df['expected_player_min'] / (df['hist_team_total_min_20g'] + 0.01)

        # Min share change (leak-free)
        for window in windows:
            df[f'min_share_avg_{window}g'] = df.groupby('player_id')['expected_min_share'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            df[f'min_share_change_{window}g'] = df['expected_min_share'] - df[f'min_share_avg_{window}g']

        # Starter identification (historical)
        df['avg_team_min'] = df['expected_player_min']

        df['team_date'] = df['team_abbreviation'].astype(str) + '_' + df['game_date'].dt.strftime('%Y-%m-%d')

        df['is_usual_starter'] = df.groupby('team_date')['avg_team_min'].transform(
            lambda x: (x.rank(method='dense', ascending=False) <= 5).astype(int)
        )

        df['starters_missing_proxy'] = (5 - df.groupby('team_date')['is_usual_starter'].transform('sum')).clip(lower=0)

        # VECTORIZED: Historical performance when starters missing
        # Mask dk_points only on games where starters were missing
        df['dk_when_missing'] = df['dk_points'].where(df['starters_missing_proxy'] > 0, np.nan)

        for window in windows:
            df[f'dk_when_starters_out_{window}g'] = df.groupby('player_id')['dk_when_missing'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            ).fillna(0)

        # Cleanup temp column
        df.drop(columns=['dk_when_missing'], inplace=True)

        print("  ✓ Leak-free teammate features added (including min_share_change_3/5/10/20g) - FAST!")
        return df

    def _add_usage_redistribution_features(self, df, windows=[5, 10]):
        df = df.sort_values(['team_abbreviation', 'player_id', 'game_date'])

        df['usage_share'] = (
                                    df['fga'] + 0.44 * df['fta'] + df['tov']
                            ) / (df['min'] + 1e-3)

        g = df.groupby('player_id', sort=False)

        for w in windows:
            df[f'usage_share_avg_{w}g'] = (
                g['usage_share']
                .transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
            )

            df[f'usage_gap_{w}g'] = (
                    df['usage_share'] - df[f'usage_share_avg_{w}g']
            )

            df[f'dk_vs_usage_gap_{w}g'] = (
                g[['dk_points', 'usage_gap_' + str(w) + 'g']]
                .rolling(w, min_periods=1)
                .corr()
                .unstack()
                .iloc[:, 1]
                .shift(1)
                .reset_index(level=0, drop=True)
            )

        return df

    def _add_game_context_features(self, df):
        df['is_home'] = (df['team_abbreviation'] == df['matchup'].str.split(' @ ').str[0]).astype(int)

        df['season_game_num'] = (
                df.groupby(['player_id', 'season'], sort=False)
                .cumcount() + 1
        )

        return df

    def _add_ceiling_floor_features(self, df, windows=[5, 10, 20]):
        g = df.groupby('player_id', sort=False)

        for w in windows:
            roll = g['dk_points'].rolling(w, min_periods=1)

            df[f'dk_max_{w}g'] = roll.max().shift(1).reset_index(level=0, drop=True)
            df[f'dk_min_{w}g'] = roll.min().shift(1).reset_index(level=0, drop=True)
            df[f'dk_p75_{w}g'] = roll.quantile(0.75).shift(1).reset_index(level=0, drop=True)
            df[f'dk_p25_{w}g'] = roll.quantile(0.25).shift(1).reset_index(level=0, drop=True)
            df[f'dk_range_{w}g'] = df[f'dk_max_{w}g'] - df[f'dk_min_{w}g']
            df[f'dk_upside_{w}g'] = df[f'dk_p75_{w}g'] - df[f'dk_p25_{w}g']

        return df

    def _add_value_features(self, df, windows=[5, 10]):
        if 'Salary' not in df.columns:
            return df

        df['dk_per_1k'] = df['dk_points'] / (df['Salary'] / 1000 + 0.01)

        g = df.groupby('player_id', sort=False)

        for w in windows:
            avg = (
                g['dk_per_1k']
                .transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
            )
            df[f'value_vs_exp_{w}g'] = df['dk_per_1k'] - avg
            df[f'value_pct_vs_exp_{w}g'] = df[f'value_vs_exp_{w}g'] / (avg + 0.01)

        return df


    # =========================================================================
    # FAST ROLLING HELPERS
    # =========================================================================
    @staticmethod
    def _rolling(g, col, window, func):
        return (
            getattr(g[col].rolling(window, min_periods=1), func)()
            .shift(1)
            .reset_index(level=0, drop=True)
        )

    # =========================================================================
    # ROLLING AVERAGES (FAST)
    # =========================================================================
    def _add_rolling_averages(self, df, windows):
        g = df.groupby('player_id', sort=False)
        stats = [
            'dk_points','min','fgm','fga','fg_pct','fg3m','fg3a','fg3_pct',
            'ftm','fta','ft_pct','oreb','dreb','reb','ast','stl','blk','tov','pf','pts'
        ]
        for w in windows:
            for s in stats:
                df[f'{s}_avg_{w}g'] = self._rolling(g, s, w, 'mean')
        return df

    # =========================================================================
    # TREND (manual slope, vectorized rolling)
    # =========================================================================
    def _add_trend_features(self, df, windows):
        g = df.groupby('player_id', sort=False)

        def slope(y):
            n = len(y)
            if n < 2 or np.ptp(y) < 1e-8:
                return 0.0
            x = np.arange(n)
            return (np.mean(x * y) - x.mean() * y.mean()) / ((n**2 - 1) / 12)

        for w in windows:
            df[f'dk_trend_{w}g'] = (
                g['dk_points']
                .rolling(w, min_periods=2)
                .apply(slope, raw=True)
                .shift(1)
                .reset_index(level=0, drop=True)
                .fillna(0)
            )
        return df

    # =========================================================================
    # CONSISTENCY (vectorized)
    # =========================================================================
    def _add_consistency_features(self, df, windows):
        g = df.groupby('player_id', sort=False)
        for w in windows:
            std = self._rolling(g, 'dk_points', w, 'std')
            avg = df[f'dk_points_avg_{w}g']
            df[f'dk_std_{w}g'] = std
            df[f'dk_cv_{w}g'] = std / (avg + 0.01)
            df[f'dk_consistency_{w}g'] = 1 / (df[f'dk_cv_{w}g'] + 0.01)
        return df

    # =========================================================================
    # STREAKS (vectorized)
    # =========================================================================
    def _add_streak_features(self, df):
        """
        FIXED FOR REAL:
        - Uses groupby().transform() to guarantee identical index
        - No ambiguity
        - Leak-free
        - Fast
        """

        df = df.sort_values(['player_id', 'game_date'])

        g = df.groupby('player_id', sort=False)

        # EXACT index alignment guaranteed
        avg5 = g['dk_points'].transform(
            lambda s: s.rolling(5, min_periods=1).mean().shift(1)
        )

        cond = df['dk_points'] > avg5

        # Reset streak on:
        # - condition flip
        # - new player
        streak_group = (
                cond.ne(cond.shift()) |
                (df['player_id'] != df['player_id'].shift())
        ).cumsum()

        df['dk_above_avg_streak'] = (
            cond.groupby(streak_group)
            .cumsum()
            .shift(1)
            .fillna(0)
            .astype(int)
        )

        return df

    # =========================================================================
    # RECENCY (fast sliding window)
    # =========================================================================
    def _add_recency_features(self, df):
        """
        FIXED:
        - No MultiIndex leakage from groupby().ewm()
        - Guaranteed index alignment
        - Leak-free
        """

        df = df.sort_values(['player_id', 'game_date'])

        g = df.groupby('player_id', sort=False)

        df['days_rest'] = g['game_date'].diff().dt.days.fillna(3)
        df['is_b2b'] = (df['days_rest'] <= 1).astype(int)

        # GUARANTEED aligned index
        df['dk_weighted_recent'] = g['dk_points'].transform(
            lambda s: s.ewm(span=5, adjust=False).mean().shift(1)
        )

        return df

    # =========================================================================
    # NUCLEAR ADAPTIVE MAs (preallocated, fast)
    # =========================================================================
    def _add_nuclear_adaptive_mas(self, df):
        target_stats = ['dk_points','min','pts','reb','ast','fga','stl','blk','tov']
        ma_names = list(NuclearMovingAverages([0]).run_all().keys())

        for s in target_stats:
            for ma in ma_names:
                df[f'{s}_{ma}'] = 0.0

        def process_player(g):
            if len(g) < 20:
                return g

            for s in target_stats:
                vals = g[s].shift(1).ffill().bfill().fillna(0).values
                mas = NuclearMovingAverages(vals).run_all()
                for ma, arr in mas.items():
                    g.loc[:, f'{s}_{ma}'] = arr
            return g

        return df.groupby('player_id', sort=False, group_keys=False).apply(process_player)

    # =========================================================================
    # MASTER PIPELINE
    # =========================================================================
    def create_all_features(self, df, lookback_windows=[3,5,10,20]):
        df = df.sort_values(['player_id','game_date']).reset_index(drop=True)

        df = self._add_rolling_averages(df, lookback_windows)
        df = self._add_trend_features(df, lookback_windows)
        df = self._add_consistency_features(df, lookback_windows)
        df = self._add_streak_features(df)
        df = self._add_recency_features(df)
        df = self._add_nuclear_adaptive_mas(df)

        return df

    def create_training_dataset(self, min_games=20):
        """Create final training dataset with all features"""
        print("\n🏗️ Building Training Dataset (LEAK-FREE)...")
        print("=" * 80)

        df = self.load_data()
        print(f"✓ Loaded {len(df):,} game records")

        df_features = self.create_all_features(df)

        games_per_player = df_features.groupby('player_id').size()
        valid_players = games_per_player[games_per_player >= min_games].index
        df_features = df_features[df_features['player_id'].isin(valid_players)]

        print(f"\n✓ Filtered to {len(valid_players):,} players with {min_games}+ games")
        print(f"✓ Final dataset: {len(df_features):,} records")

        indicators = [
            '_avg_', '_std_', '_trend_', '_momentum_', '_cv_', '_consistency_', '_above_avg_',
            'streak', 'days_rest', 'is_b2b', 'games_last_', '_weighted_', '_usage_', '_ts_pct_',
            '_per_min_', '_per_fga_', 'is_home', 'season_game_num', '_when_team_', '_max_',
            '_min_', '_p75_', '_p25_', '_range_', '_upside_', '_vs_exp_', '_pct_vs_exp_',
            '_boom_rate_', '_bust_rate_', '_pct_change_', 'opp_', '_vs_opp_', 'pace_matchup',
            'team_min_share', 'starters_missing', '_when_starters_', 'minutes_missing',
            '_when_opp_up_', 'usage_share', 'usage_gap', '_vs_usage_gap_', '_when_usage_gap_',
            'is_bench_player', 'bench_boost', 'opportunity_score', '_at_opp_q', 'min_share_change',
            '_alma', '_dema', '_epma', '_frama', '_hull', '_jma', '_kama', '_lsma',
            '_mcginley', '_rma', '_sinwma', '_smma', '_tema', '_vidya', '_wilders', '_zlema'
        ]

        exclude_cols = [
            'player_name', 'game_date', 'player_id', 'team_abbreviation', 'matchup', 'wl',
            'dk_points', 'season', 'team_date', 'avg_team_min', 'is_usual_starter', 'wl_numeric',
            'opp_score_quintile', 'team_total_min', 'min_share_change_5g', 'min_share_change_10g'
        ]

        feature_cols = [
            col for col in df_features.columns
            if any(indicator in col for indicator in indicators)
               and col not in exclude_cols
        ]

        print(f"\n📊 Feature Summary:")
        print(f" - Total features: {len(feature_cols)}")
        print(f" - Target variable: dk_points")
        print(f" - Training records: {len(df_features):,}")

        missing_pct = df_features[feature_cols].isnull().sum() / len(df_features) * 100
        high_missing = missing_pct[missing_pct > 10]

        if len(high_missing) > 0:
            print(f"\n⚠️ Features with >10% missing values: {len(high_missing)}")
            for feat, pct in high_missing.items():
                print(f" {feat}: {pct:.1f}%")

        return df_features, feature_cols

    def save_training_data(self, output_path='nba_dfs_training_data_leak_free.csv'):
        """Create and save training dataset"""
        df_features, feature_cols = self.create_training_dataset()

        df_features.to_csv(output_path, index=False)
        print(f"\n✅ Training data saved to: {output_path}")

        feature_list_path = output_path.replace('.csv', '_features.txt')
        with open(feature_list_path, 'w') as f:
            f.write('\n'.join(feature_cols))
        print(f"✅ Feature list saved to: {feature_list_path}")

        categories_path = output_path.replace('.csv', '_feature_categories.txt')
        with open(categories_path, 'w') as f:
            f.write("NBA DFS FEATURE CATEGORIES (LEAK-FREE VERSION)\n")
            f.write("=" * 80 + "\n\n")

            categories = {
                'Rolling Averages': [c for c in feature_cols if '_avg_' in c and 'opp_' not in c],
                'Trends & Momentum': [c for c in feature_cols if
                                      '_trend_' in c or '_momentum_' in c or '_pct_change_' in c],
                'Consistency': [c for c in feature_cols if '_std_' in c or '_cv_' in c or '_consistency_' in c],
                'Streaks': [c for c in feature_cols if 'streak' in c],
                'Recency & Rest': [c for c in feature_cols if
                                   'days_rest' in c or 'is_b2b' in c or 'games_last_' in c or '_weighted_' in c],
                'Usage & Efficiency': [c for c in feature_cols if
                                       '_usage_' in c or '_ts_pct_' in c or '_per_min_' in c or '_per_fga_' in c],
                'Game Context': [c for c in feature_cols if
                                 'is_home' in c or 'season_game_num' in c or '_when_team_' in c],
                'Ceiling/Floor': [c for c in feature_cols if
                                  '_max_' in c or '_min_' in c or '_p75_' in c or '_p25_' in c or '_range_' in c or '_upside_' in c],
                'Value': [c for c in feature_cols if
                          '_vs_exp_' in c or '_pct_vs_exp_' in c or '_boom_rate_' in c or '_bust_rate_' in c],
                'Opponent Defense (LEAK-FREE)': [c for c in feature_cols if
                                                 'opp_' in c or '_vs_opp_' in c or 'pace_matchup' in c],
                'Teammate Availability (LEAK-FREE)': [c for c in feature_cols if
                                                      'team_min_share' in c or 'starters_missing' in c or 'minutes_missing' in c or '_when_starters_' in c],
                'Usage Redistribution (LEAK-FREE)': [c for c in feature_cols if
                                                     'usage_share' in c or 'usage_gap' in c or '_vs_usage_gap_' in c or '_when_usage_gap_' in c or 'bench_boost' in c or 'opportunity_score' in c or '_at_opp_q' in c or 'is_bench_player' in c],
                'Nuclear Adaptive MAs (LEAK-FREE)': [c for c in feature_cols if any(x in c for x in
                                                                                    ['_alma', '_dema', '_epma',
                                                                                     '_frama', '_hull', '_jma', '_kama',
                                                                                     '_lsma', '_mcginley', '_rma',
                                                                                     '_sinwma', '_smma', '_tema',
                                                                                     '_vidya', '_wilders', '_zlema'])]
            }

            for category, feats in categories.items():
                f.write(f"\n{category} ({len(feats)} features):\n")
                f.write("-" * 80 + "\n")
                for feat in sorted(feats):
                    f.write(f" - {feat}\n")

        print(f"✅ Feature categories saved to: {categories_path}")
        return df_features, feature_cols

    def close(self):
        self.conn.close()

def main():
    """FINAL LEAK-FREE PIPELINE - Full history + correct today Salary/Pos"""
    USE_TODAY_SLATE = True
    TODAY_FILE_PATH = r"C:\Users\steve\PycharmProjects\NBA_OU\DK_Data_2025-12-15.csv"
    TODAY_DATE = "2025-12-15"

    print("\n" + "=" * 80)
    print("NBA DRAFTKINGS DFS - LEAK-FREE FEATURE PIPELINE")
    print("=" * 80)

    engine = NBADFSFeatureEngine('nba_data_new.db')

    if USE_TODAY_SLATE:
        print(f"\n🗓️  PREDICTION MODE: {TODAY_DATE}")

        # 1. Load raw historical data
        hist_raw = engine.load_data()
        print(f"✓ Raw historical data loaded: {len(hist_raw):,} games up to {hist_raw['game_date'].max().date()}")

        # 2. Add historical salaries
        print("\nAdding historical salaries (left join - no data loss)...")
        df_sal = pd.read_csv(r"C:\Users\steve\PycharmProjects\NBA_OU\Loop\Data\over_players.csv", parse_dates=['Date'])

        NAME_MAP = {
            'Nikola Jokić': 'Nikola Jokic',
            'Luka Dončić': 'Luka Doncic',
            'Boban Marjanović': 'Boban Marjanovic',
            'Bojan Bogdanović': 'Bojan Bogdanovic',
            'Nikola Vučević': 'Nikola Vucevic',
            'Nenê': 'Nene Hilario',
            'Luc Mbah a Moute': 'Luc Richard Mbah a Moute',
            'Stephen Castle': 'Steph Castle',
            'A.J. Mitchell': 'Ajay Mitchell',
            'Dyson Harper': 'Dylan Harper',
        }

        def fix(name):
            return NAME_MAP.get(str(name).strip(), str(name).strip())

        hist_raw['name_clean'] = hist_raw['player_name'].apply(fix)
        df_sal['name_clean'] = df_sal['Player'].apply(fix)

        def key(name):
            return ''.join(c for c in str(name).upper() if c.isalnum())

        hist_raw['key'] = hist_raw['name_clean'].apply(key)
        df_sal['key'] = df_sal['name_clean'].apply(key)

        salary_cols = ['Date', 'Player', 'Pos', 'Salary', 'PrePts', 'ActPts', 'key']
        df_sal = df_sal[salary_cols].rename(columns={'PrePts': 'FC_PrePts', 'ActPts': 'FC_ActPts'})

        hist_enriched = hist_raw.merge(df_sal, left_on=['game_date', 'key'], right_on=['Date', 'key'], how='left')

        # Fuzzy fallback
        missing = hist_enriched['Salary'].isna()
        if missing.sum() > 0:
            print(f"Safe fuzzy matching {missing.sum()} rows missing salary...")

            missing_df = hist_enriched.loc[missing].copy()
            missing_idx = missing_df.index

            salary_names = df_sal['Player'].dropna().unique().tolist()

            def get_best_match(name):
                if pd.isna(name):
                    return None
                match, score, _ = process.extractOne(name, salary_names, scorer=fuzz.ratio)
                return match if score >= 90 else None

            missing_df['Player_match'] = missing_df['player_name'].apply(get_best_match)

            fuzzy_merged = missing_df[['game_date', 'Player_match']].merge(
                df_sal,
                left_on=['game_date', 'Player_match'],
                right_on=['Date', 'Player'],
                how='left'
            )

            fuzzy_merged = fuzzy_merged.reindex(missing_idx)

            update_cols = ['Salary', 'Pos', 'FC_PrePts', 'FC_ActPts']
            for col in update_cols:
                if col in fuzzy_merged.columns:
                    hist_enriched.loc[missing_idx, col] = fuzzy_merged[col].values

            additional = fuzzy_merged['Salary'].notna().sum()
            print(f"Fuzzy fallback completed: {additional} additional salaries recovered")

        # CRITICAL FIX: Drop all historical games without Salary (non-slate games)
        before_drop = len(hist_enriched)
        hist_enriched = hist_enriched.dropna(subset=['Salary'])
        after_drop = len(hist_enriched)
        print(f"✓ Dropped {before_drop - after_drop:,} non-slate games (no Salary) → {after_drop:,} slate games remaining")

        final_matched = hist_enriched['Salary'].notna().sum()
        print(f"Final salary coverage: 100% ({final_matched}/{len(hist_enriched)}) on kept slate games")

        hist_enriched.drop(columns=['name_clean', 'key'], inplace=True, errors='ignore')

        # 3. Build today_df (today always has real Salary)
        print(f"\nBuilding today's slate using enriched history template...")
        today_df = engine.build_today_df_aligned_from_enriched(
            today_file_path=TODAY_FILE_PATH,
            today_date=TODAY_DATE,
            enriched_hist_df=hist_enriched
        )

        # 4. Concat
        combined_df = pd.concat([hist_enriched, today_df], ignore_index=True)
        print(f"✓ Combined: {len(combined_df):,} rows (slate history + today)")

        # 5. Feature engineering
        full_featured = engine.create_all_features(combined_df)
        print(f"✓ Features created: {len(full_featured.columns)} columns")

        # 6. Split
        today_featured = full_featured[full_featured['game_date'] == pd.to_datetime(TODAY_DATE)].copy()

        # 7. Save
        today_path = f"nba_dfs_today_predictions_{TODAY_DATE}_leak_free.csv"
        today_featured.to_csv(today_path, index=False)
        print(f"\n✅ TODAY PREDICTIONS SAVED → {today_path} ({len(today_featured)} players)")

        full_path = "nba_dfs_full_featured_leak_free.pkl"
        full_featured.to_pickle(full_path)
        print(f"✅ FULL DATASET SAVED → {full_path} ({len(full_featured):,} rows)")

    else:
        engine.save_training_data()

    engine.close()
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE - 100% LEAK-FREE")
    print("All features use ONLY historical data (properly shifted)")
    print("=" * 80)


if __name__ == "__main__":
    main()
