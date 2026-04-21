import pandas as pd
import pandas_ta_classic as pta
import talib
import tulipy as ti
import numpy as np
import warnings
import time
import ta
from finta import TA
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import ADXIndicator
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator
import logging

warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(processName)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('technical_indicators.log')
    ]
)
logger = logging.getLogger(__name__)

# Constants
EPS = 0.000000001
HALVING_DATES = [
    pd.Timestamp('2012-11-28'),
    pd.Timestamp('2016-07-09'),
    pd.Timestamp('2020-05-11'),
    pd.Timestamp('2024-04-13'),
    pd.Timestamp('2028-04-01')
]




def custom_kst(df, r1=10, r2=15, r3=20, r4=30, n1=10, n2=10, n3=10, n4=15, nsig=9, short=False):
    if short:
        r1, r2, r3, r4 = 3, 5, 8, 10
        n1, n2, n3, n4 = 3, 3, 3, 5
        nsig = 3
    close = df['close']
    roc1 = close.pct_change(r1) * 100
    roc2 = close.pct_change(r2) * 100
    roc3 = close.pct_change(r3) * 100
    roc4 = close.pct_change(r4) * 100
    sma1 = roc1.rolling(window=n1, min_periods=1).mean()
    sma2 = roc2.rolling(window=n2, min_periods=1).mean()
    sma3 = roc3.rolling(window=n3, min_periods=1).mean()
    sma4 = roc4.rolling(window=n4, min_periods=1).mean()
    kst = (sma1 * 1 + sma2 * 2 + sma3 * 3 + sma4 * 4) / 10
    signal = kst.rolling(window=nsig, min_periods=1).mean()
    return pd.DataFrame({
        'KST': kst,
        'signal': signal
    }, index=df.index)

class TechnicalIndicators:
    def __init__(self, df):
        self.df = df.copy()
        self.original_columns = self.df.columns.tolist()
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df.set_index('Date', inplace=True)
        self.df.sort_index(inplace=True)
        self.column_map = {
            'Open': 'open', 'High': 'high', 'Low': 'low',
            'Close': 'close', 'Volume': 'volume'
        }
        self.ohlcv_map = {}
        self.original_non_ohlcv_columns = set()
        for col in self.df.columns:
            col_upper = col.upper()
            for key in self.column_map:
                if col_upper == key.upper():
                    self.ohlcv_map[col] = self.column_map[key]
                    break
            else:
                self.ohlcv_map[col] = col
                if col != 'Date':
                    self.original_non_ohlcv_columns.add(col)
        self.df.columns = [self.ohlcv_map[col] for col in self.df.columns]
        self.open = self.df.get('open', pd.Series()).to_numpy()
        self.high = self.df.get('high', pd.Series()).to_numpy()
        self.low = self.df.get('low', pd.Series()).to_numpy()
        self.close = self.df.get('close', pd.Series()).to_numpy()
        self.volume = self.df.get('volume', pd.Series()).to_numpy()
        self.added_indicators = []

    @staticmethod
    def wilders_ema(data, period):
        alpha = 1 / period
        ema = [data[0]]
        for i in range(1, len(data)):
            ema.append(alpha * data[i] + (1 - alpha) * ema[-1])
        return np.array(ema)

    def calculate_twiggs_money_flow(self, high, low, close, volume, period=21):
        prev_close = np.roll(close, 1)
        prev_close[0] = close[0]
        truehigh = np.maximum(high, prev_close)
        truelow = np.minimum(low, prev_close)
        denominator = truehigh - truelow
        denominator[denominator == 0] = EPS
        money_flow = volume * (2 * (close - truelow) / denominator - 1)
        ema_numerator = self.wilders_ema(money_flow, period)
        ema_denominator = self.wilders_ema(volume, period)
        ema_denominator[ema_denominator == 0] = EPS
        tmf = ema_numerator / ema_denominator
        tmf[:period - 1] = np.nan
        return tmf

    def calculate_support_resistance(self, period, suffix):
        """Calculate support, resistance, and their ratios to Close price for a given period."""
        try:
            support = self.df['low'].rolling(window=period, min_periods=1).min()
            resistance = self.df['high'].rolling(window=period, min_periods=1).max()
            support_to_close = support / self.df['close']
            resistance_to_close = resistance / self.df['close']
            return {
                f'Support_{suffix}': support,
                f'Resistance_{suffix}': resistance,
                f'Support_to_Close_{suffix}': support_to_close,
                f'Resistance_to_Close_{suffix}': resistance_to_close
            }
        except Exception as e:
            logger.error(f"Failed to compute support/resistance_{suffix}: {e}")
            return {
                f'Support_{suffix}': pd.Series(np.nan, index=self.df.index),
                f'Resistance_{suffix}': pd.Series(np.nan, index=self.df.index),
                f'Support_to_Close_{suffix}': pd.Series(np.nan, index=self.df.index),
                f'Resistance_to_Close_{suffix}': pd.Series(np.nan, index=self.df.index)
            }

    def add_specific_indicators(self):
        feature_cols = [
    'others_cr', 'TRIX_30_9', 'TRIXs_30_9', 'NATR_14', 'hour', 'vhf', 'KVOs_34_55_13',
    'volatility_dcw', 'twiggs_mf', 'momentum_pvo_signal', 'trend_kst_sig',
    'volatility_kcw', 'macd_signal', 'KURT_30', 'volume_vpt', 'ABER_ATR_5_15',
    'trend_kst_diff', 'PPOh_12_26_9', 'volume_cmf', 'momentum_pvo_hist', 'COPC_11_14_10',
    'TRIX_15_5', 'TRIXs_15_5', 'TRIX_60_12', 'TRIXs_60_12',
    'NATR_7', 'NATR_28',
    'KVOs_20_34_8', 'KVOs_55_89_21',
    'volatility_dcw_10', 'volatility_dcw_40',
    'volatility_kcw_10', 'volatility_kcw_40',
    'macd_signal_6_13_5', 'macd_signal_24_52_18',
    'KURT_15', 'KURT_60',
    'volume_vpt_diff',
    'volume_cmf_10', 'volume_cmf_40',
    'momentum_pvo_signal_6_13_5', 'momentum_pvo_hist_6_13_5',
    'momentum_pvo_signal_24_52_18', 'momentum_pvo_hist_24_52_18',
    'trend_kst_sig_fast', 'trend_kst_diff_fast',
    'trend_kst_sig_slow', 'trend_kst_diff_slow',
    'ABER_ATR_5', 'ABER_ATR_30',
    'PPOh_6_13_5', 'PPOh_24_52_18',
    'COPC_7_10_5', 'COPC_14_21_14',
    'vhf_14', 'vhf_56',
    'volume_vpt_diff_short',
    'volume_vpt_diff_diff', 'volume_vpt_diff_diff_short',
    'others_cr_short',
    'TRIX_8_3_short', 'TRIXs_8_3_short',
    'NATR_5_short',
    'hour_short',
    'vhf_7_short',
    'KVOs_13_21_5_short',
    'volatility_dcw_5_short',
    'twiggs_mf_10_short',
    'momentum_pvo_signal_3_6_3_short',
    'trend_kst_sig_short',
    'volatility_kcw_5_short',
    'macd_signal_3_6_3_short',
    'KURT_8_short',
    'volume_vpt_short',
    'ABER_ATR_3_short',
    'trend_kst_diff_short',
    'PPOh_3_6_3_short',
    'volume_cmf_5_short',
    'momentum_pvo_hist_3_6_3_short',
    'COPC_5_7_3_short',
    'TRIX_8_3_short2', 'TRIXs_8_3_short2',
    'NATR_3_short',
    'KVOs_8_13_3_short',
    'volatility_dcw_3_short',
    'volatility_kcw_3_short',
    'macd_signal_2_5_2_short',
    'KURT_5_short',
    'volume_cmf_3_short',
    'momentum_pvo_signal_2_5_2_short', 'momentum_pvo_hist_2_5_2_short',
    'trend_kst_sig_very_short', 'trend_kst_diff_very_short',
    'ABER_ATR_2_short',
    'PPOh_2_5_2_short',
    'COPC_3_5_2_short',
    'vhf_5_short',
    'RSI_3', 'RSI_4', 'RSI_5', 'RSI_7', 'RSI_14', 'RSI_28',
    'ADX_7', 'ADX_14', 'ADX_28',
    'BB_PB_10', 'BB_PB_20', 'BB_PB_40',
    'Stoch_K_5', 'Stoch_D_5', 'Stoch_K_14', 'Stoch_D_14', 'Stoch_K_21', 'Stoch_D_21',
    'OBV', 'OBV_Diff_5', 'OBV_Diff_10', 'OBV_Diff_20',
    # New support and resistance features
    'Support_14', 'Resistance_14', 'Support_to_Close_14', 'Resistance_to_Close_14',
    'Support_7', 'Resistance_7', 'Support_to_Close_7', 'Resistance_to_Close_7',
    'Support_3_short', 'Resistance_3_short', 'Support_to_Close_3_short', 'Resistance_to_Close_3_short'
]
        indicator_series = {}

        # talib indicators
        for period, suffix in [(14, '14'), (7, '7'), (28, '28'), (5, '5_short'), (3, '3_short')]:
            if f'NATR_{suffix}' in feature_cols:
                try:
                    indicator_series[f'NATR_{suffix}'] = pd.Series(
                        talib.NATR(self.high, self.low, self.close, timeperiod=period),
                        index=self.df.index
                    )
                    #logger.info(f"Computed NATR_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute NATR_{suffix}: {e}")
                    indicator_series[f'NATR_{suffix}'] = pd.Series(np.nan, index=self.df.index)


        # Separate block for RSI_3, RSI_4, RSI_5
        for period, suffix in [(3, '3'), (4, '4'), (5, '5'),(7, '7'), (14, '14'), (28, '28')]:
            if f'RSI_{suffix}' in feature_cols:
                try:
                    if self.df['close'].isna().all() or len(self.df['close']) < period:
                        logger.warning(
                            f"Invalid close data for RSI_{suffix}: NaNs={self.df['close'].isna().sum()}, rows={len(self.df['close'])}")
                        indicator_series[f'RSI_{suffix}'] = pd.Series(np.nan, index=self.df.index)
                    else:
                        rsi_data = RSIIndicator(self.df['close'], window=period).rsi()
                        indicator_series[f'RSI_{suffix}'] = pd.Series(rsi_data, index=self.df.index)
                        #logger.info(f"Computed RSI_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute RSI_{suffix}: {e}")
                    indicator_series[f'RSI_{suffix}'] = pd.Series(np.nan, index=self.df.index)


        for params, suffix in [
            ((12, 26, 9), ''), ((6, 13, 5), '_6_13_5'), ((24, 52, 18), '_24_52_18'),
            ((3, 6, 3), '_3_6_3_short'), ((2, 5, 2), '_2_5_2_short')
        ]:
            if f'macd_signal{suffix}' in feature_cols:
                try:
                    indicator_series[f'macd_signal{suffix}'] = pd.Series(
                        talib.MACD(self.close, fastperiod=params[0], slowperiod=params[1], signalperiod=params[2])[1],
                        index=self.df.index
                    )
                    #logger.info(f"Computed macd_signal_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute macd_signal_{suffix}: {e}")
                    indicator_series[f'macd_signal{suffix}'] = pd.Series(np.nan, index=self.df.index)

        # tulipy indicators
        for period, suffix in [(28, ''), (14, '_14'), (56, '_56'), (7, '_7_short'), (5, '_5_short')]:
            if f'vhf{suffix}' in feature_cols:
                try:
                    vhf_data = ti.vhf(self.close, period=period)
                    indicator_series[f'vhf{suffix}'] = pd.Series(
                        np.concatenate([np.full(len(self.df) - len(vhf_data), np.nan), vhf_data]),
                        index=self.df.index
                    )
                    #logger.info(f"Computed vhf_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute vhf_{suffix}: {e}")
                    indicator_series[f'vhf{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for short_p, long_p, signal_p, suffix in [
            (34, 55, 13, '_34_55_13'), (20, 34, 8, '_20_34_8'), (55, 89, 21, '_55_89_21'),
            (13, 21, 5, '_13_21_5_short'), (8, 13, 3, '_8_13_3_short')
        ]:
            if f'KVOs{suffix}' in feature_cols:
                try:
                    kvo_data = ti.kvo(self.high, self.low, self.close, self.volume, short_period=short_p,
                                      long_period=long_p)
                    indicator_series[f'KVOs{suffix}'] = pd.Series(
                        np.concatenate([np.full(len(self.df) - len(kvo_data), np.nan), kvo_data]),
                        index=self.df.index
                    ).ewm(span=signal_p).mean()
                    #logger.info(f"Computed KVOs_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute KVOs_{suffix}: {e}")
                    indicator_series[f'KVOs{suffix}'] = pd.Series(np.nan, index=self.df.index)

        # Custom KST indicators
        for params, suffix in [
            (dict(r1=10, r2=15, r3=20, r4=30, n1=10, n2=10, n3=10, n4=15, nsig=9), ''),
            (dict(r1=5, r2=10, r3=15, r4=20, n1=5, n2=5, n3=5, n4=10, nsig=5), '_fast'),
            (dict(r1=15, r2=20, r3=30, r4=40, n1=15, n2=15, n3=15, n4=20, nsig=12), '_slow'),
            (dict(r1=3, r2=5, r3=8, r4=10, n1=3, n2=3, n3=3, n4=5, nsig=3, short=True), '_short'),
            (dict(r1=2, r2=4, r3=6, r4=8, n1=2, n2=2, n3=2, n4=4, nsig=2, short=True), '_very_short')
        ]:
            if any(f'trend_kst_{x}{suffix}' in feature_cols for x in ['sig', 'diff']):
                try:
                    kst_data = custom_kst(self.df, **params)
                    if f'trend_kst_sig{suffix}' in feature_cols:
                        indicator_series[f'trend_kst_sig{suffix}'] = pd.Series(
                            kst_data['signal'], index=self.df.index
                        )
                        #logger.info(f"Computed trend_kst_sig_{suffix}")
                    if f'trend_kst_diff{suffix}' in feature_cols:
                        indicator_series[f'trend_kst_diff{suffix}'] = pd.Series(
                            kst_data['KST'] - kst_data['signal'], index=self.df.index
                        )
                        #logger.info(f"Computed trend_kst_diff_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute trend_kst_{suffix}: {e}")
                    if f'trend_kst_sig{suffix}' in feature_cols:
                        indicator_series[f'trend_kst_sig{suffix}'] = pd.Series(np.nan, index=self.df.index)
                    if f'trend_kst_diff{suffix}' in feature_cols:
                        indicator_series[f'trend_kst_diff{suffix}'] = pd.Series(np.nan, index=self.df.index)

        # Custom indicators
        if 'hour' in feature_cols or 'hour_short' in feature_cols:
            try:
                indicator_series['hour'] = pd.Series(self.df.index.hour, index=self.df.index)
                #logger.info("Computed hour")
                if 'hour_short' in feature_cols:
                    indicator_series['hour_short'] = indicator_series['hour']
                    #logger.info("Computed hour_short")
            except Exception as e:
                logger.error(f"Failed to compute hour: {e}")
                indicator_series['hour'] = pd.Series(np.nan, index=self.df.index)
                if 'hour_short' in feature_cols:
                    indicator_series['hour_short'] = indicator_series['hour']
                    #logger.info("Computed hour_short")
        for period, suffix in [(21, ''), (10, '_10_short')]:
            if f'twiggs_mf{suffix}' in feature_cols:
                try:
                    indicator_series[f'twiggs_mf{suffix}'] = pd.Series(
                        self.calculate_twiggs_money_flow(self.high, self.low, self.close, self.volume, period=period),
                        index=self.df.index
                    )
                    #logger.info(f"Computed twiggs_mf_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute twiggs_mf_{suffix}: {e}")
                    indicator_series[f'twiggs_mf{suffix}'] = pd.Series(np.nan, index=self.df.index)

        # ta indicators
        if 'others_cr' in feature_cols or 'others_cr_short' in feature_cols:
            try:
                cr = ta.others.cumulative_return(self.df['close'])
                indicator_series['others_cr'] = pd.Series(cr, index=self.df.index)
                #logger.info("Computed others_cr")
                if 'others_cr_short' in feature_cols:
                    indicator_series['others_cr_short'] = indicator_series['others_cr']
                    #logger.info("Computed others_cr_short")
            except Exception as e:
                logger.error(f"Failed to compute others_cr: {e}")
                indicator_series['others_cr'] = pd.Series(np.nan, index=self.df.index)
                if 'others_cr_short' in feature_cols:
                    indicator_series['others_cr_short'] = indicator_series['others_cr']
                    #logger.info("Computed others_cr_short")
        for window, suffix in [(20, ''), (10, '_10'), (40, '_40'), (5, '_5_short'), (3, '_3_short')]:
            if f'volatility_dcw{suffix}' in feature_cols:
                try:
                    indicator_series[f'volatility_dcw{suffix}'] = pd.Series(
                        ta.volatility.donchian_channel_wband(
                            self.df['high'], self.df['low'], self.df['close'], window=window
                        ), index=self.df.index
                    )
                    #logger.info(f"Computed volatility_dcw_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute volatility_dcw_{suffix}: {e}")
                    indicator_series[f'volatility_dcw{suffix}'] = pd.Series(np.nan, index=self.df.index)
            if f'volatility_kcw{suffix}' in feature_cols:
                try:
                    indicator_series[f'volatility_kcw{suffix}'] = pd.Series(
                        ta.volatility.keltner_channel_wband(
                            self.df['high'], self.df['low'], self.df['close'], window=window
                        ), index=self.df.index
                    )
                    #logger.info(f"Computed volatility_kcw_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute volatility_kcw_{suffix}: {e}")
                    indicator_series[f'volatility_kcw{suffix}'] = pd.Series(np.nan, index=self.df.index)
            if f'volume_cmf{suffix}' in feature_cols:
                try:
                    indicator_series[f'volume_cmf{suffix}'] = pd.Series(
                        ta.volume.chaikin_money_flow(
                            self.df['high'], self.df['low'], self.df['close'], self.df['volume'], window=window
                        ), index=self.df.index
                    )
                    #logger.info(f"Computed volume_cmf_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute volume_cmf_{suffix}: {e}")
                    indicator_series[f'volume_cmf{suffix}'] = pd.Series(np.nan, index=self.df.index)
        if any(f'volume_vpt{x}' in feature_cols for x in ['', '_diff', '_short', '_diff_short', '_diff_diff', '_diff_diff_short']):
            try:
                vpt = ta.volume.volume_price_trend(self.df['close'], self.df['volume'])
                for suffix in ['', '_short']:
                    if f'volume_vpt{suffix}' in feature_cols:
                        indicator_series[f'volume_vpt{suffix}'] = pd.Series(vpt, index=self.df.index)
                        #logger.info(f"Computed volume_vpt_{suffix}")
                for suffix in ['_diff', '_diff_short']:
                    if f'volume_vpt{suffix}' in feature_cols:
                        indicator_series[f'volume_vpt{suffix}'] = pd.Series(vpt.diff(), index=self.df.index)
                        #logger.info(f"Computed volume_vpt_{suffix}")
                for suffix in ['_diff_diff', '_diff_diff_short']:
                    if f'volume_vpt{suffix}' in feature_cols:
                        indicator_series[f'volume_vpt{suffix}'] = pd.Series(vpt.diff().diff(), index=self.df.index)
                        #logger.info(f"Computed volume_vpt_{suffix}")
            except Exception as e:
                logger.error(f"Failed to compute volume_vpt: {e}")
                for suffix in ['', '_diff', '_short', '_diff_short', '_diff_diff', '_diff_diff_short']:
                    if f'volume_vpt{suffix}' in feature_cols:
                        indicator_series[f'volume_vpt{suffix}'] = pd.Series(np.nan, index=self.df.index)

        # pandas_ta indicators
        for length, signal, suffix in [
            (30, 9, '_30_9'), (15, 5, '_15_5'), (60, 12, '_60_12'),
            (8, 3, '_8_3_short'), (8, 3, '_8_3_short2')
        ]:
            if f'TRIX{suffix}' in feature_cols or f'TRIXs{suffix}' in feature_cols:
                try:
                    trix_data = pta.trix(self.df['close'], length=length, signal=signal)
                    #logger.info(f"TRIX columns for {suffix}: {trix_data.columns.tolist()}")
                    if f'TRIX{suffix}' in feature_cols:
                        indicator_series[f'TRIX{suffix}'] = pd.Series(trix_data[f'TRIX_{length}_{signal}'],
                                                                      index=self.df.index)
                        #logger.info(f"Computed TRIX_{suffix}")
                    if f'TRIXs{suffix}' in feature_cols:
                        indicator_series[f'TRIXs{suffix}'] = pd.Series(trix_data[f'TRIXs_{length}_{signal}'],
                                                                       index=self.df.index)
                        #logger.info(f"Computed TRIXs_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute TRIX_{suffix}: {e}")
                    if f'TRIX{suffix}' in feature_cols:
                        indicator_series[f'TRIX{suffix}'] = pd.Series(np.nan, index=self.df.index)
                    if f'TRIXs{suffix}' in feature_cols:
                        indicator_series[f'TRIXs{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for fast, slow, signal, suffix in [
            (12, 26, 9, ''), (6, 13, 5, '_6_13_5'), (24, 52, 18, '_24_52_18'),
            (3, 6, 3, '_3_6_3_short'), (2, 5, 2, '_2_5_2_short')
        ]:
            if any(f'momentum_pvo_{x}{suffix}' in feature_cols for x in ['signal', 'hist']):
                try:
                    pvo_data = pta.pvo(self.df['volume'], fast=fast, slow=slow, signal=signal)
                    #logger.info(f"PVO columns for {suffix}: {pvo_data.columns.tolist()}")
                    if f'momentum_pvo_signal{suffix}' in feature_cols:
                        indicator_series[f'momentum_pvo_signal{suffix}'] = pd.Series(
                            pvo_data[f'PVOs_{fast}_{slow}_{signal}'], index=self.df.index
                        )
                        #logger.info(f"Computed momentum_pvo_signal_{suffix}")
                    if f'momentum_pvo_hist{suffix}' in feature_cols:
                        indicator_series[f'momentum_pvo_hist{suffix}'] = pd.Series(
                            pvo_data[f'PVOh_{fast}_{slow}_{signal}'], index=self.df.index
                        )
                        #logger.info(f"Computed momentum_pvo_hist_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute momentum_pvo_{suffix}: {e}")
                    if f'momentum_pvo_signal{suffix}' in feature_cols:
                        indicator_series[f'momentum_pvo_signal{suffix}'] = pd.Series(np.nan, index=self.df.index)
                    if f'momentum_pvo_hist{suffix}' in feature_cols:
                        indicator_series[f'momentum_pvo_hist{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for length, suffix in [(30, '_30'), (15, '_15'), (60, '_60'), (8, '_8_short'), (5, '_5_short')]:
            if f'KURT{suffix}' in feature_cols:
                try:
                    indicator_series[f'KURT{suffix}'] = pd.Series(
                        pta.kurtosis(self.df['close'], length=length), index=self.df.index
                    )
                    #logger.info(f"Computed KURT_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute KURT_{suffix}: {e}")
                    indicator_series[f'KURT_{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for length, suffix in [(5, '_5'), (15, '_5_15'), (30, '_30'), (3, '_3_short'), (2, '_2_short')]:
            if f'ABER_ATR{suffix}' in feature_cols:
                try:
                    atr_data = pta.atr(self.df['high'], self.df['low'], self.df['close'], length=length)
                    indicator_series[f'ABER_ATR{suffix}'] = pd.Series(atr_data, index=self.df.index)
                    #logger.info(f"Computed ABER_ATR_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute ABER_ATR_{suffix}: {e}")
                    indicator_series[f'ABER_ATR_{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for fast, slow, signal, suffix in [
            (12, 26, 9, '_12_26_9'), (6, 13, 5, '_6_13_5'), (24, 52, 18, '_24_52_18'),
            (3, 6, 3, '_3_6_3_short'), (2, 5, 2, '_2_5_2_short')
        ]:
            if f'PPOh{suffix}' in feature_cols:
                try:
                    ppo_data = pta.ppo(self.df['close'], fast=fast, slow=slow, signal=signal)
                    #logger.info(f"PPO columns for {suffix}: {ppo_data.columns.tolist()}")
                    col_name = next((col for col in ppo_data.columns if f'PPOh_{fast}_{slow}_{signal}' in col), None)
                    if col_name:
                        indicator_series[f'PPOh{suffix}'] = pd.Series(ppo_data[col_name], index=self.df.index)
                        #logger.info(f"Computed PPOh_{suffix} using column {col_name}")
                    else:
                        raise KeyError(f"PPOh_{fast}_{slow}_{signal} not found in ppo_data columns: {ppo_data.columns.tolist()}")
                except Exception as e:
                    logger.error(f"Failed to compute PPOh_{suffix}: {e}")
                    indicator_series[f'PPOh{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for fast, slow, length, suffix in [
            (11, 14, 10, '_11_14_10'), (7, 10, 5, '_7_10_5'), (14, 21, 14, '_14_21_14'),
            (5, 7, 3, '_5_7_3_short'), (3, 5, 2, '_3_5_2_short')
        ]:
            if f'COPC{suffix}' in feature_cols:
                try:
                    coppock_data = pta.coppock(self.df['close'], fast=fast, slow=slow, length=length)
                    indicator_series[f'COPC{suffix}'] = pd.Series(coppock_data, index=self.df.index)
                    #logger.info(f"Computed COPC_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute COPC_{suffix}: {e}")
                    indicator_series[f'COPC{suffix}'] = pd.Series(np.nan, index=self.df.index)

        # New indicators using ta library
        for period, suffix in [(7, '_7'), (14, '_14'), (28, '_28')]:
            if f'ADX{suffix}' in feature_cols:
                try:
                    indicator_series[f'ADX{suffix}'] = pd.Series(
                        ADXIndicator(self.df['high'], self.df['low'], self.df['close'], window=period).adx(),
                        index=self.df.index
                    )
                    #logger.info(f"Computed ADX_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute ADX_{suffix}: {e}")
                    indicator_series[f'ADX{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for period, suffix in [(10, '_10'), (20, '_20'), (40, '_40')]:
            if f'BB_PB{suffix}' in feature_cols:
                try:
                    bb = BollingerBands(self.df['close'], window=period, window_dev=2)
                    indicator_series[f'BB_PB{suffix}'] = pd.Series(
                        bb.bollinger_pband(),
                        index=self.df.index
                    )
                    #logger.info(f"Computed BB_PB_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute BB_PB_{suffix}: {e}")
                    indicator_series[f'BB_PB{suffix}'] = pd.Series(np.nan, index=self.df.index)
        for window, suffix in [(5, '_5'), (14, '_14'), (21, '_21')]:
            if f'Stoch_K{suffix}' in feature_cols or f'Stoch_D{suffix}' in feature_cols:
                try:
                    stoch = StochasticOscillator(self.df['high'], self.df['low'], self.df['close'], window=window, smooth_window=3)
                    if f'Stoch_K{suffix}' in feature_cols:
                        indicator_series[f'Stoch_K{suffix}'] = pd.Series(stoch.stoch(), index=self.df.index)
                        #logger.info(f"Computed Stoch_K_{suffix}")
                    if f'Stoch_D{suffix}' in feature_cols:
                        indicator_series[f'Stoch_D{suffix}'] = pd.Series(stoch.stoch_signal(), index=self.df.index)
                        #logger.info(f"Computed Stoch_D_{suffix}")
                except Exception as e:
                    logger.error(f"Failed to compute Stoch_{suffix}: {e}")
                    if f'Stoch_K{suffix}' in feature_cols:
                        indicator_series[f'Stoch_K{suffix}'] = pd.Series(np.nan, index=self.df.index)
                    if f'Stoch_D{suffix}' in feature_cols:
                        indicator_series[f'Stoch_D{suffix}'] = pd.Series(np.nan, index=self.df.index)
        if any(f'OBV{x}' in feature_cols for x in ['', '_Diff_5', '_Diff_10', '_Diff_20']):
            try:
                obv = OnBalanceVolumeIndicator(self.df['close'], self.df['volume']).on_balance_volume()
                indicator_series['OBV'] = pd.Series(obv, index=self.df.index)
                #logger.info("Computed OBV")
                for period, suffix in [(5, '_Diff_5'), (10, '_Diff_10'), (20, '_Diff_20')]:
                    if f'OBV{suffix}' in feature_cols:
                        indicator_series[f'OBV{suffix}'] = pd.Series(obv.diff(period), index=self.df.index)
                        #logger.info(f"Computed OBV_{suffix}")
            except Exception as e:
                logger.error(f"Failed to compute OBV: {e}")
                for suffix in ['', '_Diff_5', '_Diff_10', '_Diff_20']:
                    if f'OBV{suffix}' in feature_cols:
                        indicator_series[f'OBV{suffix}'] = pd.Series(np.nan, index=self.df.index)
            # Support and Resistance indicators
            for period, suffix in [(14, '14'), (7, '7'), (3, '3_short')]:
                if any(f'{x}_{suffix}' in feature_cols for x in
                       ['Support', 'Resistance', 'Support_to_Close', 'Resistance_to_Close']):
                    try:
                        sr_data = self.calculate_support_resistance(period, suffix)
                        for key, value in sr_data.items():
                            if key in feature_cols:
                                indicator_series[key] = pd.Series(value, index=self.df.index)
                                #logger.info(f"Computed {key}")
                    except Exception as e:
                        logger.error(f"Failed to compute support/resistance_{suffix}: {e}")
                        for key in [f'Support_{suffix}', f'Resistance_{suffix}', f'Support_to_Close_{suffix}',
                                    f'Resistance_to_Close_{suffix}']:
                            if key in feature_cols:
                                indicator_series[key] = pd.Series(np.nan, index=self.df.index)

        # Concatenate all indicators to DataFrame
        if indicator_series:
            indicator_df = pd.DataFrame(indicator_series, index=self.df.index)
            #logger.info(f"Indicators computed: {list(indicator_series.keys())}")
            self.df = pd.concat([self.df, indicator_df], axis=1)
            self.added_indicators.extend(indicator_series.keys())
            #logger.info(f"Total indicators added: {len(self.added_indicators)}")

    def clean_data(self):
        self.df.replace([np.inf, -np.inf], np.nan, inplace=True)
        numeric_cols = self.df.select_dtypes(include=[np.number])
        missing_cols = [col for col in self.added_indicators if col not in self.df.columns]
        if missing_cols:
            logger.warning(f"Missing indicators after concatenation: {missing_cols}")
            # Ensure RSI indicators are not dropped
            for col in ['RSI_3', 'RSI_4', 'RSI_5', 'RSI_7', 'RSI_14', 'RSI_28']:
                if col in missing_cols and col in self.added_indicators:
                    self.df[col] = np.nan
                    logger.info(f"Restored missing RSI column: {col}")
        mean_values = numeric_cols.median()
        self.df.fillna(value=mean_values, inplace=True)

def add_all_indicators(df, save_path=r"C:\Users\steve\PycharmProjects\crypto\Data\TrainData"):
    ti = TechnicalIndicators(df)
    start_time = time.time()
    #logger.info(f"Input DataFrame rows: {len(df)}")
    ti.add_specific_indicators()
    #logger.info(f"Columns after adding indicators: {ti.df.columns.tolist()}")
    ti.clean_data()
    reverse_map = {v: k for k, v in ti.column_map.items()}
    ti.df.columns = [reverse_map.get(col, col) for col in ti.df.columns]
    #logger.info(f"Columns after reverse mapping: {ti.df.columns.tolist()}")
    ti.added_indicators = [reverse_map.get(ind, ind) for ind in ti.added_indicators]
    ti.added_indicators = [ind for ind in ti.added_indicators if ind != 'Coin']
    enhanced_df = ti.df.reset_index()
    #print(f"Total Unique Indicators: {len(ti.added_indicators)}")
    #print(f"Processing took {time.time() - start_time:.2f} seconds")
    return enhanced_df, ti.added_indicators

if __name__ == "__main__":
    sample_data = pd.DataFrame({
        'Date': pd.date_range(start='2023-01-01', periods=1000, freq='H'),
        'Open': np.random.random(1000) * 100,
        'High': np.random.random(1000) * 110,
        'Low': np.random.random(1000) * 90,
        'Close': np.random.random(1000) * 100,
        'Volume': np.random.random(1000) * 1000
    })
    enhanced_df, indicator_list = add_all_indicators(sample_data)
    #print("Added indicators:", indicator_list)