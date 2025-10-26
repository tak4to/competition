"""
Advanced Feature Engineering Module for Financial Time Series

This module provides advanced feature engineering techniques including:
- Time series features (momentum, volatility, trends)
- Cross-sectional features
- Interaction features
- Statistical transformations
- Rank-based features
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
from sklearn.decomposition import PCA
from scipy import stats


class AdvancedFeatureEngineer:
    """
    Advanced feature engineering class for financial time series data.
    """

    def __init__(self, lookback_windows: Optional[List[int]] = None):
        """
        Initialize the feature engineer.

        Args:
            lookback_windows: List of lookback windows for rolling features.
                            Default: [5, 10, 20, 63, 126, 252]
        """
        self.lookback_windows = lookback_windows or [5, 10, 20, 63, 126, 252]
        self.pca_models = {}

    @staticmethod
    def mad_winsorize(s: pd.Series, c: float = 4.0) -> pd.Series:
        """
        Winsorize using Median Absolute Deviation (MAD).

        Args:
            s: Input series
            c: Number of MAD units for clipping

        Returns:
            Winsorized series
        """
        med = s.median()
        mad = (s - med).abs().median()
        if mad == 0 or np.isnan(mad):
            return s
        scale = 1.4826 * mad
        lower = med - c * scale
        upper = med + c * scale
        return s.clip(lower, upper)

    @staticmethod
    def rate_of_change(s: pd.Series, k: int) -> pd.Series:
        """
        Calculate rate of change over k periods (look-ahead bias free).

        Args:
            s: Input series
            k: Lookback period

        Returns:
            Rate of change series
        """
        return s.shift(1) / s.shift(k+1) - 1

    @staticmethod
    def ols_slope(series: pd.Series, window: int) -> pd.Series:
        """
        Calculate OLS slope over rolling window.

        Args:
            series: Input series
            window: Window size

        Returns:
            Rolling OLS slope
        """
        y = series.shift(1)
        t = np.arange(window)
        denom = np.sum((t - t.mean()) ** 2)

        def slope(x):
            if x.isna().sum() > window // 2:
                return np.nan
            return np.sum((t - t.mean()) * (x - x.mean())) / denom

        return y.rolling(window).apply(slope, raw=False)

    @staticmethod
    def realized_vol(ret: pd.Series, window: int) -> pd.Series:
        """Calculate realized volatility."""
        return ret.shift(1).rolling(window).std()

    @staticmethod
    def rolling_zscore(s: pd.Series, window: int) -> pd.Series:
        """Calculate rolling z-score."""
        mean = s.rolling(window).mean().shift(1)
        std = s.rolling(window).std().shift(1)
        return (s.shift(1) - mean) / std

    def create_momentum_features(self, df: pd.DataFrame, price_col: str) -> pd.DataFrame:
        """
        Create momentum-based features.

        Args:
            df: Input dataframe
            price_col: Name of price column

        Returns:
            DataFrame with momentum features
        """
        features = pd.DataFrame(index=df.index)
        p = df[price_col]

        # Rate of change for multiple periods
        for window in self.lookback_windows:
            features[f'roc_{window}'] = self.rate_of_change(p, window)

        # Trend slopes
        for window in [20, 60, 126, 252]:
            features[f'trend_slope_{window}'] = self.ols_slope(p, window)

        # Acceleration (momentum of momentum)
        features['momentum_accel_20'] = features['roc_20'].diff()
        features['momentum_accel_63'] = features['roc_63'].diff()

        # Momentum strength (sum of recent momentum)
        features['momentum_strength_10'] = features['roc_5'].rolling(10).sum()
        features['momentum_strength_20'] = features['roc_10'].rolling(20).sum()

        # Exponential moving average crossovers
        ema_fast = p.ewm(span=12).mean()
        ema_slow = p.ewm(span=26).mean()
        features['ema_cross'] = (ema_fast - ema_slow) / ema_slow

        # MACD
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=9).mean()
        features['macd'] = macd.shift(1)
        features['macd_signal'] = signal.shift(1)
        features['macd_diff'] = (macd - signal).shift(1)

        return features

    def create_volatility_features(self, df: pd.DataFrame, vol_cols: List[str],
                                   price_col: Optional[str] = None) -> pd.DataFrame:
        """
        Create volatility-based features.

        Args:
            df: Input dataframe
            vol_cols: List of volatility column names
            price_col: Optional price column for realized volatility

        Returns:
            DataFrame with volatility features
        """
        features = pd.DataFrame(index=df.index)

        # Basic volatility statistics
        vol_data = df[vol_cols]
        features['vol_mean'] = vol_data.mean(axis=1)
        features['vol_std'] = vol_data.std(axis=1)
        features['vol_min'] = vol_data.min(axis=1)
        features['vol_max'] = vol_data.max(axis=1)
        features['vol_range'] = features['vol_max'] - features['vol_min']

        # Volatility of volatility
        for window in [5, 20, 63]:
            features[f'vov_{window}'] = features['vol_mean'].rolling(window).std()

        # Z-scored volatility features
        for col in vol_cols[:5]:  # Limit to first 5 to avoid too many features
            for window in [20, 63]:
                features[f'{col}_z{window}'] = self.rolling_zscore(
                    self.mad_winsorize(df[col]), window
                )

        # Volatility regime (high vs low)
        vol_pct = features['vol_mean'].rolling(252).rank(pct=True)
        features['vol_regime'] = vol_pct
        features['vol_regime_high'] = (vol_pct > 0.75).astype(int)
        features['vol_regime_low'] = (vol_pct < 0.25).astype(int)

        # Realized volatility from price if available
        if price_col and price_col in df.columns:
            ret = df[price_col].pct_change()
            for window in [5, 20, 63]:
                features[f'realized_vol_{window}'] = self.realized_vol(ret, window)

        # Volatility skewness and kurtosis
        for window in [20, 63]:
            features[f'vol_skew_{window}'] = vol_data.rolling(window).skew().mean(axis=1)
            features[f'vol_kurt_{window}'] = vol_data.rolling(window).kurt().mean(axis=1)

        return features

    def create_interest_rate_features(self, df: pd.DataFrame,
                                     interest_cols: List[str]) -> pd.DataFrame:
        """
        Create interest rate structure features.

        Args:
            df: Input dataframe
            interest_cols: List of interest rate column names

        Returns:
            DataFrame with interest rate features
        """
        features = pd.DataFrame(index=df.index)

        if len(interest_cols) < 2:
            return features

        # PCA for term structure
        X = df[interest_cols].apply(self.mad_winsorize)
        X = X.shift(1).ffill()

        n_components = min(3, len(interest_cols))
        pca = PCA(n_components=n_components)
        pcs = pca.fit_transform(X.fillna(0))

        for i in range(n_components):
            features[f'I_PC{i+1}'] = pcs[:, i]
            features[f'I_PC{i+1}_diff'] = features[f'I_PC{i+1}'].diff()
            features[f'I_PC{i+1}_roc'] = features[f'I_PC{i+1}'].pct_change()

        # Store PCA model for future use
        self.pca_models['interest_rates'] = pca

        # Yield curve slope (if we have short and long rates)
        if len(interest_cols) >= 3:
            features['yield_curve_slope'] = (
                df[interest_cols[-1]].shift(1) - df[interest_cols[0]].shift(1)
            )
            features['yield_curve_curvature'] = (
                2 * df[interest_cols[len(interest_cols)//2]].shift(1)
                - df[interest_cols[0]].shift(1)
                - df[interest_cols[-1]].shift(1)
            )

        # Interest rate volatility
        ir_mean = df[interest_cols].mean(axis=1)
        for window in [20, 63]:
            features[f'ir_vol_{window}'] = ir_mean.rolling(window).std()

        return features

    def create_macro_features(self, df: pd.DataFrame,
                             macro_cols: List[str]) -> pd.DataFrame:
        """
        Create macroeconomic surprise features.

        Args:
            df: Input dataframe
            macro_cols: List of macro column names

        Returns:
            DataFrame with macro features
        """
        features = pd.DataFrame(index=df.index)

        if not macro_cols:
            return features

        E = df[macro_cols].apply(self.mad_winsorize)

        # Surprise relative to different historical averages
        for window in [63, 252, 252*2, 252*5]:
            E_mean = E.shift(1).rolling(window, min_periods=window//2).mean()
            features[f'macro_surprise_{window}'] = (E.shift(1) - E_mean).mean(axis=1)

        # Macro momentum
        features['macro_momentum_20'] = E.shift(1).diff(20).mean(axis=1)
        features['macro_momentum_63'] = E.shift(1).diff(63).mean(axis=1)

        # Macro volatility
        for window in [20, 63]:
            features[f'macro_vol_{window}'] = E.rolling(window).std().mean(axis=1)

        # Individual macro indicator z-scores
        for col in macro_cols[:5]:  # Limit to first 5
            features[f'{col}_z63'] = self.rolling_zscore(E[col], 63)

        return features

    def create_sentiment_features(self, df: pd.DataFrame,
                                  sentiment_cols: List[str]) -> pd.DataFrame:
        """
        Create sentiment-based features.

        Args:
            df: Input dataframe
            sentiment_cols: List of sentiment column names

        Returns:
            DataFrame with sentiment features
        """
        features = pd.DataFrame(index=df.index)

        if not sentiment_cols:
            return features

        S = df[sentiment_cols].apply(self.mad_winsorize)

        # Basic sentiment aggregations
        features['sentiment_mean'] = S.shift(1).mean(axis=1)
        features['sentiment_median'] = S.shift(1).median(axis=1)
        features['sentiment_std'] = S.shift(1).std(axis=1)

        # Z-scored sentiment
        S_z = S.apply(lambda col: self.rolling_zscore(col, 63))
        features['sentiment_level'] = S_z.mean(axis=1)

        # Sentiment shocks
        features['sentiment_shock_1d'] = features['sentiment_level'].diff(1)
        features['sentiment_shock_5d'] = features['sentiment_level'].diff(5)
        features['sentiment_shock_20d'] = features['sentiment_level'].diff(20)

        # Sentiment momentum
        for window in [5, 20, 63]:
            features[f'sentiment_momentum_{window}'] = (
                features['sentiment_level'].rolling(window).mean()
            )

        # Sentiment extremes
        sentiment_pct = features['sentiment_level'].rolling(252).rank(pct=True)
        features['sentiment_extreme_positive'] = (sentiment_pct > 0.9).astype(int)
        features['sentiment_extreme_negative'] = (sentiment_pct < 0.1).astype(int)

        # Individual sentiment z-scores
        for col in sentiment_cols[:5]:  # Limit to first 5
            features[f'{col}_z63'] = self.rolling_zscore(S[col], 63)

        return features

    def create_event_features(self, df: pd.DataFrame,
                            event_cols: List[str]) -> pd.DataFrame:
        """
        Create event-based features.

        Args:
            df: Input dataframe
            event_cols: List of event column names

        Returns:
            DataFrame with event features
        """
        features = pd.DataFrame(index=df.index)

        if not event_cols:
            return features

        D = df[event_cols].fillna(0)

        # Event windows (pre and post event)
        features['event_window_3d'] = D.rolling(3, center=True).max().mean(axis=1)
        features['event_window_5d'] = D.rolling(5, center=True).max().mean(axis=1)

        # Days since last event
        for col in event_cols[:3]:  # Limit to first 3
            last_event = (D[col] != 0).astype(int)
            days_since = last_event.cumsum() - last_event.cumsum().where(~last_event.astype(bool)).ffill().fillna(0)
            features[f'{col}_days_since'] = days_since

        # Event count in recent periods
        for window in [5, 20, 63]:
            features[f'event_count_{window}'] = D.abs().rolling(window).sum().mean(axis=1)

        return features

    def create_interaction_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between different feature groups.

        Args:
            features_df: DataFrame with base features

        Returns:
            DataFrame with interaction features
        """
        interactions = pd.DataFrame(index=features_df.index)

        # Define key feature patterns
        momentum_features = [col for col in features_df.columns if 'roc_' in col or 'momentum' in col]
        vol_features = [col for col in features_df.columns if 'vol_' in col or 'vov_' in col]
        sentiment_features = [col for col in features_df.columns if 'sentiment' in col]
        macro_features = [col for col in features_df.columns if 'macro' in col]

        # Momentum × Volatility interactions
        if momentum_features and vol_features:
            interactions['momentum_vol_ratio'] = (
                features_df[momentum_features[0]] / (features_df[vol_features[0]] + 1e-6)
            )
            if len(momentum_features) > 1 and len(vol_features) > 1:
                interactions['momentum_vol_product'] = (
                    features_df[momentum_features[0]] * features_df[vol_features[0]]
                )

        # Sentiment × Volatility
        if sentiment_features and vol_features:
            interactions['sentiment_vol_product'] = (
                features_df['sentiment_level'] * features_df[vol_features[0]]
                if 'sentiment_level' in features_df.columns else np.nan
            )

        # Macro × Market conditions
        if macro_features and momentum_features:
            if 'macro_surprise_252' in features_df.columns and momentum_features:
                interactions['macro_momentum_interaction'] = (
                    features_df['macro_surprise_252'] * features_df[momentum_features[0]]
                )

        return interactions

    def create_rank_features(self, df: pd.DataFrame,
                           numeric_cols: List[str]) -> pd.DataFrame:
        """
        Create rank-based features.

        Args:
            df: Input dataframe
            numeric_cols: List of numeric columns to rank

        Returns:
            DataFrame with rank features
        """
        ranks = pd.DataFrame(index=df.index)

        # Limit to avoid too many features
        for col in numeric_cols[:10]:
            if col in df.columns:
                # Rolling percentile rank
                for window in [20, 63, 252]:
                    ranks[f'{col}_rank_{window}'] = (
                        df[col].rolling(window).rank(pct=True)
                    )

        return ranks

    def create_statistical_features(self, df: pd.DataFrame,
                                   numeric_cols: List[str]) -> pd.DataFrame:
        """
        Create statistical transformation features.

        Args:
            df: Input dataframe
            numeric_cols: List of numeric columns

        Returns:
            DataFrame with statistical features
        """
        stat_features = pd.DataFrame(index=df.index)

        # Limit to avoid explosion of features
        for col in numeric_cols[:5]:
            if col in df.columns:
                s = df[col]

                # Non-linear transformations
                stat_features[f'{col}_squared'] = s ** 2
                stat_features[f'{col}_sqrt'] = np.sqrt(np.abs(s)) * np.sign(s)
                stat_features[f'{col}_log'] = np.log1p(np.abs(s)) * np.sign(s)

                # Rolling statistics
                for window in [20, 63]:
                    stat_features[f'{col}_skew_{window}'] = s.rolling(window).skew()
                    stat_features[f'{col}_kurt_{window}'] = s.rolling(window).kurt()
                    stat_features[f'{col}_q25_{window}'] = s.rolling(window).quantile(0.25)
                    stat_features[f'{col}_q75_{window}'] = s.rolling(window).quantile(0.75)
                    stat_features[f'{col}_iqr_{window}'] = (
                        stat_features[f'{col}_q75_{window}'] - stat_features[f'{col}_q25_{window}']
                    )

        return stat_features

    def create_lag_features(self, df: pd.DataFrame,
                          important_cols: List[str],
                          lags: List[int] = [1, 2, 3, 5, 10]) -> pd.DataFrame:
        """
        Create lagged features for important columns.

        Args:
            df: Input dataframe
            important_cols: List of important columns to lag
            lags: List of lag periods

        Returns:
            DataFrame with lagged features
        """
        lag_features = pd.DataFrame(index=df.index)

        for col in important_cols[:5]:  # Limit to top 5 important features
            if col in df.columns:
                for lag in lags:
                    lag_features[f'{col}_lag{lag}'] = df[col].shift(lag)

        return lag_features

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering transformations.

        Args:
            df: Input dataframe with raw features

        Returns:
            DataFrame with engineered features
        """
        all_features = [df.copy()]

        # Identify column groups
        price_cols = [c for c in df.columns if c.startswith("P")]
        vol_cols = [c for c in df.columns if c.startswith("V")]
        interest_cols = [c for c in df.columns if c.startswith("I")]
        macro_cols = [c for c in df.columns if c.startswith("E")]
        sentiment_cols = [c for c in df.columns if c.startswith("S")]
        event_cols = [c for c in df.columns if c.startswith("D")]

        # Create feature groups
        if price_cols:
            print("Creating momentum features...")
            momentum_feats = self.create_momentum_features(df, price_cols[0])
            all_features.append(momentum_feats)

        if vol_cols:
            print("Creating volatility features...")
            vol_feats = self.create_volatility_features(
                df, vol_cols, price_cols[0] if price_cols else None
            )
            all_features.append(vol_feats)

        if interest_cols:
            print("Creating interest rate features...")
            ir_feats = self.create_interest_rate_features(df, interest_cols)
            all_features.append(ir_feats)

        if macro_cols:
            print("Creating macro features...")
            macro_feats = self.create_macro_features(df, macro_cols)
            all_features.append(macro_feats)

        if sentiment_cols:
            print("Creating sentiment features...")
            sentiment_feats = self.create_sentiment_features(df, sentiment_cols)
            all_features.append(sentiment_feats)

        if event_cols:
            print("Creating event features...")
            event_feats = self.create_event_features(df, event_cols)
            all_features.append(event_feats)

        # Combine all features
        combined = pd.concat(all_features, axis=1)

        # Create interaction features
        print("Creating interaction features...")
        interaction_feats = self.create_interaction_features(combined)
        all_features.append(interaction_feats)

        # Final combination
        final_features = pd.concat(all_features, axis=1)

        # Winsorize all numeric columns
        print("Applying winsorization...")
        numeric_cols = final_features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            final_features[col] = self.mad_winsorize(final_features[col], c=4.0)

        return final_features


def create_advanced_features(train_df: pd.DataFrame,
                            test_df: Optional[pd.DataFrame] = None,
                            target_col: str = 'market_forward_excess_returns',
                            exclude_cols: Optional[List[str]] = None) -> Tuple[pd.DataFrame, ...]:
    """
    High-level function to create advanced features for train and test sets.

    Args:
        train_df: Training dataframe
        test_df: Optional test dataframe
        target_col: Name of target column
        exclude_cols: Columns to exclude from features

    Returns:
        Tuple of (X_train, y_train, X_test) or (X_train, y_train) if no test set
    """
    if exclude_cols is None:
        exclude_cols = ['date_id', 'forward_returns', 'risk_free_rate',
                       'market_forward_excess_returns']

    # Initialize feature engineer
    engineer = AdvancedFeatureEngineer()

    # Create features for training data
    print("Engineering features for training data...")
    train_features = engineer.fit_transform(train_df)

    # Prepare training data
    y_train = train_df[target_col]
    X_train = train_features.drop(columns=[c for c in exclude_cols if c in train_features.columns],
                                   errors='ignore')
    X_train = X_train.ffill().bfill().fillna(0)

    if test_df is not None:
        print("Engineering features for test data...")
        test_features = engineer.fit_transform(test_df)

        test_exclude = ['date_id', 'is_scored', 'lagged_forward_returns',
                       'lagged_market_forward_excess_returns', 'lagged_risk_free_rate']
        X_test = test_features.drop(columns=[c for c in test_exclude if c in test_features.columns],
                                    errors='ignore')
        X_test = X_test.ffill().bfill().fillna(0)

        # Align columns
        common_cols = list(set(X_train.columns) & set(X_test.columns))
        X_train = X_train[common_cols]
        X_test = X_test[common_cols]

        return X_train, y_train, X_test

    return X_train, y_train


if __name__ == "__main__":
    # Example usage
    print("Feature Engineering Module loaded successfully!")
    print("Use create_advanced_features() to generate features.")
