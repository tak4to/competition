# Advanced Feature Engineering Guide

このガイドでは、`src/feature_engineering.py`モジュールの使い方と、既存の実装からの改善点について説明します。

## 改善点の概要

### 1. より高度な時系列特徴量

#### モメンタム特徴量の拡張
- **複数期間のモメンタム**: 5, 10, 20, 63, 126, 252日の変化率
- **モメンタムの加速度**: モメンタムの変化（二次導関数）
- **モメンタム強度**: 複数期間のモメンタムの合計
- **MACD**: 指数移動平均の差分とシグナル
- **EMA クロスオーバー**: 短期・長期指数移動平均の比率

#### ボラティリティ特徴量の拡張
- **ボラティリティのボラティリティ**: 複数期間（5, 20, 63日）
- **ボラティリティレジーム**: 高ボラ期・低ボラ期の識別
- **歪度・尖度**: ボラティリティ分布の形状特徴
- **実現ボラティリティ**: 価格から計算される実際のボラティリティ

### 2. 金利構造特徴量の拡張

- **PCAの拡張**: 最大3つの主成分を抽出
- **主成分の変化率**: PC1, PC2, PC3の差分と変化率
- **イールドカーブスロープ**: 長短金利差
- **イールドカーブカーブチャー**: カーブの凸凹具合
- **金利ボラティリティ**: 複数期間での金利変動

### 3. マクロ経済特徴量の拡張

- **複数期間のサプライズ**: 63, 252, 504, 1260日の平均との差
- **マクロモメンタム**: 20日・63日の変化
- **マクロボラティリティ**: 20日・63日の標準偏差

### 4. センチメント特徴量の拡張

- **基本統計量**: 平均、中央値、標準偏差
- **複数期間のショック**: 1日、5日、20日の変化
- **センチメントモメンタム**: 5, 20, 63日の移動平均
- **極端なセンチメント**: 上位10%・下位10%のフラグ

### 5. イベント特徴量の拡張

- **イベントウィンドウ**: 3日・5日のウィンドウ
- **最終イベントからの日数**: 各イベントタイプごと
- **イベント頻度**: 5, 20, 63日のイベント数

### 6. 相互作用特徴量（新規）

異なる特徴グループ間の相互作用を捉えます：

- **モメンタム × ボラティリティ**: リスク調整後リターン
- **センチメント × ボラティリティ**: センチメントの市場インパクト
- **マクロ × モメンタム**: マクロ環境下でのモメンタム

### 7. ランク特徴量（新規）

- **ローリングパーセンタイルランク**: 20, 63, 252日の期間での相対的順位
- クロスセクショナルな相対評価を可能にする

### 8. 統計変換特徴量（新規）

- **非線形変換**: 二乗、平方根、対数変換
- **高次統計量**: 歪度、尖度
- **分位点とIQR**: 25%点、75%点、四分位範囲

## 使用方法

### 基本的な使用方法

```python
from src.feature_engineering import create_advanced_features
import pandas as pd

# データ読み込み
train_df = pd.read_csv('./data/train.csv')
test_df = pd.read_csv('./data/test.csv')

# 特徴量エンジニアリング実行
X_train, y_train, X_test = create_advanced_features(
    train_df,
    test_df,
    target_col='market_forward_excess_returns'
)

print(f"作成された特徴量数: {X_train.shape[1]}")
```

### カスタマイズされた使用方法

```python
from src.feature_engineering import AdvancedFeatureEngineer

# カスタムルックバックウィンドウを指定
engineer = AdvancedFeatureEngineer(
    lookback_windows=[5, 10, 20, 60, 120, 240]
)

# 個別に特徴量グループを作成
momentum_features = engineer.create_momentum_features(train_df, 'P1')
volatility_features = engineer.create_volatility_features(train_df, vol_cols)
# ... など
```

### スクリプトから実行

```bash
cd /home/user/competition
python scripts/train_with_advanced_features.py
```

このスクリプトは以下を実行します：
1. データ読み込み
2. 高度な特徴量エンジニアリング
3. LightGBMのハイパーパラメータ最適化（Optuna使用）
4. モデル訓練
5. 特徴量重要度分析
6. 予測生成

## 特徴量グループ一覧

### モメンタム系
- `roc_*`: 変化率（複数期間）
- `trend_slope_*`: トレンド傾き
- `momentum_accel_*`: モメンタム加速度
- `momentum_strength_*`: モメンタム強度
- `ema_cross`: EMAクロスオーバー
- `macd`, `macd_signal`, `macd_diff`: MACD指標

### ボラティリティ系
- `vol_mean`, `vol_std`, `vol_min`, `vol_max`: 基本統計量
- `vov_*`: ボラティリティのボラティリティ
- `*_z*`: Zスコア変換
- `vol_regime`, `vol_regime_high`, `vol_regime_low`: ボラレジーム
- `realized_vol_*`: 実現ボラティリティ
- `vol_skew_*`, `vol_kurt_*`: 歪度・尖度

### 金利構造系
- `I_PC1`, `I_PC2`, `I_PC3`: 主成分
- `I_PC*_diff`, `I_PC*_roc`: 主成分の変化
- `yield_curve_slope`: イールドカーブスロープ
- `yield_curve_curvature`: カーブチャー
- `ir_vol_*`: 金利ボラティリティ

### マクロ経済系
- `macro_surprise_*`: マクロサプライズ（複数期間）
- `macro_momentum_*`: マクロモメンタム
- `macro_vol_*`: マクロボラティリティ

### センチメント系
- `sentiment_mean`, `sentiment_median`, `sentiment_std`: 基本統計量
- `sentiment_level`: Zスコア化センチメント
- `sentiment_shock_*`: センチメントショック
- `sentiment_momentum_*`: センチメントモメンタム
- `sentiment_extreme_positive`, `sentiment_extreme_negative`: 極端値フラグ

### イベント系
- `event_window_*`: イベントウィンドウ
- `*_days_since`: 最終イベントからの日数
- `event_count_*`: イベント頻度

### 相互作用系
- `momentum_vol_ratio`: モメンタム/ボラティリティ比
- `momentum_vol_product`: モメンタム×ボラティリティ
- `sentiment_vol_product`: センチメント×ボラティリティ
- `macro_momentum_interaction`: マクロ×モメンタム

## パフォーマンス最適化のヒント

### 1. 特徴量選択
すべての特徴量を使用すると計算コストが高くなります。以下の方法で特徴量を選択してください：

```python
# 特徴量重要度で上位N個を選択
importance_df = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

top_features = importance_df.head(100)['feature'].tolist()
X_train_selected = X_train[top_features]
```

### 2. ルックバックウィンドウの調整
デフォルトでは6つのウィンドウ [5, 10, 20, 63, 126, 252] を使用しますが、少なくすることで計算時間を短縮できます：

```python
engineer = AdvancedFeatureEngineer(
    lookback_windows=[20, 63, 252]  # 3つのみ使用
)
```

### 3. 特徴量グループの選択的使用
すべての特徴量グループが必要ない場合は、個別に作成してください：

```python
engineer = AdvancedFeatureEngineer()

# 必要な特徴量グループのみ作成
momentum_feats = engineer.create_momentum_features(df, 'P1')
vol_feats = engineer.create_volatility_features(df, vol_cols)
# 相互作用特徴量はスキップ
```

## 既存実装との比較

| 特徴 | 既存実装 (ligthgbm_VER2) | 新実装 (feature_engineering.py) |
|------|------------------------|--------------------------------|
| モメンタム期間 | 20, 63, 252 | 5, 10, 20, 63, 126, 252 |
| トレンド傾き | 60, 200 | 20, 60, 126, 252 |
| ボラティリティ指標 | 基本的なVoV | VoV + レジーム + 歪度/尖度 |
| MACD | なし | あり |
| 金利PCA成分 | 2 | 最大3 + 変化率 |
| イールドカーブ | なし | スロープ + カーブチャー |
| マクロサプライズ | 5年平均のみ | 複数期間（63日〜5年） |
| センチメント変化 | 1次差分のみ | 1日, 5日, 20日の変化 |
| 相互作用特徴量 | なし | モメンタム×ボラ等 |
| ランク特徴量 | なし | ローリングパーセンタイル |
| 統計変換 | なし | 二乗、平方根、対数、歪度、尖度 |
| 特徴量数 | ~122 | ~300-500（設定による） |

## トラブルシューティング

### メモリエラー
特徴量が多すぎる場合：
1. ルックバックウィンドウを減らす
2. 統計変換特徴量の対象列を減らす
3. ランク特徴量を無効化

### NaN値が多い
初期の行ではルックバック期間が不足するためNaNが発生します：
- `ffill().bfill().fillna(0)` で補完
- または初期行を削除

### 計算時間が長い
1. 並列処理を検討（特徴量グループごと）
2. キャッシング機能の追加を検討
3. より効率的なアルゴリズムの使用

## 今後の拡張案

1. **時系列交差検証**: ウォークフォワード検証の実装
2. **自動特徴量選択**: 相関の高い特徴量の自動除去
3. **ターゲットエンコーディング**: カテゴリ特徴量の高度なエンコード
4. **ディープラーニング特徴量**: オートエンコーダーによる圧縮特徴量
5. **外部データ統合**: マーケットデータ、ニュースセンチメント等

## 参考資料

- LightGBM公式ドキュメント: https://lightgbm.readthedocs.io/
- Optuna（ハイパーパラメータ最適化）: https://optuna.org/
- 金融時系列分析のベストプラクティス: [各種論文参照]

## ライセンス

このモジュールはコンペティション用に作成されています。
