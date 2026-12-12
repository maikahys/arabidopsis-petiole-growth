# Figure 6の円弧モデルを用いた曲率変化予測

新しい実行ファイル: RUN_figure6.py。元のRUN.pyは変更していません。
RUN_figure6.pyと_figure6_model.pyを同じフォルダに置いて実行してください。

    python3 RUN_figure6.py

同じリポジトリのPIPELINEフォルダから_general_analysis.pyと_curve_analysis.pyを読み込みます。データの保存先はルートのconfig.local.jsonで設定します（ルートのREADME.md参照）。
出力先はこの新しいスクリプトと同じフォルダのresults/<試料名>/です。元データ側の既存出力を上書きしません。

これはPolko et al. (2012) Figure 6の円弧幾何を、追跡細胞のstretchに適用したモデルです。論文のFigure 6そのものを再現した値ではありません。論文の200 µm区間・細胞長フィット・細胞数補正をそのまま採用しておらず、既存解析に合わせ幅600の移動窓を用います。論文の8%の細胞数補正や最終形状へのフィットは行いません。

## 計算

1. 既存解析が採用する細胞を、signed_distanceの正（既定ラベル4）・負（ラベル3）に分ける。距離ゼロ、欠損・非有限値、非正stretchを除外。各窓で両側3細胞以上必要。
2. 各側のstretchを算術平均し、厚さdを「正側の平均距離 + 負側の平均絶対距離」で推定する。これは細胞位置からの有効厚さで、器官表面間の厚さの直接測定ではない。
3. 両側stretchと厚さを、既存解析と同じsigma=300のGaussianで平滑化する。欠損部は補間後に平滑化し、元の欠損位置をNaNに戻す。
4. 開始時の符号付き面内曲率k0を既存のcurvature_componentsで取得する。これは既存と同じ曲率平滑化を含む。
5. 厚さが時間区間内で変化しないこと、中心線の両側にd/2ずつ離れた円弧を仮定する。

正方向が正側へ曲がる向きの座標系で、初期中心線長を1として:

    i0 = 1 - k0*d/2
    j0 = 1 + k0*d/2
    i1 = mean_stretch_positive * i0
    j1 = mean_stretch_negative * j0
    k1 = 2*(j1-i1) / (d*(i1+j1))
    predicted_dkappa = k1-k0

i=(r-d/2)*theta、j=(r+d/2)*thetaという同心円弧の関係から直接計算する。直線k0=0にも対応。非正の厚さ/伸長、|k0*d/2|>=1など不適切な幾何はNaNにする。

PCAの符号が未確認なので、k0を各仮定の座標系に変換して予測した後、既存のPCA座標系へ戻す。2本を単純な符号反転で作るわけではない。時点ごとの符号は実測に都合よく選ばない。

## RUN_figure6.pyの設定

    fig6_positive_side = None  # 両方向を表示。+1は正の曲率がラベル4側、-1はラベル3側
    fig6_thickness = None      # 細胞距離から推定。実測の固定厚さを使う場合は数値
    fig6_min_cells_per_side = 3

上下の生物学的名称は未確認なので図はラベル番号を使う。長さ単位は入力と同じで、µm入力なら曲率変化はµm^-1。時間で割っていない。

## 出力

- analysis/dkappa_in_figure6_comparison.png と.svg: 時間区間ごとの実測・従来予測・円弧予測2方向。
- analysis/measured_vs_predicted_figure6.png と.svg: 3モデルの実測対予測散布図。モデル間で共通の有限値を持つ細胞のみを比較し、r・RMSE・NRMSEと細胞数を保存。
- 既存analysis/dkappa_in_pred.pngにも円弧予測2方向の曲線を追加。
- curves/*.csvに新しい予測値、初期面内曲率、厚さ、上下stretch、窓内細胞数を追加。
- heatmaps/CURVATUREに新しい2方向の予測heatmapを追加。
- analysis/figure6_model_settings.json: 仮定・厚さ範囲・有効点数。
- analysis/figure6_comparison_metrics.json: 各モデルの比較指標。

既存concordanceは従来モデルのまま。既存の実測曲率、従来予測値、gradientの式は変更しない。散布図の従来予測は、既存同様にgradientとbaselineを各細胞位置へ補間してから掛ける。新モデルは計算済み予測曲線を補間する。重なる移動窓と平滑化により細胞間の点は独立ではなく、rは適合の記述値である。

## 検証

6つの幾何検証（無成長、等しい上下stretch、既知の同心円弧、直線からの屈曲、上下と符号の入れ替え、不適切な入力）とTest69 S4の3区間を使った全RUN処理を実行。出力を作業フォルダへ切り替えた実行により既存データ出力を保護して確認。図の描画も確認済み。

参照:
https://nph.onlinelibrary.wiley.com/doi/10.1111/j.1469-8137.2011.03920.x
https://nph.onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1111%2Fj.1469-8137.2011.03920.x&file=NPH_3920_sm_FigS1-S8-MethodsS1.doc
