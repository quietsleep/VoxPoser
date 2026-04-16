# VoxPoser 開発者ガイド

VoxPoser は、大規模言語モデル (LLM) と視覚言語モデル (VLM) を利用して、ロボットマニピュレーションタスクの軌道をゼロショットで合成する手法です。自然言語の指示から 3D ボクセル空間上の「バリューマップ」を生成し、それを基に経路計画と制御を行います。

本リポジトリは [RLBench](https://sites.google.com/view/rlbench) シミュレーション環境上でのデモ実装を提供します。

---

## 目次

1. [アーキテクチャ概要](#アーキテクチャ概要)
2. [ディレクトリ構成](#ディレクトリ構成)
3. [処理パイプライン](#処理パイプライン)
4. [コアモジュール詳細](#コアモジュール詳細)
5. [ボクセルマップの種類](#ボクセルマップの種類)
6. [LMP の階層構造とプロンプト設計](#lmp-の階層構造とプロンプト設計)
7. [設定ファイル](#設定ファイル)
8. [環境への拡張・実ロボットへの適用](#環境への拡張実ロボットへの適用)
9. [セットアップと実行方法](#セットアップと実行方法)
10. [主要な依存関係](#主要な依存関係)

---

## アーキテクチャ概要

VoxPoser の全体アーキテクチャは以下の通りです:

```
自然言語指示
    │
    ▼
┌──────────────┐
│  Planner LMP │  高レベルの指示をサブタスク列に分解
└──────┬───────┘
       │ composer("grasp the block"), composer("move to ..."), ...
       ▼
┌──────────────┐
│ Composer LMP │  サブタスクをボクセルマップ生成コードに変換
└──────┬───────┘
       │ parse_query_obj, get_affordance_map, get_avoidance_map, ...
       ▼
┌──────────────────────────────────┐
│  低レベル LMP 群 (Value Map 生成) │
│  - parse_query_obj               │
│  - get_affordance_map            │
│  - get_avoidance_map             │
│  - get_velocity_map              │
│  - get_rotation_map              │
│  - get_gripper_map               │
└──────────────┬───────────────────┘
               │ 3D ボクセルマップ (numpy 配列)
               ▼
┌──────────────────┐
│  LMP_interface   │  ボクセル空間 API + execute() の呼び出し
│  (interfaces.py) │
└──────┬───────────┘
       │
       ├──▶ PathPlanner (planners.py)  … 貪欲法による経路最適化
       │
       └──▶ Controller (controllers.py) … ウェイポイント追従 / MPC 制御
              │
              └──▶ PushingDynamicsModel (dynamics_models.py) … 押し操作のダイナミクス
```

### 設計思想

- **ゼロショット**: 学習データやファインチューニングは一切不要。LLM のコード生成能力を活用して指示を実行可能なプログラムに変換します。
- **合成可能 (Composable)**: 複数のボクセルマップ (目標・障害物・速度・回転・グリッパー) を独立に生成し、組み合わせることで複雑な動作を表現します。
- **閉ループ制御**: `execute()` 内で繰り返し最新の観測からボクセルマップを再評価し、経路を再計画します。

---

## ディレクトリ構成

```
VoxPoser/
├── README.md                  # プロジェクト概要
├── requirements.txt           # Python 依存パッケージ
├── voxposer.pdf               # 論文 PDF
├── media/                     # デモ用メディア
└── src/
    ├── playground.ipynb        # デモノートブック (エントリポイント)
    ├── LMP.py                  # Language Model Program の実装
    ├── interfaces.py           # LMP とプランナー・コントローラーの橋渡し
    ├── planners.py             # 貪欲経路プランナー
    ├── controllers.py          # ウェイポイントコントローラー + MPC
    ├── dynamics_models.py      # ヒューリスティクスベースの押し操作ダイナミクス
    ├── utils.py                # ユーティリティ関数・ラッパークラス
    ├── LLM_cache.py            # LLM API 応答のディスクキャッシュ
    ├── visualizers.py          # Plotly による 3D 可視化
    ├── arguments.py            # YAML 設定ファイルの読み込み
    ├── configs/
    │   └── rlbench_config.yaml # 全モジュールの設定
    ├── envs/
    │   ├── rlbench_env.py      # RLBench 環境ラッパー
    │   └── task_object_names.json  # タスクごとのオブジェクト名マッピング
    └── prompts/
        └── rlbench/            # 各 LMP 用のプロンプトテンプレート
            ├── planner_prompt.txt
            ├── composer_prompt.txt
            ├── parse_query_obj_prompt.txt
            ├── get_affordance_map_prompt.txt
            ├── get_avoidance_map_prompt.txt
            ├── get_velocity_map_prompt.txt
            ├── get_rotation_map_prompt.txt
            └── get_gripper_map_prompt.txt
```

---

## 処理パイプライン

### 1. 初期化 (`playground.ipynb`)

```python
config = get_config('rlbench')
visualizer = ValueMapVisualizer(config['visualizer'])
env = VoxPoserRLBench(visualizer=visualizer)
lmps, lmp_env = setup_LMP(env, config, debug=False)
voxposer_ui = lmps['plan_ui']
```

`setup_LMP()` (`interfaces.py:401-447`) が全体の初期化を担当します:
1. `LMP_interface` を作成し、環境・プランナー・コントローラーを接続
2. LMP が使える API (固定変数 + 動的変数) を組み立て
3. 低レベル LMP 群、Composer LMP、Planner LMP を階層的に構築

### 2. タスク実行の流れ

```
voxposer_ui("put the rubbish in the bin")
```

以下の順序で処理が進みます:

1. **Planner LMP** が指示をサブタスク列に分解 (例: `composer("grasp the rubbish")` → `composer("move to top of bin")` → `composer("open gripper")`)
2. **Composer LMP** が各サブタスクに対してボクセルマップ生成コードを出力 (例: `get_affordance_map(...)`, `get_avoidance_map(...)`, `execute(...)`)
3. **低レベル LMP** が各マップ生成関数を実行し、3D numpy 配列を返す
4. **`execute()`** がマップを受け取り、プランナーで経路を最適化し、コントローラーで各ウェイポイントを実行

### 3. コード生成と実行のメカニズム

LLM が生成するのは **Python コード** であり、`exec_safe()` (`LMP.py:171-189`) で安全に実行されます。セキュリティのため `import` 文と `__` (ダンダー) が禁止されています。

```python
# LMP.py:172-174 - 安全性チェック
banned_phrases = ['import', '__']
for phrase in banned_phrases:
    assert phrase not in code_str
```

---

## コアモジュール詳細

### LMP (`LMP.py`)

Language Model Program の中核クラスです。

| メソッド | 役割 |
|---------|------|
| `build_prompt(query)` | ベースプロンプト + コンテキスト + クエリを結合してプロンプトを構築 |
| `_cached_api_call(**kwargs)` | OpenAI API 呼び出し (キャッシュ付き)。Chat API と Completion API を自動判別 |
| `__call__(query)` | プロンプト構築 → API 呼び出し → コード実行の一連の処理を実行 |

**重要な設計**: 低レベル LMP (`composer`, `planner` 以外) は、生成されたコードを `def ret_val(): ...` でラップして **関数として返します** (`LMP.py:132-133`)。これにより遅延評価が可能になり、`execute()` 時に最新の観測情報を使ってボクセルマップを再生成できます。

```python
# LMP.py:132-133 - 関数としてラップ (遅延評価のため)
if not self._name in ['composer', 'planner']:
    to_exec = 'def ret_val():\n' + to_exec.replace('ret_val = ', 'return ')
```

### LMP_interface (`interfaces.py`)

LMP から呼び出される API を提供するインターフェースクラスです。

#### LLM に公開される主要 API

| メソッド | 説明 |
|---------|------|
| `detect(obj_name)` | オブジェクト名から3D観測 (位置、AABB、点群、法線) を取得 |
| `execute(movable, affordance_map, ...)` | ボクセルマップ群を使って経路計画・制御を実行 |
| `get_ee_pos()` | エンドエフェクタのボクセル座標を取得 |
| `cm2index(cm, direction)` | cm をボクセルインデックスに変換 |
| `index2cm(index, direction)` | ボクセルインデックスを cm に変換 |
| `set_voxel_by_radius(map, xyz, radius, value)` | 指定半径内のボクセル値を設定 |
| `get_empty_*_map()` | 各種空のボクセルマップを取得 |
| `pointat2quat(vector)` | 指差し方向ベクトルからクォータニオンを計算 |
| `reset_to_default_pose()` | ロボットをデフォルト姿勢にリセット |

#### ボクセル座標系

- ワールド座標 (メートル) とボクセル座標 (整数インデックス) の間を変換
- マップサイズはデフォルト `100x100x100` (設定で変更可能)
- 座標軸: x=前後, y=左右, z=上下

```python
# interfaces.py:289-295 - ワールド → ボクセル変換
def _world_to_voxel(self, world_xyz):
    voxel_xyz = pc2voxel(world_xyz, bounds_min, bounds_max, map_size)
    return voxel_xyz
```

#### `execute()` の詳細フロー (`interfaces.py:78-207`)

```
1. ボクセルマップを遅延評価 (最新の観測を使用)
2. 回避マップにシーン衝突情報を統合 (_preprocess_avoidance_map)
3. PathPlanner で経路を最適化
4. 経路を軌道に変換 (_path2traj): 回転・速度・グリッパー情報を付加
5. Controller で各ウェイポイントを実行
6. 到達判定で早期終了 or 再計画 (max_plan_iter まで)
7. 最終位置への補正移動 (エンドエフェクタ直接操作時)
```

### PathPlanner (`planners.py`)

貪欲法ベースの経路プランナーです。

**計画アルゴリズム**:
1. 目標マップに距離変換を適用し、目標への距離に基づくコストを計算
2. 障害物マップにガウシアンフィルタを適用してスムージング
3. 両マップを重み付き合成してコストマップを生成
4. 現在位置の近傍ボクセルから最小コストのものを繰り返し選択 (貪欲探索)
5. 訪問済みボクセルのコストを増加させてバックトラックを防止

**後処理** (`_postprocess_path`):
1. Savitzky-Golay フィルタによるスムージング
2. 曲率が閾値を超える箇所での早期打ち切り
3. ウェイポイント間隔の調整 (目標間隔にスキップ)
4. 最終ウェイポイントを目標ボクセルに強制

### Controller (`controllers.py`)

2つの制御モードを持ちます:

1. **エンドエフェクタ直接制御** (object_centric=False):
   ウェイポイントの目標姿勢 (位置+回転+グリッパー) を環境に直接適用

2. **オブジェクト中心制御** (object_centric=True):
   Model Predictive Control (MPC) によるランダムシューティング法で、オブジェクトを目標位置に移動させる制御入力を最適化

**MPC の仕組み** (`random_shooting_MPC`):
```
for each horizon step:
    1. オブジェクト点群上からランダムに接触点をサンプリング
    2. 接触点から目標方向への押し方向を計算
    3. 押し距離をランダムサンプリング [-0.02, 0.09] m
    4. ダイナミクスモデルで次状態を予測
コスト (目標位置との距離) が最小の制御列を選択
```

### PushingDynamicsModel (`dynamics_models.py`)

ヒューリスティクスベースの簡易ダイナミクスモデルです:
- オブジェクト点群をグリッパーの押し方向に平行移動
- 外向きの押し (オブジェクト中心から離れる方向) は無効化
- バッチ処理に対応 (MPC の多数のサンプルを効率的に処理)

---

## ボクセルマップの種類

VoxPoser の核心は、LLM が生成する 5種類の 3D ボクセルマップです:

| マップ | 形状 | 値の意味 | デフォルト値 |
|--------|------|----------|-------------|
| **Affordance Map** | `(N, N, N)` | 目標位置 (1=目標, 0=それ以外) | 全て 0 |
| **Avoidance Map** | `(N, N, N)` | 回避領域 (1=障害物, 0=安全) | 全て 0 |
| **Velocity Map** | `(N, N, N)` | 速度倍率 (0.0~1.0) | 全て 1.0 |
| **Rotation Map** | `(N, N, N, 4)` | クォータニオン (wxyz) | 現在のEE回転 |
| **Gripper Map** | `(N, N, N)` | グリッパー状態 (1=開, 0=閉) | 最後のグリッパー状態 |

`N` はマップサイズ (デフォルト 100)。

全てのマップは `VoxelIndexingWrapper` (`utils.py:234-362`) でラップされ、LLM が生成するコードの非整数インデックスや負のインデックスを安全に処理します。

---

## LMP の階層構造とプロンプト設計

### 階層構造

```
plan_ui (Planner LMP)
  └── composer (Composer LMP)
        ├── parse_query_obj     ... オブジェクト名 → 観測情報
        ├── get_affordance_map  ... 目標マップ生成
        ├── get_avoidance_map   ... 回避マップ生成
        ├── get_velocity_map    ... 速度マップ生成
        ├── get_rotation_map    ... 回転マップ生成
        └── get_gripper_map     ... グリッパーマップ生成
```

### プロンプトの構成

各 LMP のプロンプト (`src/prompts/rlbench/`) は以下の構造を持ちます:

1. **インポート文**: LMP が使える関数・モジュールを宣言
2. **コンテキスト**: 現在のシーンのオブジェクトリスト (`objects = [...]`)
3. **Few-shot 例**: 自然言語クエリと対応する Python コードのペア
4. **クエリ**: 実行時に追加される実際の指示

例 (Planner プロンプトより):
```python
objects = ['blue block', 'yellow block', 'mug']
# Query: place the blue block on the yellow block, and avoid the mug.
composer("grasp the blue block while keeping at least 15cm away from the mug")
composer("back to default pose")
composer("move to 5cm on top of the yellow block while keeping at least 15cm away from the mug")
composer("open gripper")
# done
```

### LLM API の使い分け

`LMP._cached_api_call()` (`LMP.py:50-91`) は、モデル名に応じて Chat API と Completion API を自動で切り替えます:
- `gpt-3.5-turbo`, `gpt-4` → Chat API (system/user/assistant メッセージ形式)
- `gpt-3.5-turbo-instruct` → Completion API (プロンプト形式)

### LLM キャッシュ (`LLM_cache.py`)

`DiskCache` クラスが API 応答をディスクにキャッシュし、同一クエリの再実行時のコストと時間を削減します:
- キーは API 呼び出しパラメータ全体の JSON 文字列
- SHA-1 ハッシュをファイル名に使用
- pickle 形式で `cache/` ディレクトリに保存
- `load_cache` 設定 (デフォルト True) で起動時に既存キャッシュを読み込み

---

## 設定ファイル

`src/configs/rlbench_config.yaml` に全モジュールの設定が集約されています。

### プランナー設定 (`planner`)

| パラメータ | デフォルト値 | 説明 |
|-----------|------------|------|
| `max_steps` | 300 | 貪欲探索の最大ステップ数 |
| `target_map_weight` | 2 | 目標マップの重み |
| `obstacle_map_weight` | 1 | 障害物マップの重み |
| `obstacle_map_gaussian_sigma` | 10 | 障害物マップのガウシアンシグマ |
| `stop_threshold` | 0.001 | 停止判定閾値 |
| `savgol_window_size` | 20 | Savitzky-Golay フィルタ窓サイズ |
| `max_curvature` | 3 | 打ち切り曲率閾値 |
| `target_spacing` | 1 | ウェイポイント間隔 (マップサイズの%) |

### コントローラー設定 (`controller`)

| パラメータ | デフォルト値 | 説明 |
|-----------|------------|------|
| `horizon_length` | 1 | MPC のホライゾン長 |
| `num_samples` | 10000 | MPC のサンプル数 |

### LMP 設定 (`lmp_config`)

| パラメータ | 説明 |
|-----------|------|
| `map_size` | ボクセルマップの解像度 (デフォルト 100) |
| `max_plan_iter` | 再計画の最大反復回数 |
| `num_waypoints_per_plan` | 計画あたりの最大ウェイポイント数 |
| `visualize` | 可視化の有無 |

各 LMP には `model`, `temperature`, `max_tokens`, `prompt_fname`, `load_cache` 等の個別設定があります。

---

## 環境への拡張・実ロボットへの適用

### 新しい RLBench タスクの追加

1. `src/envs/task_object_names.json` にタスク名と対応するオブジェクト名マッピングを追加:
   ```json
   "task_name": [
     ["exposed_name_for_llm", "internal_scene_object_name"],
     ...
   ]
   ```
2. `playground.ipynb` の `env.load_task()` にタスクを指定

### 実ロボットへの適用

`rlbench_env.py` の `VoxPoserRLBench` クラスと同じインターフェースを持つ環境クラスを新たに実装します。必要な API:

| メソッド | 説明 |
|---------|------|
| `workspace_bounds_min/max` | ワークスペース境界 (numpy 配列) |
| `get_ee_pos()` | エンドエフェクタ位置 [x, y, z] |
| `get_ee_quat()` | エンドエフェクタ回転 [w, x, y, z] |
| `get_3d_obs_by_name(name)` | オブジェクトの点群と法線 |
| `get_scene_3d_obs()` | シーン全体の点群と色 |
| `apply_action(action)` | アクション適用 [x,y,z, qw,qx,qy,qz, gripper] |
| `move_to_pose(pose)` | 指定姿勢への移動 |
| `open_gripper()` / `close_gripper()` | グリッパー操作 |
| `reset_to_default_pose()` | デフォルト姿勢へのリセット |
| `get_last_gripper_action()` | 最後のグリッパー状態 |

論文で使用された知覚パイプライン: OWL-ViT (物体検出) → SAM (セグメンテーション) → XMEM (トラッキング)。現在は SAM 2 で統合的に実装可能です。

---

## セットアップと実行方法

### 環境構築

```bash
# Conda 環境作成
conda create -n voxposer-env python=3.9
conda activate voxposer-env

# PyRep と RLBench をインストール (公式手順に従う)
# https://github.com/stepjam/RLBench#install

# その他の依存パッケージ
pip install -r requirements.txt
```

### 実行

1. `src/playground.ipynb` を開く
2. 最初のセルで OpenAI API キーを設定
3. セルを順に実行

**ヘッドレス環境**: ディスプレイがない場合は [RLBench のヘッドレスモード手順](https://github.com/stepjam/RLBench#running-headless) を参照してください。

---

## 主要な依存関係

| パッケージ | 用途 |
|-----------|------|
| `openai` | GPT-4 / GPT-3.5 API 呼び出し |
| `numpy` | ボクセルマップ・数値計算全般 |
| `scipy` | 距離変換、ガウシアンフィルタ、Savitzky-Golay フィルタ |
| `transforms3d` | クォータニオン・オイラー角変換 |
| `open3d` | 点群処理 (法線推定、ボクセルダウンサンプリング) |
| `plotly` | 3D 可視化 (バリューマップ、軌道) |
| `pyrep` | CoppeliaSim バインディング (RLBench の基盤) |
| `rlbench` | ロボットマニピュレーションベンチマーク環境 |
| `pygments` | 生成コードのシンタックスハイライト |
| `jupyter` | デモノートブック実行 |
