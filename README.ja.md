# volta-doctor

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/Target-NVIDIA%20Tesla%20V100%20%28GV100%29-76B900.svg" alt="Target Tesla V100" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/Python-3.9%2B%20Zero--Dep%20Inline%20PTX-2563EB.svg" alt="Python 3.9+ Zero-Dep" /></a>
  <a href="docs/SAFETY.md"><img src="https://img.shields.io/badge/Safety-Zero--Flash%20%7C%20Zero--SBE-059669.svg" alt="Zero-Flash Zero-SBE" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**NVIDIA Tesla V100 (GV100) 向けの包括的なハードウェア診断、Zero-SBE HBM2 シリコン歩留まりクリフプローバー、ゼロフラッシュ対応アンロックスイート、およびリアルタイム温度・ECC ガードです。**

- **外部 Python 依存ゼロ**：純粋な Python 標準ライブラリ（`>=3.9`）+ `ctypes`（`libcuda.so.1`）とインライン SM 7.0 PTX カーネルのみで動作します（`nvcc`、PyTorch、CuPy は不要）。
- **SPI フラッシュ書き込みゼロ**：すべてのアンロックは揮発性かつ可逆であり、再起動するだけで工場出荷時の EEPROM 状態に復元されます。
- **プロプライエタリなファームウェアブロブ不使用**：Soft-vBIOS は各 GPU の BAR0 PROM（`0x300000`）を読み取り専用で取得し、InfoROM/ECC/リタイア済みページテーブルを 100% 保持したうえで全バイトを検証します。

**目次：** [クイックスタート](#クイックスタート) · [ハードウェア診断 (`check`)](#1-10項目のハードウェア診断とアンロック適性検査-check--status) · [HBM2 クリフプローバー (`probe`)](#2-zero-sbe-hbm2-シリコン歩留まりクリフプローバー-probe) · [アンロックスイート](#3-安全ティア別ゼロフラッシュ対応-v100-完全アンロックスイート) · [ウォッチドッグ (`guard`)](#4-リアルタイム温度と-zero-sbe-ecc-ウォッチドッグ-guard--install) · [ドキュメント](#ドキュメント)

---

## クイックスタート

### 1. インストール

```bash
git clone https://github.com/wjsghk7664/volta-doctor.git
cd volta-doctor
sudo pip3 install --no-build-isolation .

# またはインストールせずに直接実行:
PYTHONPATH=src sudo -E python3 -m volta_doctor.cli --help
```

### 2. 推奨ワークフロー（Check → Probe → Apply → Verify → Guard）

```bash
# 1. 読み取り専用の包括的診断（稼働中のワークロード下でも安全に実行可能）
sudo volta-doctor check
sudo volta-doctor check --markdown --redact --out report.md

# 2. 各カードの Zero-SBE HBM2 シリコン歩留まりクリフを探索し、ガードバンド付き設定を書き出す（対象 GPU はアイドル状態必須！）
sudo volta-doctor probe cliff --card 0000:c6:00.0 --duration 90 --guard-band 3 --write-conf

# 3. Tier 1 保守的 Soft-vBIOS のドライランおよび適用（1912 MHz / 純正 VFE。GPU クライアント 0 件の状態で適用）
sudo volta-doctor apply vbios --dry-run
sudo volta-doctor apply vbios --save-cache

# 4. 4 カーネル演算および HBM2 整合性ゲートを検証
sudo volta-doctor probe gate

# 5. systemd 永続化および Zero-SBE 温度・ECC ガードデーモンをインストール
sudo volta-doctor install --sbe-trip 1 --sbe-action restore

# 6. 揮発性の変更をいつでも即座にロールバック
sudo volta-doctor restore all
```

---

## 機能概要

### 1. 10項目のハードウェア診断とアンロック適性検査 (`check` / `status`)

- **GPU・BAR0 識別**：`PMC_BOOT_0 == 0x140000A1` カナリア検証、リアルタイム VID PWM レール電圧、NAFLL `M` 分周比、16-FBPA HBM2 PLL `NDIV`、および 8-PLL 36-bit ハードウェア実測 DRAM 周波数。
- **VBIOS・ドライバー WAR 検出**：BAR0 PROM からネイティブの BIT `'i'` チェンジリストおよびボード SKU を読み出します。
  - NVIDIA RM にハードコードされた 300 W WAR（`88.00.13.00.02` 上の `_nv051723rm`、`G5030201 CL < 22,687,965`）を自動検出します。
- **ECC・シリコン健全性グレーディング（`A / B / C / D`）**：揮発性／累積の SBE・DBE およびリタイア済み／保留中ページを追跡し、安全な開始 NDIV ステップを推奨します。
- **フリート冷却偏り検出**：同一 SKU の他 GPU より `>= +10°C` 高温で動作している GPU をフラグ通知します（TIM の乾燥やウォーターブロックの接触不良を検出）。
- **インターコネクト・エラー監査**：PCIe 世代／レーン幅、`MaxPayload`、`MaxReadReq`、`ExtTag`、`Relaxed Ordering`、BAR1、NVLink 2.0 速度、BDF ごとの `dmesg` PCIe AER、および NVRM `Xid` カウント。
- **シリコンビニング検査**：アクティブ SM 数（例：`80/84`）、ソフトウェアビニング済み TPC と物理欠陥 TPC の区別、FP64 ヒューズ、およびセキュリティヒューズ状態を読み取り専用で監査します。
- **共有向け出力**：ターミナル表形式、`--json`、`--markdown`、および `--redact`（シリアル番号、UUID、フィンガープリント、ホスト名を自動マスキング）。

### 2. Zero-SBE HBM2 シリコン歩留まりクリフプローバー (`probe`)

短時間のシーケンシャルコピーテストでは、実際の LLM 推論で数時間後に破綻するようなギリギリの HBM2 クロックを見逃してしまいます。`volta-doctor probe` は、インライン SM 7.0 PTX を用いて HBM2 のタイミングマージンを直接検証します。

- **マルチパターン全 VRAM スイープ（~80% VRAM）**：SSO `0xAAAAAAAA/0x55555555`、バイト・レーンクロストーク `0x00FF00FF/0xFF00FF00`、およびアドレスハッシュ PRNG / 反転 PRNG。
- **ランダム・バンクコンフリクトハンマー（`mem_bank_hammer`）**：全単射の 1.3 MiB 互いに素なストライドと `ld.global.cv` + `st.global.wt` を用い、全 32 FBPA サブパーティションの `tRC`/`tFAW` に集中的に負荷をかけます。
- **パルス `di/dt` 電圧ドループストレス**：高速な `0% <-> 100%` Tensor Core HMMA バーストと HBM2 リードバックを交互に実行します。
- **Zero-SBE 自動クリフ探索（`probe cliff`）**：
  - 1 Hz で DRAM の SBE/DBE をポーリングしながら `NDIV` を段階的に引き上げ、**最初の `SBE >= 1` を検知した瞬間に即座に中止**して安全なクロックに復元します。
  - **24/7 運用向けガードバンド（`cliff - 3`、リタイア済みページがある場合は `cliff - 4`）**を `/etc/volta-doctor/hbm.conf` に書き出します。
- **4 カーネル・ビット一致演算ゲート（`probe gate`）**：決定論的 FP32 リフレクションチェーン、HMMA、L2/XBAR 2 MiB 帯域幅テスト、および ECC/Xid チェック。

### 3. 安全ティア別ゼロフラッシュ対応 V100 完全アンロックスイート

| ティア | 機能 | コマンド | リスク・要件 |
| :--- | :--- | :--- | :--- |
| **Tier 1 (24/7 安全)** | GPU 別 Soft-vBIOS（`1912 MHz` SM、純正 VFE／温度ディレーティング、純正 PL または `4F` SXM2 で `350 W`。**PCIe は `250 W` 固定**） | `volta-doctor apply vbios --save-cache` | ゼロフラッシュ、`rmmod` 不要、InfoROM/ECC を 100% 保持（`4F.00.09`, `13.00.02`, `7E.00.03`） |
| **Tier 1 (24/7 安全)** | カード別 HBM2 PLL `NDIV`（`65..82`、`877.5..1107.0 MHz`、アイドル時のみ引き上げ） | `volta-doctor apply hbm` | `probe cliff` のガードバンド設定および `guard` デーモンとの併用必須 |
| **Tier 1 (24/7 安全)** | 最大アプリケーションクロック固定および Persistence モード | `volta-doctor apply app-clock` | 安全 |
| **Tier 2 (高電力)** | SXM2 高電力化（`4F` で最大 `351..380 W`。**PCIe は恒久的に `250 W` 上限**） | `volta-doctor apply vbios --pl 380 --allow-high-power --i-understand-risk` | 専用液冷、サーバー VRM／キャリア冷却、および `guard` デーモン必須 |
| **Tier 2 (VFE/クロック)** | ブースト上限拡張（`1912..2500 MHz`）および保守的 VFE 引き上げ（`mild 1.100 V` / `high 1.125 V`） | `volta-doctor apply vbios --clock 2100 --vfe mild --i-understand-risk` | 液冷必須。工場出荷時の電源レール／熱安全不変条件を保持 |
| **Tier 3 (実験的)** | AVFS NAFLL `M` チューニング（`sm 25..27`、`xbar0`/`xbarE`/`video 23..27`）および HBM2 `NDIV 83..84`（最大 `1134 MHz`） | `volta-doctor apply nafll --card <BDF> --domain xbar0=24 --i-understand-risk` | アイドル時専用。`sm M < 27` は `P0 -> P8` 遷移時にハングする恐れあり。24/7 運用には Soft-vBIOS を推奨 |

- **厳格な安全不変条件**：PCIe カードの上限は恒久的に **250 W** に固定されており、VFE 引き上げ時も **`1.125 V`** および純正の **`-1,093.75 uV/°C`** 温度ディレーティングを絶対に超えません。

### 4. リアルタイム温度と Zero-SBE ECC ウォッチドッグ (`guard` / `install`)

- **デュアル温度センサー（`max(temp_gpu_c, temp_hbm_c)`）**：不変の PCI BDF（`-i 0000:xx:00.0`）を指定し、GPU ダイ温度と HBM2 ジャンクション温度の両方を監視します。
- **HBM2 および電力アンロックの両方に対応**：
  - **HBM2 アンロック時（`> 900 MHz`）**：`>= 67°C` でソフトスロットル（`180 W`、`<= 58°C` で自動解除）、`>= 70°C × 3` 回または `>= 75°C` で `877.5 MHz` に強制復元します。
  - **電力アンロック時（`> 300 W` SXM2 / `> 250 W` PCIe）**：`72°C` でソフトスロットル、`76°C` で純正電力制限に強制引き下げします。
- **Zero-SBE デフォルト設定（`--sbe-trip 1`）**：訂正不能な DBE（`Xid 48`）でジョブがクラッシュする前に、HBM2 のマージン逸脱を検知します。
  - `--sbe-action restore`（*デフォルト*）：即座に `877.5 MHz` へ復元し、電力制限を引き下げたうえで `TRIPPED_ECC` をラッチします。
  - `--sbe-action stepdown`：最初の SBE で HBM2 を `-2 NDIV`（`-27 MHz`）引き下げ、2 回目の SBE または任意の DBE 発生時に `877.5 MHz` へ強制復元します。
- **ワンコマンド `systemd` 永続化（`install` / `uninstall`）**：
  - `volta-doctor-vbios.service`（`Before=nvidia-persistenced.service`）、`volta-doctor-hbm.service`、および `volta-doctor-guard.service` をインストールします。

---

## ドキュメント

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**：GV100 BAR0 HBM2 PLL、GPU ごとの procfs Soft-vBIOS、RM `88.00.13.00.02` 300 W WAR、VFE プリセット、NAFLL ドメイン、および HBM2 歩留まり物理。
- **[docs/SAFETY.md](docs/SAFETY.md)**：安全ティア、アクセス禁止 BAR0 ウィンドウ、GPU 交換時のキャッシュ保護、および復旧手順。

---

## ライセンス

MIT License（詳細は [LICENSE](LICENSE) を参照）。ハードウェアの改造およびオーバークロックはすべて自己責任で実施してください。詳細は [docs/SAFETY.md](docs/SAFETY.md) を参照してください。
