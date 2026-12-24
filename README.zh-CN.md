# volta-doctor

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#快速开始"><img src="https://img.shields.io/badge/Target-NVIDIA%20Tesla%20V100%20%28GV100%29-76B900.svg" alt="目标硬件：NVIDIA Tesla V100" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/Python-3.9%2B%20Zero--Dep%20Inline%20PTX-2563EB.svg" alt="Python 3.9+ 零依赖内联 PTX" /></a>
  <a href="docs/SAFETY.md"><img src="https://img.shields.io/badge/Safety-Zero--Flash%20%7C%20Zero--SBE-059669.svg" alt="免刷写 Zero-SBE 安全机制" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="许可证：MIT" /></a>
</p>

**面向 NVIDIA Tesla V100 (GV100) 的全面硬件诊断工具、Zero-SBE HBM2 硅片良率悬崖探测器、免刷写解锁套件及实时温度/ECC 守护程序。**

- **零外部 Python 依赖** — 纯 Python 标准库（`>=3.9`）+ `ctypes`（`libcuda.so.1`）配合内联 SM 7.0 PTX 内核（无需 `nvcc`、PyTorch 或 CuPy）。
- **零 SPI Flash 写入** — 所有解锁均为易失性且可逆；重启即可干净恢复出厂 EEPROM。
- **零专有固件二进制文件** — Soft-vBIOS 以只读方式读取每张 GPU 的 BAR0 PROM（`0x300000`），100% 保留 InfoROM/ECC/退役页表，并逐字节校验。

**快速跳转：** [快速开始](#快速开始) · [硬件诊断 (`check`)](#1-10项硬件与解锁就绪诊断-check--status) · [HBM2 悬崖探测 (`probe`)](#2-zero-sbe-hbm2-硅片良率悬崖探测器-probe) · [解锁套件](#3-完整-v100-安全分级免刷写解锁套件) · [看门狗 (`guard`)](#4-实时温度与-zero-sbe-ecc-看门狗-guard--install) · [文档](#文档)

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/wjsghk7664/volta-doctor.git
cd volta-doctor
sudo pip3 install --no-build-isolation .

# 或无需安装直接运行：
PYTHONPATH=src sudo -E python3 -m volta_doctor.cli --help
```

### 2. 推荐工作流（检查 → 探测 → 应用 → 验证 → 守护）

```bash
# 1. 只读全面诊断（在线负载运行期间也可安全执行）
sudo volta-doctor check
sudo volta-doctor check --markdown --redact --out report.md

# 2. 探测每张卡的 Zero-SBE HBM2 硅片良率悬崖并写入带保护裕量的配置（目标 GPU 必须空闲！）
sudo volta-doctor probe cliff --card 0000:c6:00.0 --duration 90 --guard-band 3 --write-conf

# 3. 演练并应用 Tier 1 保守型 Soft-vBIOS（1912 MHz / 原厂 VFE；需在无 GPU 客户端占用时部署）
sudo volta-doctor apply vbios --dry-run
sudo volta-doctor apply vbios --save-cache

# 4. 验证 4 内核计算与 HBM2 完整性门槛
sudo volta-doctor probe gate

# 5. 安装 systemd 持久化服务 + Zero-SBE 温度/ECC 守护进程
sudo volta-doctor install --sbe-trip 1 --sbe-action restore

# 6. 随时即时回滚易失性修改
sudo volta-doctor restore all
```

---

## 功能概览

### 1. 10项硬件与解锁就绪诊断 (`check` / `status`)

- **GPU 与 BAR0 身份校验**：`PMC_BOOT_0 == 0x140000A1` 金丝雀校验、实时 VID PWM 供电轨电压、NAFLL `M` 分频器、16-FBPA HBM2 PLL `NDIV` 以及 8-PLL 36-bit 硬件计量 DRAM 频率。
- **VBIOS 与驱动 WAR 检测**：从 BAR0 PROM 读取原生 BIT `'i'` 变更列表（changelist）与板卡 SKU。
  - 自动检测 NVIDIA RM 硬编码的 300 W WAR（`_nv051723rm`，`88.00.13.00.02` 上的 `G5030201 CL < 22,687,965`）。
- **ECC 与硅片健康分级（`A / B / C / D`）**：追踪易失性/累计 SBE 与 DBE、已退役/待退役页面，并推荐安全的起始 NDIV 档位。
- **集群散热偏差检测**：标记比同 SKU 其他 GPU 温度高 `>= +10°C` 的卡（及时发现硅脂干裂或水冷头接触不良）。
- **互联与错误审计**：PCIe 代数/通道数、`MaxPayload`、`MaxReadReq`、`ExtTag`、`Relaxed Ordering`、BAR1、NVLink 2.0 速率、按 BDF 分类的 `dmesg` PCIe AER 以及 NVRM `Xid` 计数。
- **硅片体质（Binning）检查器**：只读熔丝（fuse）审计，显示活跃 SM 数量（如 `80/84`）、软件屏蔽与物理缺陷 TPC、FP64 熔丝及安全熔丝状态。
- **可分享输出格式**：终端表格、`--json`、`--markdown` 以及 `--redact`（自动脱敏序列号、UUID、指纹与主机名）。

### 2. Zero-SBE HBM2 硅片良率悬崖探测器 (`probe`)

短暂的顺序拷贝测试无法暴露处于临界边缘的 HBM2 频率，这些频率往往会在真实 LLM 推理数小时后才出错。`volta-doctor probe` 通过内联 SM 7.0 PTX 直接冲击 HBM2 时序裕量：

- **多模式全显存扫描（~80% VRAM）**：同步开关输出（SSO）`0xAAAAAAAA/0x55555555`、字节通道串扰 `0x00FF00FF/0xFF00FF00`，以及地址哈希 PRNG / 反相 PRNG。
- **随机 Bank 冲突锤击（`mem_bank_hammer`）**：使用双射 1.3 MiB 互质步长配合 `ld.global.cv` + `st.global.wt`，在全部 32 个 FBPA 子分区上剧烈冲击 `tRC`/`tFAW` 时序。
- **脉冲式 `di/dt` 电压跌落压力测试**：将快速 `0% <-> 100%` Tensor Core HMMA 突发负载与 HBM2 回读交替执行。
- **Zero-SBE 自动悬崖探测（`probe cliff`）**：
  - 逐步抬高 `NDIV` 同时以 1 Hz 轮询 DRAM SBE/DBE，**一旦出现首次 `SBE >= 1` 立即中止**并恢复安全频率。
  - 将 **24/7 保护裕量配置（`cliff - 3`，存在退役页时为 `cliff - 4`）**写入 `/etc/volta-doctor/hbm.conf`。
- **4 内核逐比特精确计算门槛（`probe gate`）**：确定性 FP32 反射链、HMMA、L2/XBAR 2 MiB 带宽测试，以及 ECC/Xid 检查。

### 3. 完整 V100 安全分级免刷写解锁套件

| 安全等级 | 功能 | 命令 | 风险与要求 |
| :--- | :--- | :--- | :--- |
| **Tier 1（24/7 安全）** | 单卡 Soft-vBIOS（`1912 MHz` SM、原厂 VFE/温控降频、原厂功耗墙或 `4F` SXM2 上 `350 W`；**PCIe 锁定 `250 W`**） | `volta-doctor apply vbios --save-cache` | 免刷写、免 `rmmod`、100% 保留 InfoROM/ECC（`4F.00.09`、`13.00.02`、`7E.00.03`） |
| **Tier 1（24/7 安全）** | 单卡 HBM2 PLL `NDIV`（`65..82`，`877.5..1107.0 MHz`，仅空闲时向上步进） | `volta-doctor apply hbm` | 需配合 `probe cliff` 保护裕量与 `guard` 守护进程使用 |
| **Tier 1（24/7 安全）** | 最大应用频率锁定与持久模式（Persistence Mode） | `volta-doctor apply app-clock` | 安全 |
| **Tier 2（高功耗）** | SXM2 高功耗模式（`4F` 最高 `351..380 W`；**PCIe 永久封顶 `250 W`**） | `volta-doctor apply vbios --pl 380 --allow-high-power --i-understand-risk` | 需专用液冷、服务器 VRM/载板散热，且必须运行 `guard` 守护进程 |
| **Tier 2（VFE/频率）** | 加速频率上限（`1912..2500 MHz`）与保守 VFE 抬升（`mild 1.100 V` / `high 1.125 V`） | `volta-doctor apply vbios --clock 2100 --vfe mild --i-understand-risk` | 必须配备液冷；保留出厂供电轨/热安全不变量 |
| **Tier 3（实验性）** | AVFS NAFLL `M` 调优（`sm 25..27`、`xbar0`/`xbarE`/`video 23..27`）与 HBM2 `NDIV 83..84`（最高 `1134 MHz`） | `volta-doctor apply nafll --card <BDF> --domain xbar0=24 --i-understand-risk` | 仅限空闲调整；`sm M < 27` 在 `P0 -> P8` 切换时可能挂死；24/7 运行优先使用 Soft-vBIOS |

- **硬性安全不变量**：PCIe 显卡永久封顶 **250 W**；VFE 抬升绝不超过 **`1.125 V`** 或原厂 **`-1,093.75 uV/°C`** 温度降额斜率。

### 4. 实时温度与 Zero-SBE ECC 看门狗 (`guard` / `install`)

- **双温度传感器监控（`max(temp_gpu_c, temp_hbm_c)`）**：通过不可变 PCI BDF（`-i 0000:xx:00.0`）同时监控 GPU 核心与 HBM2 结温。
- **全面覆盖 HBM2 与功耗解锁**：
  - **已解锁 HBM2（`> 900 MHz`）**：`>= 67°C` 触发软限流（`180 W`，降至 `<= 58°C` 自动解除）；连续 3 次 `>= 70°C`（`>= 70°C × 3`）或 `>= 75°C` 强制回退至 `877.5 MHz`。
  - **已解锁功耗（`> 300 W` SXM2 / `> 250 W` PCIe）**：`72°C` 触发软限流，`76°C` 强制削减回原厂功耗上限。
- **默认 Zero-SBE 策略（`--sbe-trip 1`）**：在不可纠正 DBE（`Xid 48`）导致作业崩溃前，第一时间捕获 HBM2 裕量越界。
  - `--sbe-action restore`（*默认*）：立即恢复 `877.5 MHz` + 降低功耗上限，并锁定 `TRIPPED_ECC` 状态。
  - `--sbe-action stepdown`：首次出现 SBE 时将 HBM2 下调 `-2 NDIV`（`-27 MHz`），第二次出现 SBE 或任意 DBE 时强制恢复 `877.5 MHz`。
- **一键 `systemd` 持久化部署（`install` / `uninstall`）**：
  - 安装 `volta-doctor-vbios.service`（`Before=nvidia-persistenced.service`）、`volta-doctor-hbm.service` 和 `volta-doctor-guard.service`。

---

## 文档

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — GV100 BAR0 HBM2 PLL、单卡 procfs Soft-vBIOS、RM `88.00.13.00.02` 300 W WAR、VFE 预设、NAFLL 时钟域以及 HBM2 良率物理特性。
- **[docs/SAFETY.md](docs/SAFETY.md)** — 安全等级划分、禁止访问的 BAR0 窗口、换卡缓存保护机制以及故障恢复流程。

---

## 许可证

采用 MIT 许可证 — 详见 [LICENSE](LICENSE)。硬件修改与超频操作风险自负；详见 [docs/SAFETY.md](docs/SAFETY.md)。
