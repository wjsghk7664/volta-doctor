# volta-doctor

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/Target-NVIDIA%20Tesla%20V100%20%28GV100%29-76B900.svg" alt="Target Tesla V100" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/Python-3.9%2B%20무의존성%20인라인%20PTX-2563EB.svg" alt="Python 3.9+ Zero-Dep" /></a>
  <a href="docs/SAFETY.md"><img src="https://img.shields.io/badge/Safety-무플래싱%20%7C%20Zero--SBE-059669.svg" alt="Zero-Flash Zero-SBE" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**NVIDIA Tesla V100 (GV100) 전용 종합 하드웨어 진단, Zero-SBE HBM2 실리콘 수율 한계 탐색기, 무플래싱 Soft-vBIOS/HBM2 언락 도구, 실시간 온도·ECC 보호 워치독입니다.**

- **외부 Python 의존성 0개** — 순수 Python 표준 라이브러리(`>=3.9`) + `ctypes`(`libcuda.so.1`) 및 인라인 SM 7.0 PTX 커널(`nvcc`, PyTorch, CuPy 불필요).
- **SPI 플래시 쓰기 0회** — 모든 언락은 휘발성·가역적이며, 재부팅만으로 순정 EEPROM 상태로 복귀합니다.
- **독점 펌웨어 블롭 0개** — Soft-vBIOS는 각 GPU 자체 BAR0 PROM(`0x300000`)을 읽기 전용으로 추출해 InfoROM/ECC/퇴역 페이지 테이블을 100% 보존하고 바이트 검증 후 패치합니다.

**빠른 이동:** [빠른 시작](#빠른-시작) · [10종 하드웨어 진단 (`check`)](#1-10종-하드웨어-및-언락-준비-진단-check--status) · [HBM2 한계 탐색 (`probe`)](#2-zero-sbe-hbm2-실리콘-수율-한계-탐색기-probe) · [언락 스위트](#3-안전-등급별-v100-무플래싱-언락-스위트) · [실시간 가드 (`guard`)](#4-실시간-온도--zero-sbe-ecc-워치독-guard--install) · [문서](#상세-문서)

---

## 빠른 시작

### 1. 설치

```bash
git clone https://github.com/wjsghk7664/volta-doctor.git
cd volta-doctor
sudo pip3 install --no-build-isolation .

# 또는 설치 없이 직접 실행:
PYTHONPATH=src sudo -E python3 -m volta_doctor.cli --help
```

### 2. 권장 실행 흐름 (진단 → 한계 탐색 → 적용 → 검증 → 가드 상주)

```bash
# 1. 읽기 전용 종합 하드웨어 진단 (실서비스 중에도 안전)
sudo volta-doctor check
sudo volta-doctor check --markdown --redact --out report.md

# 2. 카드별 Zero-SBE HBM2 수율 한계 탐색 및 안전 마진 설정 저장 (대상 GPU 유휴 상태 필수!)
sudo volta-doctor probe cliff --card 0000:c6:00.0 --duration 90 --guard-band 3 --write-conf

# 3. Tier 1 보수적 Soft-vBIOS 드라이런 및 적용 (1912 MHz / 순정 VFE; GPU 클라이언트 0개일 때 적용)
sudo volta-doctor apply vbios --dry-run
sudo volta-doctor apply vbios --save-cache

# 4. 4-커널 연산 및 HBM2 무결성 게이트 검증
sudo volta-doctor probe gate

# 5. systemd 부팅 자동화 및 Zero-SBE 온도·ECC 가드 데몬 설치
sudo volta-doctor install --sbe-trip 1 --sbe-action restore

# 6. 언제든 즉시 순정 상태로 롤백
sudo volta-doctor restore all
```

---

## 주요 기능 개요

### 1. 10종 하드웨어 및 언락 준비 진단 (`check` / `status`)

- **GPU · BAR0 식별**: `PMC_BOOT_0 == 0x140000A1` 확인, 실시간 VID PWM 전압, NAFLL `M`-분주비, 16-FBPA HBM2 PLL `NDIV`, 8-PLL 36비트 하드웨어 계측 DRAM 주파수.
- **VBIOS · 드라이버 WAR 감지**: BAR0 PROM에서 BIT `'i'` 빌드 번호 및 보드 SKU를 직접 조회합니다.
  - NVIDIA RM의 300 W 하드코딩 WAR(`_nv051723rm`, `88.00.13.00.02`의 `G5030201 CL < 22,687,965`)을 자동 감지합니다.
- **ECC · 실리콘 건강 등급 (`A / B / C / D`)**: 휘발성/누적 SBE·DBE, 퇴역/보류 페이지를 추적하고 안전한 시작 NDIV 단계를 권장.
- **플릿 쿨링 편차 감지**: 동일 SKU 동료 GPU보다 `>= +10°C` 높은 카드를 경고(써멀 경화·워터블록 밀착 불량 조기 발견).
- **인터커넥트 · 에러 감사**: PCIe Gen/Width, `MaxPayload`, `MaxReadReq`, `ExtTag`, `Relaxed Ordering`, BAR1, NVLink 2.0 속도, BDF별 `dmesg` PCIe AER 및 NVRM `Xid` 집계.
- **실리콘 비닝 검사**: 활성 SM 수(예: `80/84`), 소프트웨어 비닝 vs 물리 결함 TPC, FP64 퓨즈, 보안 퓨즈 상태 읽기 전용 조회.
- **공유용 출력**: 터미널 표, `--json`, `--markdown`, `--redact`(시리얼·UUID·지문·호스트명 자동 마스킹).

### 2. Zero-SBE HBM2 실리콘 수율 한계 탐색기 (`probe`)

단순 순차 복사 벤치마크는 실제 LLM 추론 몇 시간 뒤에 터지는 아슬아슬한 HBM2 클럭을 걸러내지 못합니다. `volta-doctor probe`는 순수 인라인 SM 7.0 PTX로 HBM2 타이밍 마진을 직접 검증합니다.

- **다중 패턴 전체 VRAM 스윕 (~80% VRAM)**: SSO 최악 패턴(`0xAAAAAAAA/0x55555555`), 바이트-레인 크로스토크(`0x00FF00FF/0xFF00FF00`), 주소 해시 PRNG / 반전 PRNG.
- **랜덤 뱅크 충돌 해머 (`mem_bank_hammer`)**: 1.3 MiB 서로소 스트라이드와 `ld.global.cv` + `st.global.wt`로 32개 FBPA 서브파티션 전체의 `tRC`/`tFAW`를 집중 타격.
- **펄스 `di/dt` 전압 강하 스트레스**: `0% <-> 100%` 텐서 코어 HMMA 버스트와 HBM2 리드백을 교차 실행해 기판/인터포저 전압 강하를 유도.
- **Zero-SBE 자동 한계 탐색 (`probe cliff`)**:
  - 유휴 GPU에서 1 Hz로 DRAM SBE/DBE를 감시하며 `NDIV`를 상승, **첫 `SBE >= 1` 즉시 중단** 후 안전 클럭을 복구합니다.
  - **24/7 가드밴드(`cliff - 3`, 퇴역 페이지 존재 시 `cliff - 4`)**를 `/etc/volta-doctor/hbm.conf`에 저장합니다.
- **4-커널 비트 일치 연산 게이트 (`probe gate`)**: 결정적 FP32 반사 체인, HMMA, L2/XBAR 2 MiB 대역폭, ECC/Xid 점검.

### 3. 안전 등급별 V100 무플래싱 언락 스위트

| 등급 | 기능 | 명령어 | 위험도 및 요구 사항 |
| :--- | :--- | :--- | :--- |
| **Tier 1 (24/7 안전)** | 카드별 Soft-vBIOS (`1912 MHz` SM, 순정 VFE·열 디레이팅, 순정 PL 또는 `4F` SXM2 `350 W`; **PCIe `250 W` 고정**) | `volta-doctor apply vbios --save-cache` | 무플래싱, 무`rmmod`, InfoROM/ECC 100% 보존 (`4F.00.09`, `13.00.02`, `7E.00.03`) |
| **Tier 1 (24/7 안전)** | 카드별 HBM2 PLL `NDIV` 언락 (`65..82`, `877.5..1107.0 MHz`, 유휴 시만 상향) | `volta-doctor apply hbm` | `probe cliff` 가드밴드 및 `guard` 데몬 병행 필수 |
| **Tier 1 (24/7 안전)** | 최대 애플리케이션 클럭 고정 & Persistence 모드 | `volta-doctor apply app-clock` | 안전 |
| **Tier 2 (고전력)** | SXM2 고전력 언락 (`4F` 최대 `351..380 W`; **PCIe 영구 `250 W` 상한**) | `volta-doctor apply vbios --pl 380 --allow-high-power --i-understand-risk` | 전용 수랭, 서버급 VRM/캐리어 냉각 및 `guard` 데몬 필수 |
| **Tier 2 (VFE/클럭)** | 부스트 상한 확장 (`1912..2500 MHz`) & 보수적 VFE 상향 (`mild 1.100 V` / `high 1.125 V`) | `volta-doctor apply vbios --clock 2100 --vfe mild --i-understand-risk` | 수랭 필수; 순정 전압 상한 및 열 디레이팅 불변식 유지 |
| **Tier 3 (실험적)** | AVFS NAFLL `M` 튜닝 (`sm 25..27`, `xbar0`/`xbarE`/`video 23..27`) 및 HBM2 `NDIV 83..84` (최대 `1134 MHz`) | `volta-doctor apply nafll --card <BDF> --domain xbar0=24 --i-understand-risk` | 유휴 전용; `sm M < 27`은 `P0 -> P8` 전환 시 행 위험; 24/7은 Soft-vBIOS 권장 |

- **고정 안전 불변식**: PCIe 카드는 **250 W** 상한이 영구 고정되며, VFE 상향 시에도 **`1.125 V`** 및 순정 **`-1,093.75 uV/°C`** 열 디레이팅을 절대 초과하지 않습니다.

### 4. 실시간 온도 · Zero-SBE ECC 워치독 (`guard` / `install`)

- **이중 온도 감시 (`max(temp_gpu_c, temp_hbm_c)`)**: GPU 다이와 HBM2 접합 온도를 모두 감시하며 불변 PCI BDF(`-i 0000:xx:00.0`) 기준으로 제어.
- **HBM2 및 전력 언락 통합 보호**:
  - **HBM2 언락 (`> 900 MHz`)**: `>= 67°C` 소프트 스로틀(`180 W`, `<= 58°C` 자동 해제), `>= 70°C × 3회` 또는 `>= 75°C` 시 `877.5 MHz` 즉시 복구.
  - **전력 언락 (`> 300 W` SXM2 / `> 250 W` PCIe)**: `72°C` 소프트 스로틀, `76°C` 순정 전력 제한 강제 복구.
- **Zero-SBE 기본 정책 (`--sbe-trip 1`)**: 복구 불가 DBE(`Xid 48`)로 작업이 죽기 전에 HBM2 마진 이탈을 선제 차단.
  - `--sbe-action restore` *(기본)*: 즉시 `877.5 MHz` 복구 + 전력 제한 하향 및 `TRIPPED_ECC` 래치.
  - `--sbe-action stepdown`: 첫 SBE 시 HBM2를 `-2 NDIV` (`-27 MHz`) 강등, 두 번째 SBE 또는 DBE 시 `877.5 MHz` 강제 복구.
- **원커맨드 `systemd` 영속화 (`install` / `uninstall`)**:
  - `volta-doctor-vbios.service`(`Before=nvidia-persistenced.service`), `volta-doctor-hbm.service`, `volta-doctor-guard.service` 자동 설치.

---

## 상세 문서

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — GV100 BAR0 HBM2 PLL, 카드별 procfs Soft-vBIOS, NVIDIA RM `88.00.13.00.02` 300 W WAR, VFE 프리셋, NAFLL 도메인, HBM2 수율 물리학.
- **[docs/SAFETY.md](docs/SAFETY.md)** — 안전 등급, 금지 BAR0 영역, GPU 교체 시 캐시 보호 및 복구 절차.

---

## 라이선스

MIT License — [LICENSE](LICENSE) 참고. 하드웨어 수정 및 오버클럭에 따른 모든 책임은 사용자 본인에게 있으며 [docs/SAFETY.md](docs/SAFETY.md)를 반드시 숙지하세요.
