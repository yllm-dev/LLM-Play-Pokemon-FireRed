# 🎮 Pokémon FireRed Dual-Brain AI Autopilot & Live Broadcast Studio

> **System 1（OpenAI Decisions GA API 快直觉决策）+ System 2（DeepSeek `deepseek-flash` / VLM 慢思考规划 + 攻略检索 Tool Calls）** 双脑协同自动游玩 GBA《宝可梦 火红》，附带 **OBS 16:9 直播视图** 与 **1080p60 H.264 MP4 一键合成录像工作台**。
>
> 📌 **调试与行为观察笔记**：官方云端 API 基线（`gpt-6-luna` + `deepseek-flash`）在简体中文 ROM 上的实测现象、已知边界情况与真机参数备忘详见 [NOTES.md](./NOTES.md)。

---

## 架构概览（System 1 + System 2 双脑协同 & 高命中率 Prefix Cache）

```mermaid
flowchart LR
    EMU["GBA Emulator<br/>(Libretro mGBA / PyMgba / Mock)"] -->|"240x160 RGB + WRAM"| VIS["Vision Pipeline<br/>(2x/3x Nearest + 16x16 Grid + dHash)"]
    VIS -->|"Static Prefix (>90% KV Hit)<br/>+ Dynamic Tail (8 Steps + PNG)"| S1["System 1: Fast Decisions<br/>POST /v1/decisions (gpt-6-luna)"]
    S1 -->|"scene + action + probabilities + confidence"| LOOP["DualBrainLoop<br/>& StuckDetector"]
    LOOP -->|"Trigger: Cold Start / New Map /<br/>conf<0.35 / needs_planner>0.60 /<br/>Stuck / Boss Battle"| S2["System 2: Slow Planner<br/>POST /chat/completions (deepseek-flash)"]
    S2 <-->|"Tool Calls (preserving reasoning_content)"| WT["Local FireRed Walkthrough KB<br/>(search / read / update_quest_state)"]
    S2 -->|"Updated QuestState JSON"| S1
    LOOP -->|"WebSocket Live Frames & Telemetry"| UI["Web Studio<br/>Console + ?mode=broadcast (OBS)"]
    LOOP -->|"1920x1080 RGB24 @ 60fps"| REC["FFmpeg H.264 MP4 Recorder<br/>+ trajectory.jsonl"]
```

### 核心特性
- **快慢双脑协同**：90%+ 的日常移动、对话推进和常规对战由 System 1 单次 `/v1/decisions` 前向计算直接读出候选动作概率分布（`probabilities`）与置信度（`confidence`）；仅在冷启动、切换新地图、低置信度（`< 0.35`）、高规划需求（`needs_planner > 0.60`）、撞墙/振荡卡死或进入馆主/劲敌关键战时按需唤醒 System 2。
- **高命中率 Prefix Cache 排布**：System 1 与 System 2 均严格将 `[固定系统规则 + 当前章节攻略原文 + 当前 QuestState JSON]` 置于静态前缀，将 `[最近 8 步摘要 + 当前帧无状态内联 Base64 PNG + 实时轻量 HUD]` 置于尾部增量；自动兼容读取 `input_tokens_details.cached_tokens`、`prompt_tokens_details.cached_tokens` 与 `prompt_cache_hit_tokens`。
- **云端 / 本地免鉴权无缝切换**：当 `DECISIONS_API_KEY` 或 `PLANNER_API_KEY` 留空时，通过自定义 `httpx.AsyncClient` 请求钩子自动移除 `Authorization` 请求头，绝不发送空 `Bearer ` 且不抛客户端初始化异常；同时完整遵循 **DeepSeek 多轮 Tool Call 回传 `reasoning_content` 铁律**，并在切换到标准 OpenAI 模型时自动剥离。
- **GBA 真机内核 + 零 ROM 演示模式**：内置纯 Python `ctypes` Libretro 前端直驱 `mgba_libretro`（自动映射 GBA EWRAM `0x02000000` / IWRAM `0x03000000` 实现只读火红 BPRE 内存探针），兼容 `pymgba`，并附带零 ROM 可玩的 `MockGbaEmulator`。
- **赛事级可视化与 1080p60 录像**：内置交互控制台模式（`/`）与 OBS 16:9 纯净直播模式（`/?mode=broadcast`），支持一键 `ffmpeg` 合成录制 `1920×1080 60fps H.264 .mp4` 及全量 `trajectory.jsonl` + 关键帧归档。

---

## 目录结构

```text
├── .env.example                 # 云端（OpenAI + DeepSeek）与本地免鉴权配置模板
├── .gitignore                   # 自动忽略 roms/、saves/、recordings/、cores/、.env
├── pyproject.toml               # 依赖与 pytest/ruff 配置
├── config.py                    # 强类型环境变量与协议兼容配置加载器
├── main.py                      # 统一 CLI 启动入口
├── emulator/
│   ├── base.py                  # GbaEmulator 抽象接口、智能动作帧稳定等待、SaveState 槽位管理
│   ├── vision.py                # 2x/3x 最近邻无损放大、16x16 (0,0) U/D/L/R 网格叠层、dHash
│   ├── wram_probe.py            # 火红 BPRE 只读 WRAM 探针（地图、坐标、加密队伍、8 徽章位图）
│   ├── libretro_backend.py      # 纯 Python ctypes Libretro 前端（驱动 mgba_libretro）
│   ├── mgba_backend.py          # 可选 pymgba 原生绑定后端
│   ├── fetch_core.py            # macOS / Linux 一键拉取 mgba_libretro 核心工具
│   └── mock_backend.py          # 零 ROM 可玩模拟器（真新镇 -> 1号道路 -> 常磐森林 -> 尼比道馆小刚）
├── walkthrough/
│   ├── index.py                 # 中英双语 BM25 攻略检索、章节读取与在线编辑热重载
│   └── guides/                  # 内置 4 篇开局至首枚灰色徽章 Markdown 攻略
├── ai/
│   ├── http_client.py           # AsyncOpenAI + 空 API Key 剥离 Authorization 请求钩子
│   ├── models.py                # 全量 Pydantic 数据模型与遥测指标
│   ├── prompts.py               # 严格前缀缓存排布的 System 1 / System 2 Prompt 构造器
│   ├── decisions_client.py      # System 1 OpenAI Decisions GA 客户端 + MockDecisionsClient
│   ├── planner_client.py        # System 2 Vision + Thinking + Tool Calls 客户端 + MockPlannerClient
│   └── loop.py                  # StuckDetector + DualBrainLoop 双脑主控循环
├── studio/
│   ├── server.py                # FastAPI + WebSocket 导播台服务与 REST 控制面
│   ├── state.py                 # 实时状态发布订阅中心
│   ├── trajectory.py            # 每局 trajectory.jsonl + 关键帧 PNG 自动归档
│   ├── recorder.py              # Pillow 1920x1080 合成器 + FFmpeg 60fps H.264 管道录制器
│   └── web/                     # 深色像素科技风前端（Console 模式 & ?mode=broadcast 直播模式）
└── tests/                       # 全链路单测与集成测试（零 ROM 即可全绿通过）
```

---

## 一键环境安装（macOS / Linux）

### 1. 系统依赖（Python 3.11+ / `uv` / `ffmpeg`）

**macOS (Homebrew)：**
```bash
brew install uv ffmpeg
```

**Ubuntu / Debian Linux：**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt-get update && sudo apt-get install -y ffmpeg
```

### 2. 安装 Python 依赖与 GBA mGBA 核心

```bash
# 1) 同步 Python 依赖
uv sync

# 2) （可选，用于运行真实 .gba ROM）一键拉取对应平台的 mgba_libretro 核心到 ./cores/
uv run python -m emulator.fetch_core
```

> 如在 Linux 下偏好原生 `pymgba` 绑定，也可安装 `sudo apt-get install -y libmgba-dev && uv pip install mgba` 并在 `.env` 设置 `EMULATOR_BACKEND=pymgba`。

---

## `.env` 配置指南

先复制模板：
```bash
cp .env.example .env
```

### 方案 A：OpenAI（Decisions）+ DeepSeek（`deepseek-flash` Planner）官方云端配置

```dotenv
# System 1: OpenAI Decisions GA API
DECISIONS_BASE_URL=https://api.openai.com/v1
DECISIONS_API_KEY=sk-proj-xxxxxxxxxxxxxxxx
DECISIONS_MODEL=gpt-6-luna
DECISIONS_EXPLICIT_CACHE_BREAKPOINT=false

# System 2: DeepSeek 官方 API (原生 Vision + Thinking + Tool Calls + 自动硬盘 KV 缓存)
PLANNER_BASE_URL=https://api.deepseek.com
PLANNER_API_KEY=sk-xxxxxxxxxxxxxxxx
PLANNER_MODEL=deepseek-flash
PLANNER_THINKING_STYLE=auto
PLANNER_THINKING_ENABLED=true
# 思考强度：disabled | low(推荐默认，避免默认 high 档长思考延迟) | medium | high | max
PLANNER_REASONING_EFFORT=low
PLANNER_REASONING_PASSBACK=auto

# 真实火红 ROM 路径（如未精确命中，会自动发现 ./roms/*.gba）
ROM_PATH=./roms/pokemon_firered.gba
EMULATOR_BACKEND=auto
AI_MODE=live
```

### 方案 B：一键迁移本地免鉴权推理引擎（Local Inference / vLLM / SGLang）

只需将 URL 指向本地推理端点并**清空 API Key**——客户端会自动剥离 `Authorization` 头，绝不报错：

```dotenv
DECISIONS_BASE_URL=http://127.0.0.1:8001/v1
DECISIONS_API_KEY=
DECISIONS_MODEL=local-decisions-vl

PLANNER_BASE_URL=http://127.0.0.1:8002/v1
PLANNER_API_KEY=
PLANNER_MODEL=local-thinking-vl
PLANNER_THINKING_STYLE=deepseek
PLANNER_THINKING_ENABLED=true
PLANNER_REASONING_PASSBACK=auto

ROM_PATH=./roms/pokemon_firered.gba
EMULATOR_BACKEND=auto
AI_MODE=live
```

---

## 启动与使用方式

### 1. 零 ROM / 零 Key 完整 UI 预览模式（开箱即看！）

无需真实 `.gba` ROM 与任何 API Key，直接体验棋盘模拟地图、实时概率雷达、System 2 攻略检索思考流、Prefix Cache 曲线及 1080p60 MP4 合成录制：

```bash
uv run python main.py --mock
```

### 2. 加载真实《宝可梦 火红》ROM 运行

将合法获取的 `.gba` ROM 放入 `./roms/` 目录后启动：

```bash
# 使用 .env 中配置的云端/本地模型运行真实火红 ROM（默认自动续接最新 autosave_latest 进度）
uv run python main.py --rom ./roms/pokemon_firered.gba

# 忽略已有自动存档，强制从全新开局启动
uv run python main.py --fresh

# 纯视觉对比测试（关闭 WRAM 内存探针，仅靠画面 + dHash 卡死检测）
uv run python main.py --rom ./roms/pokemon_firered.gba --pure-vision

# 仅跑无头步进测试（不启动 Web 服务）
uv run python main.py --mock --headless-steps 20
```

打开浏览器访问：
- **交互控制台模式**：`http://127.0.0.1:8000/`（支持暂停/继续、单步、方向键/`Z`/`X`/`Enter` 手动接管、即时 Save/Load 槽位、强行召唤 System 2、倍速调节、在线编辑攻略与一键录制 MP4）
- **OBS 16:9 纯净直播视图**：`http://127.0.0.1:8000/?mode=broadcast`

---

## OBS 直播接入与 1080p60 MP4 录制指南

### OBS Studio 接入（Browser Source）
1. 在 OBS 中新增来源 ➔ **浏览器（Browser）**；
2. URL 填写：`http://127.0.0.1:8000/?mode=broadcast`；
3. 宽度设为 `1920`，高度设为 `1080`，帧率设为 `60`；
4. 所有多余控制台按钮会自动隐藏，完整呈现 `16:9` 电竞直播布局（主画面 + 按键回显 + System 1 概率雷达 + System 2 思考/攻略追踪 + Prefix Cache 曲线）。

### 一键导出 1080p60 H.264 MP4 录像
- 在交互控制台点击右上角 **⏺ 录制 MP4** 开始实时合成录制，再次点击停止后自动在 `./recordings/broadcast_YYYYMMDD_HHMMSS.mp4` 生成标准 `1920×1080 60fps libx264 yuv420p` 视频（兼容 QuickTime、浏览器、B站/YouTube 直接投稿）；
- 每局运行的完整步进日志与关键帧截图会自动保存在 `./recordings/run_YYYYMMDD_HHMMSS/trajectory.jsonl` 与 `keyframes/`。

---

## 运行自动化测试

```bash
uv run pytest -v
```

测试套件完整覆盖：
- 空 API Key 剥离 `Authorization` 请求头 vs 非空 Key 发送 `Bearer`；
- OpenAI Decisions GA 请求结构（静态前缀优先、`input_image.image_url` 字符串格式、3 并发问题）、列表/字典概率分布归一化与 `refusal` 降级；
- DeepSeek 多轮 Tool Call 完整保留回传 `reasoning_content`（以及切换到 OpenAI 模型自动剥离）；
- 火红 BPRE WRAM 内存结构、Gen 3 加密 `BoxPokemon` 解密与 8 徽章位图解码；
- `MockGbaEmulator`、无损放大与 `16×16` 中心 `(0,0)` 网格叠层、WRAM / 纯视觉 `StuckDetector`；
- FastAPI + WebSocket 实时状态推送、`trajectory.jsonl` 归档，以及真实 `ffmpeg` 1080p60 `.mp4` 合成视频 `ffprobe` 校验。
