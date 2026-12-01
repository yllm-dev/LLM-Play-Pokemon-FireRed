# 🎮 Pokémon FireRed Pure-Screen Agent Harness & Live Broadcast Studio

> **AlphaGo 式纯视觉自主游玩 GBA《宝可梦 火红》**：AI 与 Harness 仅以 `240×160` 游戏屏幕作为输入、仅通过标准 GBA 手柄按键操作游戏（零游戏内存读取）。
>
> 在此基础上构建跨游戏可迁移的 **四层自主游玩 Harness**：**长远战役总监（Strategic Director）+ 短期战术规划（Tactical Agent）+ 快速决策哨兵（System 1 Decisions API）+ 确定性机械技能引擎（Visual Odometry + 有向拓扑记忆 + A\* 寻路 + 闭环起名）**，兼顾真人级操作流畅度与高观赏性（并可迁移至红/蓝/绿宝石等同类 GBA RPG），附带 **60fps 实时 WebSocket 导播台、OBS 16:9 直播视图** 与 **1080p60 H.264 MP4 一键合成录像**。
>
> 📌 **扩展阅读**：开发者与 Coding Agent 架构约束详见 [AGENTS.md](./AGENTS.md)；云端 API 基线（`gpt-6-luna` + `deepseek-flash`）在简体中文 ROM 上的实测记录详见 [NOTES.md](./NOTES.md)。

---

## 架构概览（纯屏幕视觉 + 多级 Agent + 确定性机械 Harness）

```mermaid
flowchart LR
    EMU["GBA Emulator (60Hz)<br/>Libretro mGBA / PyMgba / Mock"] -->|"240x160 RGB Pixels ONLY<br/>(Zero WRAM to AI/Harness)"| VIS["Pure-Screen Vision & Odometry<br/>16px Tile Shift + Choice/Keyboard Detector"]
    VIS -->|"VisualPose + Affordance Grid"| HARN["Mechanical Harness (Option A)<br/>WorldMemory + Directed A* + enter_text / Macros"]
    HARN -->|"GBA Controller Buttons ONLY"| EMU
    VIS -->|"Static Prefix (>90% KV Hit)<br/>+ Dynamic Tail (8 Steps + PNG)"| S1["System 1: Fast Sentinel<br/>POST /v1/decisions (gpt-6-luna)"]
    S1 -->|"Freeform Action / Escalation"| HARN
    HARN -->|"Wakeup: Cold Start / Area Warp /<br/>Text Entry / Choice Box / Stuck / Low Conf"| S2["System 2: Tactical Agent<br/>POST /chat/completions (deepseek-flash)"]
    S2 <-->|"Tool Calls (preserving reasoning_content)"| KB["Pluggable Knowledge Base<br/>12 Kanto Guides + 3 Gen 3 Mechanics Docs"]
    S2 -->|"Skills (navigate_to / enter_text /<br/>press_buttons / advance_dialog) + QuestState"| HARN
    S2 -->|"Escalate / Periodic Review"| DIR["Strategic Director<br/>Long-Horizon CampaignPlan"]
    DIR -->|"Team / Level / Catching Directive"| S2
    EMU -.->|"Optional Spectator-Only HUD<br/>(Never fed to AI/Harness)"| UI["Web Studio (60fps WS)<br/>Console + ?mode=broadcast (OBS)"]
    HARN -->|"State, Topology & Telemetry"| UI
    UI -->|"1920x1080 RGB24 @ 60fps"| REC["FFmpeg H.264 MP4 Recorder<br/>+ trajectory.jsonl"]
```

### 核心特性

1. **纯屏幕感知 + 纯手柄操控（零内存读取）**
   - AI（System 1 / Tactical Agent / Strategic Director）与整个 Harness 核心**绝不读取任何 GBA WRAM/EWRAM 内存**（详见 [AGENTS.md](./AGENTS.md)）；动作稳定等待、场景识别、选项框检测、起名键盘读盘全部基于 `240×160` RGB 像素完成。
   - **16px 纯像素视觉里程计 (`VisualOdometry`)**：屏蔽中心 `16×32` 主角精灵、左上角地名弹窗和室内黑边，自动识别 `MOVED`（16px/8px）、`JUMPED`（32px 单向矮崖跳跃）、`BLOCKED`（实心墙/NPC）、`ANIMATING`（演出动画）与 `WARPED`（门/楼梯切图并支持双向门洞自动恢复旧区域）。
   - **有向拓扑记忆 (`WorldMemory`)**：全自动记录有向通行边、实心障碍（`#`）、游走 NPC 临时障碍（`~`，TTL 自动过期）、单向跳崖与门洞/楼梯传送格（`W`，防进出门无限回弹），并实时渲染为 `ASCII TOPOLOGICAL MAP` 与画面视觉标注。
   - **观众席 HUD 物理隔离**：`SPECTATOR_WRAM_HUD`（控制台 `📺 观众HUD` 开关）仅用于给人类观众在 OBS 直播间展示队伍血条与徽章记分牌，与 AI 和 Harness 完全隔离。

2. **多级大脑协同 + 机械工具丝滑操控（高观赏性）**
   - **Strategic Director（长远战役总监）**：异步制定宏观 `CampaignPlan`（下一阶段道馆/里程碑、主力首发、目标练级等级、推荐捕捉补盲与道具补给策略）。
   - **Tactical Agent（短期战术规划器）**：看图并结合拓扑记忆与知识库，直接派发确定性机械技能，而非逐格微操：
     - `navigate_to(dx, dy)` / `navigate_to(target_x, target_y)`：直接读取屏幕 `(0,0)` 网格偏移量，由 A\* 在 60Hz 时钟下丝滑执行（步间延迟低至 `15ms`），遇未知障碍即时避障绕路，遇切图/遭遇战立刻中断上报；
     - `explore_frontier`：自动沿指定方向探索未知前沿格（`?`），绝不误踩已知门洞；
     - `enter_text(text)`：纯像素闭环起名输入工具，自动识别 3 页字库背景色（蓝=大写 / 棕=小写 / 绿=数字）与无闪烁红框光标坐标，先用 `B` 清除残留错字、再用 `SELECT` 切页逐字精准输入并通过 `START -> A` 提交（开局主角名可通过 `.env` `PLAYER_NAME` 或 `--player-name` 配置，默认 `jasl`）；
     - `press_buttons`：1–48 键原子序列宏（彻底杜绝「是/否」上下横跳与菜单误操作）；
     - `advance_dialog`：纯像素自动推进普通对话，一旦画面出现「是/否」或选项弹窗，在按 `A` **之前**立刻停手交还决策权。
   - **System 1 Sentinel（快直觉决策哨兵）**：通过 OpenAI Decisions GA API 单次前向计算输出 `scene`、`needs_planner` 与动作概率分布，承担自由探索、战斗与突发交互，并在低置信度、连续 `WAIT` / 重复按键或卡死时迅速唤醒 System 2。

3. **可插拔知识库 & 跨游戏可迁移设计**
   - 内置 **12 篇完整关都全流程攻略**（[walkthrough/guides/](./walkthrough/guides/)，无硬编码坐标脚本）+ **3 篇跨版本第三世代通用常识与机制手册**（[walkthrough/mechanics/](./walkthrough/mechanics/)：建筑/门垫/楼梯/起名键盘常识、属性克制与物理/特殊分化、收服/道具/秘传机规范）。
   - 支持 **`--no-walkthrough` 纯自主探索模式**（关闭剧情攻略，仅保留通用操作常识 + 视觉拓扑记忆与情景笔记 `record_memory_note`）、Web 在线热编辑及 `POST /api/walkthrough/inject` 运行时动态注入外部资料。
   - [adapters/](./adapters/) 通过 GBA 卡带 ROM 头 4 字节 Game Code 自动适配火红/叶绿（`BPRE`/`BPGE`）、红/蓝/绿宝石（`AXVE`/`AXPE`/`BPEE`）及其他 GBA RPG（`PureVisionAdapter`）。

4. **工程级性能、兼容与直播体验**
   - **高命中率 Prefix Cache 排布**：静态前缀严格前置 `[系统规则 + 通用 GBA 常识与玩家配置 + 当前章节攻略 + 战役计划 + QuestState JSON]`，尾部仅附增量 `[最近 8 步轨迹 + 实时拓扑/按键上下文 + 当前帧 PNG]`，稳定达成 `>90%` KV 缓存命中。
   - **云端 / 本地免鉴权无缝切换**：API Key 留空时通过 `httpx` 请求钩子自动移除 `Authorization` 头；完整支持 DeepSeek `reasoning_content` 多轮工具回传、实时思考强度切换（`disabled / low / medium / high / max`）与可配置 `PLANNER_MAX_TOKENS`（设为 `0` 即取消输出上限）。
   - **真 60fps 视频解耦 & 一键暂停/接管/录像**：后台独立 60Hz `RealtimeEmulatorTicker` 通过 `/ws/video` 持续推流，支持随时按 `Space` 暂停/继续（暂停瞬间取消在途异步思考）、键盘方向键/`Z`/`X`/`Enter` 手动接管、自动滚动存读档（`autosave_latest` / `autosave_prev`）及 `1920×1080 60fps H.264 MP4` 一键合成录制。

---

## 目录结构

```text
├── AGENTS.md                    # 开发者与 Coding Agent 架构约束（纯屏幕+纯手柄铁律、游戏无关性、测试规范）
├── .env.example                 # 云端（OpenAI + DeepSeek）与本地免鉴权全量配置模板
├── .gitignore                   # 自动忽略 roms/、saves/、recordings/、cores/、.env
├── pyproject.toml               # 依赖与 pytest/ruff 配置
├── config.py                    # 强类型环境变量与协议兼容配置加载器
├── main.py                      # 统一 CLI 启动入口
├── adapters/
│   └── base.py                  # 游戏无关适配器接口、ROM Game Code 自动检测、纯像素场景分类器（FireRed / Hoenn / PureVision）
├── harness/
│   ├── visual_odometry.py       # 16px 纯像素视觉里程计、选项框检测、无闪烁 GBA 起名键盘状态读盘
│   ├── world_memory.py          # 持久化有向图拓扑记忆、游走 NPC TTL、双向传送点、ASCII 地图与视觉标注
│   ├── pathfinder.py            # 有向网格 A* 寻路（防误入已知门洞）与未知前沿发现
│   └── skill_runner.py          # 确定性机械技能执行器（navigate_to / explore_frontier / enter_text / press_buttons / advance_dialog）
├── emulator/
│   ├── base.py                  # GbaEmulator 抽象接口、纯像素淡入淡出稳定等待、SaveState 槽位管理
│   ├── vision.py                # 2x/3x 无损放大、16x16 (0,0) U/D/L/R + 拓扑标注网格叠层、dHash 与 UI 签名
│   ├── wram_probe.py            # 仅用于可选 OBS 观众席 HUD 记分牌的只读解码器（绝不输入 AI/Harness）
│   ├── libretro_backend.py      # 纯 Python ctypes Libretro 前端（驱动 mgba_libretro）
│   ├── mgba_backend.py          # 可选 pymgba 原生绑定后端
│   ├── fetch_core.py            # macOS / Linux 一键拉取 mgba_libretro 核心工具
│   └── mock_backend.py          # 零 ROM 可玩模拟器（真新镇 -> 1号道路 -> 常磐森林 -> 尼比道馆小刚）
├── walkthrough/
│   ├── index.py                 # 中英双语 BM25 知识检索、在线热编辑与运行时文档注入
│   ├── guides/                  # 12 篇完整关都剧情与道馆攻略（开局至四天王殿堂）
│   └── mechanics/               # 3 篇跨版本第三世代通用常识、属性克制物特分化与队伍/秘传机手册
├── ai/
│   ├── http_client.py           # AsyncOpenAI + 空 API Key 剥离 Authorization 请求钩子
│   ├── models.py                # 全量 Pydantic 数据模型（CampaignPlan / QuestState / StepRecord / Telemetry）
│   ├── prompts.py               # 严格前缀缓存排布的 System 1 / Tactical Agent / Strategic Director Prompt 与工具集
│   ├── decisions_client.py      # System 1 OpenAI Decisions GA 客户端 + 纯视觉 MockDecisionsClient
│   ├── planner_client.py        # System 2 Tactical & Strategic Director 客户端（含同轮技能去重与截断兜底）
│   └── loop.py                  # StuckDetector（含连续 WAIT/START 保护）+ DualBrainLoop 零 WRAM 主循环
├── studio/
│   ├── realtime.py              # 60Hz 实时模拟器时钟与二进制 PNG 视频推流中心
│   ├── server.py                # FastAPI + WebSocket 导播台服务与 REST 控制面（含知识注入 API）
│   ├── state.py                 # 实时状态发布订阅中心
│   ├── trajectory.py            # 每局 trajectory.jsonl + 关键帧 PNG 自动归档
│   ├── recorder.py              # Pillow 1920x1080 合成器 + FFmpeg 60fps H.264 管道录制器
│   └── web/                     # 深色像素科技风前端（Console 模式 & ?mode=broadcast 直播模式）
└── tests/                       # 45 项全链路单测与铁律集成测试（零 ROM 即可全绿通过）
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
# 思考强度：disabled | low(推荐默认) | medium | high | max
PLANNER_REASONING_EFFORT=low
PLANNER_REASONING_PASSBACK=auto
# 单轮输出 token 上限（设为 0 / -1 / unlimited 即关闭上限）
PLANNER_MAX_TOKENS=3072

# 真实火红 ROM 路径（如未精确命中，会自动发现 ./roms/*.gba）
ROM_PATH=./roms/pokemon_firered.gba
EMULATOR_BACKEND=auto
GAME_ADAPTER=auto
HARNESS_NAV_MODE=mechanical
# 开局主角名字（1-7 位 ASCII 字符，默认 jasl）
PLAYER_NAME=jasl
AI_MODE=live

# AI/Harness 永远纯屏幕+纯手柄（ENABLE_WRAM_PROBE=false）
ENABLE_WRAM_PROBE=false
# 可选：仅用于 OBS 观众席 HUD 记分牌展示队伍/徽章（绝不传给 AI）
SPECTATOR_WRAM_HUD=true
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

无需真实 `.gba` ROM 与任何 API Key（自动将模拟存档隔离在 `./saves/mock`，绝不覆盖真实存档）：

```bash
uv run python main.py --mock
```

### 2. 加载真实 GBA ROM 运行

将合法获取的 `.gba` ROM 放入 `./roms/` 目录后启动：

```bash
# 运行真实火红 ROM（默认自动续接最新 autosave_latest 进度）
uv run python main.py --rom ./roms/pokemon_firered.gba

# 忽略已有自动存档，强制从全新开局启动（自动按 PLAYER_NAME 输入名字）
uv run python main.py --fresh

# 自定义开局主角名
uv run python main.py --fresh --player-name jasl

# 无攻略纯探索模式（关闭 12 章剧情攻略，仅凭视觉、通用常识与拓扑记忆自主开荒）
uv run python main.py --no-walkthrough

# 关闭观众席 WRAM HUD（彻底零内存读取，连观众记分牌也纯视觉展示）
uv run python main.py --pure-vision

# 切换逐格 System 1 监督寻路模式（默认 mechanical 为 A* 丝滑快路径）
uv run python main.py --nav-mode supervised

# 仅跑无头步进测试（不启动 Web 服务）
uv run python main.py --mock --headless-steps 20
```

打开浏览器访问：
- **交互控制台模式**：`http://127.0.0.1:8000/`（支持 `Space` 暂停/继续、单步、方向键/`Z`/`X`/`Enter` 手动接管、即时 Save/Load 槽位、强行召唤 System 2、思考强度实时切换、知识库开关与在线编辑、倍速调节及一键录制 MP4）
- **OBS 16:9 纯净直播视图**：`http://127.0.0.1:8000/?mode=broadcast`

---

## OBS 直播接入与 1080p60 MP4 录制指南

### OBS Studio 接入（Browser Source）
1. 在 OBS 中新增来源 ➔ **浏览器（Browser）**；
2. URL 填写：`http://127.0.0.1:8000/?mode=broadcast`；
3. 宽度设为 `1920`，高度设为 `1080`，帧率设为 `60`；
4. 所有控制台按钮自动隐藏，完整呈现 `16:9` 电竞直播布局（60fps 主画面 + `👁 SCREEN-ONLY + PAD` 标识 + 按键回显 + System 1 概率雷达 + 战役目标/System 2 思考流 + Prefix Cache 曲线）。

### 一键导出 1080p60 H.264 MP4 录像
- 在交互控制台点击右上角 **⏺ 录制 MP4** 开始实时合成录制，再次点击停止后自动在 `./recordings/broadcast_YYYYMMDD_HHMMSS.mp4` 生成标准 `1920×1080 60fps libx264 yuv420p` 视频（兼容 QuickTime、浏览器、B站/YouTube 直接投稿）；
- 每局运行的完整步进日志与关键帧截图会自动保存在 `./recordings/run_YYYYMMDD_HHMMSS/trajectory.jsonl` 与 `keyframes/`。

---

## 运行自动化测试与代码检查

```bash
uv run ruff check .
uv run pytest -v
```

测试套件（45 项全绿）完整覆盖：
- **铁律零 WRAM 审计**：将 `emulator.read_wram_snapshot` 强制拦截为抛异常，端到端验证障碍物 A\* 绕路、纯像素选项框打断 + 原子确认、System 1/2 调用、手动接管与存读档全程 **0 次 WRAM 读取**；
- **纯像素视觉里程计与闭环起名**：16px/32px 位移、`BLOCKED`、双向门洞 `WARPED` 恢复、纯像素场景分类、无闪烁光标读盘及 `enter_text("jasl")` 残字清除 + 错位恢复；
- **有向拓扑记忆与寻路**：有向边障碍、游走 NPC TTL、防门洞回弹 A\*、未知前沿发现、`StuckDetector` 连续 `WAIT`/`START`/振荡检测与 `PlannerClient` 同轮技能去重；
- **多 Agent 与知识库**：`StrategicDirector` 战役计划升级、`--no-walkthrough` 静默探索、`POST /api/walkthrough/inject` 运行时注入与火红/绿宝石 ROM 适配器自动识别；
- **API 协议与导播台**：空 API Key 剥离 `Authorization`、OpenAI Decisions GA 静态前缀字节不变性与 KV 缓存解析、DeepSeek `reasoning_content` 回传与 `PLANNER_MAX_TOKENS` 无上限/截断兜底、60fps 二进制视频推流及真实 `ffmpeg` 1080p60 `.mp4` 合成校验。
