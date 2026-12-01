# 调试与行为观察笔记（`NOTES.md`）

> **致后续接手调试的开发者 / Agent**：本文档记录了在 **官方云端 API 基线** 下的真实运行实测现象与已校准的硬件/ROM 细节，方便迁移到自有本地推理引擎或继续调优双脑策略时快速对照，避免重复踩坑。

---

## 基准环境标识（Official Cloud Baseline）

- **System 1（官方云端）**：OpenAI `POST https://api.openai.com/v1/decisions`，模型 `gpt-6-luna`
- **System 2（官方云端）**：DeepSeek `POST https://api.deepseek.com/chat/completions`，模型 `deepseek-flash`（Thinking Mode + Tool Calls）
- **ROM 与模拟器**：简体中文版 `roms/Pokémon_FireRed_chs.gba`（基于 `BPRE` v1.0），`mgba_libretro.dylib`（`VISION_SCALE=2` `480×320`，开启 16×16 网格与 WRAM 探针）
- **采样实录**：55 步全自主监督游玩（`recordings/supervised_chs_session.mp4`、`recordings/supervised_chs_session/trajectory.jsonl`）

---

## 现象一 `[官方云端基线实测现象]`：无对话框的脚本演出期间被误判为 `[BLOCKED]`

### 现象描述
在 Step 50–55（真新镇 `(12, 1)` 触发大木博士「嘿，等等！别急着出去！」后），火红会播放约 **150 帧的纯动画过场脚本**（主角头顶出现 `!`，随后大木博士从画面底部一路走到 `(12, 2)` 与主角面对面停稳）：
- 此期间**无对话框显示**（因此 `scene` 容易被判为 `overworld`），但玩家方向键被游戏脚本完全锁定；
- 每步推进 28 帧期间，主角 WRAM 坐标 `(12, 1)` 保持不变，但画面上大木博士正在持续走动（图像 `dHash` / 像素在变化）；
- 当前 `DualBrainLoop` 在 `ai/loop.py` 中将其判定为 `[BLOCKED]`（`move_blocked_by_obstacle_or_npc`），并触发 System 1 低置信度唤醒 System 2；
- 官方 `deepseek-flash` 在看不到连续视频帧的情况下，把正在走近的大木背影误判为“站在 `(12, 2)` 挡路的小男孩 NPC”，连续触发了多次不必要的重规划（类似场景在后续「大木领进研究所」「劲敌/道馆过场走位」中也会出现）。

### 机械层与提示词协同修复状态
- **非 AI 机械层（主责，已补齐）**：`ai/loop.py` 现已通过 `_outer_screen_changed`（屏蔽主角中心 `(7,5)` 瓦片后计算全屏像素变化）区分「真撞墙 `[BLOCKED]`」与「无对话框 NPC/镜头脚本演出 `[ANIMATING]`」；判定为 `[ANIMATING]` 时不再累加 `StuckDetector` 撞墙计数，避免误报卡死。
- **提示词层（辅助，已补齐）**：`ai/prompts.py` 的 `SYSTEM2_STATIC_RULES` 已新增规则——遇到 `[ANIMATING]` 或 `!` 气泡触发后坐标未变时，不得误判为死胡同，直接指示 System 1 用 `A` / `WAIT` 等过场结束。

---

## 现象二 `[官方云端基线实测现象]`：System 2 长思维链尾延迟与多轮 Tool Call 输出放大

### 现象描述
在官方 `deepseek-flash` 默认 Thinking Mode 下（不限制输出长度）：
- 常规 2 轮唤醒耗时约 `6.7s – 11.6s`；但在复杂局部卡点（如 Step 11 楼梯口、Step 45/55 大木过场期间）触发 3–4 轮 Tool Calls 时，单次唤醒尾延迟会飙升至 **`38s – 86s`**；
- 55 步期间 14 次 System 2 唤醒共输出了 **`57,156` 个思维链 + 工具 Token**（平均每次唤醒约 `4,080` output tokens），占整个会话延迟与官方 API 费用的绝大部分（System 1 `gpt-6-luna` 66 次调用平均仅 `546ms`、稳态 `327–398ms`）。
- 缓存表现则非常理想：OpenAI `gpt-6-luna` 静态前缀 100% 命中缓存（整体 `68%–73%`），DeepSeek KV 缓存命中 **`79.6%–89.9%`**。

### 机械层与提示词协同建议（迁移自有本地引擎参考）
1. **已接入 `PLANNER_REASONING_EFFORT`（默认 `low`）与控制台热切换**：实测 `deepseek-flash` 不传 `reasoning_effort` 时默认按 `high` 档位执行（“雷霆思考”），改为 `PLANNER_REASONING_EFFORT=low` 后常规响应降至 ~0.7–3s，亦可在 Web 控制台顶部下拉框实时切换 `关(disabled) / 低(low) / 中 / 高 / 满血(max)`；
2. **提示词层（软约束，已补齐）**：`ai/prompts.py` 的 `SYSTEM2_STATIC_RULES` 已明确要求思考保持精炼，且**当前章节原文已在 `ACTIVE WALKTHROUGH CHAPTER` 中给出，切图前不要重复调用 `search_walkthrough` / `read_walkthrough_section`**，可直接砍掉多轮无效工具往返；
3. **机械 / 推理引擎层（硬上限，自有引擎必备）**：已提供可选 `PLANNER_MAX_TOKENS`（默认 `0` 不限）与 `PLANNER_MAX_TOOL_ROUNDS` 配置；自有推理引擎还可进一步支持 `max_thinking_tokens`；
4. **免鉴权协议核对**：自有本地引擎切换时，只需在 `.env` 清空 `DECISIONS_API_KEY` / `PLANNER_API_KEY`（`ai/http_client.py` 已通过 `httpx` hook 彻底剥离 `Authorization` 头），并按引擎特性调整 `PLANNER_THINKING_STYLE` 与 `PLANNER_REASONING_PASSBACK`。

---

## 现象三：已校准的 GBA 火红 (`BPRE` / 简体中文版) 硬件与 ROM 细节（防回退备忘）

以下参数已在真实 `roms/Pokémon_FireRed_chs.gba` 上逐一实测校准，后续重构时请勿回退：

| 项目 | 实测结论与代码位置 |
| :--- | :--- |
| **玩家中心瓦片坐标** | GBA `240×160`（`15×10` 瓦片）中，主角脚下碰撞格位于 **`(col=7, row=5)`**（`y=80..96`），而非 `row=4`（见 `emulator/vision.py` `PLAYER_TILE_ROW = 5`）。 |
| **方向键按住帧数** | `overworld` 必须 **`hold_frames = 12` + `settle_frames = 16`** 才能一次完成「90° 转向 + 迈出精确 1 格」（`6` 帧只原地转身不走路，浪费一半步数）；菜单/战斗/对话则保持 **`hold_frames = 3`** 防止光标连跳（见 `emulator/base.py`）。 |
| **进出门/楼梯黑屏渐隐** | 火红踩门垫/楼梯后约第 `+30f..+40f` 为纯黑屏、`+60f` 才完全渐入新地图。`emulator/base.py` 已内置亮度 `< 12.0` / 切图自动等稳循环。 |
| **金钱 WRAM 异或加密** | `SaveBlock1 + 0x0290` 需与 `gSaveBlock2Ptr(0x0300500C) + 0x0F20` 的 `encryptionKey` 异或解密，否则初始 `₽3000` 会读成乱码 `1923815949`（已在 `emulator/wram_probe.py` 修复）。 |
| **简体中文取名键盘防死循环** | 汉化版 `你的名字？` 直接进入 `A B C...` 键盘且无前置预设名单：必须按 `A` 录入 1 个字母后立刻按 `START` 跳至右下角黄色 `OK` 再按 `A` 确认（已写入 `ai/prompts.py` 与 `01_pallet_town_start.md`）。 |
| **本地离线攻略库** | `walkthrough/guides/01..12.md` 已完整覆盖开局至 8 道馆、七之岛、冠军之路与四天王/冠军，全程零联网搜索依赖。 |

---

## 本地预置调试存档参考（`saves/`，已被 `.gitignore` 忽略）

- `saves/chs_bedroom_start.state`：简体中文版刚完成取名、位于 `主角家 2F (6,6)` 的干净开局存档（适合重复回归测试前期走图与双脑协同）；
- `saves/autosave_latest.state`：55 步监督游玩结束时的自动交接点（真新镇 `(12,1)`，大木博士正站在主角面前，直接 `uv run python main.py` 即可无缝续玩进研究所选御三家）；
- 如需忽略自动存档从标题界面全新开局，执行 `uv run python main.py --fresh`。
