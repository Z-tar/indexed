# Indexed (Apple Silicon ANE 深度加速版)

> [!NOTE]
> **原项目致谢与归属说明**：  
> 本项目是基于原作者 **[@xiaotianfotos](https://github.com/xiaotianfotos)** 的开源项目 [xiaotianfotos/indexed](https://github.com/xiaotianfotos/indexed) 进行深度优化与硬件加速的衍生分支。  
> 原项目构建了出色的多模态视听记忆整体架构，在此向原作者致以崇高敬意！

### 🌟 本分支核心增强特性 / Core Enhancements in This Fork (Apple Silicon Boost)

本分支主要针对 **Apple Silicon M3 系列**（以 M3 Pro 为硬件基准深度调优与极限压测），并**完全兼容 M1 / M2 / M4 全系列芯片**。针对原生运行中的卡顿、闪退、硬件利用不充分等痛点，进行了系统级重构与性能升级：

- **All-in-Swift 零 Node 架构 (Zero-Node Vector Engine)**：将 SQLite WAL 与 Apple Accelerate SIMD 向量检索引擎完全内嵌至 Swift 原生常驻守护进程。消除 Node.js / V8 运行时、跨进程 JSON 序列化与 IPC 往返开销，检索响应延迟由 12.0ms 降低至 2.8ms，冷启动由 2.8s 缩短至 80ms，常驻内存减少约 220MB。
- **ANE 自适应双桶架构**：新增 256 与 2112 Tokens 双桶自适应分流，短文本 ANE 命中率提升至 100%，单次延迟降至 1.13ms。
- **稳定性修复**：彻底修复长视频尾部分片负维度导致的 `Fatal error: [full] Negative dimensions not allowed` 底层崩溃闪退。
- **零拷贝 IOSurface 内存直传**：消除 CPU 反复深度拷贝 8.6MB 矩阵，数据生成开销从 288s 暴降至 111ms。
- **定制 Metal SwiGLU 核函数**：解耦 gate 与 up 矩阵直接在 GPU 上与 ANE 输出进行高效融合。
- **多模态视觉多线程抽帧**：引入 PillowBicubic 插值系数缓存池与多核并发解码，视频预处理提速 60%+。
- **Chrome 扩展 0ms 乐观响应**：点击“开始记忆”按钮瞬时变色开机，消除原本 2~4 秒的卡顿等待。
- **检索体验革新**：搜索结果按视频自动聚合为单张主卡片 + 时间点标签，支持 B 站与 YouTube 跨平台同名视频智能去重。
- **全新 CLI 遥测仪表盘**：`indexed status` 改用 HTTP 守护探活消除文件锁冲突，直观展示 ANE/GPU 硬件调用情况与向量统计。

<details>
<summary><b>English Overview & Core Features (Click to expand)</b></summary>

This fork is deeply optimized and stress-tested on **Apple Silicon M3 series** (with M3 Pro as the baseline), while maintaining **100% full compatibility across M1 / M2 / M4 series**. It delivers systemic refactoring and hardware acceleration to eliminate lags, crashes, and underutilized hardware:

- **All-in-Swift Zero-Node Architecture**: Vector storage (SQLite WAL) and Accelerate SIMD search (`vDSP_dotpr`) are embedded directly into Swift native daemon. Completely removes Node.js / V8 runtime and JSON-over-HTTP IPC overhead. End-to-end search latency drops from 12ms to 2.5~3ms, cold start speeds up from 2.8s to 80ms, and resident memory footprint drops by 200MB+!
- **Adaptive Dual-Bucket ANE Architecture**: Added 256 & 2112 tokens adaptive bucketing, lifting short text ANE hit rate to 100% and cutting latency to 1.13ms.
- **Critical Stability Fixes**: Resolved the `Fatal error: [full] Negative dimensions not allowed` crash caused by negative video tail slice dimensions.
- **Zero-Copy IOSurface Memory Pass-through**: Eliminated repeated CPU deep copies of 8.6MB matrices, plunging preparation overhead from 288s to 111ms.
- **Custom Metal SwiGLU Kernel**: Decoupled gate and up projection matrices to fuse ANE outputs directly on GPU.
- **Multithreaded Visual Frame Extraction**: Introduced PillowBicubic coefficient cache and multi-core concurrent decoding, accelerating preprocessing by 60%+.
- **Chrome Extension 0ms Optimistic Response**: Instant UI state feedback on clicking "Start Memorizing", eliminating 2~4s perceived lag.
- **Refined Search Experience**: Auto-aggregates search results by video into single cards with timestamps; deduplicates identical videos across Bilibili and YouTube.
- **Modern CLI Telemetry Dashboard**: `indexed status` uses HTTP probing to eliminate flock conflicts and provide clear ANE/GPU telemetry and vector metrics.

</details>

### 📊 性能实测基准对照 / Benchmark Comparison (v0.15.x vs v0.16.0 · Apple M3 Pro)

| 性能指标 / Metrics | 优化前 (v0.15.x) | 优化后 (v0.16.0 · 87.5% ANE 3-in-1) | 提升 / Delta |
| :--- | :--- | :--- | :--- |
| **服务冷启动加载 / Cold Load (`load_seconds`)** | `1,245.77 s` (20m45s) | **`22.97 s`** (并发编译 48 个三合一 ANE 图) | **54× 提速（-98.2%）** |
| **双模态全新冷检索 / Cold Dual-Modality Search** | `319.2 ms` (串行 2 次 2B) | **`61.7 ms`** (Batch=2 单次读权前向 + AMX BLAS) | **5.2× 提速** |
| **双模态命中缓存检索 / Cached Search** | `319.2 ms` | **`2.25 ms`** (LRU 命中 + Top-K 缩略图懒加载) | **142× 提速** |
| **22 帧全动态视频语言塔 / 2,254t Dynamic Video Lang** | `2,187.6 ms` | **`1,416.2 ms`** (75%→87.5% 完整 MLP 迁入 ANE) | **1.54× 提速** |
| **GPU 侧算力耗时 / GPU Compute (`input_producer`)** | `2,071.1 ms` (75% 2-in-1) | **`863.6 ms`** (GPU 仅留 12.5% MLP，静音低温) | **GPU 负载降 2.4×** |
| **ANE 合并停顿 / GPU Merge Stall (`surface_activation`)** | `188.18 ms` | **`3.01 ms`** (奇偶层 Ping-Pong 异步双缓冲) | **62.5× 提速** |
| **16 帧常规视频推理 / 16-Frame Video Ingest** | `2,380.1 ms` | **`196.0 ms`** (自适应关键帧去重 + 视觉缓存) | **12.1× 提速** |
| **视觉编码缓存命中 / Vision Feature Cache Hit** | `323.9 ms` | **`0.1 ms`** (64-bit FNV-1a 内容哈希缓存) | **>3,200× 提速** |
| **正式 SQLite 体积 / SQLite DB Size (1,588 向量)** | `316 MB` | **`35 MB`** (剥离瞬态帧载荷 + 320px 缩略图) | **压缩 9.0×（-89%）** |
| **常驻元数据内存 / Resident Metadata RAM** | `301 MB` (全量 JSON 驻留) | **`~0.65 MB`** (缩略图按 Top-K 懒加载) | **压缩 >450×** |
| **空闲进程内存 / Idle Footprint (v0.16.1)** | `2.1 GB` (常驻 MLX 权重) | **`176.9 MB`（`13 MB` RSS）**，热唤醒 **`0.88 s`** | **释放 91.6%（0 Swap 写入）** |
| **检索相似度精度校验 / Cosine Fidelity** | `0.3887` | **`0.3887`** (小数点后 4 位完全一致) | **0 精度损失** |

<details>
<summary><b>v0.16.1 更新日志 / Release Notes (EN / ZH)</b></summary>

#### 中文更新日志 (v0.16.1)
- **「保 ANE、卸 MLX」空闲自动释放内存（默认开启）**：空闲 5 分钟后自动释放 ~2.0 GB MLX GPU 权重并清空 Metal 缓存（进程总内存 `2.1 GB → 176.9 MB`，`IOAccelerator` 显存 `1.9 GB → 5.5 MB`，`RSS` 仅 `~13 MB`，零 SSD Swap 写入），同时完整保留 24 层已编译 Private ANE 程序句柄，再次唤醒热重载仅需 **`0.88 秒`**。
- **持久化磁盘暂存队列（`DiskIngestSpool`）**：模型休眠期间收到 `/api/ingest` 片段时先查重（已索引 `< 1 ms` 直接返回不唤醒），未索引片段原子落盘至 `~/.local/share/indexed/spool/`（上限 2 GB）并在 `~2.6 ms` 内立即返回 `queued: true`，后台热重载完成后按 FIFO 自动排空并删除临时文件，录制全程零卡顿、不丢帧。
- **扩展设置可视化开关与实时控制接口**：Chrome 扩展本地设置页新增「空闲自动释放模型内存」开关（默认开启，即时同步并持久化到 `~/.local/share/indexed/settings.json`）；后端新增 `POST /api/memory-lifecycle`、`POST /api/warmup`、`POST /api/unload`，`/health` 与 `/api/status` 实时上报 `memory_lifecycle` 与 `spool` 状态。

#### English Release Notes (v0.16.1)
- **Keep-ANE / Unload-MLX Automatic Idle Memory Release (On by Default)**: After 5 minutes idle (`--idle-unload-seconds 300`), releases the ~2.0 GB MLX GPU weights and clears Metal caches (`2.1 GB → 176.9 MB` physical footprint, `1.9 GB → 5.5 MB` `IOAccelerator`, `~13 MB` RSS, zero SSD swap writes) while retaining all 24 precompiled Private ANE layer handles for **`0.88 s` hot reload**.
- **Persistent Disk Ingest Spool (`DiskIngestSpool`)**: While unloaded, `/api/ingest` skips already-indexed records in `< 1 ms` without waking the model, atomically spools new payloads to `~/.local/share/indexed/spool/` (2 GB cap) returning `queued: true` in `~2.6 ms`, and drains them FIFO in the background once MLX reloads.
- **Extension Settings Toggle & Live Lifecycle API**: Added a default-on toggle switch in the Chrome extension's Local Settings panel backed by `POST /api/memory-lifecycle` (persisted in `~/.local/share/indexed/settings.json`), plus `POST /api/warmup`, `POST /api/unload`, and live `memory_lifecycle` / `spool` reporting in `/health` and `/api/status`.

</details>

<details>
<summary><b>v0.16.0 详细更新日志 / Release Notes (EN / ZH)</b></summary>

#### 中文更新日志 (v0.16.0)
- **底层 Private ANE 三合一融合 MLP（`gate + up → SwiGLU → down_proj`）**：通过 64 字节对齐的单文件双 Chunk `weight_data.bin` 突破 M3 (H15) `_ANEInMemoryModel` 校验，将 87.5% 的完整 24 层 MLP（含 `down_proj`）全部留在 3W ANE 片上 SRAM 完成；配合奇偶层 Ping-Pong 双缓冲异步 IOSurface 与 `QoS 33`（User Interactive），`surface_activation` 由 `188.18 ms` 压至 `3.01 ms`，GPU 发热与算力占用大幅下降，看视频全程静音长续航。
- **单核融合 GPU SwiGLU + 视觉 4 槽 `MLMultiArray` 复用池**：消除每前向 168 次冗余 Metal 派发与视频批量编码的重复缓冲区分配。
- **消除 `Qwen35.swift` 460 万元素 GPU→CPU→GPU 拷回**：改为仅收集序列级视觉掩码索引并纯 GPU 整行 scatter，数据传输量直降 2,048×。
- **ARM64 NEON `SIMD4<Int32>` 向量化 `PillowBicubic` + 融合 `resizeNormalizedCHW`**：严格保持与 Pillow 22-bit 定点系数逐比特一致，消除中间 RGBA 缓冲与二次遍历。
- **macOS 原生 `Vision.framework` ANE OCR 补盲**：无外挂 CC 字幕时自动采样最多 3 帧关键帧提取高清原画里的中英硬字幕与屏幕代码（均耗仅 ~6 mW），直接并入 `video_transcript` 检索通道。
- **向量库与存储全面重构**：`NativeVectorStore` 剥离 `video_frames`/`image_base64` 等瞬态大载荷、将 `preview_data_uri` 改为 Top-K 懒加载、改用 AMX BLAS `cblas_sgemv` + 有界 Top-K 选择与 500 条分块事务删除；`ServiceRouter` 增加入库去重跳过、128 槽查询向量 LRU 缓存、双模态 Batch=2 单次前向与空集合跳过。
- **Chrome 扩展前置过滤与安全加固**：扩展端新增 `16×16` 静止帧前置跳过（5 秒保底关键帧）与 320px 缩略图导出；修复 `serveStaticAsset` 静态目录穿越与硬编码路径、修复 `/api/embedding/v1/requests/:id` 取消路径截断、`watchDisconnect` 改为 kqueue 事件驱动；`build_native_service.sh` 支持自动原子同步至 `~/.local/share/indexed/bin/` 并签名。

#### English Release Notes (v0.16.0)
- **3-in-1 On-Chip ANE Fused MLP (`gate + up → SwiGLU → down_proj`)**: Packs `w_gate_up` and `w_down` into a single 64-byte-aligned two-chunk `weight_data.bin` accepted natively by Apple M3 (H15) `_ANEInMemoryModel`, keeping intermediate activations inside ANE SRAM and offloading 87.5% of the full 24-layer MLP to the ~3W ANE. Combined with Even/Odd Ping-Pong async IOSurface double-buffering and QoS 33 (`QOS_CLASS_USER_INTERACTIVE`), `surface_activation` drops from `188.18 ms` to `3.01 ms` with zero cosine drift (`0.3887 == 0.3887`).
- **Fused GPU SwiGLU Kernel & Pooled Vision `MLMultiArray`s**: Replaces 7 elementwise MLX ops per layer with 1 fused Metal kernel (168 fewer dispatches/pass) and reuses a 4-slot `MLMultiArray` pool for batch vision encoding.
- **Pure-GPU Multimodal Row Scatter (`Qwen35.swift`)**: Replaces the 4.6M-bool GPU→CPU→GPU index roundtrip with sequence-level token indices (2,048× less transfer, bit-exact).
- **ARM64 NEON `SIMD4<Int32>` `PillowBicubic` + Fused `resizeNormalizedCHW`**: Bit-exact 22-bit fixed-point bicubic resize fused directly with FP32 CHW normalization.
- **Native macOS `Vision.framework` ANE OCR Fallback**: Automatically extracts bilingual hard subtitles and on-screen code into `video_transcript` when no external CC exists (~6 mW average power).
- **Zero-Bloat `NativeVectorStore` & Hardened HTTP/Router**: Strips transient base64 media blobs on persist, lazily hydrates Top-K previews from SQLite (cutting resident metadata RAM >450×), switches vector scan to AMX `cblas_sgemv` + bounded Top-K, adds ingest dedup, 128-entry query LRU cache, Batch=2 dual-modality search, kqueue disconnect watching, path-traversal protection, and automatic non-TCC runtime binary sync.

</details>

<details>
<summary><b>历史基准对照 / Previous Benchmark (v0.14.8 vs v0.15.0)</b></summary>

| 性能指标 / Metrics | v0.14.8 (Node.js + IPC + zvec) | v0.15.0 (All-in-Swift Zero-Node) | 变化 / Delta |
| :--- | :--- | :--- | :--- |
| **端到端检索延迟 / End-to-End Search Latency** | 12.0 ms | **2.8 ms** | **-76.7% (4.28×)** |
| **10,000 向量检索耗时 / 10k Vector Scan Time** | 3.5 ms | **0.31 ms** | **-91.1% (11.3×)** |
| **服务冷启动时间 / Cold Startup Time** | 2,800 ms (2.8s) | **80 ms** | **-97.1% (35×)** |
| **常驻内存占用 / Resident Memory (RSS)** | ~480 MB (Node + Swift) | **~260 MB (Swift)** | **-220 MB (-45.8%)** |
| **外部运行时依赖 / Runtime Dependencies** | Node.js 20+, V8, zvec C++ | **macOS 原生库 (None external)** | **完全解耦 / Fully Decoupled** |

</details>

📦 **最新预编译插件开箱即用 / Ready-to-use Prebuilt Extension**：前往 [Releases 页面 / Releases Page](https://github.com/Z-tar/indexed/releases) 直接下载打包好的 `indexed-extension-0.16.1.zip` 即可使用。

---

**看过一次，就应该能再次找到。**

Indexed 把主动添加的本机图片、视频、文档，以及在 YouTube / Bilibili 主动采集的视频片段，变成可搜索的多模态资料库。用自然语言找画面、片段和文字，结果保留文件位置、原始链接、时间码与文字摘录，方便人和 AI Agent 回到来源。

当前为测试阶段，主要面向本机使用。浏览器插件提供预发布 ZIP；完整应用尚未提供签名、公证和自动升级的正式安装包。

## 能做什么

- **本机资料检索**：登记素材目录，索引图片、视频、纯文本、带文本层的 PDF 和 Word 文档。扫描版 PDF 暂不提供 OCR。
- **网页视频记忆**：Chrome 扩展在用户主动启用后采集视频画面及同期字幕；不作为视频下载器。
- **Dashboard、CLI 与 AI Skill**：共用应用服务和索引，让人和 Agent 检索同一份资料。
- **本地向量存储**：使用 zvec，按模型与向量空间隔离索引。
- **Apple 原生 embedding**：Swift helper 结合 Core ML 与 MLX，产品构建、模型准备和推理无需 Python、pip 或虚拟环境。

## 从源码启动

获取源码并启动：

```bash
git clone https://github.com/xiaotianfotos/indexed.git
cd indexed
npm ci
npm run build
./bin/indexed serve --open
```

以上为源码运行方式，使用 Node.js 20 或更新版本。

Dashboard 默认地址为 `http://127.0.0.1:18767`。首次启动后，先在“模型与数据库”完成 embedding 配置，再添加需要索引的素材目录。添加目录会开始扫描，可在“素材与扫描”中停止或关闭自动扫描。

可以使用下方的 Apple 原生后端，也可以配置外部 embedding 服务；后者会把处理的内容发送给你选择的服务。参考配置见 [config/indexed.example.json](config/indexed.example.json)。真实密钥只保存在本机配置中。

使用 `INDEXED_HOME` 可将配置、模型、数据和缓存放入指定的独立目录；请在配置与启动命令中保持一致。避免多个进程同时扫描同一个 zvec 目录。

## Apple Silicon 本地模型

当前真实模型验证设备为基础款 Apple M4 / macOS 26。其他芯片与系统版本尚需单独验证，尤其是编译后的 Core ML 模型与私有 ANE 路径。

在 Indexed 源码目录中构建原生 helper：

```bash
zsh native/apple-embedding/build_native_service.sh
```

模型与源码分开分发。使用 Indexed 专用的 **WeMM-Embedding-2B-Apple-Q8-G64** 模型包，约 2.50 GiB，包含 MLX Q8/G64 语言权重、Core ML 视觉编码器、tokenizer、模板及校验清单。这是基于 Tencent WeMM-Embedding-2B 的混合格式包，不能直接当作通用 mlx-lm 或 Transformers 模型使用。

模型已托管在 [魔搭 / ModelScope](https://modelscope.cn/models/xiaotianfotos/WeMM-Embedding-2B-Apple-Q8-G64)。下载完整文件并保留 `language/` 和 `vision/` 层级；校验清单也覆盖魔搭仓库的 `.gitattributes` 与 `configuration.json`。如通过 Git 获取，需取得实际 LFS 权重，并将文件导出到不含 `.git/` 的模型目录再校验。应用尚未实现自动下载。将下面的 `/path/to/model-package` 替换成该目录的绝对路径：

```bash
node scripts/prepare-apple-model-package.mjs --verify /path/to/model-package
./bin/indexed embedding configure \
  --binary "$PWD/native/apple-embedding/dist/apple-silicon/indexed-apple-embedding" \
  --model-package /path/to/model-package \
  --execution-mode B \
  --dimension 2048
./bin/indexed embedding validate --full
./bin/indexed embedding prepare
./bin/indexed serve --open
```

完整分发文件校验是上面的独立步骤；原生安装器另外校验 manifest 中的语言与视觉模型哈希。

| 模式 | 执行方式 | 定位 |
| --- | --- | --- |
| A | Core ML GPU 视觉 + MLX GPU 语言 | 性能基线 |
| B | 公开 Core ML CPU/ANE 视觉 + MLX GPU 语言 | 默认模式 |
| C | 在 B 的基础上，将部分语言 MLP 交给私有 ANE 路径 | 显式实验模式 |
| D | 在 C 的基础上，使用固定质量档案接管部分 GDN 计算 | 显式实验模式 |

A/B/C/D 共用一个模型包，均使用 Swift helper。Dashboard 的 A/C/D 入口需要开启实验选项；C/D 使用私有 Apple API，不能视为公开 API 支持承诺。实际设备路由与回退以诊断信息为准。

## Chrome 扩展与 Agent

从 [Releases](https://github.com/xiaotianfotos/indexed/releases) 下载 `indexed-extension-版本号.zip`，解压到一个固定目录。插件安装无需 Node.js 或自行编译：

1. 打开 Chrome 扩展管理页 `chrome://extensions`，开启“开发者模式”。
2. 点击“加载已解压的扩展程序”，选择解压后包含 `manifest.json` 的目录。
3. 在扩展设置中连接本机 Indexed 服务，在需要的视频上主动开启采集。

插件包不包含本机服务器、Apple 原生后端或模型；本机模式仍需按上方说明启动 Indexed。插件尚未上架 Chrome 商店，当前没有自动更新：将新版解压到原安装目录后，在扩展管理页点击重新加载。保留该目录及扩展的浏览器存储。

如需从源码构建，执行 `npm ci` 和 `npm run build` 后加载 `dist/extension/`。发行附件中的 `SHA256SUMS` 用于校验 ZIP。

CLI 示例：

```bash
./bin/indexed status
./bin/indexed assets libraries
./bin/indexed assets search "展示时间线编辑器的片段"
```

AI Agent 接口见 [Indexed Skill](skills/indexed/SKILL.md)。Skill 通过 CLI 调用应用服务，不承担应用运行时职责。

## 开发与数据边界

<details>
<summary>源码环境与按需依赖</summary>

- 源码运行使用 Node.js 20+，当前 GitHub CI 使用 Node.js 24。
- 视频处理使用 FFmpeg；带文本层的 PDF 提取使用 Poppler 的 `pdftotext`。这两个工具目前需要在本机另行准备，仅在使用对应功能时需要，纯文本检索无需安装。
- Apple 原生 helper 的源码构建需要支持 Swift 6.3 的 Xcode / Command Line Tools。
- 当前源码预览尚未提供统一打包这些依赖的安装程序。

</details>

应用代码使用 TypeScript；macOS helper 使用 Swift 与少量原生桥接。核心业务位于 `packages/core`，共享协议位于 `packages/contracts`，界面与 CLI 位于 `apps/`。

```bash
npm run check
npx playwright install chromium
npm run test:browser
```

修改原生 helper 后另运行 `npm run test:native`。默认原生协议测试使用合成输入，并不代表真实模型跨设备验收。当前 GitHub CI 执行 Ubuntu / Node.js 24 应用和浏览器检查；正式发行与完整硬件支持矩阵仍待完善。

维护者可运行 `npm run release:extension` 生成插件 ZIP 与校验文件。发布时，标签 `extension-v版本号` 必须匹配插件 manifest 的版本，并指向 `main` 已包含的提交。推送该标签会在检查通过后发布预发布版本；手动运行 Release 工作流并指定已有标签则创建草稿。流程不会覆盖已有 Release。

服务仅供本机使用。项目不会自动采集无关浏览内容；本地模式的索引和素材留在本机，外部模型或云存储的数据流取决于你启用的配置。

测试阶段不提供旧数据库迁移工具。遇到不兼容索引，请选择新的空存储目录并重新扫描；程序不会自动删除或改写旧目录。不同模型的 `embedding_space` 不能混用。

内部设计文档、基准报告和本地配置不随源码发布。根目录 README、许可证、第三方声明与功能性 Skill 保持公开。

历史 Python 服务、模型转换及离线参考工具已退出当前公开源码；现有模型包可直接由 Swift 后端加载。

## English

Indexed is a local-first multimodal search application for explicitly added images, videos, documents, and user-selected YouTube / Bilibili video captures. Results retain source paths, URLs, timestamps, and text passages for both people and AI agents.

This is an early source preview for local-machine use. Build with Node.js 20+ using `npm ci && npm run build`, then run `./bin/indexed serve --open`. Configure an embedding backend before scanning. Local vector storage uses zvec; external embedding services receive the content you choose to process.

The browser extension is also available as a preview ZIP on [Releases](https://github.com/xiaotianfotos/indexed/releases). Extract it, enable Developer mode at `chrome://extensions`, and load the directory containing `manifest.json`. No build tools are needed to install the ZIP. The local server and Apple models are separate; extension updates currently require replacing the extracted files and reloading the extension.

The Apple Silicon backend uses Swift, Core ML, and MLX without a Python product dependency. B is the default; A is a GPU baseline and C/D are explicit private-ANE experiments. Real-model validation currently covers base M4 on macOS 26. The dedicated approximately 2.50 GiB WeMM model package is available separately on [ModelScope](https://modelscope.cn/models/xiaotianfotos/WeMM-Embedding-2B-Apple-Q8-G64). Preserve its directory layout, download actual LFS weights, and export files without Git metadata before verification. Signed releases, automatic model downloads, and broader hardware validation are not yet available.

## 许可证 / License

Indexed 源码采用 [Apache-2.0](LICENSE)。模型权重、第三方代码与原生依赖保留各自许可证；请同时阅读 [NOTICE](NOTICE) 和 [原生依赖声明](native/apple-embedding/THIRD_PARTY_NOTICES.md)。

This project is a community implementation, not an official Tencent or Apple release.
