# l-test · Kukkiri 多卡视频修复

适用于一台 Linux 服务器上的多张 NVIDIA GPU。默认配置为 8 张 H100、LTX-2.5 22B Dev 原生 BF16、Kiyo v1.2 修复 LoRA 和 RF-DETR v2。先逐帧扫描，再将就绪窗口分给空闲的卡。单卡默认最多同时对两个窗口做 Transformer 推理。程序保留完整视频，同时导出 **约 100 MB 一份、可独立播放的 MP4**。

该仓库公开可见。把有权处理的素材直接传到自己的服务器，视频、权重、访问令牌和检测结果都不要提交到 Git。

## 1. 安装

使用 Linux、Python 3.12、带 libx265 的 FFmpeg 6+ 和 ffprobe。安装脚本复用项目中的 `.venv`，若不存在则新建。建议使用本地 NVMe，给权重预留约 59 GB，另留 Python 环境、输入文件、至少两份成片及临时封装所需的空间。8 卡建议配备 128 GB 以上主机内存。H100 缺少 NVENC，视频解码和 HEVC 编码使用 CPU。

安装脚本按驱动选择 [PyTorch 官方构建](https://pytorch.org/get-started/previous-versions/#v2140)。驱动 580 及以上默认选 `cu130`，550.90.07 默认选 `cu126`。驱动版本只用于选包，安装结束仍实测 GPU 运算。可以用 `LTEST_CUDA=cu126 bash scripts/setup.sh` 或 `LTEST_CUDA=cu130 bash scripts/setup.sh` 显式指定。旧驱动使用 CUDA 12.x 时建议保留默认的非编译模式，参见 [NVIDIA 兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。

Ubuntu 24.04 可先装系统依赖。已是 root 时可以去掉 sudo。

```bash
sudo apt-get update
sudo apt-get install -y git ffmpeg build-essential python3.12 python3.12-venv python3.12-dev
git clone https://github.com/Kidand/l-test.git
cd l-test
nvidia-smi
bash scripts/setup.sh
.venv/bin/python scripts/check_gpu.py --expect 8
```

## 2. 模型下载与单卡自检

先登录 [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)，阅读并接受模型访问条件。在服务器上用同一账号的只读 Token 进行交互式登录。不要把 Token 写进命令、Git 配置或仓库。

```bash
.venv/bin/hf auth login
bash scripts/download-models.sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/check_model.py --batch-size 2 --frames 96
```

默认下载约 42.02 GB 的官方非蒸馏 Dev BF16 Transformer，以及约 16.45 GB 的 Kiyo v1.2 配套文件，包含架构元数据、VAE、LoRA、提示向量及检测器。下载完成会校验 SHA-256。再次运行可续传或复验。已有官方 Dev 文件可先执行 `.venv/bin/python scripts/fetch_bf16.py --local /path/to/ltx-2.5-22b-dev-transformer-bf16.safetensors`。若需自定义权重盘，登录后在所有步骤前设置同一 `KUKKIRI_WEIGHTS_ROOT`。

**模型兼容性**：原版 Kiyo v1.2 使用蒸馏 INT8 底模。本项目的 BF16 组合是实验性移植。它从配套文件读取视频结构，从官方 Dev 文件严格匹配视频分支的浮点张量，再合并 Kiyo LoRA。未使用的音频分支无需加载，原音轨直接复制。保留 Kiyo 两步修复配置，关闭可选低精度内核。该组合不会静默回退到量化权重，实际画质需自行评估。脚本仅在自检时生成合成张量，测试检测器、真实模型前向和输出形状，不读取用户视频。

自检会用合成输入比较首窗和续窗的单窗、批量输出，报告耗时、MAE、最大误差、PSNR。默认省略 `--frames` 时只测 17 帧。96 帧更接近生产负载。MAE 超过 2 个灰度级或 PSNR 低于 35 dB 时自检返回失败，建议先用 `--batch-size 1`。这是差异告警，不能保证任意素材的感知质量或逐像素一致。真实 BF16 推理、显存及吞吐请在目标 GPU 上验证。

## 3. 放入视频并启动

### 把同一视频的 27 个上传分片作为一个任务

把 `part-0001.mp4` 至 `part-0027.mp4` 放在仓库的 `input/` 目录中。原始切片清单 `manifest.json` 和 `SHA256SUMS` 可一起放入，检测到后会自动核对。不要同时运行逐文件循环。下面的命令从仓库根目录启动一个任务，输出主干为 `full-v2`。

```bash
nohup .venv/bin/python -u bin/h100.py run input/ --expected-parts 27 --job-name full-v2 \
  --gpus 8 --precision bf16 --scheduler window --batch-size 2 --encoders 4 --part-mb 100 \
  >> work/full-v2.log 2>&1 &
.venv/bin/python bin/h100.py status input/ --job-name full-v2 --watch
```

- 目录模式按编号顺序读取从 0001 开始的连续分片。缺号、重复、文件校验失败或音视频时间轴异常都会阻止启动。若清单缺失，使用 `--expected-parts` 可发现尾部漏传。可按实际数量调整该参数。
- 分片应来自同一视频，视频参数一致，每片从零时间戳的关键帧开始。支持整数恒定帧率的 HEVC 或 H.264 和可选的连续 AAC 包。各自重新编码、各带编码器延迟的独立视频可能无法合并。
- 程序无转码地拼接压缩数据包，按帧数和音频采样数分别接续时间戳，并核验包内容和顺序。全片共用一份扫描计划和一组常驻推理进程。每张参与推理的卡在本轮修复阶段只加载一次 LTX。窗口可以跨上传分片，常规的 30 秒分段和切场逻辑照常生效。
- 为 `work/full-v2/input.mp4` 额外预留约等于全部输入之和的空间。暂停时保留已校验的临时合并文件，完整成片及下载分片校验成功后自动清理。上传原件保留。用 `pause input/ --job-name full-v2` 暂停，重启时重复相同的运行命令。
- 完整成片为 `output/full-v2.mp4`。下载目录只有一份 `output/full-v2-parts/`，按整片时间从 `part-0001.mp4` 连续编号，附 `manifest.json`。每份约 100 MB，数量由成片码率和关键帧决定。复检使用整片时间轴，结果见 `work/full-v2/residuals.csv`。

### 单个视频文件

将视频直接传到服务器的 `l-test/input/test.mp4`。也可以用其他文件名，不同任务使用不同的文件名主干。当前长片入口支持从 0 开始的整数恒定帧率、无旋转的 8 位限幅 yuv420p 单视频流，可带一条 AAC 音轨。支持无声视频。字幕和额外数据轨不包含在输出内。

以下命令从仓库根目录执行。H100 入口将 RF-DETR 的普通马赛克与人脸马赛克候选统一送入跟踪和修复，不再按人脸标签排除整条轨迹。模型生成的细节可能失真，不能用于确认真实身份。无需 torchrun，也无需手动切成 8 份。

```bash
nohup .venv/bin/python -u bin/h100.py run input/test.mp4 --gpus 8 --precision bf16 \
  --scheduler window --batch-size 2 --encoders 4 --part-mb 100 > work/test.log 2>&1 &
tail -f work/test.log
```

`Ctrl+C` 退出 tail 不影响后台任务。若只想先拿统计，使用下面一组命令替代上面的一键运行。

```bash
.venv/bin/python bin/h100.py scan input/test.mp4 --gpus 8
.venv/bin/python bin/h100.py render input/test.mp4 --gpus 8 --precision bf16 --part-mb 100
```

- `frames` 是已扫描帧数，`restore` 是跟踪后需要处理的唯一帧数，`ltx` 是其中分给 LTX 的唯一帧数。多个区域和相邻窗口重叠会使 `ltx_with_overlap` 的帧次增加。
- 30 秒分段用于扫描、编码与断点。跨分段独立跟踪，目标跨段时可能出现轻微差异。保持原画面尺寸和帧率，视频统一重编码为 HEVC，默认 CRF 16。生成细节可能偏离原始内容。
- 可设置 `CUDA_VISIBLE_DEVICES` 指定可见设备。参数 `--gpus` 是卡数。每个进程绑定一张卡并复用模型。可选 `--compile` 开启 torch.compile，首次编译可能较慢。默认关闭以便排错。
- 如果明确选择 `--precision int8`，会改用原版 Kiyo 的蒸馏 INT8 计算，不能和同一任务已生成的 BF16 片段混用。规则网格物体素材可选 `--detector grid`，此模式不识别人脸。默认 `--detector rf` 适用于自动扫描。

### 多区域检测与旧任务重跑

扫描版本已升级。新版不会复用旧版的遮罩、窗口或成片。对同一输入文件重跑时，用 `--job-name` 指定新任务名，可避免复制输入和覆盖旧结果。暂停、续跑、分步执行以及查看进度时沿用同一任务名。

```bash
.venv/bin/python bin/h100.py run input/test.mp4 --job-name test-v2 --gpus 8 \
  --precision bf16 --scheduler window --batch-size 2 --part-mb 100
.venv/bin/python bin/h100.py status input/test.mp4 --job-name test-v2 --watch
```

- 默认 `--detector rf --rf-tiles` 在每一帧跑全图和 4 个重叠分块。FFmpeg 解码一次，直接从原图缩放出两种尺寸。分块来自 640×640 图的四角，每块 384×384，相邻分块交叠 128 像素。跨边界的候选按遮罩拼合和去重。轻微相交的区域可以形成独立轨迹，短暂漏检会按运动和缩放插值遮罩。分段边界与切场处重置跟踪。
- 每帧有 5 个检测输入，扫描和复检会更耗时。如需对照，可用 `--no-rf-tiles` 只做全图检测。环境变量 `KUKKIRI_RF_BATCH` 控制每批检测输入数，默认 32。LTX 精度和批大小由独立参数控制。更改检测设置需换任务名。
- `plan.json` 的 `detected_regions` 为检测出的区域总次数，`planned_regions` 和 `ltx_regions` 按轨迹和帧去重，`multi_region_frames` 为同时安排两个及以上区域的帧数，`max_regions` 为单帧最多区域数。举例来说，两个区域同时持续 100 帧，均走 LTX，`ltx` 为 100，`ltx_regions` 为 200。
- `regions.json` 记录实际贴回情况。`blended_regions` 只计合并重叠窗口后有效贴回权重大于零的区域次数，`empty_alpha_regions` 表示权重全零，缺失推理结果会触发错误。区域有有效权重仍无法保证视觉效果。每段 `tracks` 中的帧号相对于分段起点，区间含起点、不含终点。
- 完整 MP4 与下载分片通过验证后，默认 `--recheck` 在成片上用相同检测配置逐帧复检，包括之前跳过的帧。可先下载分片。复检单独保存断点和 GPU 统计，不会再次生成或修改视频。用 `--no-recheck` 可跳过此步骤，之后去掉该参数重复同一条命令即可补检。
- `residuals.csv` 中 `continuous` 表示同一场景连续至少两帧检出候选，`isolated` 表示单帧命中。复检按实际检测统计，不计插值帧。时间区间使用全片时间，含起点、不含终点。疑似残留可能是误检，同一检测器也可能重复漏检。报告不保存画面和坐标。

### 窗口调度和批大小

- `--scheduler auto` 在 BF16 且 `--ltx-min-size 0` 时采用窗口调度，这是默认值。混合轻量模型或 INT8 的任务自动使用原分段调度。可用 `--scheduler segment` 复现旧调度。
- 在窗口模式下，调度器优先让空闲卡领到任务。不同分段、不同目标的窗口可以并发。同一轨迹的续窗必须等待前序结果，使用原始 96 帧窗口、12 帧重叠和 9 帧重投影参考。没有足够的独立任务时，加载阶段、片尾或单条长轨迹仍可能出现空闲。
- 每张卡并行预取多批裁剪输入，只将按 LTX 原有规则补齐到同一长度、参考条件布局一致的窗口沿批维度合并。每窗独立补至 `8k+1` 帧并按原始长度输出，例如 95 帧和 96 帧均补到 97 帧。VAE 仍逐窗编解码，去噪器按批执行，随机种子、两步采样、BF16 路径、512² 画布、羽化和输出编码设置保持不变。显存不足只缩小该卡批次重试，单窗仍失败时保留断点并报错。
- `--batch-size` 允许 1–8。建议先用 2，显存有余量且就绪队列充足时再实测 4。批量越大不一定越快。比较时使用相同素材、不同输入文件名主干，避免复用旧结果。若要避免批量计算引入舍入差异，可保留窗口调度并用 `--batch-size 1`。
- 默认按容器的 CPU 配额估算编码进程数，最多自动启动 16 个。可用 `--encoders` 显式指定。每个编码进程默认用 2 个贴回线程，按原帧序写入 x265。每个窗口的缓存映射按需读取，避免复制整窗。分段贴回和编码与 GPU 推理并行。
- `--input-workers` 控制每卡读入窗口和准备参考帧的线程数，默认根据 CPU 配额选 1 或 2。`--prefetch 3` 允许每卡最多有 3 批在途，含当前批。可兼容的相邻窗口会复用本卡解码管道和重叠帧，未命中时依旧精确寻址。调度器会尽早完成先加入的分段，让编码及时启动。
- `--window-cache-gib 24` 是默认无损窗口预算。输入窗口缓存和推理结果共用这一上限。分段推理结束后释放对应的输入缓存，分段编码校验后释放推理结果。另需为完整源视频副本、在途批次、模型、进程内存和已编码分段预留空间。增大预算可以减少等待，但无法消除长时间的编码积压。

### 输入准备和 CUDA 传输

- 默认 `--input-mode auto`。指定 `--window-cache-dir` 后，对窗口密集的分段只启动一次 FFmpeg，按时间顺序解码并给各个区域生成 512² 的无损 BGR 输入。重叠窗口共用同一批源帧。续窗保留未缩放的参考区域，待前驱结果写完再做投影。已命中断点的窗口跳过准备。
- `--input-mode segment` 允许在普通工作盘上使用分段解码。`--input-mode window` 保持原有的按需解码。自动模式会把稀疏分段分给按需路径。若没有足够预算同时保存该段输入和结果，程序也会按需解码。临时输入在正常退出或暂停时清理。
- `--segment-workers` 控制整机同时准备分段的进程数，默认按 CPU 配额和卡数选择，自动值上限 12。模型加载可以和首批分段解码重叠。提高这个值会增加 CPU、内存和临时盘压力。
- `--cuda-overlap` 默认开启。每批像素和参考帧一次打包到锁页内存，在独立 CUDA 流上传。BF16 常驻模型可在下一窗 VAE 解码时回传上一窗结果，整批确认数值有效后再异步写入文件。依赖该批的窗口仍会等待写入成功。锁页内存不足时回退到同步路径。可用 `--no-cuda-overlap` 对照测试。
- 空闲卡上可用以下命令检查异步路径与同步参考的差异。前两条仅用合成张量，最后一条需要已下载的模型。测试时不要和生产任务共用 GPU。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tests/test_cuda_transfer.py -v
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tests/test_ltx_output.py -v
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/check_model.py --batch-size 2 --frames 96 --mixed-lengths
```

### 大内存八卡服务器

以下示例适合约 180 个可用 CPU 核心、8 张 H100、内存宽裕的单机。先检查 `df -h /dev/shm` 和容器内存配额。共享内存中的文件会消耗主机内存。空间不足时改用本地 NVMe 绝对路径，或省略 `--window-cache-dir` 继续使用工作目录。先安全暂停正在运行的旧进程，等待任务锁释放后再切换代码，沿用原任务名和输入。

```bash
.venv/bin/python -u bin/h100.py run input/ --expected-parts 27 --job-name full-v2 \
  --gpus 8 --precision bf16 --scheduler window --batch-size 2 --input-workers 2 --prefetch 3 \
  --input-mode auto --segment-workers 12 --cuda-overlap \
  --encoders 14 --replay-threads 2 --x265-pools 4 --window-cache-dir /dev/shm \
  --window-cache-gib 160 --part-mb 100 --progress on
```

快速缓存使用私有子目录，内有源视频的临时副本与未编码的窗口。程序先校验源副本的 SHA-256，优先复用工作目录下的原有窗口。已编码分段和扫描记录始终保留在工作目录，按原有规则清理。正常暂停会删除源副本，保留未提交分段的窗口。续跑请沿用同一个缓存路径。重启服务器可能清空共享内存，此时只需重算丢失的窗口。异常掉电或强制杀进程可能留下临时文件。

`--x265-pools` 只调节每个编码进程的 x265 工作线程数，默认 2。CRF、预设、帧线程、画面尺寸及 LTX 推理配置不变。不要把每卡输入线程和编码进程同时加到最大，CPU 或存储饱和时增加并发可能拖慢整片。

## 4. 查看进度、暂停及续跑

修复时可在另一终端查看每张卡的实时统计。扫描和复检期间分别将文件名换为 `gpu-scan.json` 与 `gpu-recheck.json`。这些文件按阶段保存在对应的任务目录，每秒左右刷新，阶段结束后保留本次运行的汇总。该命令不读取视频。

```bash
.venv/bin/python bin/gpu_stats.py work/test/gpu-render.json --watch
```

`Util%`、`Avg%`、`Peak%` 是 nvidia-smi 的整卡采样值，包含空闲期和同卡其他程序。`MiB-peak` 是采样显存峰值。若采样不可用会显示 `-`，计时仍然可用。`LTX(s)` 是窗口模式下推理的累计墙钟秒数，`s/win` 是摊到每窗的时间，`Avg-B` 是实际平均批大小。JSON 中 `by_kind` 分别记录加载、输入准备、推理及写缓存时间。输入预取可与推理重叠，`Work(s)` 是任务耗时之和，不能直接当作整机耗时。中断后续跑会重新统计本轮的 GPU 数据，已完成工作仍按断点计算。

窗口调度还会报告以下指标。各环节可以重叠，不能相加后当作总耗时。

- `Active%` 是本卡第一次推理开始到最后一次已完成推理结束之间的平均利用率。`LTX%` 是该区间内推理墙钟时间的占比。`Avg%` 仍统计整个阶段，包含加载和等待最终编码的时间。
- `PrepWait(s)` 是 GPU 工作进程实际阻塞等待输入的秒数，`QueueWait(s)` 是两批之间等待调度的秒数。它们在批次完成时计入统计。`Since(s)` 是距最近一次已报告推理结束的时间，阶段完成后显示为 `Tail(s)`。
- `status.json` 在修复期间报告 `ready_windows`、`inflight_batches`、`queued_for_encoding`、`encoding_segments`、`cache_reserved_gib` 和 `cache_wait_s`。若队列空且持续等待缓存，先检查编码并发和临时盘。若队列充足但输入等待长，优先调节输入并发。
- `gpu-render.json` 的每卡 `pipeline` 字段和 `gpu_stats.py` 第三张表展示上传量、锁页打包及提交时间、回退次数，以及 VAE 编码、DiT 去噪、VAE 解码、回传的累计 CUDA 秒数。打包时间含 CPU 复制。异步回传能与计算重叠，不能将这些数据相加作为总时长。可用 `KUKKIRI_LTX_PROFILE=0` 关闭 CUDA 事件计时。
- `prepared_segments`、`prepared_windows` 分别是已准备的分段和窗口数，`segment_decode_frames` 是这些分段实际解码的源帧数，`segment_window_frames` 包含多轨和重叠的帧次。`decoder_starts` 和 `decoder_hits` 只统计按需路径。`input_budget_fallbacks` 记录因缓存预算不足而改为按需解码的段数。
- `render-timing.json` 保存本轮队列、解码器复用、预算和等待汇总。`regions.json` 中每段的 `replay_timing` 区分解码读取、窗口打开、贴回线程累计耗时、写管道阻塞与关闭编码器的时间。已完成分段的统计包含重启前保留的记录。

前台运行时，终端自动显示 `tqdm`。扫描、修复和复检各有一条进度条，主进程汇总各卡的帧数、速度、预计剩余时间和已完成分段。扫描条的 `ltx`、修复条的 `restored` 仅统计已经写入断点的分段。当前帧数还包括各卡正在处理的部分，恢复任务时从已确认的断点继续。模型下载与校验、成片合并、解码验证和下载分片也有进度提示。

使用 `nohup` 时默认保留逐段 JSON 日志。另开终端，在项目目录运行以下命令即可跟踪同一任务。文件名应和启动任务时一致。按 `Ctrl+C` 只退出监视，不会暂停处理。

```bash
.venv/bin/python bin/h100.py status input/test.mp4 --watch
```

新版在扫描、修复和复检期间约每两秒更新 `status.json`，含 `frames_done`、`total_frames`、`percent`、`fps` 和 `eta_s`。刚启动或加载模型时 ETA 可能为空。旧任务仍可监视，按已完成分段显示。合并、校验和分片的细进度显示在原前台终端，监视命令显示对应阶段。可通过 `--progress on` 强制显示，或用 `--progress off` 关闭。独立下载、分片脚本使用环境变量 `LTEST_PROGRESS=auto|on|off`。

只查看一次状态或请求暂停可分别执行以下命令。

```bash
.venv/bin/python bin/h100.py status input/test.mp4
.venv/bin/python bin/h100.py pause input/test.mp4
```

暂停会等待已派发的窗口和编码任务完成。暂停或服务器重启后，重新执行相同的 `run` 命令。程序校验输入与配置，跳过已提交的分段，复用校验通过且前序有效的窗口。窗口结果在 `work/test/windows/` 中以无损 uint8 BGR 缓存，含私人画面，请保护此目录。分段通过校验后删除对应遮罩和窗口缓存。已编码的分段在完整成片通过帧数、时长、AAC 载荷和解码验证后释放。不要在运行时修改代码或删除工作目录。

## 5. 下载

| 路径 | 用途 |
|---|---|
| `output/test.mp4` | 完整成片 |
| `output/test-parts/part-0001.mp4`、`part-0002.mp4` … | 按时间顺序排列的独立 MP4 |
| `output/test-parts/manifest.json` | 每份的字节数、帧数、时长和 SHA-256 |
| `work/test/status.json`、`work/test/plan.json` | 任务进度和分段统计，仅保存在服务器 |
| `work/test/regions.json` | 按分段、轨迹记录计划和有效贴回次数 |
| `work/test/residuals.csv`、`work/test/residuals.json` | 疑似残留时间区间及复检统计 |

若设置了 `--job-name test-v2`，上表中的 `test` 相应变为 `test-v2`。分片目标是 100,000,000 字节，切点对齐关键帧，大小可能略有浮动，最后一份可以更小。这些 MP4 可直接播放。下载分片不再转码。如需补回缺件，可执行以下命令。

```bash
.venv/bin/python bin/split_downloads.py output/test.mp4 output/test-parts --target-mb 100
```

## 来源与测试

基于 [iXerol/kukkiri-mlx v0.1.3](https://github.com/iXerol/kukkiri-mlx/tree/f21e08cda45af1ef475d94453cff55369a15a667) 和 [treehog2/kukkiri](https://github.com/treehog2/kukkiri)。本地分支增加了规则网格检测、长视频调度、CPU HEVC、原生 BF16 加载和按大小导出。保留 [GPL-3.0](LICENSE)、[附加许可](LICENSE-EXCEPTION.md) 和[第三方声明](NOTICE.md)。权重单独下载，受各自许可约束。

可用 `.venv/bin/python tests/test_server.py -v` 运行合成视频调度与封装测试，使用 `.venv/bin/python tests/test_bf16.py -v` 做小张量测试。这些测试不代表实际 H100 推理通过，请执行上面的单卡自检。
