# l-test · Kukkiri 多卡视频修复

适用于一台 Linux 服务器上的多张 NVIDIA GPU。默认配置为 8 张 H100、LTX-2.5 22B Dev 原生 BF16、Kiyo v1.2 修复 LoRA 和 RF-DETR v2。先逐帧扫描并输出统计，再按工作量调度修复。程序保留完整视频，同时导出 **约 100 MB 一份、可独立播放的 MP4**。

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
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/check_model.py
```

默认下载约 42.02 GB 的官方非蒸馏 Dev BF16 Transformer，以及约 16.45 GB 的 Kiyo v1.2 配套文件，包含架构元数据、VAE、LoRA、提示向量及检测器。下载完成会校验 SHA-256。再次运行可续传或复验。已有官方 Dev 文件可先执行 `.venv/bin/python scripts/fetch_bf16.py --local /path/to/ltx-2.5-22b-dev-transformer-bf16.safetensors`。若需自定义权重盘，登录后在所有步骤前设置同一 `KUKKIRI_WEIGHTS_ROOT`。

**模型兼容性**：原版 Kiyo v1.2 使用蒸馏 INT8 底模。本项目的 BF16 组合是实验性移植。它从配套文件读取视频结构，从官方 Dev 文件严格匹配视频分支的浮点张量，再合并 Kiyo LoRA。未使用的音频分支无需加载，原音轨直接复制。保留 Kiyo 两步修复配置，关闭可选低精度内核。该组合不会静默回退到量化权重，实际画质需自行评估。脚本仅在自检时生成合成张量，测试检测器、真实模型前向和输出形状，不读取用户视频。

## 3. 放入视频并启动

将视频直接传到服务器的 `l-test/input/test.mp4`。也可以用其他文件名，不同任务使用不同的文件名主干。当前长片入口支持从 0 开始的整数恒定帧率、无旋转的 8 位限幅 yuv420p 单视频流，可带一条 AAC 音轨。支持无声视频。字幕和额外数据轨不包含在输出内。

以下命令从仓库根目录执行。默认用所有符合条件的区域跑 LTX，原版检测器标记的人脸区域会被过滤。无需 torchrun，也无需手动切成 8 份。

```bash
nohup .venv/bin/python -u bin/h100.py run input/test.mp4 --gpus 8 --precision bf16 --part-mb 100 > work/test.log 2>&1 &
tail -f work/test.log
```

`Ctrl+C` 退出 tail 不影响后台任务。若只想先拿统计，使用下面一组命令替代上面的一键运行。

```bash
.venv/bin/python bin/h100.py scan input/test.mp4 --gpus 8
.venv/bin/python bin/h100.py render input/test.mp4 --gpus 8 --precision bf16 --part-mb 100
```

- `frames` 是已扫描帧数，`restore` 是跟踪后需要处理的唯一帧数，`ltx` 是其中分给 LTX 的唯一帧数。多个区域和相邻窗口重叠会使 `ltx_with_overlap` 的帧次增加。
- 按 30 秒切分工作单元。每个进程绑定一张卡，分阶段加载模型并在该阶段复用。长片跨工作单元独立跟踪，目标跨段时可能出现轻微差异。保持原画面尺寸和帧率，视频统一重编码为 HEVC，默认 CRF 16。生成细节可能偏离原始内容。
- 可设置 `CUDA_VISIBLE_DEVICES` 指定可见设备。参数 `--gpus` 是卡数。模型不跨卡切分，短片的片段数少于卡数时不会占满所有卡。可选 `--compile` 开启 torch.compile，首次编译可能较慢。默认关闭以便排错。
- 如果明确选择 `--precision int8`，会改用原版 Kiyo 的蒸馏 INT8 计算，不能和同一任务已生成的 BF16 片段混用。规则网格物体素材可选 `--detector grid`，此模式不识别人脸。默认 `--detector rf` 适用于自动扫描。

## 4. 查看进度、暂停及续跑

前台运行时，终端自动显示 `tqdm`。扫描和修复各有一条进度条，主进程汇总各卡的帧数、速度、预计剩余时间和已完成分段。扫描条的 `ltx`、修复条的 `restored` 仅统计已经写入断点的分段。当前帧数还包括各卡正在处理的部分，恢复任务时从已确认的断点继续。模型下载与校验、成片合并、解码验证和下载分片也有进度提示。

使用 `nohup` 时默认保留逐段 JSON 日志。另开终端，在项目目录运行以下命令即可跟踪同一任务。文件名应和启动任务时一致。按 `Ctrl+C` 只退出监视，不会暂停处理。

```bash
.venv/bin/python bin/h100.py status input/test.mp4 --watch
```

新版在扫描和修复期间约每两秒更新 `status.json`，含 `frames_done`、`total_frames`、`percent`、`fps` 和 `eta_s`。刚启动或加载模型时 ETA 可能为空。旧任务仍可监视，按已完成分段显示。合并、校验和分片的细进度显示在原前台终端，监视命令显示对应阶段。可通过 `--progress on` 强制显示，或用 `--progress off` 关闭。独立下载、分片脚本使用环境变量 `LTEST_PROGRESS=auto|on|off`。

只查看一次状态或请求暂停可分别执行以下命令。

```bash
.venv/bin/python bin/h100.py status input/test.mp4
.venv/bin/python bin/h100.py pause input/test.mp4
```

暂停会等待已派发的分段完成。暂停或服务器重启后，重新执行相同的 `run` 命令。程序按文件摘要、分段设置及渲染配置校验断点，跳过已完成片段。每段通过校验后会立即删除对应遮罩和中间缓存。保留已编码的分段用于断点恢复，完整成片通过帧数、时长、AAC 载荷和解码验证后释放。请勿在运行时删除 `work/test/`。

## 5. 下载

| 路径 | 用途 |
|---|---|
| `output/test.mp4` | 完整成片 |
| `output/test-parts/part-0001.mp4`、`part-0002.mp4` … | 按时间顺序排列的独立 MP4 |
| `output/test-parts/manifest.json` | 每份的字节数、帧数、时长和 SHA-256 |
| `work/test/status.json`、`work/test/plan.json` | 任务进度和分段统计，仅保存在服务器 |

分片目标是 100,000,000 字节，切点对齐关键帧，大小可能略有浮动，最后一份可以更小。这些 MP4 可直接播放。下载分片不再转码。如需补回缺件，可执行以下命令。

```bash
.venv/bin/python bin/split_downloads.py output/test.mp4 output/test-parts --target-mb 100
```

## 来源与测试

基于 [iXerol/kukkiri-mlx v0.1.3](https://github.com/iXerol/kukkiri-mlx/tree/f21e08cda45af1ef475d94453cff55369a15a667) 和 [treehog2/kukkiri](https://github.com/treehog2/kukkiri)。本地分支增加了规则网格检测、长视频调度、CPU HEVC、原生 BF16 加载和按大小导出。保留 [GPL-3.0](LICENSE)、[附加许可](LICENSE-EXCEPTION.md) 和[第三方声明](NOTICE.md)。权重单独下载，受各自许可约束。

可用 `.venv/bin/python tests/test_server.py -v` 运行合成视频调度与封装测试，使用 `.venv/bin/python tests/test_bf16.py -v` 做小张量测试。这些测试不代表实际 H100 推理通过，请执行上面的单卡自检。
