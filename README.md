# π0.5 for Piper：双臂机械臂适配

源码：[CORAZON1823/pi05-piper](https://github.com/CORAZON1823/pi05-piper) · 数据集：[Corazon123456/glue_stick_handover_50_v1](https://huggingface.co/datasets/Corazon123456/glue_stick_handover_50_v1)

基于 [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi) 的Piper双臂适配。
提供Piper数据配置、LoRA训练命令和ROS实机部署（同步/RTC）。
上游固定版本：`215abfb217dbac7d5f1273282331b9b1866c0479`。
[官方原始说明](README_UPSTREAM.md) · [数据准备](#数据准备) · [任务与实验报告](docs/glue_stick_handover.md)

## 包含什么

- 官方模型、LoRA和训练实现。
- 一个Piper训练配置：`pi05_piper_gluestick_lora`。
- ROS观察/控制接口、普通同步推理和推理时RTC。
- Hugging Face胶棒数据集的LeRobot v2.1训练配置。
- RTC算法和模拟通信的自动化回归测试。

## 胶棒交接实验

任务为左臂抓取胶棒、交给右臂，再由右臂放回桌面。以释放、撤离后胶棒直立作为任务成功标准，
完成释放后倾倒记为部分完成。普通推理与RTC各10次的设置、逐次结果和统计见[任务与实验报告](docs/glue_stick_handover.md)。

[观看π0.5双臂胶棒交接演示](media/videos/pi05_glue_stick_handover.mp4)（约41秒）。

## 数据与机器人约定

| 项目 | 本适配 |
|---|---|
| 相机 | 前视、左腕、右腕RGB；ROS输入640×480 rgb8 |
| 状态/动作 | 左6关节+左夹爪+右6关节+右夹爪，共14维 |
| 数值 | 原生绝对关节目标（弧度）、夹爪开度（米） |
| 预测长度 | 32步 |
| 部署目标频率 | 30Hz |
| 同步重规划 | 默认每16个动作点 |
| RTC重规划 | 最少16个控制步后发起下一次预测，按实际延迟对齐 |
| 数据集 | 50条×750帧，37,500帧；图像224×224无损PNG嵌入Parquet |

数据位于同级项目 `glue-stick-handover-dataset/lerobot/Corazon123456/glue_stick_handover_50_v1/`，约4.76GiB。
全部50条用于训练。校验清单位于数据集项目的 `lerobot_manifest.json`。

任务文本：

> Pick up the glue stick with the left gripper, hand it over to the right gripper, and place it back on the table.

## 数据准备

源码、说明和演示视频发布到GitHub。胶棒交接数据集发布到Hugging Face Dataset仓库，
包含供ACT使用的HDF5和供π0.5使用的LeRobot两种格式。
将三个项目放在同一级目录：

```text
workspace/
├── ACT-piper/
├── pi05-piper/
└── glue-stick-handover-dataset/
    ├── hdf5/glue_handover/
    └── lerobot/Corazon123456/glue_stick_handover_50_v1/
```

`source examples/piper/env.sh` 默认从同级数据集项目的 `lerobot/` 读取数据。自定义路径时：

```bash
export PIPER_DATA_HOME=/path/to/glue-stick-handover-dataset/lerobot
source examples/piper/env.sh
```

Hugging Face上的LeRobot文件放在数据集仓库根目录 `data/`、`meta/`。
安装下面的模型环境后，在pi05-piper根目录下载到本地默认位置：

```bash
source examples/piper/env.sh
piper_dataset_repo=Corazon123456/glue_stick_handover_50_v1
uv run huggingface-cli download "$piper_dataset_repo" --repo-type dataset \
  --include "data/**" "meta/**" \
  --local-dir "$HF_LEROBOT_HOME/Corazon123456/glue_stick_handover_50_v1"
```

数据集发布地址：[Corazon123456/glue_stick_handover_50_v1](https://huggingface.co/datasets/Corazon123456/glue_stick_handover_50_v1)。

## 已训练模型

胶棒模型权重通过Hugging Face Model仓库单独发布。推理包包含：

```text
29999/
├── params/
└── assets/Corazon123456/glue_stick_handover_50_v1/norm_stats.json
```

模型发布地址：[Corazon123456/pi05-piper-gluestick](https://huggingface.co/Corazon123456/pi05-piper-gluestick)。安装模型环境后，在pi05-piper根目录运行：

```bash
piper_model_repo=Corazon123456/pi05-piper-gluestick
uv run huggingface-cli download "$piper_model_repo" \
  --local-dir checkpoints/pi05_piper_gluestick_lora/glue_stick_run03_b16_direct/29999
```

下面的推理命令使用此下载位置。自行训练时，将PIPER_CHECKPOINT设置为自己的训练输出目录。

## 1. 安装模型环境

Linux、CUDA GPU；模型环境沿用上游依赖。机器人侧采用ROS1 Noetic及对应Python环境。

```bash
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
source examples/piper/env.sh
```

依赖安装详见[官方环境说明](README_UPSTREAM.md)。数据下载与校验方式见独立数据集项目的README。

## 2. 直接用官方入口训练

在仓库根目录运行：

```bash
source examples/piper/env.sh
uv run scripts/compute_norm_stats.py --config-name pi05_piper_gluestick_lora
uv run scripts/train.py pi05_piper_gluestick_lora \
  --exp-name piper_gluestick_b16 \
  --batch-size 16 \
  --num-train-steps 30000
```

配置为普通LoRA，沿用官方冻结规则、flow loss及学习率/优化器默认设置，EMA关闭。
首次训练会下载官方pi05_base初始化权重。

训练中断后，在同一训练命令末尾加 `--resume`：

```bash
uv run scripts/train.py pi05_piper_gluestick_lora \
  --exp-name piper_gluestick_b16 \
  --batch-size 16 \
  --num-train-steps 30000 \
  --resume
```

断点恢复使用官方实现。归一化统计在 `assets/pi05_piper_gluestick_lora/`，
checkpoint在 `checkpoints/pi05_piper_gluestick_lora/piper_gluestick_b16/`。
默认从数据集任务字段读取文本；要适配别的Piper任务，应更新repo_id/数据和任务描述。

## 3. 准备Piper硬件与ROS

先配置CAN并启动Piper机械臂驱动和相机驱动。
机械臂驱动使用自主控制模式`mode=1`接收下面的两个目标话题。
启动推理前，先结束录制用的`mode=0`遥操节点和其他控制指令发布程序。

| 接口 | 话题 | 类型/要求 |
|---|---|---|
| 前视 | /camera_f/color/image_raw | sensor_msgs/Image，640×480 rgb8 |
| 左腕 | /camera_l/color/image_raw | 同上 |
| 右腕 | /camera_r/color/image_raw | 同上 |
| 左从臂反馈 | /puppet/joint_left | sensor_msgs/JointState，7个position |
| 右从臂反馈 | /puppet/joint_right | 同上 |
| 左目标 | /master/joint_left | sensor_msgs/JointState，左6关节+夹爪 |
| 右目标 | /master/joint_right | 同上 |

启动好硬件驱动和相机，按设备自己的回位工具回到示范起点，摆好物体。
告诉启动脚本使用哪套ROS环境。例如：

```bash
export PIPER_ROS_SETUP=/path/to/your/catkin_ws/devel/setup.bash
export PIPER_ROS_PYTHON=/usr/bin/python3
```

该setup应包含rospy、cv_bridge及机器人消息定义所需路径。
若用Conda运行ROS，PIPER_ROS_PYTHON应指定那套兼容ROS的Python绝对路径。
模型客户端自动使用本仓库.venv，与ROS环境分离。
ros_sensors.py当前要求相机和关节数据新鲜且同步，并检查目标话题的发布者和mode=1订阅者。
使用其他Piper驱动时，按其参数命名调整ros_sensors.py中的模式检查。

## 4. 普通同步推理

模型终端，先配置自己的已训练权重：

```bash
source examples/piper/env.sh
export PIPER_CHECKPOINT="$PWD/checkpoints/pi05_piper_gluestick_lora/glue_stick_run03_b16_direct/29999"
uv run scripts/serve_policy.py --port=8000 \
  policy:checkpoint \
  --policy.config=pi05_piper_gluestick_lora \
  --policy.dir="$PIPER_CHECKPOINT"
```

操作终端（同样在仓库根目录，并配置ROS环境）：

```bash
bash examples/piper/infer.sh --execute --steps 0 --chunk-steps 16
```

此命令会控制机械臂，持续执行至Ctrl+C。
`--prompt '任务文本'`可显式指定送给模型的指令；更换任务通常还需配套数据/模型。

## 5. RTC推理

停止普通模型服务和执行客户端，使用同一checkpoint启动RTC服务：

```bash
source examples/piper/env.sh
export PIPER_CHECKPOINT="$PWD/checkpoints/pi05_piper_gluestick_lora/glue_stick_run03_b16_direct/29999"
uv run examples/piper/serve_rtc.py --checkpoint "$PIPER_CHECKPOINT"
```

服务从独立数据集项目的LeRobot数据读取首条观察预热；`--warmup-dataset`可指定具体数据集目录。
等待RTC READY与server listening后，在操作终端启动：

```bash
bash examples/piper/infer_rtc.sh --execute --steps 0 --min-execute-steps 16
```

RTC在独立线程继续发布旧队列动作，在模型采样中使用VJP引导和指数软掩码，并按已执行控制步对齐新计划。
RTC复用同一份训练权重。
[RTC论文](https://arxiv.org/abs/2506.07339)。

同步与RTC入口均自动启动通信桥，Ctrl+C退出后清理桥。
运行记录存入 `runs/piper/sync/<时间>/` 或 `runs/piper/rtc/<时间>/`，可用PIPER_RUNS修改位置。

## 代码结构

- **ros_sensors.py**：Piper话题与14维动作接口。
- **ros_observations.py**：ROS环境中的通信桥，读图像/反馈并发布客户端送来的目标。
- **execute.py**：模型客户端，读取实时观察、请求预测、执行选定长度的动作。
- **infer.sh**：启动桥和客户端，处理环境隔离及退出清理。
- **rtc_math.py / rtc_policy.py**：RTC引导采样实现。
- **rtc_queue.py / ros_rtc.py / execute_rtc.py**：RTC动作队列、持续控制与异步预测衔接。

## 自动化测试

```bash
JAX_PLATFORMS=cpu uv run examples/piper/test_rtc.py
```

测试使用小型模拟模型和模拟传感器，检查RTC采样、动作队列和通信流程。

## 许可证

上游源码许可证见[LICENSE](LICENSE)和[LICENSE_GEMMA.txt](LICENSE_GEMMA.txt)。
