# FoundationPose Python Worker（ROS 控制版）

该目录中的 `foundationpose_worker.py` 不导入 `rclpy`。它通过三块 POSIX 共享内存与 ROS 2 C++ Bridge 通讯：

- `/foundationpose_rgbd`：C++ 写 RGB、Depth、K；Python 读。
- `/foundationpose_control`：C++ 写启停、重初始化和动态参数；Python 读。
- `/foundationpose_result`：Python 写位姿、Debug 图、Mask、状态；C++ 读并发布 ROS Topic/TF。

## 环境配置

需要conda环境

```bash
conda env create -n foundationpose -f environment.full.yml
```



## 目录要求

建议将整个目录复制到：

```bash
FoundationPose/foundationpose_server
```

此时上一级目录应当是 FoundationPose 仓库根目录，并存在：

```text
estimater.py
datareader.py
```

## 单独启动 Worker

先启动 ROS Bridge，再执行：

```bash
conda activate foundationpose
cd /home/spaaaaace/Code/FoundationPose
python foundationpose_server/foundationpose_worker.py \
  --weights foundationpose_server/weiget/best.pt \
  --mesh-file foundationpose_server/obj_model/real_color_obj.obj \
  --mesh-scale 0.001 \
  --device 0 \
  --half 1 \
  --show-window 0
```

`--show-window 0` 表示 Python 不开 OpenCV 窗口，Debug 图通过 ROS Topic 发布。

> [!NOTE]
>
> 本项目由ChatGPT协助编写
