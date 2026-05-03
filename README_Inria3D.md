# DSNet Inria 3DMovie Evaluation

这个文件说明如何把 DSNet 接到 Inria 3DMovie / Inria 3D Movie `video_segmentation` 数据集上做单机八卡评测。评测脚本会读取左图 `*.jpg`，用 DSNet 预测右图，再和同目录里的右图 `*.jpg.right` 计算 `PSNR / SSIM / SIoU / RMSE / FPS`。

## 新增文件

```text
DSNet-main (1)/
├── eval_inria3d.py
├── README_Inria3D.md
├── 20260427_011538_dspshift_v4_epoch19.pth
└── outputs/
    └── inria3d_eval/
        ├── metrics.csv
        ├── metrics_summary.json
        └── inria3d_evaluation_results.txt
```

`eval_inria3d.py` 支持 `torchrun` 单机多卡。相对路径默认从 DSNet 仓库根目录解析，方便后续对接和迁移。

## 数据集放置

推荐把数据集放在 DSNet 仓库同级目录：

```text
D:/VSCode_MyCode/
├── DSNet-main (1)/
└── inria_stereo_dataset_video_segmentation/
    └── inria_stereo_dataset/
        └── video_segmentation/
            └── frames/
                ├── 1/
                │   ├── 00012248.jpg
                │   ├── 00012248.jpg.right
                │   └── ...
                ├── 2/
                └── ...
```

下载地址：

```bash
https://www.di.ens.fr/willow/research/stereoseg/dataset/inria_stereo_dataset_video_segmentation.tar
```

Linux 解压示例：

```bash
cd ..
wget https://www.di.ens.fr/willow/research/stereoseg/dataset/inria_stereo_dataset_video_segmentation.tar
tar -xf inria_stereo_dataset_video_segmentation.tar
```

Windows PowerShell 下载/解压示例：

```powershell
cd ..
Invoke-WebRequest -Uri "https://www.di.ens.fr/willow/research/stereoseg/dataset/inria_stereo_dataset_video_segmentation.tar" -OutFile "inria_stereo_dataset_video_segmentation.tar"
tar -xf inria_stereo_dataset_video_segmentation.tar
```

## 单机八卡评测

在 DSNet 仓库根目录执行：

```bash
torchrun --standalone --nproc_per_node=8 eval_inria3d.py \
  --ckpt 20260427_011538_dspshift_v4_epoch19.pth \
  --data_root ../inria_stereo_dataset_video_segmentation \
  --out_dir outputs/inria3d_eval \
  --eval_width 1280 \
  --eval_height 800 \
  --postprocess none
```

如果 Windows 环境下 `torchrun` 报 `use_libuv was requested but PyTorch was built without libuv support`，先设置：

```powershell
$env:USE_LIBUV=0
```

然后再运行上面的 `torchrun` 命令。如果当前 PyTorch/Windows 构建仍然在 `torchrun` 启动阶段报同样错误，这是分布式运行环境问题，建议在 Linux/WSL 或服务器环境执行八卡评测；单进程评测命令不受影响。

当前本机路径对应的相对写法就是：

```bash
--ckpt 20260427_011538_dspshift_v4_epoch19.pth
--data_root ../inria_stereo_dataset_video_segmentation
```

## 单卡/调试

只跑每个序列前 2 张，快速检查流程：

```bash
python eval_inria3d.py \
  --max_samples 2 \
  --eval_width 1280 \
  --eval_height 800
```

只跑指定序列：

```bash
python eval_inria3d.py --sequences 1,2,14 --max_samples 5
```

保存预测右图：

```bash
python eval_inria3d.py --save_pred
```

预测图会写到：

```text
outputs/inria3d_eval/pred_right/<sequence>/*.png
```

## 输出结果

评测结束后，主要看这三个文件：

```text
outputs/inria3d_eval/metrics.csv
outputs/inria3d_eval/metrics_summary.json
outputs/inria3d_eval/inria3d_evaluation_results.txt
```

`metrics.csv` 是逐帧结果；`metrics_summary.json` 包含整体平均、每个 sequence 的平均值、评测分辨率、权重路径和数据路径；`inria3d_evaluation_results.txt` 是便于直接查看的文本摘要。

## 参数说明

```text
--ckpt          DSNet 权重，默认 20260427_011538_dspshift_v4_epoch19.pth
--data_root     Inria 数据根目录，默认 ../inria_stereo_dataset_video_segmentation
--out_dir       输出目录，默认 outputs/inria3d_eval
--eval_width    评测宽度，默认 1280，必须是 32 的倍数
--eval_height   评测高度，默认 800，必须是 32 的倍数
--postprocess   none/cubic/lanczos，默认 none
--max_samples   每个 sequence 最多评测多少张，0 表示全部
--sequences     指定 sequence，例如 1,2,14；空表示全部
--save_pred     保存预测右图
```

默认会评测 Inria `video_segmentation/frames` 下 36 个 sequence 的全部 2727 对 stereo frames。
