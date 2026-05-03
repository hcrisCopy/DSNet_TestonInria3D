#!/usr/bin/env python3
import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    from skimage.measure import compare_ssim as ssim

from train_cnn import DispShiftNetV4, disp_shift_render


DEFAULT_CKPT = Path("20260427_011538_dspshift_v4_epoch19.pth")
DEFAULT_DATA_ROOT = Path("..") / "inria_stereo_dataset_video_segmentation"
DEFAULT_OUT_DIR = Path("outputs") / "inria3d_eval"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DSNet on the Inria 3DMovie video_segmentation stereo pairs."
    )
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT,
                        help="DSNet .pth checkpoint path. Relative paths are resolved from this repo.")
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="Inria dataset root. Supports the extracted root or the frames directory.")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Directory for metrics and optional predictions.")
    parser.add_argument("--eval_width", type=int, default=1280)
    parser.add_argument("--eval_height", type=int, default=800)
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Single-process device. Ignored under torchrun DDP.")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Limit samples per sequence; 0 means all samples.")
    parser.add_argument("--sequences", type=str, default="",
                        help="Comma-separated sequence ids, for example: 1,2,14. Empty means all 36.")
    parser.add_argument("--postprocess", choices=["none", "cubic", "lanczos"], default="none",
                        help="none uses DSNet bilinear warp; cubic/lanczos re-warp the left image by shift map.")
    parser.add_argument("--save_pred", action="store_true",
                        help="Save predicted right images under out_dir/pred_right/<sequence>.")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Warmup iterations before timed evaluation.")
    return parser.parse_args()


def repo_root():
    return Path(__file__).resolve().parent


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (repo_root() / path).resolve()


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
            init_method = os.environ.get("DSNET_INIT_METHOD", "env://")
            if init_method == "env://":
                dist.init_process_group(backend=backend, init_method=init_method)
            else:
                dist.init_process_group(
                    backend=backend,
                    init_method=init_method,
                    rank=rank,
                    world_size=world_size,
                )
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def cleanup_ddp(is_ddp: bool):
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def all_reduce_sum(values, device):
    backend = dist.get_backend() if dist.is_available() and dist.is_initialized() else None
    tensor_device = device if backend == "nccl" else torch.device("cpu")
    tensor = torch.tensor(values, dtype=torch.float64, device=tensor_device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.cpu().tolist()


def all_reduce_max(value: float, device):
    backend = dist.get_backend() if dist.is_available() and dist.is_initialized() else None
    tensor_device = device if backend == "nccl" else torch.device("cpu")
    tensor = torch.tensor([value], dtype=torch.float64, device=tensor_device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.cpu().item())


def load_state_dict(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if isinstance(ckpt, dict):
        for key in ("ema_state_dict", "model_state_dict", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(ckpt)}")

    state = {}
    for key, value in ckpt.items():
        state[key[7:] if key.startswith("module.") else key] = value

    missing, unexpected = model.load_state_dict(state, strict=False)
    return len(missing), len(unexpected)


def find_frames_root(data_root: Path) -> Path:
    candidates = [
        data_root,
        data_root / "frames",
        data_root / "video_segmentation" / "frames",
        data_root / "inria_stereo_dataset" / "video_segmentation" / "frames",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(p.is_dir() for p in candidate.iterdir()):
            if any(any(f.suffix.lower() in IMAGE_EXTS for f in seq.iterdir() if f.is_file())
                   for seq in candidate.iterdir() if seq.is_dir()):
                return candidate
    raise FileNotFoundError(
        "Could not find Inria frames directory. Expected one of: "
        "frames/, video_segmentation/frames/, or inria_stereo_dataset/video_segmentation/frames/."
    )


def sequence_key(path_or_name):
    name = path_or_name.name if hasattr(path_or_name, "name") else str(path_or_name)
    return (0, int(name)) if name.isdigit() else (1, name)


def collect_inria_pairs(frames_root: Path, max_samples: int, sequences: str):
    selected = None
    if sequences.strip():
        selected = {s.strip() for s in sequences.split(",") if s.strip()}

    samples = []
    for seq_dir in sorted((p for p in frames_root.iterdir() if p.is_dir()), key=sequence_key):
        if selected is not None and seq_dir.name not in selected:
            continue
        left_files = [
            p for p in seq_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.lower().endswith(".right")
        ]
        left_files = sorted(left_files, key=lambda p: p.name)
        if max_samples > 0:
            left_files = left_files[:max_samples]

        for left_path in left_files:
            right_path = left_path.with_name(left_path.name + ".right")
            if not right_path.exists():
                right_candidates = sorted(seq_dir.glob(left_path.stem + ".*.right"))
                if not right_candidates:
                    continue
                right_path = right_candidates[0]
            samples.append({"sequence": seq_dir.name, "left": left_path, "right": right_path})
    return samples


def resize_rgb(path: Path, size):
    with Image.open(path) as img:
        return np.array(img.convert("RGB").resize(size, Image.BILINEAR))


def image_to_tensor(rgb_np: np.ndarray, device: torch.device):
    tensor = torch.from_numpy(rgb_np.transpose(2, 0, 1).astype(np.float32) / 255.0)
    return tensor.unsqueeze(0).to(device, non_blocking=True) * 2.0 - 1.0


def tensor_to_uint8(tensor: torch.Tensor):
    arr = ((tensor + 1.0) * 0.5).squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


def warp_with_cv2(shift_map: np.ndarray, left_rgb: np.ndarray, interpolation: int):
    h, w = left_rgb.shape[:2]
    if shift_map.ndim == 3:
        shift_map = shift_map[:, :, 0]
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    map_x = np.clip(xs + shift_map.astype(np.float32), 0, w - 1)
    map_y = np.repeat(ys, w, axis=1)
    return cv2.remap(left_rgb, map_x, map_y, interpolation=interpolation, borderMode=cv2.BORDER_REPLICATE)


def detect_edges(image, low=100, high=200):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.Canny(gray.astype(np.uint8), low, high)


def edge_overlap(edge1, edge2):
    intersection = np.logical_and(edge1, edge2).sum()
    union = np.logical_or(edge1, edge2).sum()
    return 0.0 if union == 0 else float(intersection / union)


def compute_siou(pred, target, left):
    pred_u8 = pred.astype(np.uint8)
    target_u8 = target.astype(np.uint8)
    left_u8 = left.astype(np.uint8)

    pred_edges = detect_edges(pred_u8)
    right_edges = detect_edges(target_u8)
    edge_iou = edge_overlap(pred_edges, right_edges)

    diff_pred = np.abs(pred_u8.astype(np.float32) - left_u8.astype(np.float32)).astype(np.uint8)
    diff_gt = np.abs(target_u8.astype(np.float32) - left_u8.astype(np.float32)).astype(np.uint8)
    diff_pred = cv2.cvtColor(diff_pred, cv2.COLOR_BGR2GRAY) if diff_pred.ndim == 3 else diff_pred
    diff_gt = cv2.cvtColor(diff_gt, cv2.COLOR_BGR2GRAY) if diff_gt.ndim == 3 else diff_gt

    diff_pred_mask = np.zeros_like(diff_pred, dtype=np.uint8)
    diff_gt_mask = np.zeros_like(diff_gt, dtype=np.uint8)
    diff_pred_mask[diff_pred > 5] = 1
    diff_gt_mask[diff_gt > 5] = 1
    diff_iou = edge_overlap(diff_pred_mask, diff_gt_mask)

    return 0.75 * edge_iou + 0.25 * diff_iou


def eval_metrics(pred, target, left):
    pred_f = pred.astype(np.float32)
    target_f = target.astype(np.float32)
    diff = pred_f - target_f
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    psnr = 100.0 if rmse < 1e-8 else float(20 * np.log10(255.0 / rmse))

    min_dim = min(pred.shape[:2])
    win_size = 7 if min_dim >= 7 else (min_dim if min_dim % 2 == 1 else min_dim - 1)
    if win_size < 3:
        raise ValueError(f"Image too small for SSIM: min_dim={min_dim}")
    try:
        ssim_value = ssim(pred.astype(np.uint8), target.astype(np.uint8),
                          channel_axis=2, win_size=win_size, data_range=255)
    except TypeError:
        ssim_value = ssim(pred.astype(np.uint8), target.astype(np.uint8),
                          multichannel=True, win_size=win_size, data_range=255)

    return {
        "rmse": rmse,
        "mse": mse,
        "psnr": psnr,
        "ssim": float(ssim_value),
        "siou": float(compute_siou(pred, target, left)),
    }


def summarize_rows(rows):
    keys = ["rmse", "mse", "psnr", "ssim", "siou", "infer_time"]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def gather_rows(rows, is_ddp, rank):
    if not is_ddp:
        return rows
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, rows)
    if rank != 0:
        return []
    merged = []
    for part in gathered:
        merged.extend(part)
    return merged


def write_outputs(output_root: Path, rows, summary, save_pred: bool):
    csv_path = output_root / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_root / "metrics_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    txt_path = output_root / "inria3d_evaluation_results.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("DSNet Inria 3DMovie Evaluation\n")
        f.write(f"Checkpoint: {summary['checkpoint']}\n")
        f.write(f"Frames root: {summary['frames_root']}\n")
        f.write(f"World size: {summary['world_size']}\n")
        f.write(f"Eval size: {summary['eval_size']['width']}x{summary['eval_size']['height']}\n")
        f.write(f"Postprocess: {summary['postprocess']}\n")
        f.write("=" * 80 + "\n")
        for seq, item in summary["sequences"].items():
            f.write(
                f"Sequence {seq:>2s} | Count: {item['count']:4d} | "
                f"PSNR: {item['psnr']:.4f} | SSIM: {item['ssim']:.4f} | "
                f"SIoU: {item['siou']:.4f} | RMSE: {item['rmse']:.4f}\n"
            )
        overall = summary["overall"]
        f.write("=" * 80 + "\n")
        f.write(
            f"Overall | Count: {overall['count']} | PSNR: {overall['psnr']:.4f} | "
            f"SSIM: {overall['ssim']:.4f} | SIoU: {overall['siou']:.4f} | "
            f"RMSE: {overall['rmse']:.4f} | Throughput FPS: {overall['throughput_fps']:.2f}\n"
        )
        if save_pred:
            f.write(f"Predictions: {output_root / 'pred_right'}\n")
    return csv_path, json_path, txt_path


def main():
    args = parse_args()
    ckpt_path = resolve_path(args.ckpt)
    data_root = resolve_path(args.data_root)
    output_root = resolve_path(args.out_dir)

    if args.eval_width % 32 != 0 or args.eval_height % 32 != 0:
        raise ValueError("--eval_width and --eval_height must be multiples of 32.")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    frames_root = find_frames_root(data_root)
    samples = collect_inria_pairs(frames_root, args.max_samples, args.sequences)
    if not samples:
        raise RuntimeError(f"No Inria stereo pairs found under: {frames_root}")

    is_ddp, rank, world_size, local_rank = setup_ddp()
    is_main = rank == 0
    if is_ddp and torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
        device = torch.device(args.device if use_cuda else "cpu")

    if is_main:
        output_root.mkdir(parents=True, exist_ok=True)
        if args.save_pred:
            (output_root / "pred_right").mkdir(parents=True, exist_ok=True)
        print(f"Frames root: {frames_root}")
        print(f"Samples: {len(samples)} | world_size: {world_size} | device: {device}")
    if is_ddp:
        dist.barrier()

    model = DispShiftNetV4().to(device)
    missing_count, unexpected_count = load_state_dict(model, ckpt_path, device)
    model.switch_to_deploy()
    model.eval()
    if is_main and (missing_count or unexpected_count):
        print(f"[WARN] load_state_dict strict=False: missing={missing_count}, unexpected={unexpected_count}")

    eval_size = (args.eval_width, args.eval_height)
    dummy = torch.zeros((1, 3, args.eval_height, args.eval_width), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for _ in range(max(args.warmup, 0)):
            shift = model.forward_backbone(dummy)
            _ = disp_shift_render(dummy, shift)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    del dummy

    my_samples = samples[rank::world_size] if is_ddp else samples
    rows = []
    local_sums = {"rmse": 0.0, "mse": 0.0, "psnr": 0.0, "ssim": 0.0, "siou": 0.0, "infer_time": 0.0}
    local_count = 0
    pred_root = output_root / "pred_right"
    wall_start = time.perf_counter()

    progress = tqdm(my_samples, desc=f"rank {rank} Inria3D", disable=not is_main, dynamic_ncols=True)
    with torch.inference_mode():
        for sample in progress:
            sequence = sample["sequence"]
            left_path = sample["left"]
            right_path = sample["right"]

            left_np = resize_rgb(left_path, eval_size)
            right_np = resize_rgb(right_path, eval_size)
            left_tf = image_to_tensor(left_np, device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            shift_map = model.forward_backbone(left_tf)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            infer_time = time.perf_counter() - start

            pred_tf = disp_shift_render(left_tf, shift_map)

            if args.postprocess == "cubic":
                shift_np = shift_map.squeeze(0).squeeze(0).detach().cpu().numpy()
                pred_np = warp_with_cv2(shift_np, left_np, cv2.INTER_CUBIC)
            elif args.postprocess == "lanczos":
                shift_np = shift_map.squeeze(0).squeeze(0).detach().cpu().numpy()
                pred_np = warp_with_cv2(shift_np, left_np, cv2.INTER_LANCZOS4)
            else:
                pred_np = tensor_to_uint8(pred_tf)

            metrics = eval_metrics(pred_np, right_np, left_np)
            metrics["infer_time"] = float(infer_time)
            for key in local_sums:
                local_sums[key] += metrics[key]
            local_count += 1

            if args.save_pred:
                seq_pred_dir = pred_root / sequence
                seq_pred_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pred_np).save(seq_pred_dir / f"{left_path.stem}.png")

            rows.append({
                "sequence": sequence,
                "name": left_path.name,
                "left": str(left_path),
                "right": str(right_path),
                **metrics,
                "fps": float(1.0 / infer_time) if infer_time > 0 else 0.0,
            })

    wall_elapsed = time.perf_counter() - wall_start
    total_values = all_reduce_sum(
        [local_sums["rmse"], local_sums["mse"], local_sums["psnr"], local_sums["ssim"],
         local_sums["siou"], local_sums["infer_time"], float(local_count)],
        device,
    )
    max_wall_elapsed = all_reduce_max(wall_elapsed, device)
    all_rows = gather_rows(rows, is_ddp, rank)

    if is_main:
        all_rows.sort(key=lambda row: (sequence_key(row["sequence"]), row["name"]))
        count = int(total_values[6])
        overall = {
            "count": count,
            "rmse": total_values[0] / count,
            "mse": total_values[1] / count,
            "psnr": total_values[2] / count,
            "ssim": total_values[3] / count,
            "siou": total_values[4] / count,
            "avg_infer_time": total_values[5] / count,
            "throughput_fps": count / max_wall_elapsed if max_wall_elapsed > 0 else 0.0,
            "wall_seconds": max_wall_elapsed,
        }

        seq_summary = {}
        for seq in sorted({row["sequence"] for row in all_rows}, key=sequence_key):
            seq_rows = [row for row in all_rows if row["sequence"] == seq]
            item = summarize_rows(seq_rows)
            item["count"] = len(seq_rows)
            seq_summary[seq] = item

        summary = {
            "checkpoint": str(ckpt_path),
            "data_root": str(data_root),
            "frames_root": str(frames_root),
            "out_dir": str(output_root),
            "world_size": world_size,
            "eval_size": {"width": args.eval_width, "height": args.eval_height},
            "postprocess": args.postprocess,
            "overall": overall,
            "sequences": seq_summary,
        }
        csv_path, json_path, txt_path = write_outputs(output_root, all_rows, summary, args.save_pred)

        print("\nOverall Results:")
        print(f" count: {overall['count']}")
        print(f" psnr: {overall['psnr']:.4f}")
        print(f" ssim: {overall['ssim']:.4f}")
        print(f" siou: {overall['siou']:.4f}")
        print(f" rmse: {overall['rmse']:.4f}")
        print(f" throughput_fps(x{world_size}): {overall['throughput_fps']:.2f}")
        print(f"Saved CSV: {csv_path}")
        print(f"Saved JSON: {json_path}")
        print(f"Saved TXT: {txt_path}")

    cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()
