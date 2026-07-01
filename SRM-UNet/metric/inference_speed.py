"""Benchmark pure inference latency and throughput for SRM-UNet and baselines.

Every model receives the same fixed image selected from the test split built
from ``train.py::CONFIG``.
The timed region excludes model construction, dataset loading,
host-to-device transfer, post-processing, metrics, and file I/O.

Examples
--------
FP32, batch size 1:
    python metric/inference_speed.py

One comparison model or all registered models:
    python metric/inference_speed.py --model unetpp
    python metric/inference_speed.py --model all --output-json metric/speed.json

AMP:
    python metric/inference_speed.py --amp

Equivalent deployment optimization (all models fuse Conv-BN; Ours also
vectorizes the four PRSF group paths):
    python metric/inference_speed.py --model all --optimize-inference

Fixed-shape TorchScript trace + freeze:
    python metric/inference_speed.py --model all --optimize-inference --backend torchscript

Custom measurement length:
    python metric/inference_speed.py --warmup 50 --repeats 300 --rounds 5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict
import warnings

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DataLoading import SegmentationDataset
from SkinDataAugmentor import SegmentationAugmentor
from models.SRM_Unet import creatUnet
from train import CONFIG as TRAIN_CONFIG


MODEL_ORDER = (
    "unet",
    "unetpp",
    "attention-unet",
    "unext-s",
    "ege-unet",
    "lb-unet",
    "aulunet",
    "sfanet",
    "ema-unet",
    "ours",
)
MODEL_NAMES = {
    "unet": "U-Net",
    "unetpp": "U-Net++",
    "attention-unet": "Attention U-Net",
    "unext-s": "UNeXt-S",
    "ege-unet": "EGE-UNet",
    "lb-unet": "LB-UNet",
    "aulunet": "AULUNet",
    "sfanet": "SFANet",
    "ema-unet": "EMA-UNet",
    "ours": "Ours (SRM-UNet)",
}
UNET_BENCHMARK_FEATURES = (16, 24, 32, 40, 48)
ATTENTION_UNET_BENCHMARK_FEATURES = (32, 64, 128, 256, 512)
MODEL_PROVENANCE = {
    "unet": {
        "source_file": "compare/Attention-Unet/Image_Segmentation-master/network.py",
        "constructor": "U_Net",
        "constructor_kwargs": {"img_ch": 3, "output_ch": 1},
        "forward_outputs": "final segmentation tensor",
    },
    "unetpp": {
        "source_file": "compare/unet++/archs.py",
        "constructor": "NestedUNet",
        "constructor_kwargs": {
            "num_classes": 1,
            "input_channels": 3,
            "deep_supervision": False,
        },
        "forward_outputs": "final segmentation tensor",
    },
    "attention-unet": {
        "source_file": "compare/Attention-Unet/Image_Segmentation-master/network.py",
        "constructor": "AttU_Net",
        "constructor_kwargs": {
            "img_ch": 3,
            "output_ch": 1,
            "features": list(ATTENTION_UNET_BENCHMARK_FEATURES),
        },
        "forward_outputs": "final segmentation tensor",
    },
    "unext-s": {
        "source_file": "compare/UNeXt/archs.py",
        "constructor": "UNext_S",
        "constructor_kwargs": {
            "num_classes": 1,
            "input_channels": 3,
            "deep_supervision": False,
            "img_size": "<runtime image_size>",
        },
        "forward_outputs": "final segmentation tensor",
    },
    "ege-unet": {
        "source_file": "compare/EGE-UNet/models/egeunet.py",
        "constructor": "EGEUNet",
        "constructor_kwargs": {
            "num_classes": 1,
            "input_channels": 3,
            "c_list": [8, 16, 24, 32, 48, 64],
            "bridge": True,
            "gt_ds": True,
        },
        "forward_outputs": "five auxiliary masks and final segmentation",
    },
    "lb-unet": {
        "source_file": "compare/LB-UNet/lbunet.py",
        "constructor": "LBUNet",
        "constructor_kwargs": {
            "num_classes": 1,
            "input_channels": 3,
            "c_list": [8, 16, 24, 32, 48, 64],
        },
        "forward_outputs": "auxiliary masks, fusion weights, and final segmentation",
    },
    "aulunet": {
        "source_file": "compare/AULUNet/models/MainPipeline.py",
        "constructor": "MainPipeline",
        "constructor_kwargs": {
            "num_classes": 1,
            "input_channels": 3,
            "c_list": [5, 10, 15, 25, 35, 60],
        },
        "forward_outputs": "final segmentation tensor",
    },
    "sfanet": {
        "source_file": "compare/SFANet/models/SFANet.py",
        "constructor": "sfanet",
        "constructor_kwargs": {},
        "forward_outputs": "four auxiliary masks and final segmentation",
    },
    "ema-unet": {
        "source_file": "compare/EMA-UNet/EMA-UNet-main/models/emaunet.py",
        "constructor": "EMAUNet",
        "constructor_kwargs": {
            "num_classes": 1,
            "input_channels": 3,
            "c_list": [8, 16, 24, 32, 48, 64],
            "bridge": True,
            "deep_supervision": True,
        },
        "forward_outputs": "five auxiliary masks and final segmentation",
    },
    "ours": {
        "source_file": "models/SRM_Unet.py",
        "constructor": "creatUnet",
        "constructor_kwargs": {
            "config_source": "train.py::CONFIG with Full switches enforced",
            "variant": "Full SRM-UNet",
        },
        "forward_outputs": (
            "eval mode: main logits, empty auxiliary list, and no boundary logits; "
            "training mode: main logits, four auxiliary logits, and boundary logits"
        ),
    },
}
EXPECTED_COMPARISON_PARAMETERS = {
    "unet": 225_905,
    "unetpp": 9_163_329,
    "attention-unet": 8_726_077,
    "unext-s": 253_561,
    "ege-unet": 53_374,
    "lb-unet": 55_865,
    "aulunet": 28_636,
    "sfanet": 37_831,
    "ema-unet": 68_161,
}
EXPECTED_ADD_FUSION_PARAMETERS = {
    "unet": 194_801,
}


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fuse_adjacent_conv_bn_for_inference(model: nn.Module) -> int:
    """Recursively fold adjacent Conv2d-BatchNorm2d pairs in Sequential blocks."""

    if model.training:
        raise RuntimeError("Conv-BN fusion requires model.eval()")

    fused_pairs = 0
    for child in model.children():
        fused_pairs += fuse_adjacent_conv_bn_for_inference(child)

    if not isinstance(model, nn.Sequential):
        return fused_pairs

    names = list(model._modules.keys())
    for conv_name, bn_name in zip(names, names[1:]):
        conv = model._modules[conv_name]
        bn = model._modules[bn_name]
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            model._modules[conv_name] = fuse_conv_bn_eval(conv, bn)
            model._modules[bn_name] = nn.Identity()
            fused_pairs += 1
    return fused_pairs


@torch.inference_mode()
def optimize_model_for_inference(
    *,
    model: nn.Module,
    model_key: str,
    audit_inputs: torch.Tensor,
) -> Dict[str, Any]:
    """Apply mathematically equivalent deployment conversions in place."""

    model.eval()
    metadata: Dict[str, Any] = {
        "enabled": True,
        "conv_bn_fusion": True,
        "prsf_exact_vectorization": model_key == "ours",
    }

    reference_logits = None
    if model_key == "ours":
        reference_outputs = model(audit_inputs, compute_auxiliary=False)
        reference_logits = reference_outputs[0].detach().clone()
        model_core = getattr(model, "module", model)
        converted_stages = model_core.vectorize_prsf_for_inference()
        metadata["prsf_vectorized_stages"] = int(converted_stages)
        model.eval()

    metadata["fused_conv_bn_pairs"] = int(
        fuse_adjacent_conv_bn_for_inference(model)
    )

    if model_key == "ours":
        optimized_outputs = model(audit_inputs, compute_auxiliary=False)
        optimized_logits = optimized_outputs[0]
        difference = (reference_logits - optimized_logits).abs()
        max_abs_diff = float(difference.max().item())
        mean_abs_diff = float(difference.mean().item())
        metadata["max_abs_output_difference"] = max_abs_diff
        metadata["mean_abs_output_difference"] = mean_abs_diff
        if not torch.allclose(
            reference_logits,
            optimized_logits,
            rtol=1e-4,
            atol=1e-3,
        ):
            raise RuntimeError(
                "Optimized Ours failed numerical equivalence audit: "
                f"max_abs_diff={max_abs_diff:.6g}, "
                f"mean_abs_diff={mean_abs_diff:.6g}"
            )

    return metadata


class MainSegmentationWrapper(nn.Module):
    """Expose only the final segmentation tensor for deployment tracing."""

    _MAIN_OUTPUT_LAST = {
        "ege-unet",
        "lb-unet",
        "sfanet",
        "ema-unet",
    }

    def __init__(self, model: nn.Module, model_key: str) -> None:
        super().__init__()
        self.model = model
        self.model_key = str(model_key)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_key == "ours":
            return self.model(x, compute_auxiliary=False)[0]

        outputs = self.model(x)
        if self.model_key in self._MAIN_OUTPUT_LAST:
            return outputs[-1]
        return outputs


@torch.inference_mode()
def convert_to_torchscript_backend(
    *,
    model: nn.Module,
    model_key: str,
    audit_inputs: torch.Tensor,
) -> tuple[torch.jit.ScriptModule, Dict[str, Any]]:
    """Trace and freeze a fixed-shape final-segmentation deployment graph."""

    wrapper = MainSegmentationWrapper(model, model_key).eval()
    reference_logits = wrapper(audit_inputs).detach().clone()
    if not torch.is_tensor(reference_logits):
        raise TypeError(
            f"{MODEL_NAMES[model_key]} main-output wrapper did not return a tensor"
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        traced = torch.jit.trace(
            wrapper,
            audit_inputs,
            strict=False,
            check_trace=False,
        )
    frozen = torch.jit.freeze(traced.eval())
    frozen_logits = frozen(audit_inputs)

    difference = (reference_logits - frozen_logits).abs()
    max_abs_diff = float(difference.max().item())
    mean_abs_diff = float(difference.mean().item())
    max_abs_tolerance = 3e-3
    mean_abs_tolerance = 1e-4
    if (
        max_abs_diff > max_abs_tolerance
        or mean_abs_diff > mean_abs_tolerance
    ):
        raise RuntimeError(
            f"{MODEL_NAMES[model_key]} TorchScript audit failed: "
            f"max_abs_diff={max_abs_diff:.6g}, "
            f"mean_abs_diff={mean_abs_diff:.6g}"
        )

    metadata = {
        "name": "torchscript_trace_freeze",
        "fixed_input_shape": list(audit_inputs.shape),
        "main_output_only": True,
        "max_abs_output_difference": max_abs_diff,
        "mean_abs_output_difference": mean_abs_diff,
        "max_abs_tolerance": max_abs_tolerance,
        "mean_abs_tolerance": mean_abs_tolerance,
    }
    return frozen, metadata


@torch.inference_mode()
def benchmark_inference_speed(
    *,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    warmup: int = 50,
    repeats: int = 300,
    rounds: int = 5,
    use_amp: bool = False,
    forward_kwargs: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Measure repeated forward-only latency on one fixed real test image."""

    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")
    if rounds <= 0:
        raise ValueError(f"rounds must be positive, got {rounds}")
    if inputs.ndim != 4 or inputs.shape[0] != 1:
        raise ValueError(
            "inputs must contain exactly one BCHW test image, "
            f"got {tuple(inputs.shape)}"
        )

    model.eval()
    inputs = inputs.to(device, non_blocking=True)
    amp_enabled = bool(use_amp and device.type == "cuda")
    forward_kwargs = {} if forward_kwargs is None else dict(forward_kwargs)

    for _ in range(warmup):
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            model(inputs, **forward_kwargs)
    _synchronize(device)

    round_ms_per_image = []
    for _ in range(rounds):
        _synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                model(inputs, **forward_kwargs)
        _synchronize(device)
        elapsed_seconds = time.perf_counter() - start
        round_ms_per_image.append(elapsed_seconds * 1000.0 / repeats)

    time_ms_per_image = mean(round_ms_per_image)
    time_std_ms = pstdev(round_ms_per_image)
    fps = 1000.0 / time_ms_per_image
    time_cv_percent = (
        100.0 * time_std_ms / time_ms_per_image
        if time_ms_per_image > 0.0
        else float("inf")
    )

    return {
        "time_ms_per_image": time_ms_per_image,
        "time_std_ms": time_std_ms,
        "time_cv_percent": time_cv_percent,
        "time_min_ms": min(round_ms_per_image),
        "time_max_ms": max(round_ms_per_image),
        "fps": fps,
        "batch_size": 1,
        "warmup": warmup,
        "repeats": repeats,
        "rounds": rounds,
        "precision": "AMP/FP16" if amp_enabled else "FP32",
        "input_shape": list(inputs.shape),
        "input_source": "one fixed image from train.py::CONFIG test split",
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU"
        ),
        "round_ms_per_image": round_ms_per_image,
    }


def _load_local_module(module_name: str, relative_path: str):
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Model source file not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import spec for: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_comparison_model(
    model_key: str,
    image_size: int,
    skip_fusion: str = "concat",
) -> torch.nn.Module:
    """Instantiate one comparison architecture with its repository defaults."""

    if model_key in {"unet", "attention-unet"}:
        module = _load_local_module(
            "_speed_attention_unet",
            "compare/Attention-Unet/Image_Segmentation-master/network.py",
        )
        if model_key == "unet":
            return module.U_Net(
                img_ch=3,
                output_ch=1,
                fusion_mode=skip_fusion,
                features=UNET_BENCHMARK_FEATURES,
            )
        return module.AttU_Net(
            img_ch=3,
            output_ch=1,
            features=ATTENTION_UNET_BENCHMARK_FEATURES,
        )

    if model_key == "unetpp":
        module = _load_local_module("_speed_unetpp", "compare/unet++/archs.py")
        return module.NestedUNet(
            num_classes=1,
            input_channels=3,
            deep_supervision=False,
        )

    if model_key == "unext-s":
        module = _load_local_module("_speed_unext", "compare/UNeXt/archs.py")
        return module.UNext_S(
            num_classes=1,
            input_channels=3,
            deep_supervision=False,
            img_size=image_size,
        )

    if model_key == "ege-unet":
        module = _load_local_module(
            "_speed_ege_unet",
            "compare/EGE-UNet/models/egeunet.py",
        )
        return module.EGEUNet(
            num_classes=1,
            input_channels=3,
            c_list=[8, 16, 24, 32, 48, 64],
            bridge=True,
            gt_ds=True,
        )

    if model_key == "lb-unet":
        module = _load_local_module("_speed_lb_unet", "compare/LB-UNet/lbunet.py")
        return module.LBUNet(
            num_classes=1,
            input_channels=3,
            c_list=[8, 16, 24, 32, 48, 64],
        )

    if model_key == "aulunet":
        module = _load_local_module(
            "_speed_aulunet",
            "compare/AULUNet/models/MainPipeline.py",
        )
        return module.MainPipeline(
            num_classes=1,
            input_channels=3,
            c_list=[5, 10, 15, 25, 35, 60],
        )

    if model_key == "sfanet":
        module = _load_local_module(
            "_speed_sfanet",
            "compare/SFANet/models/SFANet.py",
        )
        return module.sfanet()

    if model_key == "ema-unet":
        module = _load_local_module(
            "_speed_ema_unet",
            "compare/EMA-UNet/EMA-UNet-main/models/emaunet.py",
        )
        return module.EMAUNet(
            num_classes=1,
            input_channels=3,
            c_list=[8, 16, 24, 32, 48, 64],
            bridge=True,
            deep_supervision=True,
        )

    raise KeyError(f"Unknown comparison model: {model_key}")


def build_ours_model() -> torch.nn.Module:
    """Build Full SRM-UNet directly, without loading checkpoint weights."""

    config = dict(TRAIN_CONFIG)
    config.update(
        {
            "use_slge": True,
            "use_prsf": True,
            "prsf_use_multidilated_dsconv": True,
            # Keep the Full training configuration and total parameter count.
            # The timed forward explicitly passes compute_auxiliary=False.
            "prsf_enable_aux_mask_supervision": True,
            "prsf_disable_prior_modulation": False,
            "prsf_use_region_prior": True,
            "prsf_use_structure_prior": True,
        }
    )
    return creatUnet(config)


@torch.inference_mode()
def _audit_ours_inference_outputs(
    model: torch.nn.Module,
    inputs: torch.Tensor,
) -> None:
    """Ensure Ours does not execute supervision-only outputs during benchmarking."""

    model.eval()
    model_core = getattr(model, "module", model)
    boundary_calls = 0

    def _count_boundary_call(_module, _inputs, _output) -> None:
        nonlocal boundary_calls
        boundary_calls += 1

    boundary_hook = model_core.boundary_head.register_forward_hook(
        _count_boundary_call
    )
    try:
        outputs = model(inputs, compute_auxiliary=False)
    finally:
        boundary_hook.remove()

    if not isinstance(outputs, (tuple, list)) or len(outputs) != 3:
        raise RuntimeError(
            "Ours inference audit failed: expected (logits, aux_logits, boundary_logit)"
        )
    _, aux_logits, boundary_logit = outputs
    if aux_logits:
        raise RuntimeError(
            "Ours inference audit failed: deep-supervision outputs are still enabled"
        )
    if boundary_logit is not None:
        raise RuntimeError(
            "Ours inference audit failed: boundary-supervision head is still enabled"
        )
    if boundary_calls != 0:
        raise RuntimeError(
            "Ours inference audit failed: boundary head was executed during test forward"
        )

    decoder_aux = [
        getattr(getattr(model_core, up_name), "last_aux", None)
        for up_name in ("up1", "up2", "up3", "up4")
    ]
    if any(aux is not None for aux in decoder_aux):
        raise RuntimeError(
            "Ours inference audit failed: decoder retained deep-supervision outputs"
        )


def load_fixed_test_image(
    *,
    config: Dict[str, Any],
    image_size: int,
    sample_index: int,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Load one deterministic image through the configured test transform."""

    dataset_config = dict(config)
    dataset_config["img_size"] = int(image_size)
    test_dataset = SegmentationDataset(
        image_folder=dataset_config["image_path"],
        mask_folder=dataset_config["mask_path"],
        split="test",
        seed=int(dataset_config["split_seed"]),
        val_split=float(dataset_config["val_split"]),
        test_split=float(dataset_config["test_split"]),
        config=dataset_config,
        verbose=False,
    )
    if len(test_dataset) <= 0:
        raise RuntimeError("The configured test split is empty")
    if sample_index < 0 or sample_index >= len(test_dataset):
        raise IndexError(
            f"--test-sample-index must be in [0, {len(test_dataset) - 1}], "
            f"got {sample_index}"
        )

    augmentor = SegmentationAugmentor(
        img_size=int(image_size),
        num_classes=int(dataset_config.get("num_classes", 1)),
        normalize=bool(dataset_config.get("normalize", True)),
        mean=dataset_config.get("mean"),
        std=dataset_config.get("std"),
        mask_threshold=dataset_config.get("mask_threshold"),
    )
    test_dataset.set_transform(augmentor.get_test_transform())

    fixed_loader = DataLoader(
        Subset(test_dataset, [sample_index]),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    inputs, _masks, sample_ids, image_paths = next(iter(fixed_loader))
    if not torch.is_tensor(inputs) or tuple(inputs.shape) != (
        1,
        3,
        image_size,
        image_size,
    ):
        raise RuntimeError(
            "Fixed testloader returned an unexpected image tensor shape: "
            f"{tuple(inputs.shape)}"
        )

    metadata = {
        "dataset_name": str(dataset_config.get("dataset_name", "")),
        "test_split_samples": len(test_dataset),
        "sample_index": int(sample_index),
        "sample_id": str(sample_ids[0]),
        "image_path": str(image_paths[0]),
        "split_seed": int(dataset_config["split_seed"]),
        "val_split": float(dataset_config["val_split"]),
        "test_split": float(dataset_config["test_split"]),
        "transform": {
            "image_size": int(image_size),
            "normalize": bool(dataset_config.get("normalize", True)),
            "mean": dataset_config.get("mean"),
            "std": dataset_config.get("std"),
        },
    }
    return inputs, metadata


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure forward-only Time (ms/img) and FPS with one protocol."
    )
    parser.add_argument(
        "--model",
        choices=(*MODEL_ORDER, "all"),
        default="ours",
        help="Architecture to benchmark; 'all' runs every registered model.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Square input size; defaults to train.py::CONFIG['img_size'].",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--test-sample-index",
        type=int,
        default=0,
        help=(
            "Deterministic index inside the train.py-configured test split. "
            "The same image is reused for every model and timed forward."
        ),
    )
    parser.add_argument(
        "--skip-fusion",
        choices=("concat", "add"),
        default="concat",
        help=(
            "Skip-fusion mode for U-Net. Add mode is a separate "
            "architecture variant; other models keep their original fusion."
        ),
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--backend",
        choices=("eager", "torchscript"),
        default="eager",
        help=(
            "Inference backend. 'torchscript' traces and freezes a graph for "
            "the selected fixed input shape."
        ),
    )
    parser.add_argument(
        "--optimize-inference",
        action="store_true",
        help=(
            "Apply equivalent deployment conversion: fuse adjacent Conv-BN "
            "for every model and exactly vectorize PRSF groups for Ours."
        ),
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Enable cuDNN autotuning for the fixed input shape.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path for saving the complete benchmark result.",
    )
    return parser


def _print_result(result: Dict[str, Any]) -> None:
    print(f"\nInference speed benchmark: {result['model']}")
    print(f"Source:        {result['source_file']}::{result['constructor']}")
    print(
        f"Parameters:    {result['parameters']:,} "
        f"({result['parameters_m']:.3f} M)"
    )
    print(f"Device:        {result['device_name']}")
    print(f"Input shape:   {tuple(result['input_shape'])}")
    print(f"Precision:     {result['precision']}")
    print(f"Backend:       {result['backend']}")
    print(f"Input source:  {result['input_source']}")
    print(f"Test sample:   {result['test_sample']['sample_id']}")
    print(f"Warmup:        {result['warmup']}")
    print(f"Timed runs:    {result['rounds']} x {result['repeats']} forwards")
    print(
        f"Time (ms/img): {result['time_ms_per_image']:.3f} "
        f"+/- {result['time_std_ms']:.3f}"
    )
    print(
        f"Round range:   {result['time_min_ms']:.3f}--"
        f"{result['time_max_ms']:.3f} ms "
        f"(CV {result['time_cv_percent']:.2f}%)"
    )
    print(f"FPS:           {result['fps']:.2f}")
    if result["time_cv_percent"] > 5.0:
        print(
            "WARNING: timing variation exceeds 5%; close GPU-accelerated "
            "applications and rerun before reporting this value."
        )
    if result.get("model_key") == "ours":
        print("Ours test mode: deep supervision OFF, boundary head OFF, priors ON")
    optimization = result.get("inference_optimization", {})
    if optimization.get("enabled"):
        message = (
            "Optimization:  Conv-BN fused "
            f"({optimization['fused_conv_bn_pairs']} pairs)"
        )
        if result.get("model_key") == "ours":
            message += (
                ", PRSF exactly vectorized "
                f"({optimization['prsf_vectorized_stages']} stages)"
            )
        print(message)


def main() -> None:
    args = _build_parser().parse_args()

    config = dict(TRAIN_CONFIG)
    selected_models = MODEL_ORDER if args.model == "all" else (args.model,)
    image_size = int(args.image_size or config.get("img_size", 256))
    if image_size <= 0:
        raise ValueError("--image-size must be positive")

    device = torch.device(
        args.device
        or config.get("device")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    config["device"] = str(device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)

    torch.manual_seed(0)
    inputs, test_sample_metadata = load_fixed_test_image(
        config=config,
        image_size=image_size,
        sample_index=int(args.test_sample_index),
    )
    print(
        f"Loaded fixed test image: dataset={test_sample_metadata['dataset_name']}, "
        f"sample_index={test_sample_metadata['sample_index']}, "
        f"sample_id={test_sample_metadata['sample_id']}, "
        f"test_split_samples={test_sample_metadata['test_split_samples']}"
    )

    results = []
    for model_key in selected_models:
        if model_key == "ours":
            model = build_ours_model().to(device)
        else:
            model = build_comparison_model(
                model_key=model_key,
                image_size=image_size,
                skip_fusion=args.skip_fusion,
            ).to(device)

        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        expected_parameters = (
            EXPECTED_ADD_FUSION_PARAMETERS.get(model_key)
            if args.skip_fusion == "add"
            and model_key in EXPECTED_ADD_FUSION_PARAMETERS
            else EXPECTED_COMPARISON_PARAMETERS.get(model_key)
        )
        if expected_parameters is not None and parameter_count != expected_parameters:
            raise RuntimeError(
                f"{MODEL_NAMES[model_key]} parameter audit failed: "
                f"expected {expected_parameters:,}, got {parameter_count:,}"
            )

        inference_optimization: Dict[str, Any] = {
            "enabled": False,
            "conv_bn_fusion": False,
            "prsf_exact_vectorization": False,
        }
        if args.optimize_inference:
            inference_optimization = optimize_model_for_inference(
                model=model,
                model_key=model_key,
                audit_inputs=inputs.to(device, non_blocking=True),
            )
        deployment_parameter_count = sum(
            parameter.numel() for parameter in model.parameters()
        )

        # Full Ours keeps its train-time auxiliary heads in the parameter count,
        # but validation/test speed must exclude deep and boundary supervision.
        forward_kwargs = (
            {"compute_auxiliary": False}
            if model_key == "ours"
            else {}
        )
        if model_key == "ours":
            _audit_ours_inference_outputs(
                model=model,
                inputs=inputs.to(device, non_blocking=True),
            )

        ours_model_metadata = None
        if model_key == "ours":
            model_core = getattr(model, "module", model)
            ours_model_metadata = {
                "features": list(model_core.features),
                "effective_switches": dict(model_core.ablation_config),
                "region_prior_internal_mask": bool(
                    model_core.prsf_use_region_prior
                ),
            }

        backend_metadata: Dict[str, Any] = {"name": "eager"}
        if args.backend == "torchscript":
            model, backend_metadata = convert_to_torchscript_backend(
                model=model,
                model_key=model_key,
                audit_inputs=inputs.to(device, non_blocking=True),
            )
            forward_kwargs = {}

        result = benchmark_inference_speed(
            model=model,
            inputs=inputs,
            device=device,
            warmup=args.warmup,
            repeats=args.repeats,
            rounds=args.rounds,
            use_amp=args.amp,
            forward_kwargs=forward_kwargs,
        )
        result["model_key"] = model_key
        result["model"] = MODEL_NAMES[model_key]
        result["parameters"] = parameter_count
        result["parameters_m"] = result["parameters"] / 1_000_000.0
        result["trainable_parameters"] = trainable_parameter_count
        result["deployment_parameters"] = deployment_parameter_count
        result["inference_optimization"] = inference_optimization
        result["backend"] = args.backend
        result["backend_metadata"] = backend_metadata
        result["test_sample"] = dict(test_sample_metadata)
        provenance = MODEL_PROVENANCE[model_key]
        result["source_file"] = provenance["source_file"]
        result["constructor"] = provenance["constructor"]
        result["constructor_kwargs"] = dict(provenance["constructor_kwargs"])
        result["forward_outputs"] = provenance["forward_outputs"]
        if model_key == "unet":
            result["constructor_kwargs"]["fusion_mode"] = args.skip_fusion
            result["constructor_kwargs"]["features"] = list(
                UNET_BENCHMARK_FEATURES
            )
        if model_key == "attention-unet":
            result["constructor_kwargs"]["features"] = list(
                ATTENTION_UNET_BENCHMARK_FEATURES
            )
        if model_key == "unext-s":
            result["constructor_kwargs"]["img_size"] = image_size
        if model_key == "ours":
            result["constructor_kwargs"]["features"] = ours_model_metadata[
                "features"
            ]
            result["constructor_kwargs"]["effective_switches"] = (
                ours_model_metadata["effective_switches"]
            )
            result["inference_auxiliary_supervision"] = {
                "mode": "same as model.eval() validation/test forward",
                "compute_auxiliary": False,
                "deep_supervision_outputs": False,
                "boundary_head_executed": False,
                "region_prior_internal_mask": ours_model_metadata[
                    "region_prior_internal_mask"
                ],
            }
        result["weights"] = "random initialization (architecture-only benchmark)"
        result["variant"] = (
            "Full SRM-UNet"
            if model_key == "ours"
            else (
                f"{args.skip_fusion}-fusion variant"
                if model_key == "unet"
                else (
                    "UNext_S class explicitly selected"
                    if model_key == "unext-s"
                    else "repository training configuration"
                )
            )
        )
        result["image_size"] = image_size
        result["cudnn_benchmark"] = bool(
            device.type == "cuda" and args.cudnn_benchmark
        )
        result["torch_version"] = torch.__version__
        result["cuda_version"] = torch.version.cuda
        result["cudnn_version"] = torch.backends.cudnn.version()
        result["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
        result["tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
        results.append(result)
        _print_result(result)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(
                results[0] if len(results) == 1 else {"results": results},
                handle,
                indent=2,
                ensure_ascii=False,
            )
        print(f"Saved result:  {output_path.resolve()}")


if __name__ == "__main__":
    main()
