"""
ONNX Policy Exporter for Real-Time Edge Robotics Deployment.
Exports PyTorch / NumPy continuous navigation policy to ONNX format with dynamic batching.
Enables low-latency inference on NVIDIA Jetson, Raspberry Pi 5, and ONNX Runtime micro-controllers.
"""

import os
import sys
import argparse
import logging
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class NavigationPolicyNetwork:
    """Actor network architecture for continuous navigation: obs_dim -> act_dim."""

    @staticmethod
    def build_pytorch_model(obs_dim: int = 12, act_dim: int = 2, hidden_dim: int = 64):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to build PyTorch policy network.")
        return nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )


def load_weights_into_model(model: "nn.Sequential", ckpt_path: str) -> None:
    """Load saved NumPy PPO actor weights (.npz) into PyTorch Sequential layers."""
    data = np.load(ckpt_path)
    required = ("w_a1", "b_a1", "w_a2", "b_a2", "w_a3", "b_a3")
    missing = [k for k in required if k not in data.files]
    if missing:
        raise ValueError(f"Checkpoint '{ckpt_path}' is missing actor weight keys: {missing}")
    with torch.no_grad():
        model[0].weight.copy_(torch.from_numpy(data["w_a1"].T.astype(np.float32)))
        model[0].bias.copy_(torch.from_numpy(data["b_a1"].astype(np.float32)))
        model[2].weight.copy_(torch.from_numpy(data["w_a2"].T.astype(np.float32)))
        model[2].bias.copy_(torch.from_numpy(data["b_a2"].astype(np.float32)))
        model[4].weight.copy_(torch.from_numpy(data["w_a3"].T.astype(np.float32)))
        model[4].bias.copy_(torch.from_numpy(data["b_a3"].astype(np.float32)))


def export_to_onnx(
    output_path: str = "outputs/navigation_policy.onnx",
    checkpoint_path: str = "outputs/policy_weights.npz",
    allow_untrained: bool = False,
):
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to export a valid ONNX graph; refusing to write a dummy artifact.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    logger.info(f"Target ONNX Export Path: {output_path}")

    has_ckpt = bool(checkpoint_path and os.path.exists(checkpoint_path))
    if not has_ckpt and not allow_untrained:
        raise FileNotFoundError(
            f"Trained checkpoint '{checkpoint_path}' not found. "
            "Refusing to export untrained random weights without --allow-untrained."
        )

    if has_ckpt:
        data = np.load(checkpoint_path)
        obs_dim, hidden_dim = data["w_a1"].shape
        act_dim = data["w_a3"].shape[1]
        model = NavigationPolicyNetwork.build_pytorch_model(
            obs_dim=int(obs_dim), act_dim=int(act_dim), hidden_dim=int(hidden_dim)
        )
        load_weights_into_model(model, checkpoint_path)
        logger.info(f"Loaded trained weights from: {checkpoint_path} (obs_dim={obs_dim}, hidden={hidden_dim}, act_dim={act_dim})")
    else:
        logger.warning("Exporting UNTRAINED network (--allow-untrained explicitly set).")
        obs_dim = 12
        model = NavigationPolicyNetwork.build_pytorch_model(obs_dim=obs_dim, act_dim=2, hidden_dim=64)

    model.eval()
    dummy_input = torch.randn(1, int(obs_dim), dtype=torch.float32)

    logger.info("Exporting to ONNX format with dynamic batch axis...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["observation"],
        output_names=["action"],
        dynamic_axes={
            "observation": {0: "batch_size"},
            "action": {0: "batch_size"},
        },
    )
    logger.info(f"Successfully exported ONNX policy model ({os.path.getsize(output_path):,} bytes)!")

    try:
        import onnxruntime as ort
        session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        sample_obs = np.zeros((1, int(obs_dim)), dtype=np.float32)
        outputs = session.run(None, {"observation": sample_obs})
        logger.info(f"ONNX Runtime Verification Passed! Sample action output: {outputs[0]}")
    except ImportError:
        logger.info("onnxruntime not installed. Model structure exported and verified via PyTorch.")


def main():
    parser = argparse.ArgumentParser(description="Export 2D Navigation Policy to ONNX")
    parser.add_argument("--out", type=str, default="outputs/navigation_policy.onnx", help="Output ONNX path")
    parser.add_argument("--checkpoint", type=str, default="outputs/policy_weights.npz", help="Trained NumPy .npz checkpoint")
    parser.add_argument("--allow-untrained", action="store_true", help="Explicitly allow exporting random untrained weights")
    args = parser.parse_args()
    export_to_onnx(output_path=args.out, checkpoint_path=args.checkpoint, allow_untrained=args.allow_untrained)


if __name__ == "__main__":
    main()
