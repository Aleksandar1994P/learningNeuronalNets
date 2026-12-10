from pathlib import Path

from .backend import cp, np


def get_latest_checkpoint_path(run_dir):
    if run_dir is None:
        raise ValueError("run_dir must not be None.")
    return Path(run_dir) / "latest_checkpoint.npz"


def get_best_checkpoint_path(run_dir, epoch):
    if run_dir is None:
        raise ValueError("run_dir must not be None.")
    return Path(run_dir) / f"best_checkpoint_epoch_{epoch}.npz"


def save_checkpoint(checkpoint_file, parameters):
    """Save model parameters to a compressed NumPy checkpoint."""
    if checkpoint_file is None:
        raise ValueError("checkpoint_file must not be None.")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty dictionary.")

    checkpoint_path = Path(checkpoint_file)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_parameters = {
        name: cp.asnumpy(value) if isinstance(value, cp.ndarray) else value
        for name, value in parameters.items()
    }
    np.savez_compressed(checkpoint_path, **cpu_parameters)

def load_checkpoint(checkpoint_file, parameters):
    """Load model parameters from a checkpoint and validate them against the model."""
    if checkpoint_file is None:
        raise ValueError("checkpoint_file must not be None.")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty dictionary.")

    checkpoint_path = Path(checkpoint_file)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
        expected_keys = set(parameters)
        checkpoint_keys = set(checkpoint.files)
        if checkpoint_keys != expected_keys:
            missing = sorted(expected_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - expected_keys)
            raise ValueError(
                f"Invalid checkpoint. Missing keys: {missing}; unexpected keys: {unexpected}"
            )

        loaded_parameters = {}
        for key in parameters:
            saved_array = checkpoint[key]
            if saved_array.shape != parameters[key].shape:
                raise ValueError(
                    f"Invalid checkpoint shape for {key}: expected "
                    f"{parameters[key].shape}, got {saved_array.shape}"
                )
            loaded_parameters[key] = np.asarray(saved_array, dtype=np.float32)

    return loaded_parameters
