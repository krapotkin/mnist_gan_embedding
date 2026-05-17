"""ClearML logger module for training scripts."""

import argparse
from typing import Any, Dict, Optional

try:
    from clearml import Task, Logger
    CLEARML_AVAILABLE = True
except ImportError:
    CLEARML_AVAILABLE = False


class ClearMLLogger:
    """Logger wrapper for ClearML integration."""

    def __init__(
        self,
        project_name: str = "mnist-gan-embedding",
        task_name: Optional[str] = None,
        enabled: bool = True,
    ):
        """Initialize ClearML logger.

        Args:
            project_name: Name of the ClearML project
            task_name: Name of the task (experiment)
            enabled: Whether ClearML logging is enabled
        """
        self.enabled = enabled and CLEARML_AVAILABLE
        if not self.enabled:
            if not CLEARML_AVAILABLE:
                print("Warning: clearml not installed. Install with: pip install clearml")
            return

        try:
            # Set environment variables for ClearML
            import os
            os.environ.setdefault("CLEARML_WEB_HOST", "http://192.168.45.90:8080")
            os.environ.setdefault("CLEARML_API_HOST", "http://192.168.45.90:8008")
            os.environ.setdefault("CLEARML_FILES_HOST", "http://192.168.45.90:8081")
            os.environ.setdefault("CLEARML_API_ACCESS_KEY", "6Z17DJMY1TEUOND99BF9AR2MOD5TIQ")
            os.environ.setdefault("CLEARML_API_SECRET_KEY", "OkrLn17sDplJVnEOzs9XLsK8WL1WdWR9VWR3JVsn_NmiPDW8J7uTwoQp_87HOHzcC70")

            self.task = Task.init(
                project_name=project_name,
                task_name=task_name,
                output_uri=True,
            )
            self.logger = self.task.get_logger()
        except Exception as e:
            print(f"Warning: ClearML initialization failed ({e}). Logging disabled.")
            self.enabled = False
            return

    def log_scalar(self, name: str, value: float, step: int) -> None:
        """Log a scalar value.

        Args:
            name: Metric name
            value: Value to log
            step: Step number (epoch or iteration)
        """
        if not self.enabled:
            return
        self.logger.report_scalar(title="Metrics", series=name, value=value, iteration=step)

    def log_scalars(
        self, metrics: Dict[str, float], step: int, category: str = "Metrics"
    ) -> None:
        """Log multiple scalar values.

        Args:
            metrics: Dictionary of metric names and values
            step: Step number
            category: Category name for grouping in UI
        """
        if not self.enabled:
            return
        for name, value in metrics.items():
            self.logger.report_scalar(title=category, series=name, value=value, iteration=step)

    def log_hyperparams(self, params: Dict[str, Any]) -> None:
        """Log hyperparameters.

        Args:
            params: Dictionary of hyperparameter names and values
        """
        if not self.enabled:
            return
        self.task.connect(argparse.Namespace(**params))

    def log_image(self, name: str, image, step: int) -> None:
        """Log an image.

        Args:
            name: Image name
            image: PIL Image or numpy array
            step: Step number
        """
        if not self.enabled:
            return
        self.logger.report_image(title="Generated Images", series=name, image=image, iteration=step)

    def finish(self) -> None:
        """Finish the ClearML task."""
        if not self.enabled:
            return
        self.task.close()


def add_clearml_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ClearML-related arguments to argument parser.

    Args:
        parser: Argument parser to extend

    Returns:
        Extended argument parser
    """
    parser.add_argument(
        "--clearml-project",
        type=str,
        default="mnist-gan-embedding",
        help="ClearML project name (default: mnist-gan-embedding)",
    )
    parser.add_argument(
        "--clearml-task",
        type=str,
        default=None,
        help="ClearML task name (default: None, uses timestamp)",
    )
    parser.add_argument(
        "--disable-clearml",
        action="store_true",
        help="Disable ClearML logging",
    )
    return parser