"""Read-only environment diagnostics; this module never installs packages."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any


PACKAGE_IMPORTS = {
    "torch": "torch",
    "transformers": "transformers",
    "sentence-transformers": "sentence_transformers",
    "langchain": "langchain",
    "pydantic": "pydantic",
    "PyYAML": "yaml",
    "rank-bm25": "rank_bm25",
    "faiss-cpu": "faiss",
    "ragas": "ragas",
    "deepeval": "deepeval",
    "dvc": "dvc",
}


@dataclass  # no slots=True: unsupported on Python 3.9 (the JupyterHub target)
class EnvironmentReport:
    python_version: str
    virtual_environment: str | None
    platform: str
    nvidia_smi_available: bool
    gpu_name: str | None
    driver_version: str | None
    cuda_version: str | None
    torch_cuda_available: bool
    torch_cuda_device_count: int
    torch_cuda_version: str | None
    gpu_total_memory_gb: float | None
    estimated_model_vram_gb: float | None
    gpu_vram_sufficient: bool | None
    packages: dict[str, str | None]
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _nvidia_summary() -> dict[str, str | float | None]:
    if shutil.which("nvidia-smi") is None:
        return {
            "gpu_name": None,
            "driver_version": None,
            "cuda_version": None,
            "gpu_total_memory_gb": None,
        }
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        first_line = completed.stdout.strip().splitlines()[0]
        gpu_name, driver_version, memory_mib = [part.strip() for part in first_line.split(",")]
        banner = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10, check=False).stdout
        cuda_version = banner.split("CUDA Version:", maxsplit=1)[1].split()[0] if "CUDA Version:" in banner else None
        return {
            "gpu_name": gpu_name,
            "driver_version": driver_version,
            "cuda_version": cuda_version,
            "gpu_total_memory_gb": round(float(memory_mib) / 1024, 2),
        }
    except (IndexError, OSError, subprocess.SubprocessError, ValueError):
        return {
            "gpu_name": None,
            "driver_version": None,
            "cuda_version": None,
            "gpu_total_memory_gb": None,
        }


def estimate_inference_vram_gb(
    parameter_count_billions: float | None,
    quantization: str = "none",
) -> float | None:
    """Estimate weight memory plus 25% runtime overhead for a model profile."""
    if parameter_count_billions is None:
        return None
    bytes_per_parameter = {"none": 2.0, "8bit": 1.0, "4bit": 0.5}[quantization]
    return round(parameter_count_billions * bytes_per_parameter * 1.25, 2)


def inspect_environment(
    model_parameters_billions: float | None = None,
    quantization: str = "none",
) -> EnvironmentReport:
    """Inspect Python, package, NVIDIA, CUDA, and PyTorch visibility."""
    nvidia = _nvidia_summary()
    packages: dict[str, str | None] = {}
    for distribution, module_name in PACKAGE_IMPORTS.items():
        try:
            importlib.import_module(module_name)
            packages[distribution] = importlib.metadata.version(distribution)
        except (ImportError, importlib.metadata.PackageNotFoundError):
            packages[distribution] = None

    torch_cuda_available = False
    device_count = 0
    torch_cuda_version = None
    try:
        torch = importlib.import_module("torch")
        torch_cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count())
        torch_cuda_version = torch.version.cuda
        if torch_cuda_available and not nvidia["gpu_name"]:
            nvidia["gpu_name"] = torch.cuda.get_device_name(0)
        if torch_cuda_available and nvidia["gpu_total_memory_gb"] is None:
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            nvidia["gpu_total_memory_gb"] = round(total_bytes / 1024**3, 2)
    except ImportError:
        pass

    estimated_model_vram_gb = estimate_inference_vram_gb(
        model_parameters_billions,
        quantization,
    )
    gpu_total_memory_gb = nvidia["gpu_total_memory_gb"]
    gpu_vram_sufficient = (
        None
        if estimated_model_vram_gb is None or gpu_total_memory_gb is None
        else bool(gpu_total_memory_gb >= estimated_model_vram_gb)
    )

    recommendations = [
        f"python -m pip install '{name}'"
        for name, version in packages.items()
        if version is None and name != "torch"
    ]
    if packages["torch"] is None:
        recommendations.append(
            "Ask the JupyterHub administrator for the approved PyTorch build "
            "matching this kernel's GPU and CUDA environment."
        )
    elif nvidia["gpu_name"] and not torch_cuda_available:
        recommendations.append(
            "PyTorch cannot use the allocated NVIDIA GPU; ask the JupyterHub administrator "
            "for the compatible CUDA-enabled build rather than replacing it automatically."
        )
    if gpu_vram_sufficient is False:
        recommendations.append(
            "Allocated GPU VRAM is below the estimated model requirement; "
            "request a larger GPU or explicitly configure validated 8-bit/4-bit quantization."
        )

    return EnvironmentReport(
        python_version=sys.version.split()[0],
        virtual_environment=os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_PREFIX"),
        platform=platform.platform(),
        nvidia_smi_available=shutil.which("nvidia-smi") is not None,
        gpu_name=nvidia["gpu_name"],
        driver_version=nvidia["driver_version"],
        cuda_version=nvidia["cuda_version"],
        torch_cuda_available=torch_cuda_available,
        torch_cuda_device_count=device_count,
        torch_cuda_version=torch_cuda_version,
        gpu_total_memory_gb=gpu_total_memory_gb,
        estimated_model_vram_gb=estimated_model_vram_gb,
        gpu_vram_sufficient=gpu_vram_sufficient,
        packages=packages,
        recommendations=recommendations,
    )


def print_environment_report(report: EnvironmentReport) -> None:
    """Render a compact diagnostic report and non-executing install suggestions."""
    print(f"Python: {report.python_version} | virtual environment: {report.virtual_environment or 'none'}")
    print(f"Platform: {report.platform}")
    print(
        f"NVIDIA GPU: {report.gpu_name or 'not detected'} | driver: {report.driver_version or 'n/a'} "
        f"| system CUDA: {report.cuda_version or 'n/a'}"
    )
    print(
        f"PyTorch CUDA: {report.torch_cuda_available} | devices: {report.torch_cuda_device_count} "
        f"| build CUDA: {report.torch_cuda_version or 'n/a'}"
    )
    print(
        f"GPU VRAM: {report.gpu_total_memory_gb or 'n/a'} GB | "
        f"estimated model requirement: {report.estimated_model_vram_gb or 'n/a'} GB | "
        f"sufficient: {report.gpu_vram_sufficient if report.gpu_vram_sufficient is not None else 'unknown'}"
    )
    for package, version in report.packages.items():
        print(f"{package}: {version or 'MISSING'}")
    if report.recommendations:
        print("\nSuggested commands (review before running; nothing is installed automatically):")
        for command in report.recommendations:
            print(f"  {command}")
