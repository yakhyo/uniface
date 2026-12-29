# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""ONNX Runtime utilities for UniFace.

This module provides helper functions for creating and managing ONNX Runtime
inference sessions with automatic hardware acceleration detection.
"""

from __future__ import annotations

import functools

try:
    import onnxruntime as ort
except ImportError as e:
    raise ImportError(
        'onnxruntime is not installed. Install it with one of:\n'
        '  pip install "uniface[cpu]"   # CPU / Apple Silicon\n'
        '  pip install "uniface[gpu]"   # NVIDIA GPU (CUDA)\n'
        'Do not install both — they conflict.'
    ) from e

from uniface.log import Logger

__all__ = ['create_onnx_session', 'get_available_providers']


@functools.lru_cache(maxsize=1)
def get_available_providers() -> list[str]:
    """Get list of available ONNX Runtime execution providers.

    Automatically detects and prioritizes hardware acceleration:
    - CoreML on Apple Silicon (M1/M2/M3/M4)
    - CUDA on NVIDIA GPUs
    - CPU as fallback (always available)

    Returns:
        Ordered list of execution providers to use.

    Example:
        >>> providers = get_available_providers()
        >>> # On macOS: ['CoreMLExecutionProvider', 'CPUExecutionProvider']
        >>> # On Linux with CUDA: ['CUDAExecutionProvider', 'CPUExecutionProvider']
    """
    available = ort.get_available_providers()
    providers = []

    # Priority order: CoreML > CUDA > CPU
    if 'CoreMLExecutionProvider' in available:
        providers.append('CoreMLExecutionProvider')
        Logger.info('CoreML acceleration enabled (Apple Silicon)')

    if 'CUDAExecutionProvider' in available:
        providers.append('CUDAExecutionProvider')
        Logger.info('CUDA acceleration enabled (NVIDIA GPU)')

    # CPU is always available as fallback
    providers.append('CPUExecutionProvider')

    if len(providers) == 1:
        Logger.info('Using CPU execution (no hardware acceleration detected)')

    return providers


def create_onnx_session(
    model_path: str,
    providers: list[str] | None = None,
    *,
    coreml: bool = True,
    input_size: tuple[int, int] | None = None,
) -> ort.InferenceSession:
    """Create an ONNX Runtime inference session with optimal provider selection.

    Args:
        model_path: Path to the ONNX model file.
        providers: List of execution providers to use. If None, automatically
            detects best available providers.
        coreml: Whether automatic detection may pick CoreML. Pass False for models that run
            slower there than on the CPU.
        input_size: The (width, height) of every input, for a model exported with a dynamic
            height and width. CoreML is much faster when it knows the size up front. It is
            skipped before ONNX Runtime 1.21 or when a side is not a multiple of 32.

    Returns:
        Configured ONNX Runtime session.

    Raises:
        RuntimeError: If session creation fails.

    Example:
        >>> session = create_onnx_session('model.onnx')
        >>> # Automatically uses best available providers

        >>> session = create_onnx_session('model.onnx', providers=['CPUExecutionProvider'])
        >>> # Force CPU-only execution
    """
    if providers is None:
        providers = [p for p in get_available_providers() if coreml or p != 'CoreMLExecutionProvider']

    # Suppress ONNX Runtime warnings (e.g., CoreML partition warnings)
    # Log levels: 0=VERBOSE, 1=INFO, 2=WARNING, 3=ERROR, 4=FATAL
    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3  # Only show ERROR and FATAL

    if input_size is not None and 'CoreMLExecutionProvider' in providers:
        width, height = input_size
        has_mlprogram = tuple(map(int, ort.__version__.split('.')[:2])) >= (1, 21)
        if has_mlprogram and width % 32 == height % 32 == 0:
            for name, size in (('batch', 1), ('batch_size', 1), ('height', height), ('width', width)):
                sess_options.add_free_dimension_override_by_name(name, size)
            # The default NeuralNetwork format loses accuracy at a fixed size
            coreml_provider = ('CoreMLExecutionProvider', {'ModelFormat': 'MLProgram'})
            providers = [coreml_provider if p == 'CoreMLExecutionProvider' else p for p in providers]
        else:
            # Older releases ignore ModelFormat without an error, and CoreML is inexact at other sizes
            providers = [p for p in providers if p != 'CoreMLExecutionProvider'] or ['CPUExecutionProvider']

    try:
        session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
        active_provider = session.get_providers()[0]
        Logger.debug(f'Session created with provider: {active_provider}')

        # DEBUG level: only visible when the user opts in via enable_logging(logging.DEBUG)
        provider_names = {
            'CoreMLExecutionProvider': 'CoreML (Apple Silicon)',
            'CUDAExecutionProvider': 'CUDA (NVIDIA GPU)',
            'CPUExecutionProvider': 'CPU',
        }
        provider_display = provider_names.get(active_provider, active_provider)
        Logger.debug(f'Model loaded from {model_path} ({provider_display})')

        return session
    except Exception as e:
        Logger.error(f'Failed to create ONNX session: {e}', exc_info=True)
        raise RuntimeError(f'Failed to initialize ONNX Runtime session: {e}') from e
