"""Limit Sobel edge magnitudes between the median and Gaussian stages."""

import math

import numpy as np

from monai.deploy.core import Image, Operator, OperatorSpec


def clip_intensity(array: np.ndarray, lower: float, upper: float) -> np.ndarray:
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 <= lower <= upper <= 1):
        raise ValueError("Clip bounds must satisfy 0 <= lower <= upper <= 1.")
    if not isinstance(array, np.ndarray) or not np.issubdtype(array.dtype, np.floating):
        raise TypeError("Clipping expects a floating-point image array.")
    if array.ndim != 3 or array.shape[-1] != 3 or not array.size or not np.isfinite(array).all():
        raise ValueError("Clipping expects a non-empty, finite H×W×3 image.")
    return np.clip(array, lower, upper).astype(array.dtype, copy=False)


class IntensityClippingOperator(Operator):
    def __init__(self, fragment, *args, lower=0.0, upper=0.12, **kwargs):
        self.lower = lower
        self.upper = upper
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("in1")
        spec.output("out1")

    def compute(self, op_input, op_output, context):
        image = op_input.receive("in1")
        if isinstance(image, Image):
            clipped = clip_intensity(image.asnumpy(), self.lower, self.upper)
            result = Image(clipped, metadata=image.metadata().copy())
        else:
            result = clip_intensity(image, self.lower, self.upper)
        op_output.emit(result, "out1")
