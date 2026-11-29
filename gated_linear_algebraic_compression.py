"""
F(x): GATED LINEAR UNIT WITH ALGEBRAIC COMPRESSION (BLOCK DIAGRAM)
==================================================================
Formula:
    F(x) = (x * Phi(1.8x)) / sqrt(1 + 0.0625 * x^2)

Complete, modular implementation of every single block depicted in the
block diagram—available in both pure Python/NumPy and PyTorch `nn.Module`
components—along with an exact step-by-step trace verifying the diagram's
worked example (x = 2 -> F(2) ≈ 1.788).

Components Implemented (matching the block diagram 1-to-1):
  Numerator (Gating Path):
    1. LinearGain           : Multiply by 1.8           -> 1.8x
    2. NormalCDF            : Standard Normal CDF Phi(.) -> Phi(1.8x)
    3. ElementWiseMultiplier: Multiply Phi(1.8x) by x   -> x * Phi(1.8x)
  Denominator (Compression Path):
    4. SquaringOperator     : Square x                  -> x^2
    5. ScalarMultiplication : Multiply by 0.0625        -> 0.0625 * x^2
    6. AdditionUnit         : Add 1                     -> 1 + 0.0625 * x^2
    7. SquareRoot           : sqrt(.)                   -> sqrt(1 + 0.0625 * x^2)
  Output Stage:
    8. DivisionUnit         : Divide Numerator by Denominator -> F(x)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Union

import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# PART 1: NUMPY / SCALAR BLOCK DIAGRAM COMPONENTS
# =============================================================================

class LinearGainNP:
    """Block 1 (Numerator Path): Multiply input x by scalar gain 1.8."""
    def __init__(self, gain: float = 1.8):
        self.gain = gain

    def forward(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.gain * x


class NormalCDFNP:
    """
    Block 2 (Numerator Path): Standard Normal Cumulative Distribution Function Phi(z).
      Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
    """
    def forward(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(z, np.ndarray):
            vec_erf = np.vectorize(math.erf)
            return 0.5 * (1.0 + vec_erf(z / math.sqrt(2.0)))
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


class ElementWiseMultiplierNP:
    """Block 3 (Numerator Path): Multiply gating value Phi(1.8x) by x."""
    def forward(
        self,
        x: Union[float, np.ndarray],
        gate: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        return x * gate


class SquaringOperatorNP:
    """Block 4 (Denominator / Compression Path): Square x -> x^2."""
    def forward(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return x ** 2


class ScalarMultiplicationNP:
    """Block 5 (Denominator / Compression Path): Multiply x^2 by 0.0625."""
    def __init__(self, scale: float = 0.0625):
        self.scale = scale

    def forward(self, x_squared: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.scale * x_squared


class AdditionUnitNP:
    """Block 6 (Denominator / Compression Path): Add 1 -> 1 + 0.0625 * x^2."""
    def __init__(self, bias: float = 1.0):
        self.bias = bias

    def forward(self, scaled_sq: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.bias + scaled_sq


class SquareRootNP:
    """Block 7 (Denominator / Compression Path): Square root -> sqrt(1 + 0.0625 * x^2)."""
    def forward(self, val: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(val, np.ndarray):
            return np.sqrt(val)
        return math.sqrt(val)


class DivisionUnitNP:
    """Block 8 (Output Stage): Divide Numerator by Denominator -> F(x)."""
    def forward(
        self,
        numerator: Union[float, np.ndarray],
        denominator: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        return numerator / denominator


@dataclass
class GatedLinearAlgebraicCompressionNP:
    """Full end-to-end NumPy / Python assembly of all 8 blocks in the diagram."""
    gain: float = 1.8
    compression_scale: float = 0.0625

    def __post_init__(self):
        # Numerator Path blocks
        self.linear_gain = LinearGainNP(gain=self.gain)
        self.normal_cdf = NormalCDFNP()
        self.elem_multiplier = ElementWiseMultiplierNP()

        # Denominator (Compression Path) blocks
        self.squaring_op = SquaringOperatorNP()
        self.scalar_mult = ScalarMultiplicationNP(scale=self.compression_scale)
        self.addition_unit = AdditionUnitNP(bias=1.0)
        self.square_root = SquareRootNP()

        # Final Output block
        self.division_unit = DivisionUnitNP()

    def forward_with_trace(self, x: Union[float, np.ndarray]) -> Dict[str, Union[float, np.ndarray]]:
        """Executes every block sequentially and returns intermediate signals."""
        # --- Numerator Path ---
        scaled_x = self.linear_gain.forward(x)                    # 1.8x
        gating_val = self.normal_cdf.forward(scaled_x)            # Phi(1.8x)
        numerator = self.elem_multiplier.forward(x, gating_val)   # x * Phi(1.8x)

        # --- Denominator (Compression Path) ---
        x_sq = self.squaring_op.forward(x)                        # x^2
        scaled_sq = self.scalar_mult.forward(x_sq)                # 0.0625 * x^2
        sum_term = self.addition_unit.forward(scaled_sq)          # 1 + 0.0625 * x^2
        denominator = self.square_root.forward(sum_term)          # sqrt(1 + 0.0625 * x^2)

        # --- Division Unit ---
        output = self.division_unit.forward(numerator, denominator)

        return {
            "input_x": x,
            "1_linear_gain_1.8x": scaled_x,
            "2_normal_cdf_Phi(1.8x)": gating_val,
            "3_numerator_x_Phi(1.8x)": numerator,
            "4_squaring_x^2": x_sq,
            "5_scalar_mult_0.0625x^2": scaled_sq,
            "6_addition_1+0.0625x^2": sum_term,
            "7_denominator_sqrt": denominator,
            "8_output_F(x)": output,
        }

    def __call__(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.forward_with_trace(x)["8_output_F(x)"]


# =============================================================================
# PART 2: PYTORCH NEURAL NETWORK BLOCK DIAGRAM COMPONENTS (nn.Module)
# =============================================================================

class LinearGain(nn.Module):
    """Block 1: Multiply input x by 1.8."""
    def __init__(self, gain: float = 1.8):
        super().__init__()
        self.gain = gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gain * x


class NormalCDF(nn.Module):
    """Block 2: Standard Normal CDF Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))."""
    def __init__(self):
        super().__init__()
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return 0.5 * (1.0 + torch.erf(z * self.inv_sqrt2))


class ElementWiseMultiplier(nn.Module):
    """Block 3: Element-wise multiply Phi(1.8x) by x."""
    def forward(self, x: torch.Tensor, gating_value: torch.Tensor) -> torch.Tensor:
        return x * gating_value


class SquaringOperator(nn.Module):
    """Block 4: Square x -> x^2."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.square(x)


class ScalarMultiplication(nn.Module):
    """Block 5: Multiply x^2 by 0.0625."""
    def __init__(self, scale: float = 0.0625):
        super().__init__()
        self.scale = scale

    def forward(self, x_sq: torch.Tensor) -> torch.Tensor:
        return self.scale * x_sq


class AdditionUnit(nn.Module):
    """Block 6: Add 1 -> 1 + 0.0625 * x^2."""
    def __init__(self, bias: float = 1.0):
        super().__init__()
        self.bias = bias

    def forward(self, scaled_sq: torch.Tensor) -> torch.Tensor:
        return self.bias + scaled_sq


class SquareRoot(nn.Module):
    """Block 7: Square root -> sqrt(1 + 0.0625 * x^2)."""
    def forward(self, sum_term: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(sum_term)


class DivisionUnit(nn.Module):
    """Block 8: Divide Numerator by Denominator -> F(x)."""
    def forward(self, numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        return numerator / denominator


class GatedLinearAlgebraicCompression(nn.Module):
    """
    PyTorch Activation Module implementing F(x) = (x * Phi(1.8x)) / sqrt(1 + 0.0625 * x^2)
    explicitly wired through all 8 block diagram submodules.
    """
    def __init__(self, gain: float = 1.8, compression_scale: float = 0.0625):
        super().__init__()
        # Numerator Path
        self.linear_gain = LinearGain(gain=gain)
        self.normal_cdf = NormalCDF()
        self.elementwise_multiplier = ElementWiseMultiplier()

        # Denominator (Compression Path)
        self.squaring_operator = SquaringOperator()
        self.scalar_multiplication = ScalarMultiplication(scale=compression_scale)
        self.addition_unit = AdditionUnit(bias=1.0)
        self.square_root = SquareRoot()

        # Output Division Stage
        self.division_unit = DivisionUnit()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Numerator Path
        z = self.linear_gain(x)
        gate = self.normal_cdf(z)
        numerator = self.elementwise_multiplier(x, gate)

        # Denominator (Compression Path)
        x_sq = self.squaring_operator(x)
        scaled_sq = self.scalar_multiplication(x_sq)
        added = self.addition_unit(scaled_sq)
        denominator = self.square_root(added)

        # Division Unit
        return self.division_unit(numerator, denominator)


# =============================================================================
# PART 3: VERIFICATION AGAINST WORKED EXAMPLE (x = 2) & GRADIENT CHECK
# =============================================================================

if __name__ == "__main__":
    # 1. Verify exact step-by-step worked example from the diagram (x = 2)
    np_block = GatedLinearAlgebraicCompressionNP()
    trace = np_block.forward_with_trace(2.0)

    print("=== STEP-BY-STEP BLOCK TRACE (Example Input x = 2) ===")
    for stage, value in trace.items():
        print(f"  {stage:<28}: {value:.6f}")

    # 2. Verify PyTorch module & autograd compatibility
    torch_act = GatedLinearAlgebraicCompression()
    x_tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
    y_tensor = torch_act(x_tensor)
    y_tensor.sum().backward()

    print("\n=== PYTORCH MODULE & AUTOGRAD VERIFICATION ===")
    print("  Input x       :", x_tensor.detach().tolist())
    print("  Output F(x)   :", [round(v, 6) for v in y_tensor.detach().tolist()])
    print("  Gradient F'(x):", [round(g, 6) for g in x_tensor.grad.tolist()])
