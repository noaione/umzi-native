"""Package layout constants and parameter tables shared by the packers."""

from __future__ import annotations

import struct
from enum import IntEnum

MAGIC = b"UMZINPKG"
VERSION = 1
MAX_SECTIONS = 32
DIGEST_SIZE = 32
PREFIX = struct.Struct("<8sIIIIQ")
HEADER_SIZE = PREFIX.size + DIGEST_SIZE
SECTION = struct.Struct("<IIQQ")
ARCHITECTURE = struct.Struct("<8I")
TENSOR_SPEC = struct.Struct("<2i")
OPERATION = struct.Struct("<11i")

# Keep the tables below in step with umzi-common and the kernels in umzi-infer.
GATERV3_FAMILY = 1
GFISRV2_FAMILY = 2
GATERV2_FAMILY = 3
MOESR_FAMILY = 4
SMOSR_FAMILY = 5
FIGSR_FAMILY = 6
MOSR_FAMILY = 7
SCHEMAS = {"gaterv3": 1, "gfisrv2": 1, "gaterv2": 1, "moesr": 1, "smosr": 2, "figsr": 1, "mosr": 1}
# GateRV2 schema 1 architecture: input, output, scale, alignment, base
# channels, levels, latent blocks, the attention epsilon as float32, four
# encoder depths and four decoder depths. Unused levels are zero.
GATERV2_ARCHITECTURE = struct.Struct("<7If8I")
# GateRV2 schema 1 parameter table entry: byte offset and float32 count.
GATERV2_PARAMETER = struct.Struct("<QQ")
GATERV2_MAX_LEVELS = 4
MOESR_ARCHITECTURE = struct.Struct("<10I")
MOESR_CONFIG = (3, 3, 4, 2, 64, 9, 4, 3, 170, 96)
GFISRV2_ARCHITECTURE = struct.Struct("<7I")
GFISRV2_CONFIG = (3, 3, 4, 48, 24, 128, 30)
SMOSR_ARCHITECTURE = struct.Struct("<8I")
SMOSR_CONFIG = (3, 3, 2, 2, 48, 2, 3, 1)
# Input channels, output channels, kernel width after padding lanes for cuDNN.
SMOSR_FILTERS = (
    (8, 16, 1),
    (8, 48, 1),
    (8, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    *((48, 48, 3), (48, 48, 3), (48, 96, 3)) * 5,
    (48, 48, 3),
    (64, 16, 3),
)
FIGSR_ARCHITECTURE = struct.Struct("<11I")
FIGSR_CONFIG = (3, 3, 2, 4, 2, 32, 12, 80, 8, 13, 17)
# Input lanes, output lanes, kernel height and width, groups.
FIGSR_HEAD = (8, 32, 3, 3, 1)
FIGSR_BLOCK_FILTERS = (
    (32, 160, 3, 3, 1),
    (16, 16, 3, 3, 16),
    (16, 16, 1, 1, 1),
    (8, 8, 13, 13, 1),
    (8, 8, 1, 17, 1),
    (8, 8, 17, 1, 1),
    (80, 32, 3, 3, 1),
)
FIGSR_TAIL = ((32, 32, 3, 3, 1), (96, 32, 1, 1, 1), (32, 16, 3, 3, 1))
MOSR_ARCHITECTURE = struct.Struct("<10I")


class GateRV3Op(IntEnum):
    PACK = 0
    CONV = 1
    RMS = 2
    LOCAL = 3
    MEAN_PROJECT = 4
    LOCAL_SKIP = 5
    INCEPTION = 6
    GLOBAL_SKIP = 7
    SHUFFLE = 8
    CONCAT = 9
    SILU = 10
    SPAN = 11
    DEPTHWISE = 12
    ATTENTION = 13
    GATE = 14
    ADD = 15
    RGB = 16
    SHUFFLE_CONCAT = 17


def mosr_parameter_sizes(
    input_channels: int,
    output_channels: int,
    scale: int,
    blocks: int,
    dim: int,
    hidden: int,
    kernel_size: int,
    upsampler: int,
    dysample_groups: int,
) -> list[int]:
    """FP32 tensor sizes in bytes in native execution order."""

    def conv(inputs: int, outputs: int, kh: int = 3, kw: int = 3, groups: int = 1, *, bias: bool = True) -> list[int]:
        sizes = [outputs * (inputs // groups) * kh * kw * 4]
        if bias:
            sizes.append(outputs * 4)
        return sizes

    block = [
        dim * 4,
        dim * 4,
        *conv(dim, 2 * hidden),
        *conv(dim, dim, kernel_size, kernel_size, groups=dim),
        *conv(hidden, dim),
    ]
    sizes = conv(input_channels, dim)
    sizes += block * blocks
    sizes += conv(dim, 2 * dim)
    sizes += conv(2 * dim, dim)
    sizes += conv(dim, dim, 1, 1)
    sizes += conv(input_channels, dim)
    sizes += conv(dim, dim)
    sizes += conv(input_channels, dim, 1, 1)
    if upsampler == 0:
        sizes += conv(dim, output_channels * scale * scale)
    elif upsampler == 1:
        sizes += conv(dim, output_channels * scale * scale * 8)
    elif upsampler == 2:
        offset_ch = 2 * dysample_groups * scale * scale
        sizes += conv(dim, offset_ch, 1, 1)
        sizes += conv(dim, offset_ch, 1, 1, bias=False)
        sizes += conv(dim, output_channels, 1, 1)
    else:
        raise ValueError(f"Unsupported MoSR upsampler kind: {upsampler}")
    return sizes


def figsr_parameter_sizes() -> list[int]:
    """Unaligned byte sizes in the same order as FiGSR's native weight layout."""

    def convolution(cin: int, cout: int, kh: int, kw: int, groups: int) -> list[int]:
        return [cout * (cin // groups) * kh * kw * 4, cout * 4]

    norm_sizes = [(2 * channels + 2) * 4 for channels in (32, 16, 8)]
    block = [*norm_sizes, *(size for shape in FIGSR_BLOCK_FILTERS for size in convolution(*shape))]
    return [
        6 * 4,
        *convolution(*FIGSR_HEAD),
        *block * 24,
        *(size for shape in FIGSR_TAIL for size in convolution(*shape)),
    ]


def gfisrv2_parameter_sizes() -> list[int]:
    """FP32 tensor sizes in bytes in native execution order."""
    cin, cout, scale, dim, blocks, hidden, fourier = GFISRV2_CONFIG
    band = (dim - fourier) // 3
    packed = 2 * fourier

    def conv(inputs: int, outputs: int, taps: int = 9, groups: int = 1) -> list[int]:
        return [outputs * (inputs // groups) * taps * 4, outputs * 4]

    block = [
        dim * 4,
        dim * 4,
        *conv(dim, 2 * hidden),
        packed * 4,
        packed * 4,
        *conv(packed, packed, groups=packed),
        *conv(packed, packed, 1),
        fourier * 4,
        fourier * 4,
        *conv(band, band, groups=band),
        *conv(band, band, 11, band),
        *conv(band, band, 11, band),
        *conv(hidden, dim),
        dim * 4,
    ]
    return conv(cin, dim) + block * blocks + conv(dim, 2 * dim) + conv(2 * dim, dim) + conv(dim, cout * scale**2)


def moesr_parameter_sizes() -> list[int]:
    """Packed parameter sizes in bytes, in the order used by the native runner."""
    _, _, _, _, dim, groups, full, reduced, full_hidden, reduced_hidden = MOESR_CONFIG
    branch = dim // 8

    def convolution(cin: int, cout: int) -> list[int]:
        return [cin * cout * 9 * 2, cout * 4]

    def block(hidden: int) -> list[int]:
        depthwise = [size for taps in (9, 11, 11) for size in (branch * taps * 4, branch * 4)]
        return [dim * 4, dim * 4, *convolution(dim, 2 * hidden), *depthwise, *convolution(hidden, dim), dim * 4]

    sizes = convolution(3, dim)
    for _ in range(groups):
        sizes += block(full_hidden) * full
        sizes += convolution(dim, dim // 4)
        sizes += block(reduced_hidden) * reduced
        sizes += convolution(dim, 4 * dim)
    return sizes + convolution(dim, 48)


def _meta_counts(dim: int) -> list[int]:
    hidden, branch = 3 * dim // 2, dim // 8
    return [
        *(dim, dim, 2 * dim * dim, 2 * dim, 2 * dim * 2 * 9, 2 * dim, dim * dim, dim, dim),
        *(dim, dim, 2 * hidden * dim, 2 * hidden),
        *(branch * 9, branch, branch * 11, branch, branch * 11, branch),
        *(dim * hidden, dim, dim),
    ]


def gaterv2_parameter_counts(
    base: int, encoder: tuple[int, ...], decoder: tuple[int, ...], latent: int, channels: int = 3
) -> list[int]:
    """Return the float32 element count of each packed GateRV2 parameter in payload order.

    Keep the order in step with the GateRV2 kernel in umzi-infer.
    """
    counts = [base * channels * 9, base]
    for level, depth in enumerate(encoder):
        dim = base << level
        for _ in range(depth):
            counts += _meta_counts(dim)
        counts.append(dim // 2 * dim * 9)
    width = base << len(encoder)
    keys = width // 16
    for _ in range(latent):
        counts += [width, width, 3 * width * width, 3 * width, (2 * keys + width) * width, 2 * keys + width]
        counts += [width * 3 * width // 2, width]
    for index, depth in enumerate(decoder):
        dim = width >> index
        counts += [2 * dim * dim * 9, dim // 2 * dim, dim // 2]
        for _ in range(depth):
            counts += _meta_counts(dim // 2)
    counts += [channels * base * 9, channels]
    return counts
