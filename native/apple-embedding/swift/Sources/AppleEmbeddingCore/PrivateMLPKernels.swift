import Foundation
import MLX
import PrivateANEBridge

/// oMLX's classic variant 8: Q8 affine, group 64, BM=64/BK=32/BN=64.
/// Uses the pinned MLX implementation of qmm_t_impl at the same fixed tile.
/// NAX is a separate, currently unsupported candidate and is never claimed here.
public enum PrivateMLPKernels {
    /// ANE consumes channel-major FP16. Materialize that layout on the GPU;
    /// exporting a transposed view through asArray otherwise copies one scalar
    /// at a time in MLX Swift's generic CPU strided-copy implementation.
    static func packedANEInput(_ x: MLXArray) -> MLXArray {
        contiguous(x.reshaped(x.size / x.dim(-1), x.dim(-1)).transposed().asType(.float16))
    }

    static let qmm = MLXFast.metalKernel(
        name: "indexed_private_q8_variant8_v1",
        inputNames: ["w", "scales", "biases", "x", "K", "N", "M"],
        outputNames: ["y"],
        source: """
        constexpr int padded = 32 + 16 / sizeof(T);
        threadgroup T Xs[64 * padded];
        threadgroup T Ws[64 * padded];
        qmm_t_impl<T, 64, 8, true, 64, 32, 64>(
            w, scales, biases, x, y, Xs, Ws, K, N, M,
            threadgroup_position_in_grid, thread_index_in_threadgroup,
            simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
        header: String(cString: indexed_mlx_affine_kernel_header())
    )

    public static func affine(_ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray) -> MLXArray {
        let rows = x.size / x.dim(-1)
        let columns = weight.dim(0)
        return qmm([weight, scales, biases, x, Int32(x.dim(-1)), Int32(columns), Int32(rows)],
            template: [("T", x.dtype)],
            grid: (((columns + 63) / 64) * 32, ((rows + 63) / 64) * 2, 2),
            threadGroup: (32, 2, 2), outputShapes: [[1, rows, columns]], outputDTypes: [x.dtype])[0]
    }

    // Match the original merge's FP32 gate*up/(1+exp(-gate)), with one cast at
    // the end. Separate FP16 silu/multiply operations change this rounding.
    static let merge = MLXFast.metalKernel(
        name: "indexed_private_ane_merge_swiglu_v1",
        inputNames: ["ane", "gpu", "M", "A", "G"], outputNames: ["out"],
        source: """
        uint n = thread_position_in_grid.x;
        uint m = thread_position_in_grid.y;
        if (m >= uint(M) || n >= uint(A + G)) return;
        float gate, up;
        if (n < uint(A)) {
            gate = float(ane[n * M + m]);
            up = float(ane[(A + n) * M + m]);
        } else {
            uint suffix = n - A;
            uint base = m * (2 * G);
            gate = float(gpu[base + suffix]);
            up = float(gpu[base + G + suffix]);
        }
        out[m * (A + G) + n] = T(gate * up / (1.0f + exp(-gate)));
        """
    )

    /// Split gate/up merge kernel supporting unpadded GPU tail blocks:
    /// ANE channel stride is `aneM` (compiled sequenceLength), while GPU suffix
    /// and output only materialize `M` (`validRows <= aneM`) rows.
    static let mergeSplit = MLXFast.metalKernel(
        name: "indexed_private_ane_merge_swiglu_split_v1",
        inputNames: ["ane", "gpu_gate", "gpu_up", "M", "aneM", "A", "G"], outputNames: ["out"],
        source: """
        uint n = thread_position_in_grid.x;
        uint m = thread_position_in_grid.y;
        if (m >= uint(M) || n >= uint(A + G)) return;
        float gate, up;
        if (n < uint(A)) {
            gate = float(ane[n * uint(aneM) + m]);
            up = float(ane[(A + n) * uint(aneM) + m]);
        } else {
            uint suffix = n - A;
            uint base = m * uint(G) + suffix;
            gate = float(gpu_gate[base]);
            up = float(gpu_up[base]);
        }
        out[m * (A + G) + n] = T(gate * up / (1.0f + exp(-gate)));
        """
    )

    /// Fused ANE SwiGLU merge kernel: ANE already computed `silu(gate) * up` on-chip
    /// into `[aneHidden, aneM]` (50% less DRAM traffic), so GPU only copies the ANE half
    /// and computes SwiGLU for the GPU suffix half.
    static let mergeFusedSplit = MLXFast.metalKernel(
        name: "indexed_private_ane_merge_fused_swiglu_split_v1",
        inputNames: ["ane", "gpu_gate", "gpu_up", "M", "aneM", "A", "G"], outputNames: ["out"],
        source: """
        uint n = thread_position_in_grid.x;
        uint m = thread_position_in_grid.y;
        if (m >= uint(M) || n >= uint(A + G)) return;
        if (n < uint(A)) {
            out[m * (A + G) + n] = T(ane[n * uint(aneM) + m]);
        } else {
            uint suffix = n - A;
            uint base = m * uint(G) + suffix;
            float gate = float(gpu_gate[base]);
            float up = float(gpu_up[base]);
            out[m * (A + G) + n] = T(gate * up / (1.0f + exp(-gate)));
        }
        """
    )

    /// 3-in-1 ANE+GPU sum kernel: ANE already computed `down_ane(silu(gate_ane) * up_ane)`
    /// into `[hiddenDim, aneM]` (channel-major FP16), and GPU computed `down_gpu(silu(gate_gpu) * up_gpu)`
    /// into `[1, M, hiddenDim]`. Final MLP output is simply their elementwise sum.
    static let addTransposedANE = MLXFast.metalKernel(
        name: "indexed_private_ane_add_down_v1",
        inputNames: ["ane", "gpu_down", "M", "aneM", "D"], outputNames: ["out"],
        source: """
        uint d = thread_position_in_grid.x;
        uint m = thread_position_in_grid.y;
        if (m >= uint(M) || d >= uint(D)) return;
        float a = float(ane[d * uint(aneM) + m]);
        float g = float(gpu_down[m * uint(D) + d]);
        out[m * uint(D) + d] = T(a + g);
        """
    )

    static func addDown(_ ane: MLXArray, gpuDown: MLXArray, validRows: Int, aneRows: Int, hiddenDim: Int) -> MLXArray {
        addTransposedANE([ane, gpuDown, Int32(validRows), Int32(aneRows), Int32(hiddenDim)],
            template: [("T", gpuDown.dtype)], grid: (hiddenDim, validRows, 1),
            threadGroup: (32, 8, 1), outputShapes: [[1, validRows, hiddenDim]], outputDTypes: [gpuDown.dtype])[0]
    }

    /// Single-pass fused GPU SwiGLU kernel: replaces 7 separate MLX elementwise ops
    /// (cast, cast, neg, exp, add, mul, div, cast) with 1 Metal dispatch per layer (168 fewer dispatches/pass).
    static let gpuSwiGLUKernel = MLXFast.metalKernel(
        name: "indexed_private_gpu_swiglu_v1",
        inputNames: ["gate", "up", "N"], outputNames: ["out"],
        source: """
        uint i = thread_position_in_grid.x;
        if (i >= uint(N)) return;
        float g = float(gate[i]);
        float u = float(up[i]);
        out[i] = T(g * u / (1.0f + exp(-g)));
        """
    )

    static func swigluSplit(_ gpuGate: MLXArray, _ gpuUp: MLXArray, rows: Int, gpuHidden: Int) -> MLXArray {
        let total = rows * gpuHidden
        return gpuSwiGLUKernel([gpuGate, gpuUp, Int32(total)],
            template: [("T", gpuGate.dtype)],
            grid: (total, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, rows, gpuHidden]],
            outputDTypes: [gpuGate.dtype])[0]
    }

    static func activation(_ ane: MLXArray, gpu: MLXArray, rows: Int, aneHidden: Int, gpuHidden: Int) -> MLXArray {
        merge([ane, gpu, Int32(rows), Int32(aneHidden), Int32(gpuHidden)],
            template: [("T", gpu.dtype)], grid: (aneHidden + gpuHidden, rows, 1),
            threadGroup: (32, 8, 1), outputShapes: [[1, rows, aneHidden + gpuHidden]], outputDTypes: [gpu.dtype])[0]
    }

    static func activation(_ ane: MLXArray, gpuGate: MLXArray, gpuUp: MLXArray,
                           validRows: Int, aneRows: Int, aneHidden: Int, gpuHidden: Int,
                           anePreActivated: Bool = false) -> MLXArray {
        let kernel = anePreActivated ? mergeFusedSplit : mergeSplit
        return kernel([ane, gpuGate, gpuUp, Int32(validRows), Int32(aneRows), Int32(aneHidden), Int32(gpuHidden)],
            template: [("T", gpuGate.dtype)], grid: (aneHidden + gpuHidden, validRows, 1),
            threadGroup: (32, 8, 1), outputShapes: [[1, validRows, aneHidden + gpuHidden]], outputDTypes: [gpuGate.dtype])[0]
    }
}
