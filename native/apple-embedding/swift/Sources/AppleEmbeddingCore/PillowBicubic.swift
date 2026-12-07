import Foundation

/// Byte-for-byte compatible ARM64 NEON SIMD implementation of Pillow's 8-bit BICUBIC resize.
///
/// WeMM's published Python path performs a forced Pillow resize to 448×448
/// before Qwen patchification.  Core Image's similarly named filter uses a
/// different downsampling kernel, which is enough to move image embeddings in
/// the unified text/image space.  This port uses exact 22-bit fixed-point
/// coefficients with `SIMD4<Int32>` NEON vectorization and an optional fused
/// CHW float normalization vertical pass (zero intermediate RGBA allocation).
enum PillowBicubic {
    private static let precisionBits = 22
    private static let coefficientScale = 1 << precisionBits
    private static let rounding = Int32(1 << (precisionBits - 1))

    private struct CacheKey: Hashable {
        let input: Int
        let output: Int
    }

    private struct Coefficients {
        let starts: [Int]
        let counts: [Int]
        let kernelSize: Int
        let values: [Int32]
    }

    private static let cacheLock = NSLock()
    private nonisolated(unsafe) static var coefficientCache: [CacheKey: Coefficients] = [:]

    /// Two-pass NEON-vectorized horizontal resample into an intermediate RGBA buffer.
    private static func horizontalPass(
        _ source: [UInt8],
        width sourceWidth: Int,
        height sourceHeight: Int,
        to targetWidth: Int,
        horizontal: Coefficients
    ) -> [UInt8] {
        var intermediate = [UInt8](repeating: 255, count: targetWidth * sourceHeight * 4)
        let roundVec = SIMD4<Int32>(repeating: rounding)
        let zeroVec = SIMD4<Int32>(repeating: 0)
        let maxVec = SIMD4<Int32>(repeating: 255)

        source.withUnsafeBufferPointer { srcBuf in
            intermediate.withUnsafeMutableBufferPointer { interBuf in
                horizontal.starts.withUnsafeBufferPointer { startsBuf in
                    horizontal.counts.withUnsafeBufferPointer { countsBuf in
                        horizontal.values.withUnsafeBufferPointer { valuesBuf in
                            let src = srcBuf.baseAddress!
                            let inter = interBuf.baseAddress!
                            let starts = startsBuf.baseAddress!
                            let counts = countsBuf.baseAddress!
                            let values = valuesBuf.baseAddress!
                            let kSize = horizontal.kernelSize
                            let srcRowStride = sourceWidth * 4
                            let dstRowStride = targetWidth * 4

                            for y in 0 ..< sourceHeight {
                                let rowSrcBase = y * srcRowStride
                                let rowDstBase = y * dstRowStride
                                for x in 0 ..< targetWidth {
                                    let start = starts[x]
                                    let count = counts[x]
                                    let kernelOffset = x * kSize
                                    let destination = rowDstBase + x * 4
                                    var px = rowSrcBase + start * 4
                                    var sum = roundVec
                                    for tap in 0 ..< count {
                                        let coeff = values[kernelOffset + tap]
                                        let pixel = SIMD4<Int32>(
                                            Int32(src[px]),
                                            Int32(src[px + 1]),
                                            Int32(src[px + 2]),
                                            0
                                        )
                                        sum &+= pixel &* coeff
                                        px += 4
                                    }
                                    let shifted = sum &>> Int32(precisionBits)
                                    let clamped = shifted.clamped(lowerBound: zeroVec, upperBound: maxVec)
                                    inter[destination] = UInt8(truncatingIfNeeded: clamped[0])
                                    inter[destination + 1] = UInt8(truncatingIfNeeded: clamped[1])
                                    inter[destination + 2] = UInt8(truncatingIfNeeded: clamped[2])
                                }
                            }
                        }
                    }
                }
            }
        }
        return intermediate
    }

    static func resizeRGBA(
        _ source: [UInt8],
        width sourceWidth: Int,
        height sourceHeight: Int,
        to targetWidth: Int,
        _ targetHeight: Int
    ) -> [UInt8] {
        precondition(source.count == sourceWidth * sourceHeight * 4)
        let horizontal = cachedCoefficients(input: sourceWidth, output: targetWidth)
        let vertical = cachedCoefficients(input: sourceHeight, output: targetHeight)
        let intermediate = horizontalPass(
            source, width: sourceWidth, height: sourceHeight, to: targetWidth, horizontal: horizontal
        )

        var output = [UInt8](repeating: 255, count: targetWidth * targetHeight * 4)
        let roundVec = SIMD4<Int32>(repeating: rounding)
        let zeroVec = SIMD4<Int32>(repeating: 0)
        let maxVec = SIMD4<Int32>(repeating: 255)

        intermediate.withUnsafeBufferPointer { interBuf in
            output.withUnsafeMutableBufferPointer { outBuf in
                vertical.starts.withUnsafeBufferPointer { startsBuf in
                    vertical.counts.withUnsafeBufferPointer { countsBuf in
                        vertical.values.withUnsafeBufferPointer { valuesBuf in
                            let inter = interBuf.baseAddress!
                            let out = outBuf.baseAddress!
                            let starts = startsBuf.baseAddress!
                            let counts = countsBuf.baseAddress!
                            let values = valuesBuf.baseAddress!
                            let kSize = vertical.kernelSize
                            let rowStride = targetWidth * 4
                            for y in 0 ..< targetHeight {
                                let start = starts[y]
                                let count = counts[y]
                                let kernelOffset = y * kSize
                                let rowDstBase = y * rowStride
                                let startRowOffset = start * rowStride
                                for x in 0 ..< targetWidth {
                                    let x4 = x * 4
                                    let destination = rowDstBase + x4
                                    var px = startRowOffset + x4
                                    var sum = roundVec
                                    for tap in 0 ..< count {
                                        let coeff = values[kernelOffset + tap]
                                        let pixel = SIMD4<Int32>(
                                            Int32(inter[px]),
                                            Int32(inter[px + 1]),
                                            Int32(inter[px + 2]),
                                            0
                                        )
                                        sum &+= pixel &* coeff
                                        px += rowStride
                                    }
                                    let shifted = sum &>> Int32(precisionBits)
                                    let clamped = shifted.clamped(lowerBound: zeroVec, upperBound: maxVec)
                                    out[destination] = UInt8(truncatingIfNeeded: clamped[0])
                                    out[destination + 1] = UInt8(truncatingIfNeeded: clamped[1])
                                    out[destination + 2] = UInt8(truncatingIfNeeded: clamped[2])
                                }
                            }
                        }
                    }
                }
            }
        }
        return output
    }

    /// Fused NEON bicubic resize + CHW FP32 normalization lookup.
    /// Produces the exact bit-identical output of `VisionPatches.normalizedCHW(resizeRGBA(...))`
    /// while eliminating the intermediate `side * side * 4` RGBA buffer and second full pass.
    static func resizeNormalizedCHW(
        _ source: [UInt8],
        width sourceWidth: Int,
        height sourceHeight: Int,
        to side: Int,
        table: [Float]
    ) -> [Float] {
        precondition(source.count == sourceWidth * sourceHeight * 4)
        precondition(table.count == 256)
        let horizontal = cachedCoefficients(input: sourceWidth, output: side)
        let vertical = cachedCoefficients(input: sourceHeight, output: side)
        let intermediate = horizontalPass(
            source, width: sourceWidth, height: sourceHeight, to: side, horizontal: horizontal
        )

        let pixels = side * side
        var result = [Float](repeating: 0, count: pixels * 3)
        let roundVec = SIMD4<Int32>(repeating: rounding)
        let zeroVec = SIMD4<Int32>(repeating: 0)
        let maxVec = SIMD4<Int32>(repeating: 255)

        intermediate.withUnsafeBufferPointer { interBuf in
            table.withUnsafeBufferPointer { tableBuf in
                result.withUnsafeMutableBufferPointer { outBuf in
                    vertical.starts.withUnsafeBufferPointer { startsBuf in
                        vertical.counts.withUnsafeBufferPointer { countsBuf in
                            vertical.values.withUnsafeBufferPointer { valuesBuf in
                                let inter = interBuf.baseAddress!
                                let lut = tableBuf.baseAddress!
                                let dst = outBuf.baseAddress!
                                let starts = startsBuf.baseAddress!
                                let counts = countsBuf.baseAddress!
                                let values = valuesBuf.baseAddress!
                                let kSize = vertical.kernelSize
                                let rowStride = side * 4
                                let c1 = pixels
                                let c2 = pixels * 2

                                for y in 0 ..< side {
                                    let start = starts[y]
                                    let count = counts[y]
                                    let kernelOffset = y * kSize
                                    let startRowOffset = start * rowStride
                                    let pixelRowBase = y * side
                                    for x in 0 ..< side {
                                        var px = startRowOffset + x * 4
                                        var sum = roundVec
                                        for tap in 0 ..< count {
                                            let coeff = values[kernelOffset + tap]
                                            let pixel = SIMD4<Int32>(
                                                Int32(inter[px]),
                                                Int32(inter[px + 1]),
                                                Int32(inter[px + 2]),
                                                0
                                            )
                                            sum &+= pixel &* coeff
                                            px += rowStride
                                        }
                                        let shifted = sum &>> Int32(precisionBits)
                                        let clamped = shifted.clamped(lowerBound: zeroVec, upperBound: maxVec)
                                        let pIdx = pixelRowBase + x
                                        dst[pIdx] = lut[Int(clamped[0])]
                                        dst[c1 + pIdx] = lut[Int(clamped[1])]
                                        dst[c2 + pIdx] = lut[Int(clamped[2])]
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return result
    }

    private static func cachedCoefficients(input: Int, output: Int) -> Coefficients {
        let key = CacheKey(input: input, output: output)
        cacheLock.lock()
        if let cached = coefficientCache[key] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()
        let computed = coefficients(input: input, output: output)
        cacheLock.lock()
        if coefficientCache.count >= 32 {
            coefficientCache.removeAll(keepingCapacity: true)
        }
        coefficientCache[key] = computed
        cacheLock.unlock()
        return computed
    }

    private static func coefficients(input: Int, output: Int) -> Coefficients {
        let scale = Double(input) / Double(output)
        let filterScale = max(scale, 1.0)
        let support = 2.0 * filterScale
        let kernelSize = Int(ceil(support)) * 2 + 1
        let inverseFilterScale = 1.0 / filterScale
        var starts = [Int](repeating: 0, count: output)
        var counts = [Int](repeating: 0, count: output)
        var values = [Int32](repeating: 0, count: output * kernelSize)

        for destination in 0 ..< output {
            let center = (Double(destination) + 0.5) * scale
            let minimum = max(0, Int(center - support + 0.5))
            let maximum = min(input, Int(center + support + 0.5))
            let count = maximum - minimum
            var weights = [Double](repeating: 0, count: count)
            var total = 0.0
            for tap in 0 ..< count {
                let distance = (Double(tap + minimum) - center + 0.5) * inverseFilterScale
                let weight = bicubic(distance)
                weights[tap] = weight
                total += weight
            }
            starts[destination] = minimum
            counts[destination] = count
            if total != 0 {
                for tap in 0 ..< count {
                    let normalized = weights[tap] / total
                    let scaled = normalized * Double(coefficientScale)
                    let rounded = normalized < 0 ? Int(scaled - 0.5) : Int(scaled + 0.5)
                    values[destination * kernelSize + tap] = Int32(rounded)
                }
            }
        }
        return Coefficients(
            starts: starts,
            counts: counts,
            kernelSize: kernelSize,
            values: values
        )
    }

    private static func bicubic(_ input: Double) -> Double {
        let x = abs(input)
        let a = -0.5
        if x < 1.0 {
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        }
        if x < 2.0 {
            return (((x - 5.0) * x + 8.0) * x - 4.0) * a
        }
        return 0.0
    }
}
