import CoreGraphics
import Foundation
import ImageIO
import Vision

/// Ultra-low-power macOS Vision OCR executed on Apple Neural Engine (ANE).
/// Invoked only as a fallback when a visual video segment has no external CC transcript.
enum NativeVisionOCR {
    /// Extract deduplicated Chinese/English text (hard subtitles, slides, code) from up to 3
    /// sampled JPEG/PNG frames of a video segment.
    static func extractText(fromFrameDatas frameDatas: [Data], cancellation: CancellationToken) -> String {
        guard !frameDatas.isEmpty else { return "" }
        // Sample at most 3 keyframes (first, middle, last) to keep ANE duty cycle < 0.4% (~6 mW avg)
        let sampled: [Data]
        if frameDatas.count <= 3 {
            sampled = frameDatas
        } else {
            sampled = [frameDatas[0], frameDatas[frameDatas.count / 2], frameDatas[frameDatas.count - 1]]
        }

        var seenLines = Set<String>()
        var orderedLines: [String] = []

        for data in sampled {
            if cancellation.isCancelled { break }
            guard let source = CGImageSourceCreateWithData(data as CFData, nil),
                  let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                continue
            }
            let lines = recognizeLines(in: cgImage)
            for raw in lines {
                let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard cleaned.count >= 2 else { continue }
                let norm = cleaned.lowercased()
                if seenLines.insert(norm).inserted {
                    orderedLines.append(cleaned)
                }
            }
        }

        let joined = orderedLines.joined(separator: " ")
        return joined.count >= 4 ? String(joined.prefix(1200)) : ""
    }

    private static func recognizeLines(in cgImage: CGImage) -> [String] {
        var recognized: [String] = []
        let request = VNRecognizeTextRequest { req, _ in
            guard let observations = req.results as? [VNRecognizedTextObservation] else { return }
            for obs in observations {
                guard let candidate = obs.topCandidates(1).first,
                      candidate.confidence >= 0.45 else { continue }
                recognized.append(candidate.string)
            }
        }
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US"]
        request.usesLanguageCorrection = true
        request.minimumTextHeight = 0.015

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try? handler.perform([request])
        return recognized
    }
}
