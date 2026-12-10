import Foundation

public struct SpooledIngestJob: Codable, Sendable {
    public let pathname: String
    public let body: Data
    public let enqueuedAt: Double
    public let recordID: String
}

public struct SpoolStatus: Sendable {
    public let pendingJobs: Int
    public let pendingBytes: UInt64
    public let isDraining: Bool
    public let drainedTotal: Int
    public let failedTotal: Int
}

/// Persistent FIFO disk spool queue for `/api/ingest` payloads.
/// When MLX weights are unloaded (or reloading), incoming video/transcript
/// segments are written atomically to disk and acknowledged immediately (~1 ms),
/// then drained asynchronously in FIFO order once MLX finishes reloading (~1.5s).
public final class DiskIngestSpool: @unchecked Sendable {
    public let directoryURL: URL
    public let maxBytes: UInt64
    private let lock = NSLock()
    private let drainQueue = DispatchQueue(label: "indexed.ingest.spool.drain", qos: .utility)
    private var sequence: UInt64 = 0
    private var isDraining = false
    private var drainedTotal = 0
    private var failedTotal = 0
    private var processor: (@Sendable (SpooledIngestJob) throws -> Void)?

    public init(directoryURL: URL, maxBytes: UInt64 = 2 * 1024 * 1024 * 1024) throws {
        self.directoryURL = directoryURL
        self.maxBytes = maxBytes
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
    }

    public func setProcessor(_ processor: @escaping @Sendable (SpooledIngestJob) throws -> Void) {
        lock.withLock { self.processor = processor }
    }

    public var hasPendingWork: Bool {
        let draining = lock.withLock { isDraining }
        if draining { return true }
        return !pendingFileURLs().isEmpty
    }

    public var status: SpoolStatus {
        let files = pendingFileURLs()
        var totalBytes: UInt64 = 0
        for url in files {
            if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
               let size = attrs[.size] as? NSNumber {
                totalBytes += size.uint64Value
            }
        }
        return lock.withLock {
            SpoolStatus(
                pendingJobs: files.count,
                pendingBytes: totalBytes,
                isDraining: isDraining,
                drainedTotal: drainedTotal,
                failedTotal: failedTotal
            )
        }
    }

    @discardableResult
    public func enqueue(pathname: String, body: Data, recordID: String) throws -> String {
        let currentStatus = status
        let estimatedSize = UInt64(body.count) + 512
        guard currentStatus.pendingBytes + estimatedSize <= maxBytes else {
            throw ServiceError.overloaded("Disk ingest spool capacity exceeded (\(maxBytes / (1024 * 1024)) MB)")
        }
        let job = SpooledIngestJob(
            pathname: pathname,
            body: body,
            enqueuedAt: Date().timeIntervalSince1970,
            recordID: recordID
        )
        let encoded = try JSONEncoder().encode(job)
        let (ms, seq) = lock.withLock { () -> (UInt64, UInt64) in
            sequence &+= 1
            return (UInt64(Date().timeIntervalSince1970 * 1000), sequence)
        }
        let name = String(format: "%016llu-%08llu-%@.json", ms, seq, String(UUID().uuidString.prefix(8)))
        let finalURL = directoryURL.appendingPathComponent(name)
        let tempURL = directoryURL.appendingPathComponent(".\(name).tmp")
        try encoded.write(to: tempURL, options: [])
        try FileManager.default.moveItem(at: tempURL, to: finalURL)
        triggerDrain()
        return name
    }

    public func startDrainingIfNeeded() {
        if !pendingFileURLs().isEmpty {
            triggerDrain()
        }
    }

    public func triggerDrain() {
        let shouldStart = lock.withLock { () -> Bool in
            guard !isDraining else { return false }
            isDraining = true
            return true
        }
        guard shouldStart else { return }
        drainQueue.async { [weak self] in
            self?.drainLoop()
        }
    }

    private func pendingFileURLs() -> [URL] {
        guard let urls = try? FileManager.default.contentsOfDirectory(
            at: directoryURL,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        return urls
            .filter { $0.pathExtension == "json" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private func drainLoop() {
        while true {
            let files = pendingFileURLs()
            if files.isEmpty {
                lock.withLock { isDraining = false }
                // Re-check in case an enqueue arrived right before releasing isDraining
                if !pendingFileURLs().isEmpty {
                    let restart = lock.withLock { () -> Bool in
                        guard !isDraining else { return false }
                        isDraining = true
                        return true
                    }
                    if restart { continue }
                }
                return
            }
            guard let handler = lock.withLock({ processor }) else {
                lock.withLock { isDraining = false }
                return
            }
            for fileURL in files {
                var succeeded = false
                var permanentFailure = false
                for attempt in 1...3 {
                    do {
                        let data = try Data(contentsOf: fileURL)
                        let job = try JSONDecoder().decode(SpooledIngestJob.self, from: data)
                        try handler(job)
                        succeeded = true
                        break
                    } catch let err as ServiceError {
                        if case .invalidRequest = err {
                            fputs("[apple-embedding] spool dropping invalid payload \(fileURL.lastPathComponent): \(err)\n", stderr)
                            permanentFailure = true
                            break
                        }
                        fputs("[apple-embedding] spool attempt \(attempt)/3 failed for \(fileURL.lastPathComponent): \(err)\n", stderr)
                        if attempt < 3 { Thread.sleep(forTimeInterval: Double(attempt)) }
                    } catch {
                        fputs("[apple-embedding] spool attempt \(attempt)/3 failed for \(fileURL.lastPathComponent): \(error)\n", stderr)
                        if attempt < 3 { Thread.sleep(forTimeInterval: Double(attempt)) }
                    }
                }
                try? FileManager.default.removeItem(at: fileURL)
                lock.withLock {
                    if succeeded {
                        drainedTotal += 1
                    } else if permanentFailure || !succeeded {
                        failedTotal += 1
                    }
                }
            }
        }
    }
}
