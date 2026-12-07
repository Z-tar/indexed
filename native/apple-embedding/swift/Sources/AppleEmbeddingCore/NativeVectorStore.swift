import Accelerate
import Foundation
import SQLite3

private let SQLITE_TRANSIENT = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

public struct VectorSearchResult: Sendable, Codable {
    public let id: String
    public let score: Float
    public let distance: Float
    public let metadata: [String: JSONValue]

    public init(id: String, score: Float, distance: Float, metadata: [String: JSONValue]) {
        self.id = id
        self.score = score
        self.distance = distance
        self.metadata = metadata
    }
}

public final class NativeVectorStore: @unchecked Sendable {
    /// Heavy raw media/embedding payload keys that must NEVER be persisted in metadata_json
    /// or held in RAM. Only lightweight metadata + optional preview_data_uri belong in SQLite.
    public static let strippedPersistenceKeys: Set<String> = [
        "video_frames",
        "video_base64",
        "image_base64",
        "preview_base64",
        "vector",
        "embedding",
        "data",
    ]

    /// Keys stripped from the hot in-memory metadata cache (fetched lazily from SQLite only
    /// for final Top-K search hits or requested video thumbnails).
    private static let lazyOnlyKeys: Set<String> = strippedPersistenceKeys.union([
        "preview_data_uri",
    ])

    private var db: OpaquePointer?
    private let lock = NSRecursiveLock()
    private let databaseURL: URL
    private let jsonDecoder = JSONDecoder()
    private let jsonEncoder = JSONEncoder()

    // In-memory cache for ultra-fast AMX BLAS vector scanning (lightweight metadata only)
    private final class CollectionCache {
        var ids: [String] = []
        var idToIndex: [String: Int] = [:]
        var vectors: [Float] = [] // Packed contiguously: count * dimension
        var metadatas: [[String: JSONValue]] = []
        let dimension: Int

        init(dimension: Int = 2048) {
            self.dimension = dimension
        }
    }

    private var caches: [String: CollectionCache] = [:]

    public init(databaseURL: URL) throws {
        self.databaseURL = databaseURL
        let directory = databaseURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        if sqlite3_open_v2(databaseURL.path, &handle, flags, nil) != SQLITE_OK {
            let message = String(cString: sqlite3_errmsg(handle))
            if let handle { sqlite3_close_v2(handle) }
            throw ServiceError.internalFailure("Failed to open SQLite vector store: \(message)")
        }
        self.db = handle
        try initSchema()
        try preloadCaches()
    }

    deinit {
        lock.lock()
        defer { lock.unlock() }
        if let db = db {
            sqlite3_close_v2(db)
            self.db = nil
        }
    }

    /// Strip heavy transient ingest payloads before persisting to SQLite.
    public static func sanitizeMetadataForPersistence(_ metadata: [String: JSONValue]) -> [String: JSONValue] {
        var cleaned: [String: JSONValue] = [:]
        cleaned.reserveCapacity(metadata.count)
        for (key, value) in metadata where !strippedPersistenceKeys.contains(key) {
            cleaned[key] = value
        }
        // Promote preview_base64 to preview_data_uri only if preview_data_uri is absent
        if cleaned["preview_data_uri"] == nil,
           let previewB64 = metadata["preview_base64"]?.stringValue,
           !previewB64.isEmpty {
            let mime = metadata["preview_mime_type"]?.stringValue ?? "image/jpeg"
            cleaned["preview_data_uri"] = .string("data:\(mime);base64,\(previewB64)")
        }
        return cleaned
    }

    /// Strip preview_data_uri and heavy keys for the hot in-memory metadata cache.
    private static func stripLazyFields(_ metadata: [String: JSONValue]) -> [String: JSONValue] {
        var light: [String: JSONValue] = [:]
        light.reserveCapacity(metadata.count)
        for (key, value) in metadata where !lazyOnlyKeys.contains(key) {
            light[key] = value
        }
        return light
    }

    private func initSchema() throws {
        let sql = """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA cache_size = -16000;
        PRAGMA temp_store = MEMORY;
        PRAGMA mmap_size = 268435456;

        CREATE TABLE IF NOT EXISTS records (
            collection TEXT NOT NULL,
            id TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            embedding BLOB NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (collection, id)
        );
        CREATE INDEX IF NOT EXISTS idx_records_collection ON records(collection);
        """
        if sqlite3_exec(db, sql, nil, nil, nil) != SQLITE_OK {
            let message = String(cString: sqlite3_errmsg(db))
            throw ServiceError.internalFailure("Failed to init SQLite schema: \(message)")
        }
    }

    private func preloadCaches() throws {
        lock.lock()
        defer { lock.unlock() }

        // Strip heavy base64 blobs inside SQLite C engine before allocating Swift Strings/JSONValues.
        let sql = """
        SELECT collection, id,
               json_remove(metadata_json,
                   '$.video_frames', '$.video_base64', '$.image_base64',
                   '$.preview_base64', '$.preview_data_uri',
                   '$.vector', '$.embedding', '$.data'),
               embedding
        FROM records
        ORDER BY created_at ASC;
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            return
        }
        defer { sqlite3_finalize(stmt) }

        while sqlite3_step(stmt) == SQLITE_ROW {
            guard let colPtr = sqlite3_column_text(stmt, 0),
                  let idPtr = sqlite3_column_text(stmt, 1),
                  let blobPtr = sqlite3_column_blob(stmt, 3) else {
                continue
            }
            let collection = String(cString: colPtr)
            let id = String(cString: idPtr)
            let blobBytes = sqlite3_column_bytes(stmt, 3)
            let floatCount = Int(blobBytes) / MemoryLayout<Float>.size
            guard floatCount > 0 else { continue }

            let cache = caches[collection] ?? CollectionCache(dimension: floatCount)
            caches[collection] = cache

            var metadata: [String: JSONValue] = [:]
            if let metaPtr = sqlite3_column_text(stmt, 2) {
                let metaBytes = Int(sqlite3_column_bytes(stmt, 2))
                let metaData = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: metaPtr), count: metaBytes, deallocator: .none)
                metadata = (try? jsonDecoder.decode([String: JSONValue].self, from: metaData)) ?? [:]
            }

            let floatPtr = blobPtr.bindMemory(to: Float.self, capacity: floatCount)
            let buffer = UnsafeBufferPointer(start: floatPtr, count: floatCount)

            cache.idToIndex[id] = cache.ids.count
            cache.ids.append(id)
            cache.metadatas.append(metadata)
            cache.vectors.append(contentsOf: buffer)
        }
    }

    public func upsert(
        collection: String,
        id: String,
        vector: [Float],
        metadata: [String: JSONValue]
    ) throws {
        lock.lock()
        defer { lock.unlock() }

        let persistedMeta = Self.sanitizeMetadataForPersistence(metadata)
        let metaData = try jsonEncoder.encode(persistedMeta)
        let metaString = String(data: metaData, encoding: .utf8) ?? "{}"
        let now = Date().timeIntervalSince1970

        let sql = """
        INSERT INTO records (collection, id, metadata_json, embedding, created_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(collection, id) DO UPDATE SET
            metadata_json = excluded.metadata_json,
            embedding = excluded.embedding,
            created_at = excluded.created_at;
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            let message = String(cString: sqlite3_errmsg(db))
            throw ServiceError.internalFailure("SQLite prepare failed: \(message)")
        }
        defer { sqlite3_finalize(stmt) }

        sqlite3_bind_text(stmt, 1, (collection as NSString).utf8String, -1, SQLITE_TRANSIENT)
        sqlite3_bind_text(stmt, 2, (id as NSString).utf8String, -1, SQLITE_TRANSIENT)
        sqlite3_bind_text(stmt, 3, (metaString as NSString).utf8String, -1, SQLITE_TRANSIENT)

        let byteCount = vector.count * MemoryLayout<Float>.size
        _ = vector.withUnsafeBytes { rawBuffer in
            sqlite3_bind_blob(stmt, 4, rawBuffer.baseAddress, Int32(byteCount), SQLITE_TRANSIENT)
        }
        sqlite3_bind_double(stmt, 5, now)

        if sqlite3_step(stmt) != SQLITE_DONE {
            let message = String(cString: sqlite3_errmsg(db))
            throw ServiceError.internalFailure("SQLite upsert failed: \(message)")
        }

        // Update in-memory cache with lightweight metadata only (no preview_data_uri / raw frames)
        let lightMeta = Self.stripLazyFields(persistedMeta)
        let cache = caches[collection] ?? CollectionCache(dimension: vector.count)
        caches[collection] = cache

        if let existingIdx = cache.idToIndex[id] {
            cache.metadatas[existingIdx] = lightMeta
            let start = existingIdx * cache.dimension
            for i in 0..<min(vector.count, cache.dimension) {
                cache.vectors[start + i] = vector[i]
            }
        } else {
            let newIdx = cache.ids.count
            cache.ids.append(id)
            cache.idToIndex[id] = newIdx
            cache.metadatas.append(lightMeta)
            cache.vectors.append(contentsOf: vector)
        }
    }

    /// Lazily fetch `preview_data_uri` from SQLite for a small set of IDs (e.g. Top-K hits or video cards).
    public func fetchPreviews(collection: String, ids: [String]) -> [String: String] {
        lock.lock()
        defer { lock.unlock() }
        guard !ids.isEmpty, let db = db else { return [:] }

        var previews: [String: String] = [:]
        previews.reserveCapacity(ids.count)

        let chunkSize = 500
        for start in stride(from: 0, to: ids.count, by: chunkSize) {
            let chunk = Array(ids[start..<min(start + chunkSize, ids.count)])
            let placeholders = chunk.map { _ in "?" }.joined(separator: ",")
            let sql = """
            SELECT id, json_extract(metadata_json, '$.preview_data_uri')
            FROM records
            WHERE collection = ? AND id IN (\(placeholders));
            """
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { continue }
            defer { sqlite3_finalize(stmt) }

            sqlite3_bind_text(stmt, 1, (collection as NSString).utf8String, -1, SQLITE_TRANSIENT)
            for (idx, id) in chunk.enumerated() {
                sqlite3_bind_text(stmt, Int32(idx + 2), (id as NSString).utf8String, -1, SQLITE_TRANSIENT)
            }
            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let idPtr = sqlite3_column_text(stmt, 0),
                      let previewPtr = sqlite3_column_text(stmt, 1) else {
                    continue
                }
                let preview = String(cString: previewPtr)
                if !preview.isEmpty {
                    previews[String(cString: idPtr)] = preview
                }
            }
        }
        return previews
    }

    public func search(
        collection: String,
        queryVector: [Float],
        limit: Int = 30,
        filter: [String: String]? = nil
    ) -> [VectorSearchResult] {
        lock.lock()
        defer { lock.unlock() }

        guard limit > 0, let cache = caches[collection], !cache.ids.isEmpty else {
            return []
        }
        let totalCount = cache.ids.count
        let dimension = cache.dimension
        guard queryVector.count == dimension else {
            return []
        }

        // Single AMX-accelerated BLAS matrix-vector multiply: scores[N] = V[N x D] * q[D]
        var scores = [Float](repeating: 0.0, count: totalCount)
        queryVector.withUnsafeBufferPointer { queryBuf in
            guard let qPtr = queryBuf.baseAddress else { return }
            cache.vectors.withUnsafeBufferPointer { vecBuf in
                guard let vPtr = vecBuf.baseAddress else { return }
                scores.withUnsafeMutableBufferPointer { outBuf in
                    guard let sPtr = outBuf.baseAddress else { return }
                    cblas_sgemv(
                        CblasRowMajor,
                        CblasNoTrans,
                        Int32(totalCount),
                        Int32(dimension),
                        1.0,
                        vPtr,
                        Int32(dimension),
                        qPtr,
                        1,
                        0.0,
                        sPtr,
                        1
                    )
                }
            }
        }

        // O(N * log(K)) / bounded Top-K selection without copying metadata during scan
        let effectiveLimit = min(limit, totalCount)
        var topIndices: [(index: Int, score: Float)] = []
        topIndices.reserveCapacity(effectiveLimit + 1)
        var minTopScore: Float = -Float.infinity

        for i in 0..<totalCount {
            let clamped = max(-1.0, min(1.0, scores[i]))
            if topIndices.count == effectiveLimit && clamped <= minTopScore {
                continue
            }
            if let filter = filter {
                let meta = cache.metadatas[i]
                var match = true
                for (k, v) in filter {
                    let valStr = meta[k]?.stringValue ?? meta[k]?.numberValue.map {
                        $0.truncatingRemainder(dividingBy: 1) == 0 ? String(Int($0)) : String($0)
                    }
                    if valStr != v {
                        match = false
                        break
                    }
                }
                if !match { continue }
            }

            // Insert into sorted descending top-K buffer
            var insertPos = topIndices.count
            while insertPos > 0 && topIndices[insertPos - 1].score < clamped {
                insertPos -= 1
            }
            topIndices.insert((index: i, score: clamped), at: insertPos)
            if topIndices.count > effectiveLimit {
                topIndices.removeLast()
            }
            if topIndices.count == effectiveLimit {
                minTopScore = topIndices[effectiveLimit - 1].score
            }
        }

        // Lazily hydrate preview_data_uri ONLY for the final Top-K hits
        let hitIds = topIndices.map { cache.ids[$0.index] }
        let previews = fetchPreviews(collection: collection, ids: hitIds)

        return topIndices.map { hit in
            let id = cache.ids[hit.index]
            var meta = cache.metadatas[hit.index]
            if let preview = previews[id] {
                meta["preview_data_uri"] = .string(preview)
            }
            return VectorSearchResult(
                id: id,
                score: hit.score,
                distance: max(0.0, min(2.0, 1.0 - hit.score)),
                metadata: meta
            )
        }
    }

    public func count(collection: String? = nil) -> Int {
        lock.lock()
        defer { lock.unlock() }
        if let col = collection {
            return caches[col]?.ids.count ?? 0
        }
        return caches.values.reduce(0) { $0 + $1.ids.count }
    }

    public func countByCollection() -> [String: Int] {
        lock.lock()
        defer { lock.unlock() }
        var result: [String: Int] = [:]
        for (k, v) in caches {
            result[k] = v.ids.count
        }
        return result
    }

    public var databasePath: String {
        databaseURL.path
    }

    public func hasRecord(collection: String, id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let cache = caches[collection] else { return false }
        return cache.idToIndex[id] != nil
    }

    public func allMetadatas(collection: String) -> [(id: String, metadata: [String: JSONValue])] {
        lock.lock()
        defer { lock.unlock() }
        guard let cache = caches[collection] else { return [] }
        var result: [(id: String, metadata: [String: JSONValue])] = []
        result.reserveCapacity(cache.ids.count)
        for i in 0..<cache.ids.count {
            result.append((id: cache.ids[i], metadata: cache.metadatas[i]))
        }
        return result
    }

    public func delete(collection: String, ids: [String]) throws {
        lock.lock()
        defer { lock.unlock() }
        guard !ids.isEmpty else { return }

        // Chunk deletes to stay safely under SQLite's SQLITE_MAX_VARIABLE_NUMBER (999)
        if sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil) != SQLITE_OK {
            let message = String(cString: sqlite3_errmsg(db))
            throw ServiceError.internalFailure("SQLite begin transaction failed: \(message)")
        }
        var committed = false
        defer {
            if !committed {
                _ = sqlite3_exec(db, "ROLLBACK;", nil, nil, nil)
            }
        }

        let chunkSize = 500
        for start in stride(from: 0, to: ids.count, by: chunkSize) {
            let chunk = Array(ids[start..<min(start + chunkSize, ids.count)])
            let placeholders = chunk.map { _ in "?" }.joined(separator: ",")
            let sql = "DELETE FROM records WHERE collection = ? AND id IN (\(placeholders));"
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
                let message = String(cString: sqlite3_errmsg(db))
                throw ServiceError.internalFailure("SQLite delete prepare failed: \(message)")
            }
            defer { sqlite3_finalize(stmt) }

            sqlite3_bind_text(stmt, 1, (collection as NSString).utf8String, -1, SQLITE_TRANSIENT)
            for (idx, id) in chunk.enumerated() {
                sqlite3_bind_text(stmt, Int32(idx + 2), (id as NSString).utf8String, -1, SQLITE_TRANSIENT)
            }
            if sqlite3_step(stmt) != SQLITE_DONE {
                let message = String(cString: sqlite3_errmsg(db))
                throw ServiceError.internalFailure("SQLite delete failed: \(message)")
            }
        }

        if sqlite3_exec(db, "COMMIT;", nil, nil, nil) != SQLITE_OK {
            let message = String(cString: sqlite3_errmsg(db))
            throw ServiceError.internalFailure("SQLite commit failed: \(message)")
        }
        committed = true

        // Rebuild cache for collection with pre-reserved capacity
        if let cache = caches[collection] {
            let idSet = Set(ids)
            let remaining = max(0, cache.ids.count - idSet.count)
            var newIds: [String] = []
            var newIdToIndex: [String: Int] = [:]
            var newMeta: [[String: JSONValue]] = []
            var newVectors: [Float] = []
            newIds.reserveCapacity(remaining)
            newIdToIndex.reserveCapacity(remaining)
            newMeta.reserveCapacity(remaining)
            newVectors.reserveCapacity(remaining * cache.dimension)

            for (idx, existingId) in cache.ids.enumerated() {
                if !idSet.contains(existingId) {
                    newIdToIndex[existingId] = newIds.count
                    newIds.append(existingId)
                    newMeta.append(cache.metadatas[idx])
                    let start = idx * cache.dimension
                    newVectors.append(contentsOf: cache.vectors[start..<(start + cache.dimension)])
                }
            }
            cache.ids = newIds
            cache.idToIndex = newIdToIndex
            cache.metadatas = newMeta
            cache.vectors = newVectors
        }
    }
}
