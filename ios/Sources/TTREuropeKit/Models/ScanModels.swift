import Foundation
#if canImport(TTRCore)
import TTRCore
#endif

public enum TTRPlayerColor: UInt8, CaseIterable, Identifiable, Codable, Sendable {
    case blue = 1
    case green = 2
    case yellow = 3
    case red = 4
    case black = 5

    public var id: UInt8 { rawValue }

    public var key: String {
        switch self {
        case .blue:   return "blue"
        case .green:  return "green"
        case .yellow: return "yellow"
        case .red:    return "red"
        case .black:  return "black"
        }
    }

    public var displayName: String {
        key.capitalized
    }
}

public enum TTRFrameDecision: UInt8, Sendable {
    case acceptedKeyframe = 0
    case rejectedBlur = 1
    case rejectedLowAngle = 2
    case offBoard = 3
    case skippedRedundant = 4

    public var badgeLabel: String {
        switch self {
        case .acceptedKeyframe: return "3D Keyframe Fused"
        case .rejectedBlur:     return "Motion Blur Rejected"
        case .rejectedLowAngle: return "Angle Too Steep"
        case .offBoard:         return "Aim at Board"
        case .skippedRedundant: return "Viewpoint Covered"
        }
    }
}

public struct TTRScanStatus: Sendable {
    public let decision: TTRFrameDecision
    public let readyToScore: Bool
    public let sharpnessScore: Float
    public let elevationDeg: Float
    public let azimuthDeg: Float
    public let processMs: Float
    public let framesSeen: UInt32
    public let keyframesFused: UInt32
    public let slotCoveragePct: Float
    public let occludedCitiesTotal: UInt32
    public let occludedCitiesLocked: UInt32
    public let routeStabilityPct: Float
    public let guidance: String

    public init(cStatus: TtrScanStatusC) {
        self.decision = TTRFrameDecision(rawValue: cStatus.decision) ?? .offBoard
        self.readyToScore = (cStatus.ready_to_score != 0)
        self.sharpnessScore = cStatus.sharpness_score
        self.elevationDeg = cStatus.elevation_deg
        self.azimuthDeg = cStatus.azimuth_deg
        self.processMs = cStatus.process_ms
        self.framesSeen = cStatus.frames_seen
        self.keyframesFused = cStatus.keyframes_fused
        self.slotCoveragePct = cStatus.slot_coverage_pct
        self.occludedCitiesTotal = cStatus.occluded_cities_total
        self.occludedCitiesLocked = cStatus.occluded_cities_locked
        self.routeStabilityPct = cStatus.route_stability_pct

        let guideTuple = cStatus.guidance
        self.guidance = withUnsafePointer(to: guideTuple) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 160) { cStr in
                String(cString: cStr)
            }
        }
    }

    public static let idle = TTRScanStatus(
        decision: .offBoard,
        readyToScore: false,
        sharpnessScore: 0,
        elevationDeg: 0,
        azimuthDeg: 0,
        processMs: 0,
        framesSeen: 0,
        keyframesFused: 0,
        slotCoveragePct: 0,
        occludedCitiesTotal: 0,
        occludedCitiesLocked: 0,
        routeStabilityPct: 0,
        guidance: "Point camera over the Ticket to Ride: Europe board to lock AR anchor."
    )

    public init(
        decision: TTRFrameDecision,
        readyToScore: Bool,
        sharpnessScore: Float,
        elevationDeg: Float,
        azimuthDeg: Float,
        processMs: Float,
        framesSeen: UInt32,
        keyframesFused: UInt32,
        slotCoveragePct: Float,
        occludedCitiesTotal: UInt32,
        occludedCitiesLocked: UInt32,
        routeStabilityPct: Float,
        guidance: String
    ) {
        self.decision = decision
        self.readyToScore = readyToScore
        self.sharpnessScore = sharpnessScore
        self.elevationDeg = elevationDeg
        self.azimuthDeg = azimuthDeg
        self.processMs = processMs
        self.framesSeen = framesSeen
        self.keyframesFused = keyframesFused
        self.slotCoveragePct = slotCoveragePct
        self.occludedCitiesTotal = occludedCitiesTotal
        self.occludedCitiesLocked = occludedCitiesLocked
        self.routeStabilityPct = routeStabilityPct
        self.guidance = guidance
    }
}

public struct TTRTicketCatalogItem: Codable, Identifiable, Hashable, Sendable {
    public let index: UInt32
    public let id: String
    public let city_a: String
    public let city_b: String
    public let points: Int
    public let is_long_route: Bool
    public let ax: Float
    public let ay: Float
    public let bx: Float
    public let by: Float

    public var title: String { "\(city_a.uppercased()) • \(city_b.uppercased())" }
}

public struct TTRStationBorrow: Codable, Hashable, Sendable {
    public let station: String
    public let route_id: String
    public let from_player: String
    public let to_city: String
}

public struct TTREvaluatedTicket: Codable, Identifiable, Hashable, Sendable {
    public let id: String
    public let city_a: String
    public let city_b: String
    public let points: Int
    public let long: Bool
    public let completed: Bool
    public let via_station: Bool
    public let signed_pts: Int
}

public struct TTRPlayerScore: Codable, Identifiable, Sendable {
    public let rank: Int
    public let color: String
    public let routes: Int
    public let trains_used: Int
    public let stations: [String]
    public let route_pts: Int
    public let station_pts: Int
    public let longest_path: Int
    public let express_bonus: Int
    public let board_pts: Int
    public let tickets_completed: Int
    public let ticket_pts: Int
    public let final_score: Int
    public let station_borrows: [TTRStationBorrow]
    public let tickets: [TTREvaluatedTicket]

    public var id: String { color }
}

public struct TTRScoreboardResponse: Codable, Sendable {
    public let players: [TTRPlayerScore]
}

/// Thread-safe Swift wrapper around the zero-dependency C++23 `TtrEngineHandle`.
public final class TTREngineBridge: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    public init(bundleAssetPath: String? = nil) throws {
        let resolvedPath: String
        if let explicit = bundleAssetPath {
            resolvedPath = explicit
        } else if let url = Bundle.main.url(forResource: "europe_board", withExtension: "ttrb")
                    ?? Bundle(for: TTREngineBridge.self).url(forResource: "europe_board", withExtension: "ttrb") {
            resolvedPath = url.path
        } else {
            throw NSError(
                domain: "TTREngineBridge",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Missing europe_board.ttrb in app or framework bundle"]
            )
        }

        guard let created = resolvedPath.withCString({ ttr_engine_create($0) }) else {
            throw NSError(
                domain: "TTREngineBridge",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed to initialize C++23 TTR engine from \(resolvedPath)"]
            )
        }
        self.handle = created
    }

    deinit {
        if let h = handle {
            ttr_engine_destroy(h)
        }
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        ttr_engine_reset(h)
    }

    public func ingestBGRAFrame(
        baseAddress: UnsafePointer<UInt8>,
        width: UInt32,
        height: UInt32,
        bytesPerRow: UInt32,
        K: [Float],
        R: [Float],
        t: [Float]
    ) -> TTRScanStatus {
        precondition(K.count == 9 && R.count == 9 && t.count == 3)
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return .idle }

        let cStatus = K.withUnsafeBufferPointer { kPtr in
            R.withUnsafeBufferPointer { rPtr in
                t.withUnsafeBufferPointer { tPtr in
                    ttr_engine_ingest_bgra_frame(
                        h, baseAddress, width, height, bytesPerRow,
                        kPtr.baseAddress, rPtr.baseAddress, tPtr.baseAddress
                    )
                }
            }
        }
        return TTRScanStatus(cStatus: cStatus)
    }

    public func loadTicketCatalog() -> [TTRTicketCatalogItem] {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let cJson = ttr_engine_ticket_catalog_json(h) else { return [] }
        let data = Data(String(cString: cJson).utf8)
        return (try? JSONDecoder().decode([TTRTicketCatalogItem].self, from: data)) ?? []
    }

    public func matchTicketOCR(_ rawText: String) -> (index: Int32, confidence: Float)? {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return nil }
        var conf: Float = 0
        let idx = rawText.withCString { cStr in
            ttr_engine_match_ticket_ocr(h, cStr, &conf)
        }
        guard idx >= 0 else { return nil }
        return (idx, conf)
    }

    public func setPlayerTickets(player: TTRPlayerColor, ticketIndices: [UInt32]) {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        ticketIndices.withUnsafeBufferPointer { ptr in
            ttr_engine_set_player_tickets(
                h, player.rawValue, ptr.baseAddress, UInt32(ticketIndices.count)
            )
        }
    }

    public func exportScoreboard() -> [TTRPlayerScore] {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let cJson = ttr_engine_export_json(h) else { return [] }
        let data = Data(String(cString: cJson).utf8)
        return (try? JSONDecoder().decode(TTRScoreboardResponse.self, from: data))?.players ?? []
    }
}
