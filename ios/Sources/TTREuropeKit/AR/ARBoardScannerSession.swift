import Foundation
import simd

#if canImport(ARKit) && canImport(UIKit)
@preconcurrency import ARKit
import UIKit
import SwiftUI

/// Live 60 Hz ARKit VIO + `ARReferenceImage` board tracker feeding posed `CVPixelBuffer` frames
/// into the zero-dependency C++23 `TTREngineBridge` without requiring LiDAR.
@MainActor
public final class ARBoardScannerSession: NSObject, ObservableObject, ARSessionDelegate {
    @Published public private(set) var status: TTRScanStatus = .idle
    @Published public private(set) var isBoardAnchorLocked: Bool = false
    @Published public private(set) var scoreboard: [TTRPlayerScore] = []
    @Published public var ticketCatalog: [TTRTicketCatalogItem] = []
    @Published public var playerTickets: [TTRPlayerColor: Set<UInt32>] = [
        .blue: [], .green: [], .yellow: [], .red: [], .black: []
    ]

    public let arSession = ARSession()
    public let engine: TTREngineBridge

    private let visionQueue = DispatchQueue(label: "com.ttr.europe.cpp23.ingest", qos: .userInitiated)
    private var boardAnchorTransform: simd_float4x4?
    private var isIngestingFrame = false
    private var lastIngestTimestamp: TimeInterval = 0
    private var didTriggerReadyHaptic = false

    /// Physical Ticket to Ride: Europe board dimensions (79.0 cm x 53.0 cm).
    nonisolated public static let physicalBoardWidthMeters: CGFloat = 0.79
    nonisolated private static let halfWidthCm: Float = 39.5
    nonisolated private static let halfHeightCm: Float = 26.5

    public init(engine: TTREngineBridge) {
        self.engine = engine
        super.init()
        self.ticketCatalog = engine.loadTicketCatalog()
        self.arSession.delegate = self
    }

    /// Start non-LiDAR `ARWorldTrackingConfiguration` locked onto the printed Europe board artwork.
    public func startScanning(referenceBoardCGImage: CGImage) {
        engine.reset()
        didTriggerReadyHaptic = false
        isBoardAnchorLocked = false
        boardAnchorTransform = nil
        status = .idle

        let refImage = ARReferenceImage(
            referenceBoardCGImage,
            orientation: .up,
            physicalWidth: Self.physicalBoardWidthMeters
        )
        refImage.name = "TicketToRideEuropeBoard"

        let config = ARWorldTrackingConfiguration()
        config.detectionImages = [refImage]
        config.maximumNumberOfTrackedImages = 1
        config.isAutoFocusEnabled = true
        config.worldAlignment = .gravity
        arSession.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    public func pauseScanning() {
        arSession.pause()
    }

    public func toggleTicket(_ ticketIndex: UInt32, for player: TTRPlayerColor) {
        var current = playerTickets[player] ?? []
        if current.contains(ticketIndex) {
            current.remove(ticketIndex)
        } else {
            current.insert(ticketIndex)
        }
        playerTickets[player] = current
        engine.setPlayerTickets(player: player, ticketIndices: Array(current).sorted())
        scoreboard = engine.exportScoreboard()
    }

    public func addRecognizedTickets(_ indices: [UInt32], for player: TTRPlayerColor) {
        var current = playerTickets[player] ?? []
        for idx in indices {
            current.insert(idx)
        }
        playerTickets[player] = current
        engine.setPlayerTickets(player: player, ticketIndices: Array(current).sorted())
        scoreboard = engine.exportScoreboard()
    }

    // MARK: - ARSessionDelegate

    nonisolated public func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        for anchor in anchors {
            if let imgAnchor = anchor as? ARImageAnchor {
                let tf = imgAnchor.transform
                Task { @MainActor in
                    self.boardAnchorTransform = tf
                    self.isBoardAnchorLocked = true
                }
            }
        }
    }

    nonisolated public func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        for anchor in anchors {
            if let imgAnchor = anchor as? ARImageAnchor, imgAnchor.isTracked {
                let tf = imgAnchor.transform
                Task { @MainActor in
                    self.boardAnchorTransform = tf
                    self.isBoardAnchorLocked = true
                }
            }
        }
    }

    nonisolated public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard case .normal = frame.camera.trackingState else { return }

        // Sample ongoing stills at ~10 Hz while moving over the board so 60 FPS AR rendering stays butter-smooth
        let ts = frame.timestamp
        Task { @MainActor in
            guard let anchorWorld = self.boardAnchorTransform,
                  !self.isIngestingFrame,
                  (ts - self.lastIngestTimestamp) >= 0.10 else { return }

            self.isIngestingFrame = true
            self.lastIngestTimestamp = ts

            let camWorld = frame.camera.transform
            let intrinsics = frame.camera.intrinsics
            let pixelBuffer = frame.capturedImage
            let eng = self.engine

            self.visionQueue.async {
                let (K, R, t) = Self.computeBoardToCameraPoseCm(
                    anchorWorld: anchorWorld,
                    cameraWorld: camWorld,
                    intrinsics: intrinsics
                )
                let newStatus = Self.ingestPixelBuffer(pixelBuffer, K: K, R: R, t: t, engine: eng)
                let updatedBoard = (newStatus.decision == .acceptedKeyframe) ? eng.exportScoreboard() : nil

                Task { @MainActor in
                    self.status = newStatus
                    if let updatedBoard {
                        self.scoreboard = updatedBoard
                    }
                    if newStatus.readyToScore && !self.didTriggerReadyHaptic {
                        self.didTriggerReadyHaptic = true
                        UINotificationFeedbackGenerator().notificationOccurred(.success)
                    }
                    self.isIngestingFrame = false
                }
            }
        }
    }

    /// Exact rigid SO(3) conversion from ARKit meters (Y-up image anchor, -Z camera optical axis)
    /// to C++23 canonical board centimeters:
    ///   Board cm: origin = NW top-left, +X = East [0..79], +Y = South [0..53], -Z = height above board.
    ///   Pinhole camera cm: +X = right, +Y = down, +Z = forward optical depth.
    nonisolated public static func computeBoardToCameraPoseCm(
        anchorWorld: simd_float4x4,
        cameraWorld: simd_float4x4,
        intrinsics: simd_float3x3
    ) -> (K: [Float], R: [Float], t: [Float]) {
        // 1. P_anchor_m = T_anchor_from_board_cm * [X_b, Y_b, Z_b, 1]^T
        //    x_a = 0.01 * (X_b - 39.5), y_a = -0.01 * Z_b, z_a = 0.01 * (Y_b - 26.5)
        let col0 = SIMD4<Float>(0.01, 0.00, 0.00, 0.0)
        let col1 = SIMD4<Float>(0.00, 0.00, 0.01, 0.0)
        let col2 = SIMD4<Float>(0.00, -0.01, 0.00, 0.0)
        let col3 = SIMD4<Float>(-0.01 * halfWidthCm, 0.0, -0.01 * halfHeightCm, 1.0)
        let tAnchorFromBoardCm = simd_float4x4(columns: (col0, col1, col2, col3))

        // 2. ARKit camera (-Z forward, +Y up) -> OpenCV pinhole cm (+Z forward, +Y down, x100 m->cm)
        let tPinholeCmFromARKitCam = simd_float4x4(
            columns: (
                SIMD4<Float>(100.0, 0.0, 0.0, 0.0),
                SIMD4<Float>(0.0, -100.0, 0.0, 0.0),
                SIMD4<Float>(0.0, 0.0, -100.0, 0.0),
                SIMD4<Float>(0.0, 0.0, 0.0, 1.0)
            )
        )

        let tWorldToCam = simd_inverse(cameraWorld)
        let tBoardCmToPinholeCm = tPinholeCmFromARKitCam * tWorldToCam * anchorWorld * tAnchorFromBoardCm

        // Extract row-major 3x3 rotation R, 3x1 translation t (cm), and row-major 3x3 K
        let c0 = tBoardCmToPinholeCm.columns.0
        let c1 = tBoardCmToPinholeCm.columns.1
        let c2 = tBoardCmToPinholeCm.columns.2
        let c3 = tBoardCmToPinholeCm.columns.3

        let R: [Float] = [
            c0.x, c1.x, c2.x,
            c0.y, c1.y, c2.y,
            c0.z, c1.z, c2.z
        ]
        let t: [Float] = [c3.x, c3.y, c3.z]

        let k0 = intrinsics.columns.0
        let k1 = intrinsics.columns.1
        let k2 = intrinsics.columns.2
        let K: [Float] = [
            k0.x, k1.x, k2.x,
            k0.y, k1.y, k2.y,
            k0.z, k1.z, k2.z
        ]
        return (K, R, t)
    }

    nonisolated private static func ingestPixelBuffer(
        _ pixelBuffer: CVPixelBuffer,
        K: [Float],
        R: [Float],
        t: [Float],
        engine: TTREngineBridge
    ) -> TTRScanStatus {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseRaw = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return .idle
        }
        let basePtr = baseRaw.assumingMemoryBound(to: UInt8.self)
        let width = UInt32(CVPixelBufferGetWidth(pixelBuffer))
        let height = UInt32(CVPixelBufferGetHeight(pixelBuffer))
        let bytesPerRow = UInt32(CVPixelBufferGetBytesPerRow(pixelBuffer))

        return engine.ingestBGRAFrame(
            baseAddress: basePtr,
            width: width,
            height: height,
            bytesPerRow: bytesPerRow,
            K: K,
            R: R,
            t: t
        )
    }
}

/// SwiftUI `UIViewRepresentable` live camera preview hosting the `ARSession`.
public struct ARBoardCameraPreview: UIViewRepresentable {
    public let session: ARSession

    public init(session: ARSession) {
        self.session = session
    }

    public func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = true
        return view
    }

    public func updateUIView(_ uiView: ARSCNView, context: Context) {}
}
#endif
