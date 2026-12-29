import Foundation

#if canImport(AVFoundation) && canImport(UIKit) && canImport(Vision)
@preconcurrency import AVFoundation
@preconcurrency import CoreVideo
import UIKit
import SwiftUI
import Vision

/// Live tracked overlay card shown in the real-time camera viewfinder while dealing tickets.
public struct LiveTrackedTicketOverlay: Identifiable, Hashable, Sendable {
    public let ticketIndex: UInt32
    public let confidence: Float
    /// UI-space normalized rect (origin top-left in [0, 1] x [0, 1]) for SwiftUI overlay drawing.
    public let uiNormalizedRect: CGRect
    /// Number of consecutive Vision passes that observed this ticket (locks at `>= 2`).
    public let consecutiveHits: Int
    public let isLockedInHand: Bool

    public var id: UInt32 { ticketIndex }
}

/// Real-time 60 FPS `AVCaptureSession` + ~8 Hz Neural Engine `TicketVisionScanner` pipeline
/// for dealing or waving Destination Ticket cards past the iPhone camera one after another.
///
/// Uses a **2-frame temporal consensus filter** (`requiredConsecutiveHits = 2`, `minConfidence = 0.80`)
/// so transient motion blur as a card enters/exits the frame never causes a false add, while a steady
/// card locks in ~240 ms with a crisp rigid haptic tick.
@MainActor
public final class LiveTicketVideoScanner: NSObject, ObservableObject {
    @Published public private(set) var isRunning: Bool = false
    @Published public var targetPlayer: TTRPlayerColor = .blue
    @Published public private(set) var liveOverlays: [LiveTrackedTicketOverlay] = []
    @Published public private(set) var lastLockedTicketIndex: UInt32?
    @Published public private(set) var visionLatencyMs: Double = 0

    public let captureSession = AVCaptureSession()

    private let scanner: TicketVisionScanner
    private let sampleQueue = DispatchQueue(label: "com.ttr.europe.ticket.livevideo", qos: .userInteractive)
    private let visionQueue = DispatchQueue(label: "com.ttr.europe.ticket.vision", qos: .userInitiated)

    private var isConfigured = false
    private var isVisionBusy = false
    private var lastVisionTimestamp: CFTimeInterval = 0

    /// Consecutive hit counter per ticket index `[0..45]` across consecutive Vision evaluations.
    private var streakByTicket: [UInt32: Int] = [:]
    private let requiredConsecutiveHits: Int = 2
    private let minLockConfidence: Float = 0.80
    private let minEvalIntervalSec: CFTimeInterval = 0.12 // ~8.3 Hz Vision sampling

    /// Callback fired on `@MainActor` whenever a ticket reaches 2-frame temporal lock for `targetPlayer`.
    public var onTicketLocked: ((UInt32, TTRPlayerColor) -> Bool)?

    public init(engine: TTREngineBridge) {
        self.scanner = TicketVisionScanner(engine: engine)
        super.init()
    }

    public func start() {
        streakByTicket.removeAll()
        liveOverlays.removeAll()
        let session = captureSession
        let needsConfig = !isConfigured
        isConfigured = true

        sampleQueue.async { [weak self] in
            guard let self else { return }
            if needsConfig {
                self.configureSessionOnQueue(session)
            }
            if !session.isRunning {
                session.startRunning()
            }
            Task { @MainActor in
                self.isRunning = session.isRunning
            }
        }
    }

    public func stop() {
        let session = captureSession
        sampleQueue.async { [weak self] in
            if session.isRunning {
                session.stopRunning()
            }
            Task { @MainActor in
                self?.isRunning = false
                self?.liveOverlays.removeAll()
                self?.streakByTicket.removeAll()
            }
        }
    }

    public func resetStreaks() {
        streakByTicket.removeAll()
        liveOverlays.removeAll()
        lastLockedTicketIndex = nil
    }

    nonisolated private func configureSessionOnQueue(_ session: AVCaptureSession) {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        if session.canSetSessionPreset(.hd1920x1080) {
            session.sessionPreset = .hd1920x1080
        }

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: camera),
              session.canAddInput(input) else {
            return
        }
        session.addInput(input)

        // Tune autofocus for close-up handheld cards (12-30 cm from lens)
        if (try? camera.lockForConfiguration()) != nil {
            if camera.isFocusModeSupported(.continuousAutoFocus) {
                camera.focusMode = .continuousAutoFocus
            }
            if camera.isAutoFocusRangeRestrictionSupported {
                camera.autoFocusRangeRestriction = .near
            }
            if camera.isExposureModeSupported(.continuousAutoExposure) {
                camera.exposureMode = .continuousAutoExposure
            }
            camera.unlockForConfiguration()
        }

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        output.setSampleBufferDelegate(self, queue: sampleQueue)
        if session.canAddOutput(output) {
            session.addOutput(output)
        }
    }

    private func handleRecognizedFrame(_ cards: [RecognizedTicketCard], elapsedMs: Double) {
        visionLatencyMs = elapsedMs

        var nextStreaks: [UInt32: Int] = [:]
        var overlays: [LiveTrackedTicketOverlay] = []

        for card in cards where card.confidence >= minLockConfidence {
            let hits = (streakByTicket[card.ticketIndex] ?? 0) + 1
            nextStreaks[card.ticketIndex] = hits

            var lockedNow = (hits >= requiredConsecutiveHits)
            if hits == requiredConsecutiveHits {
                // First frame reaching temporal consensus: notify session & trigger haptic if newly added
                let wasNewlyAdded = onTicketLocked?(card.ticketIndex, targetPlayer) ?? false
                if wasNewlyAdded {
                    lastLockedTicketIndex = card.ticketIndex
                    UIImpactFeedbackGenerator(style: .rigid).impactOccurred()
                }
                lockedNow = true
            }

            // Convert Vision bottom-left [0,1] rect -> SwiftUI top-left [0,1] rect
            let vb = card.normalizedBounds
            let uiRect = CGRect(
                x: max(0.02, min(0.94, vb.minX)),
                y: max(0.02, min(0.94, 1.0 - vb.maxY)),
                width: min(0.96, max(0.16, vb.width)),
                height: min(0.96, max(0.12, vb.height))
            )

            overlays.append(
                LiveTrackedTicketOverlay(
                    ticketIndex: card.ticketIndex,
                    confidence: card.confidence,
                    uiNormalizedRect: uiRect,
                    consecutiveHits: hits,
                    isLockedInHand: lockedNow
                )
            )
        }

        streakByTicket = nextStreaks
        liveOverlays = overlays
    }
}

extension LiveTicketVideoScanner: AVCaptureVideoDataOutputSampleBufferDelegate {
    nonisolated public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let now = CACurrentMediaTime()
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        Task { @MainActor in
            guard !self.isVisionBusy,
                  (now - self.lastVisionTimestamp) >= self.minEvalIntervalSec else { return }
            self.isVisionBusy = true
            self.lastVisionTimestamp = now
            let localScanner = self.scanner

            self.visionQueue.async {
                let t0 = CACurrentMediaTime()
                let cards = (try? localScanner.recognizeTickets(
                    in: pixelBuffer,
                    orientation: .right,
                    accurateMode: true
                )) ?? []
                let dtMs = (CACurrentMediaTime() - t0) * 1000.0

                Task { @MainActor in
                    self.handleRecognizedFrame(cards, elapsedMs: dtMs)
                    self.isVisionBusy = false
                }
            }
        }
    }
}

/// SwiftUI `UIViewRepresentable` hosting the 60 FPS `AVCaptureVideoPreviewLayer`.
public struct LiveTicketCameraPreview: UIViewRepresentable {
    public let session: AVCaptureSession

    public init(session: AVCaptureSession) {
        self.session = session
    }

    public func makeUIView(context: Context) -> PreviewContainerView {
        let view = PreviewContainerView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    public func updateUIView(_ uiView: PreviewContainerView, context: Context) {
        if uiView.previewLayer.session !== session {
            uiView.previewLayer.session = session
        }
    }

    public final class PreviewContainerView: UIView {
        override public class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        public var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
}
#endif
