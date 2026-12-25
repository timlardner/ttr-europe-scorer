import Foundation

#if canImport(Vision) && canImport(CoreImage) && canImport(CoreVideo)
import Vision
import CoreImage
import CoreVideo

public struct RecognizedTicketCard: Identifiable, Hashable, Sendable {
    public let ticketIndex: UInt32
    public let rawOCR: String
    public let confidence: Float
    /// Vision normalized bounding box (origin bottom-left in [0, 1] x [0, 1]).
    public let normalizedBounds: CGRect

    public var id: UInt32 { ticketIndex }

    public init(ticketIndex: UInt32, rawOCR: String, confidence: Float, normalizedBounds: CGRect) {
        self.ticketIndex = ticketIndex
        self.rawOCR = rawOCR
        self.confidence = confidence
        self.normalizedBounds = normalizedBounds
    }
}

/// On-device Apple Neural Engine scanner for Ticket to Ride: Europe Destination Ticket cards.
/// Supports both zero-copy live `CVPixelBuffer` video streams and still `CGImage` frames.
/// Detects one or more cards (`44x68 mm` or `56x87 mm`) via `VNDetectRectanglesRequest`,
/// runs `VNRecognizeTextRequest` seeded with all 47 1901 European city spellings, and snaps to
/// the exact official ticket via C++23 `ttr_engine_match_ticket_ocr`.
public final class TicketVisionScanner: Sendable {
    public static let europe1901CustomVocabulary: [String] = [
        "EDINBURGH", "LONDON", "AMSTERDAM", "BRUXELLES", "DIEPPE", "BREST", "PARIS",
        "PAMPLONA", "MADRID", "LISBOA", "CADIZ", "CÁDIZ", "BARCELONA", "MARSEILLE",
        "ZURICH", "ZÜRICH", "FRANKFURT", "ESSEN", "BERLIN", "KOBENHAVN", "KØBENHAVN",
        "STOCKHOLM", "MUNCHEN", "MÜNCHEN", "VENEZIA", "ROMA", "PALERMO", "BRINDISI",
        "WIEN", "ZAGREB", "ZÁGRÁB", "ZAGRAB", "BUDAPEST", "SARAJEVO", "DANZIG",
        "WARSZAWA", "RIGA", "PETROGRAD", "WILNO", "SMOLENSK", "MOSKVA", "KYIV",
        "KHARKOV", "ROSTOV", "SOCHI", "ERZURUM", "ANGORA", "CONSTANTINOPLE",
        "SMYRNA", "ATHINA", "SOFIA", "BUCURESTI"
    ]

    private let engine: TTREngineBridge

    public init(engine: TTREngineBridge) {
        self.engine = engine
    }

    /// Zero-copy live-video entry point for `AVCaptureVideoDataOutput` frames.
    public func recognizeTickets(
        in pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .right,
        accurateMode: Bool = true
    ) throws -> [RecognizedTicketCard] {
        let handler = VNImageRequestHandler(
            cvPixelBuffer: pixelBuffer,
            orientation: orientation,
            options: [:]
        )
        return try performRecognition(with: handler, accurateMode: accurateMode)
    }

    /// Still-image entry point for unit tests or photo-library frames.
    public func recognizeTickets(
        in cgImage: CGImage,
        orientation: CGImagePropertyOrientation = .up
    ) throws -> [RecognizedTicketCard] {
        let handler = VNImageRequestHandler(
            cgImage: cgImage,
            orientation: orientation,
            options: [:]
        )
        return try performRecognition(with: handler, accurateMode: true)
    }

    private func performRecognition(
        with handler: VNImageRequestHandler,
        accurateMode: Bool
    ) throws -> [RecognizedTicketCard] {
        var recognizedCards: [RecognizedTicketCard] = []
        var seenIndices = Set<UInt32>()

        let rectReq = VNDetectRectanglesRequest()
        rectReq.minimumAspectRatio = 0.56
        rectReq.maximumAspectRatio = 0.75
        rectReq.minimumSize = 0.12
        rectReq.minimumConfidence = 0.65
        rectReq.maximumObservations = 6

        let textReq = VNRecognizeTextRequest()
        textReq.recognitionLevel = accurateMode ? .accurate : .fast
        textReq.usesLanguageCorrection = false
        textReq.minimumTextHeight = 0.018
        textReq.customWords = Self.europe1901CustomVocabulary

        try handler.perform([rectReq, textReq])

        let textObs = textReq.results ?? []
        let cardRects = rectReq.results ?? []

        // Pass 1: Group OCR banner lines + point dial digits inside each detected card rectangle
        for card in cardRects {
            let box = card.boundingBox.insetBy(dx: -0.02, dy: -0.02)
            let linesInCard = textObs.compactMap { obs -> String? in
                guard box.intersects(obs.boundingBox) else { return nil }
                return obs.topCandidates(1).first?.string
            }
            let combined = linesInCard.joined(separator: " ")
            if let match = engine.matchTicketOCR(combined) {
                let idx = UInt32(match.index)
                if seenIndices.insert(idx).inserted {
                    recognizedCards.append(
                        RecognizedTicketCard(
                            ticketIndex: idx,
                            rawOCR: combined,
                            confidence: match.confidence,
                            normalizedBounds: card.boundingBox
                        )
                    )
                }
            }
        }

        // Pass 2: Fallback banner line + adjacent dial scan (handles close-up cards filling the frame)
        for obs in textObs {
            guard let topStr = obs.topCandidates(1).first?.string else { continue }
            if let match = engine.matchTicketOCR(topStr) {
                let idx = UInt32(match.index)
                if seenIndices.insert(idx).inserted {
                    recognizedCards.append(
                        RecognizedTicketCard(
                            ticketIndex: idx,
                            rawOCR: topStr,
                            confidence: match.confidence,
                            normalizedBounds: obs.boundingBox.insetBy(dx: -0.04, dy: -0.08)
                        )
                    )
                }
            }
        }

        return recognizedCards
    }
}
#endif
