#if canImport(ARKit) && canImport(UIKit)
import SwiftUI
import UIKit
#if canImport(TTREuropeKit)
import TTREuropeKit
#endif

/// iOS Application Entry Point (`Info.plist` requires `NSCameraUsageDescription`).
/// Bundle `europe_board.ttrb` (2.4 MB) and `EuropeBoardReference.jpg` (top-down bare board artwork
/// used by `ARReferenceImage` at `0.79m` physical width) in the Xcode app target resources.
@main
struct TTREuropeScorerApp: App {
    @StateObject private var scannerSession: ARBoardScannerSession = {
        do {
            let bridge = try TTREngineBridge()
            return ARBoardScannerSession(engine: bridge)
        } catch {
            fatalError("Failed to initialize C++23 TTREngineBridge: \(error.localizedDescription)")
        }
    }()

    private let referenceBoardCGImage: CGImage? = {
        UIImage(named: "EuropeBoardReference")?.cgImage
    }()

    var body: some Scene {
        WindowGroup {
            TTREuropeScorerRootView(
                session: scannerSession,
                referenceBoardImage: referenceBoardCGImage
            )
        }
    }
}
#endif
