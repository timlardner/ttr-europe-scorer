# Ticket to Ride: Europe — Non-LiDAR 3D AR & Live-Video iOS Scorer

Automated computer-vision board, 3D station, and live-video Destination Ticket recognition & official scoring iOS app for **Ticket to Ride: Europe**, powered by a **zero-dependency C++23 core (`-std=c++23`)** paired with **SwiftUI + ARKit VIO + Apple Vision**.

## Highlights

- **Non-LiDAR Multi-View 3D Reconstruction (`cpp/`):**
  - Uses ARKit Visual-Inertial Odometry (`ARWorldTrackingConfiguration` + `0.79 m` `ARReferenceImage`) to sample posed frames at ~10 Hz as you pan your iPhone over the board.
  - Projects 3D train-car rays (`Z = 0 mm` vs `Z = -4.5 mm`) across all **101 routes (300 car slots)** and 3D station spire rays (`Z = 0..-18 mm`) across all **47 cities**, rejecting motion blur in `0.16 ms`, fusing keyframes in `~25–30 ms`, and triggering a haptic **"Enough Data Collected"** lock automatically.
- **Continuous Live-Video Destination Ticket Stream (`LiveTicketVideoScanner.swift`):**
  - 60 FPS `AVCaptureSession` with near-range continuous autofocus + ~8.3 Hz Neural Engine `VNDetectRectanglesRequest` & 1901-vocabulary `VNRecognizeTextRequest`.
  - C++23 `match_ticket_ocr` folds European diacritics (`Á, Ü, Ø`), normalizes 1901 spellings (`ZÁGRÁB → Zagreb`, `KØBENHAVN → Kobenhavn`) and display-serif confusions (`DANZIC → Danzig`, `ANCORA → Angora`), and locks each dealt card after **2 consecutive frames (~240 ms)** with live AR `+pts / -pts / VIA STATION` overlays.
- **Exact Europe Station Route-Borrowing Solver & Official 4-Tier Tie-Breaker:**
  - Searches all joint opponent-route assignments across a player's placed Stations (`1` fixed incident opponent route per Station across all held tickets) to maximize net ticket points, plus `+10` **European Express** longest continuous path and `+4` per unused Station.

---

## Build & Run on Your iPhone (Xcode)

No external dependencies, CocoaPods, or Homebrew tools are required—`TTREuropeScorer.xcodeproj`, `europe_board.ttrb` (`2.4 MB`), and `EuropeBoardReference.jpg` (`Assets.xcassets`) are pre-configured in the repo:

1. Clone and open directly in Xcode (`Xcode 16+` / `iOS 17+`):
   ```bash
   git clone https://github.com/timlardner/ttr-europe-scorer.git
   cd ttr-europe-scorer
   open TTREuropeScorer.xcodeproj
   ```
2. In Xcode, select the **`TTREuropeScorer`** target → **Signing & Capabilities** → pick your **Personal Team** (Apple ID).
3. Plug in your iPhone (or connect wirelessly), select it as the run destination, and press **⌘R**.

*(Optional CLI build check on macOS without code signing:)*
```bash
xcodebuild -project TTREuropeScorer.xcodeproj -scheme TTREuropeScorer \
  -configuration Release -destination 'generic/platform=iOS' \
  CODE_SIGNING_ALLOWED=NO build
```

---

## Repository Layout

- `TTREuropeScorer.xcodeproj` & `project.yml` — Turnkey iOS Xcode project & XcodeGen spec
- `Package.swift` — Swift 6.0 / C++23 SwiftPM package (`TTRCore` + `TTREuropeKit`)
- `cpp/`
  - `include/ttr/engine.hpp` & `src/engine.cpp` — Zero-dependency C++23 3D multi-view engine, 1901 fuzzy OCR matcher, and optimal Station route-borrowing solver
  - `include/ttr/ios_bridge.h` & `src/ios_bridge.cpp` — Zero-copy `CVPixelBuffer` C-ABI bridge
  - `data/europe_board.ttrb` — Packed binary canonical Europe board graph, Lab background, WB anchors, and 46 official Destination Tickets
- `ios/`
  - `App/TTREuropeScorerApp.swift`, `App/Info.plist`, `App/Assets.xcassets` (`EuropeBoardReference`)
  - `Sources/TTREuropeKit/AR/ARBoardScannerSession.swift` — Non-LiDAR ARKit 6-DoF tracker & pose converter
  - `Sources/TTREuropeKit/Vision/TicketVisionScanner.swift` & `LiveTicketVideoScanner.swift` — Real-time live-video Destination Ticket scanner
  - `Sources/TTREuropeKit/Views/` — `ScannerHUDView.swift`, `TicketScannerSheet.swift`, `FinalScoreboardView.swift`
- `.github/workflows/ios-build.yml` — Automated macOS Xcode CI build
