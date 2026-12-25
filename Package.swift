// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "TTREuropeScorer",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "TTREuropeKit",
            targets: ["TTREuropeKit"]
        )
    ],
    targets: [
        // Zero-dependency C++23 3D multi-view piece, station, OCR & scoring core
        .target(
            name: "TTRCore",
            path: "cpp",
            sources: [
                "src/engine.cpp",
                "src/ios_bridge.cpp"
            ],
            resources: [
                .copy("data/europe_board.ttrb")
            ],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("include"),
                .unsafeFlags(["-O3", "-ffast-math"])
            ]
        ),
        // SwiftUI + ARKit + Vision iOS UI Wrapper
        .target(
            name: "TTREuropeKit",
            dependencies: ["TTRCore"],
            path: "ios/Sources/TTREuropeKit",
            swiftSettings: [
                .interoperabilityMode(.Cxx)
            ]
        )
    ],
    cxxLanguageStandard: .cxx2b
)
