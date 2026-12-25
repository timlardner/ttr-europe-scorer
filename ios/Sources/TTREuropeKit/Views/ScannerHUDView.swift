import SwiftUI

/// Real-time AR camera HUD displaying board slot coverage, 3D station spire lock progress,
/// motion-blur warnings, and the automatic "Enough Data Collected" readiness trigger.
public struct ScannerHUDView: View {
    public let status: TTRScanStatus
    public let isAnchorLocked: Bool
    public let onProceedToTickets: () -> Void
    public let onRescan: () -> Void

    public init(
        status: TTRScanStatus,
        isAnchorLocked: Bool,
        onProceedToTickets: @escaping () -> Void,
        onRescan: @escaping () -> Void
    ) {
        self.status = status
        self.isAnchorLocked = isAnchorLocked
        self.onProceedToTickets = onProceedToTickets
        self.onRescan = onRescan
    }

    private var stationProgressPct: Double {
        guard status.occludedCitiesTotal > 0 else { return 0 }
        return Double(status.occludedCitiesLocked) / Double(status.occludedCitiesTotal)
    }

    public var body: some View {
        VStack(spacing: 14) {
            // Top telemetry bar
            HStack(spacing: 10) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(status.readyToScore ? Color.green : (isAnchorLocked ? Color.yellow : Color.orange))
                        .frame(width: 9, height: 9)
                    Text(status.readyToScore ? "3D LOCK COMPLETE" : (isAnchorLocked ? "TRACKING BOARD" : "SEARCHING BOARD"))
                        .font(.caption.weight(.bold))
                        .tracking(0.6)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial, in: Capsule())

                Spacer()

                Text(String(format: "%d KFs • %.1f ms", status.keyframesFused, status.processMs))
                    .font(.caption.monospacedDigit())
                    .padding(.horizontal, 11)
                    .padding(.vertical, 7)
                    .background(.ultraThinMaterial, in: Capsule())

                Button(action: onRescan) {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.caption.weight(.semibold))
                        .padding(8)
                        .background(.ultraThinMaterial, in: Circle())
                }
                .accessibilityLabel("Reset scan")
            }

            Spacer()

            // Live 3-pillar convergence gauges (Slot Coverage, 3D Station Lock, Multi-View Consensus)
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    MetricGaugePill(
                        title: "Board Slots",
                        valueText: String(format: "%.0f%%", status.slotCoveragePct),
                        progress: Double(status.slotCoveragePct) / 100.0,
                        tint: .cyan
                    )
                    MetricGaugePill(
                        title: "3D Stations",
                        valueText: "\(status.occludedCitiesLocked)/\(status.occludedCitiesTotal)",
                        progress: stationProgressPct,
                        tint: .orange
                    )
                    MetricGaugePill(
                        title: "Consensus",
                        valueText: String(format: "%.0f%%", status.routeStabilityPct),
                        progress: Double(status.routeStabilityPct) / 100.0,
                        tint: .green
                    )
                }

                HStack(spacing: 10) {
                    Image(systemName: iconForDecision(status.decision, ready: status.readyToScore))
                        .foregroundStyle(colorForDecision(status.decision, ready: status.readyToScore))
                        .font(.headline)
                    Text(status.guidance)
                        .font(.subheadline.weight(.medium))
                        .fixedSize(horizontal: false, vertical: true)
                }

                if status.readyToScore {
                    Button(action: onProceedToTickets) {
                        HStack {
                            Image(systemName: "checkmark.seal.fill")
                            Text("Enough Data Collected — Scan Tickets & Score")
                                .fontWeight(.bold)
                            Spacer()
                            Image(systemName: "chevron.right")
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 13)
                        .foregroundStyle(.black)
                        .background(Color.green, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }
                }
            }
            .padding(16)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        }
        .padding()
    }

    private func iconForDecision(_ d: TTRFrameDecision, ready: Bool) -> String {
        if ready { return "sparkles" }
        switch d {
        case .acceptedKeyframe: return "viewfinder.circle.fill"
        case .rejectedBlur:     return "hand.raised.fill"
        case .rejectedLowAngle: return "angle"
        case .offBoard:         return "camera.viewfinder"
        case .skippedRedundant: return "arrow.triangle.2.circlepath.camera"
        }
    }

    private func colorForDecision(_ d: TTRFrameDecision, ready: Bool) -> Color {
        if ready { return .green }
        switch d {
        case .acceptedKeyframe: return .cyan
        case .rejectedBlur:     return .red
        case .rejectedLowAngle: return .orange
        case .offBoard:         return .yellow
        case .skippedRedundant: return .secondary
        }
    }
}

private struct MetricGaugePill: View {
    let title: String
    let valueText: String
    let progress: Double
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(title)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(valueText)
                    .font(.caption.monospacedDigit().weight(.bold))
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.primary.opacity(0.14))
                    Capsule()
                        .fill(tint)
                        .frame(width: max(0, min(1, progress)) * geo.size.width)
                }
            }
            .frame(height: 5)
        }
        .frame(maxWidth: .infinity)
    }
}
