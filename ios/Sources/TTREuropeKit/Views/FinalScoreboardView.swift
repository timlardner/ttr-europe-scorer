import SwiftUI

#if canImport(ARKit) && canImport(UIKit)
import UIKit

/// Stage 3 iOS View: Official Ticket to Ride: Europe final scoreboard with 4-tier tie-breaker ranking,
/// route & unused-station points, European Express (+10), optimal Station route-borrowing breakdown,
/// and per-ticket completion audit.
public struct FinalScoreboardView: View {
    public let players: [TTRPlayerScore]
    public let onEditTickets: () -> Void
    public let onNewGameScan: () -> Void

    public init(
        players: [TTRPlayerScore],
        onEditTickets: @escaping () -> Void,
        onNewGameScan: @escaping () -> Void
    ) {
        self.players = players
        self.onEditTickets = onEditTickets
        self.onNewGameScan = onNewGameScan
    }

    public var body: some View {
        ScrollView {
            VStack(spacing: 16) {
                if let winner = players.first {
                    WinnerHeroBanner(winner: winner)
                }

                ForEach(players) { player in
                    PlayerScoreBreakdownCard(player: player)
                }

                HStack(spacing: 12) {
                    Button(action: onEditTickets) {
                        Label("Adjust Tickets", systemImage: "ticket.fill")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Color(uiColor: .secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                    }
                    Button(action: onNewGameScan) {
                        Label("New Board Scan", systemImage: "arkit")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 12))
                            .foregroundStyle(.white)
                    }
                }
                .padding(.top, 6)
            }
            .padding(16)
        }
    }
}

private struct WinnerHeroBanner: View {
    let winner: TTRPlayerScore

    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: "crown.fill")
                .font(.largeTitle)
                .foregroundStyle(.yellow)
            VStack(alignment: .leading, spacing: 3) {
                Text("OFFICIAL EUROPE WINNER")
                    .font(.caption.weight(.heavy))
                    .tracking(0.8)
                    .foregroundStyle(.secondary)
                Text("\(winner.color.capitalized) Wins — \(winner.final_score) Points")
                    .font(.title3.weight(.heavy))
                Text("\(winner.routes) routes (\(winner.trains_used) cars) • \(winner.tickets_completed) tickets completed")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
        }
        .padding(16)
        .background(
            LinearGradient(
                colors: [Color.yellow.opacity(0.18), Color.orange.opacity(0.08)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            ),
            in: RoundedRectangle(cornerRadius: 18, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(Color.yellow.opacity(0.45), lineWidth: 1)
        )
    }
}

private struct PlayerScoreBreakdownCard: View {
    let player: TTRPlayerScore

    private var swatchColor: Color {
        switch player.color {
        case "blue":   return .blue
        case "green":  return .green
        case "yellow": return .yellow
        case "red":    return .red
        default:       return Color(white: 0.25)
        }
    }

    private var unusedStations: Int {
        max(0, 3 - player.stations.count)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Header row: Rank, color, European Express badge, Final Score
            HStack(spacing: 10) {
                Text("#\(player.rank)")
                    .font(.headline.monospacedDigit().weight(.heavy))
                    .foregroundStyle(.secondary)

                Circle()
                    .fill(swatchColor)
                    .frame(width: 14, height: 14)

                Text(player.color.capitalized)
                    .font(.headline.weight(.bold))

                if player.express_bonus > 0 {
                    Label("European Express +10 (\(player.longest_path))", systemImage: "train.side.front.car")
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Color.purple.opacity(0.15), in: Capsule())
                        .foregroundStyle(.purple)
                }

                Spacer()

                Text("\(player.final_score)")
                    .font(.title2.monospacedDigit().weight(.heavy))
                Text("pts")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Divider()

            // 4-column score ledger
            HStack {
                LedgerCell(label: "Claimed Routes", value: "+\(player.route_pts)", sub: "\(player.trains_used) cars")
                Spacer()
                LedgerCell(label: "Unused Stations", value: "+\(player.station_pts)", sub: "\(unusedStations)/3 kept")
                Spacer()
                LedgerCell(label: "Longest Path", value: player.express_bonus > 0 ? "+10" : "0", sub: "\(player.longest_path) len")
                Spacer()
                LedgerCell(
                    label: "Dest. Tickets",
                    value: player.ticket_pts >= 0 ? "+\(player.ticket_pts)" : "\(player.ticket_pts)",
                    sub: "\(player.tickets_completed)/\(player.tickets.count) done"
                )
            }

            // Placed stations & optimal route borrows
            if !player.stations.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Placed 3D Stations: \(player.stations.joined(separator: ", "))")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    ForEach(player.station_borrows, id: \.station) { b in
                        HStack(spacing: 6) {
                            Image(systemName: "arrow.triangle.branch")
                                .font(.caption2)
                                .foregroundStyle(.orange)
                            Text("**\(b.station)** borrowed \(b.from_player.capitalized)'s route to **\(b.to_city)**")
                                .font(.caption)
                        }
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
            }

            // Ticket list
            if !player.tickets.isEmpty {
                VStack(spacing: 6) {
                    ForEach(player.tickets) { t in
                        HStack {
                            Image(systemName: t.completed ? "checkmark.circle.fill" : "xmark.circle.fill")
                                .foregroundStyle(t.completed ? .green : .red)
                                .font(.caption)
                            Text("\(t.city_a) – \(t.city_b)")
                                .font(.caption.weight(.semibold))
                            if t.long {
                                Text("LONG")
                                    .font(.system(size: 9, weight: .heavy))
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1)
                                    .background(Color.blue.opacity(0.15), in: Capsule())
                                    .foregroundStyle(.blue)
                            }
                            if t.via_station {
                                Text("VIA STATION")
                                    .font(.system(size: 9, weight: .heavy))
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1)
                                    .background(Color.orange.opacity(0.18), in: Capsule())
                                    .foregroundStyle(.orange)
                            }
                            Spacer()
                            Text(t.signed_pts >= 0 ? "+\(t.signed_pts)" : "\(t.signed_pts)")
                                .font(.caption.monospacedDigit().weight(.bold))
                                .foregroundStyle(t.completed ? .green : .red)
                        }
                    }
                }
            }
        }
        .padding(15)
        .background(Color(uiColor: .secondarySystemBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}

private struct LedgerCell: View {
    let label: String
    let value: String
    let sub: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.monospacedDigit().weight(.bold))
            Text(sub)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }
}

/// Top-level 3-stage SwiftUI coordinator view connecting:
///   1. Non-LiDAR ARKit Board Sweep (`ARBoardCameraPreview` + `ScannerHUDView`)
///   2. Apple Vision Destination Ticket Scanner (`TicketScannerSheet`)
///   3. Official Europe Final Scoreboard (`FinalScoreboardView`)
public struct TTREuropeScorerRootView: View {
    public enum WorkflowStage: String, CaseIterable {
        case boardScan = "1. Board AR"
        case tickets = "2. Tickets"
        case scoreboard = "3. Score"
    }

    @ObservedObject public var session: ARBoardScannerSession
    public let referenceBoardImage: CGImage?
    @State private var stage: WorkflowStage = .boardScan

    public init(session: ARBoardScannerSession, referenceBoardImage: CGImage?) {
        self.session = session
        self.referenceBoardImage = referenceBoardImage
    }

    public var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                Picker("Stage", selection: $stage) {
                    ForEach(WorkflowStage.allCases, id: \.self) { s in
                        Text(s.rawValue).tag(s)
                    }
                }
                .pickerStyle(.segmented)
                .padding(.horizontal, 16)
                .padding(.vertical, 8)

                Group {
                    switch stage {
                    case .boardScan:
                        ZStack {
                            ARBoardCameraPreview(session: session.arSession)
                                .ignoresSafeArea(edges: .bottom)
                            ScannerHUDView(
                                status: session.status,
                                isAnchorLocked: session.isBoardAnchorLocked,
                                onProceedToTickets: {
                                    session.pauseScanning()
                                    stage = .tickets
                                },
                                onRescan: {
                                    if let ref = referenceBoardImage {
                                        session.startScanning(referenceBoardCGImage: ref)
                                    }
                                }
                            )
                        }
                    case .tickets:
                        TicketScannerSheet(session: session) {
                            stage = .scoreboard
                        }
                    case .scoreboard:
                        FinalScoreboardView(
                            players: session.scoreboard,
                            onEditTickets: { stage = .tickets },
                            onNewGameScan: {
                                stage = .boardScan
                                if let ref = referenceBoardImage {
                                    session.startScanning(referenceBoardCGImage: ref)
                                }
                            }
                        )
                    }
                }
            }
            .navigationTitle("TTR Europe 3D Scorer")
            .navigationBarTitleDisplayMode(.inline)
            .onAppear {
                if let ref = referenceBoardImage, session.status.framesSeen == 0 {
                    session.startScanning(referenceBoardCGImage: ref)
                }
            }
        }
    }
}
#endif
