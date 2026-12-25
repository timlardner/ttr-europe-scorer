import SwiftUI

#if canImport(ARKit) && canImport(UIKit) && canImport(AVFoundation)
import UIKit
import AVFoundation

/// Stage 2 iOS View: Continuous Live-Video Destination Ticket Scanner & 46-Card Catalog.
/// Players deal or wave their physical Europe Destination Ticket cards past the live camera feed
/// one after another (`LiveTicketVideoScanner`), locking each card in ~240 ms (2-frame Vision consensus)
/// with real-time bounding-box `+pts / -pts / VIA STATION` AR overlays and in-camera player switching.
public struct TicketScannerSheet: View {
    @ObservedObject public var session: ARBoardScannerSession
    public let onViewScoreboard: () -> Void

    @StateObject private var liveVideoScanner: LiveTicketVideoScanner
    @State private var selectedPlayer: TTRPlayerColor = .blue
    @State private var isLiveCameraExpanded: Bool = true
    @State private var searchText: String = ""
    @State private var deckFilter: DeckFilter = .all

    public enum DeckFilter: String, CaseIterable, Identifiable {
        case all = "All (46)"
        case longRoutes = "Blue Long (6)"
        case regular = "Regular Tan (40)"

        public var id: String { rawValue }
    }

    public init(session: ARBoardScannerSession, onViewScoreboard: @escaping () -> Void) {
        self.session = session
        self.onViewScoreboard = onViewScoreboard
        _liveVideoScanner = StateObject(wrappedValue: LiveTicketVideoScanner(engine: session.engine))
    }

    private var activePlayerScore: TTRPlayerScore? {
        session.scoreboard.first { $0.color == selectedPlayer.key }
    }

    private var evaluatedByTicketId: [String: TTREvaluatedTicket] {
        guard let score = activePlayerScore else { return [:] }
        return Dictionary(uniqueKeysWithValues: score.tickets.map { ($0.id, $0) })
    }

    private var catalogByIndex: [UInt32: TTRTicketCatalogItem] {
        Dictionary(uniqueKeysWithValues: session.ticketCatalog.map { ($0.index, $0) })
    }

    private var heldItemsForActivePlayer: [TTRTicketCatalogItem] {
        let indices = Array(session.playerTickets[selectedPlayer] ?? []).sorted()
        return indices.compactMap { catalogByIndex[$0] }
    }

    private var filteredCatalog: [TTRTicketCatalogItem] {
        session.ticketCatalog.filter { item in
            switch deckFilter {
            case .all: break
            case .longRoutes: if !item.is_long_route { return false }
            case .regular: if item.is_long_route { return false }
            }
            let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
            if q.isEmpty { return true }
            return item.city_a.localizedCaseInsensitiveContains(q)
                || item.city_b.localizedCaseInsensitiveContains(q)
                || String(item.points) == q
        }
    }

    public var body: some View {
        VStack(spacing: 0) {
            // 5-Player selector bar (switches target player instantly even while live video is running!)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(TTRPlayerColor.allCases) { player in
                        let pScore = session.scoreboard.first { $0.color == player.key }
                        let count = session.playerTickets[player]?.count ?? 0
                        PlayerTabPill(
                            player: player,
                            ticketCount: count,
                            liveScore: pScore?.final_score ?? 0,
                            isSelected: player == selectedPlayer
                        ) {
                            selectedPlayer = player
                            liveVideoScanner.targetPlayer = player
                            liveVideoScanner.resetStreaks()
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
            }
            .background(Color(uiColor: .secondarySystemBackground))

            // Continuous Live-Video Card-Dealing Viewfinder Drawer
            if isLiveCameraExpanded {
                LiveTicketStreamCardView(
                    scanner: liveVideoScanner,
                    selectedPlayer: selectedPlayer,
                    heldIndices: session.playerTickets[selectedPlayer] ?? [],
                    catalogByIndex: catalogByIndex,
                    evaluatedByTicketId: evaluatedByTicketId,
                    onCollapse: {
                        liveVideoScanner.stop()
                        isLiveCameraExpanded = false
                    }
                )
                .padding(.horizontal, 16)
                .padding(.top, 10)
            }

            // Rolling strip of locked tickets for current player (1-tap undo chip) + toggle live camera
            VStack(spacing: 8) {
                HStack(spacing: 10) {
                    Button {
                        if isLiveCameraExpanded {
                            liveVideoScanner.stop()
                            isLiveCameraExpanded = false
                        } else {
                            isLiveCameraExpanded = true
                            bindAndStartLiveScanner()
                        }
                    } label: {
                        Label(
                            isLiveCameraExpanded ? "Hide Live Video" : "Resume Live Video Stream",
                            systemImage: isLiveCameraExpanded ? "video.fill" : "video.badge.plus"
                        )
                        .font(.caption.weight(.bold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(
                            isLiveCameraExpanded ? Color.green.opacity(0.18) : Color.accentColor,
                            in: Capsule()
                        )
                        .foregroundStyle(isLiveCameraExpanded ? Color.green : Color.white)
                    }

                    Spacer()

                    Picker("Deck", selection: $deckFilter) {
                        ForEach(DeckFilter.allCases) { f in
                            Text(f.rawValue).tag(f)
                        }
                    }
                    .pickerStyle(.menu)
                    .font(.caption.weight(.semibold))
                }

                if !heldItemsForActivePlayer.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(heldItemsForActivePlayer) { item in
                                let ev = evaluatedByTicketId[item.id]
                                LockedTicketChip(item: item, evaluated: ev) {
                                    session.toggleTicket(item.index, for: selectedPlayer)
                                }
                            }
                        }
                    }
                }

                if let borrows = activePlayerScore?.station_borrows, !borrows.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(borrows, id: \.station) { b in
                            HStack(spacing: 6) {
                                Image(systemName: "building.columns.fill")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                                Text("Station at **\(b.station)** borrows \(b.from_player.capitalized)'s route to **\(b.to_city)**")
                                    .font(.caption)
                                Spacer()
                            }
                        }
                    }
                    .padding(9)
                    .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 8)

            // Searchable 46-ticket fallback / audit catalog
            List(filteredCatalog) { item in
                let selected = session.playerTickets[selectedPlayer]?.contains(item.index) ?? false
                let eval = evaluatedByTicketId[item.id]
                Button {
                    session.toggleTicket(item.index, for: selectedPlayer)
                } label: {
                    TicketCatalogRow(item: item, isSelected: selected, evaluated: eval)
                }
                .buttonStyle(.plain)
            }
            .listStyle(.plain)
            .searchable(text: $searchText, prompt: "Or tap/filter 46 tickets (e.g. Zagrab, Moskva, 21)")

            // Bottom CTA to Final Official Scoreboard
            VStack(spacing: 0) {
                Divider()
                Button {
                    liveVideoScanner.stop()
                    onViewScoreboard()
                } label: {
                    HStack {
                        Image(systemName: "trophy.fill")
                        Text("Compute Official Europe Scoreboard")
                            .fontWeight(.bold)
                        Spacer()
                        Image(systemName: "arrow.right.circle.fill")
                    }
                    .padding(.horizontal, 18)
                    .padding(.vertical, 14)
                    .foregroundStyle(.white)
                    .background(Color.indigo, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
                .padding(14)
            }
            .background(.regularMaterial)
        }
        .onAppear {
            if isLiveCameraExpanded {
                bindAndStartLiveScanner()
            }
        }
        .onDisappear {
            liveVideoScanner.stop()
        }
    }

    private func bindAndStartLiveScanner() {
        liveVideoScanner.targetPlayer = selectedPlayer
        liveVideoScanner.onTicketLocked = { [weak session] ticketIdx, player in
            guard let session else { return false }
            let existing = session.playerTickets[player] ?? []
            guard !existing.contains(ticketIdx) else { return false }
            session.addRecognizedTickets([ticketIdx], for: player)
            return true
        }
        liveVideoScanner.start()
    }
}

/// Live camera viewfinder card with real-time Vision bounding boxes and `+pts / -pts / VIA STATION` pills.
private struct LiveTicketStreamCardView: View {
    @ObservedObject var scanner: LiveTicketVideoScanner
    let selectedPlayer: TTRPlayerColor
    let heldIndices: Set<UInt32>
    let catalogByIndex: [UInt32: TTRTicketCatalogItem]
    let evaluatedByTicketId: [String: TTREvaluatedTicket]
    let onCollapse: () -> Void

    var body: some View {
        ZStack {
            LiveTicketCameraPreview(session: scanner.captureSession)

            // Subtle card-dealing guide reticle when no card is currently in frame
            if scanner.liveOverlays.isEmpty {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(style: StrokeStyle(lineWidth: 1.5, dash: [7, 5]))
                    .foregroundStyle(.white.opacity(0.55))
                    .padding(.horizontal, 38)
                    .padding(.vertical, 28)
            }

            // Live AR bounding boxes for cards currently under the lens
            GeometryReader { geo in
                ForEach(scanner.liveOverlays) { ov in
                    let rect = CGRect(
                        x: ov.uiNormalizedRect.minX * geo.size.width,
                        y: ov.uiNormalizedRect.minY * geo.size.height,
                        width: ov.uiNormalizedRect.width * geo.size.width,
                        height: ov.uiNormalizedRect.height * geo.size.height
                    )
                    let item = catalogByIndex[ov.ticketIndex]
                    let eval = item.flatMap { evaluatedByTicketId[$0.id] }
                    let isHeld = heldIndices.contains(ov.ticketIndex) || ov.isLockedInHand

                    ZStack(alignment: .topLeading) {
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(isHeld ? Color.green : Color.yellow, lineWidth: 2.5)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill((isHeld ? Color.green : Color.yellow).opacity(0.14))
                            )

                        if let item {
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 4) {
                                    Image(systemName: isHeld ? "checkmark.seal.fill" : "viewfinder")
                                    Text("\(item.city_a.uppercased())•\(item.city_b.uppercased()) (\(item.points))")
                                        .fontWeight(.heavy)
                                }
                                .font(.caption2)

                                if let eval {
                                    Text(
                                        (eval.completed ? "+\(eval.points) COMPLETED" : "-\(eval.points) INCOMPLETE")
                                        + (eval.via_station ? " • VIA STATION" : "")
                                    )
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                } else {
                                    Text("Frame \(ov.consecutiveHits)/2 stabilizing…")
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                }
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .foregroundStyle(.black)
                            .background(isHeld ? Color.green : Color.yellow, in: RoundedRectangle(cornerRadius: 8))
                            .offset(y: -26)
                        }
                    }
                    .frame(width: rect.width, height: rect.height)
                    .position(x: rect.midX, y: rect.midY)
                    .animation(.easeOut(duration: 0.12), value: ov.uiNormalizedRect)
                }
            }

            // Top & bottom live telemetry bars
            VStack {
                HStack(spacing: 8) {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(scanner.isRunning ? Color.green : Color.orange)
                            .frame(width: 7, height: 7)
                        Text("LIVE STREAM → \(selectedPlayer.displayName.uppercased())")
                            .font(.caption2.weight(.heavy))
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(.ultraThinMaterial, in: Capsule())

                    Spacer()

                    if scanner.visionLatencyMs > 0 {
                        Text(String(format: "%.0f ms OCR", scanner.visionLatencyMs))
                            .font(.caption2.monospacedDigit())
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .background(.ultraThinMaterial, in: Capsule())
                    }

                    Button(action: onCollapse) {
                        Image(systemName: "xmark")
                            .font(.caption2.weight(.bold))
                            .padding(6)
                            .background(.ultraThinMaterial, in: Circle())
                    }
                }

                Spacer()

                Text("Deal \(selectedPlayer.displayName)'s tickets past the lens one by one — auto-locks in 2 frames")
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(.ultraThinMaterial, in: Capsule())
            }
            .padding(10)
        }
        .frame(height: 195)
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.15), lineWidth: 1)
        )
    }
}

private struct LockedTicketChip: View {
    let item: TTRTicketCatalogItem
    let evaluated: TTREvaluatedTicket?
    let onRemove: () -> Void

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill((evaluated?.completed ?? true) ? Color.green : Color.red)
                .frame(width: 7, height: 7)
            Text("\(item.city_a)–\(item.city_b)")
                .font(.caption.weight(.semibold))
            if let ev = evaluated {
                Text(ev.signed_pts >= 0 ? "+\(ev.signed_pts)" : "\(ev.signed_pts)")
                    .font(.caption.monospacedDigit().weight(.heavy))
                    .foregroundStyle(ev.completed ? .green : .red)
            }
            Button(action: onRemove) {
                Image(systemName: "xmark.circle.fill")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color(uiColor: .secondarySystemBackground), in: Capsule())
    }
}

private struct PlayerTabPill: View {
    let player: TTRPlayerColor
    let ticketCount: Int
    let liveScore: Int
    let isSelected: Bool
    let action: () -> Void

    var swatchColor: Color {
        switch player {
        case .blue:   return .blue
        case .green:  return .green
        case .yellow: return .yellow
        case .red:    return .red
        case .black:  return Color(white: 0.22)
        }
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Circle()
                    .fill(swatchColor)
                    .frame(width: 12, height: 12)
                VStack(alignment: .leading, spacing: 1) {
                    Text(player.displayName)
                        .font(.subheadline.weight(.bold))
                    Text("\(liveScore) pts • \(ticketCount) tix")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 13)
            .padding(.vertical, 7)
            .background(
                isSelected ? swatchColor.opacity(0.20) : Color(uiColor: .systemBackground),
                in: RoundedRectangle(cornerRadius: 12, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(isSelected ? swatchColor : Color.clear, lineWidth: 2)
            )
        }
        .buttonStyle(.plain)
    }
}

private struct TicketCatalogRow: View {
    let item: TTRTicketCatalogItem
    let isSelected: Bool
    let evaluated: TTREvaluatedTicket?

    var body: some View {
        HStack(spacing: 12) {
            ZStack {
                Circle()
                    .fill(item.is_long_route ? Color.blue.opacity(0.18) : Color.orange.opacity(0.16))
                    .frame(width: 38, height: 38)
                Circle()
                    .strokeBorder(item.is_long_route ? Color.blue : Color.brown.opacity(0.65), lineWidth: 2)
                    .frame(width: 38, height: 38)
                Text("\(item.points)")
                    .font(.subheadline.monospacedDigit().weight(.heavy))
                    .foregroundStyle(item.is_long_route ? Color.blue : Color.red)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(item.title)
                        .font(.subheadline.weight(.bold))
                    if item.is_long_route {
                        Text("LONG")
                            .font(.system(size: 10, weight: .heavy))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.blue.opacity(0.16), in: Capsule())
                            .foregroundStyle(.blue)
                    }
                }
                if let ev = evaluated {
                    HStack(spacing: 6) {
                        Text(ev.completed ? "COMPLETED (+\(ev.points))" : "INCOMPLETE (-\(ev.points))")
                            .font(.caption.weight(.bold))
                            .foregroundStyle(ev.completed ? .green : .red)
                        if ev.via_station {
                            Text("VIA STATION")
                                .font(.system(size: 10, weight: .heavy))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.orange.opacity(0.2), in: Capsule())
                                .foregroundStyle(.orange)
                        }
                    }
                } else {
                    Text(item.is_long_route ? "Blue Long-Route Destination Card" : "Regular Europe Destination Card")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Spacer()

            Image(systemName: isSelected ? "checkmark.circle.fill" : "plus.circle")
                .font(.title3)
                .foregroundStyle(isSelected ? Color.accentColor : Color.secondary.opacity(0.5))
        }
        .padding(.vertical, 3)
    }
}
#endif
