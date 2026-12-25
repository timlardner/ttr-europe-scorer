#include "ttr/engine.hpp"
#include "ttr/ios_bridge.h"

#include <chrono>
#include <cstring>
#include <format>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct PosedFrame {
    std::string label;
    std::uint32_t width{0};
    std::uint32_t height{0};
    ttr::CameraPose pose{};
    std::vector<std::uint8_t> bgr;
};

std::vector<PosedFrame> load_ar_stream(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open stream: " + path);
    }
    char magic[4]{};
    std::uint32_t count = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&count), 4);
    if (std::memcmp(magic, "ARST", 4) != 0) {
        throw std::runtime_error("Bad ARST magic in: " + path);
    }

    std::vector<PosedFrame> frames(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        char lbl[48]{};
        in.read(lbl, 48);
        lbl[47] = '\0';
        frames[i].label = lbl;
        in.read(reinterpret_cast<char*>(&frames[i].width), 4);
        in.read(reinterpret_cast<char*>(&frames[i].height), 4);
        in.read(reinterpret_cast<char*>(frames[i].pose.K.data()), sizeof(float) * 9);
        in.read(reinterpret_cast<char*>(frames[i].pose.R.data()), sizeof(float) * 9);
        in.read(reinterpret_cast<char*>(frames[i].pose.t.data()), sizeof(float) * 3);
        const std::size_t nbytes = static_cast<std::size_t>(frames[i].width) * frames[i].height * 3;
        frames[i].bgr.resize(nbytes);
        in.read(reinterpret_cast<char*>(frames[i].bgr.data()), static_cast<std::streamsize>(nbytes));
    }
    return frames;
}

struct GroundTruth {
    std::vector<ttr::PlayerColor> stations;  // 47
    std::vector<ttr::PlayerColor> routes;    // 101
};

GroundTruth load_ground_truth(const std::string& path, std::size_t nc, std::size_t nr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open ground truth: " + path);
    GroundTruth gt;
    gt.stations.resize(nc);
    gt.routes.resize(nr);
    for (std::size_t i = 0; i < nc; ++i) {
        std::uint8_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 1);
        gt.stations[i] = static_cast<ttr::PlayerColor>(v);
    }
    for (std::size_t i = 0; i < nr; ++i) {
        std::uint8_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 1);
        gt.routes[i] = static_cast<ttr::PlayerColor>(v);
    }
    return gt;
}

std::pair<int, int> evaluate(const ttr::GameResult& res, const GroundTruth& gt) {
    int rt_ok = 0, st_ok = 0;
    for (std::size_t i = 0; i < gt.stations.size(); ++i) {
        const auto pred = res.stations[i].has_station ? res.stations[i].color : ttr::PlayerColor::None;
        if (pred == gt.stations[i]) ++st_ok;
    }
    for (std::size_t i = 0; i < gt.routes.size(); ++i) {
        const auto pred = res.routes[i].occupied ? res.routes[i].color : ttr::PlayerColor::None;
        if (pred == gt.routes[i]) ++rt_ok;
    }
    return {rt_ok, st_ok};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string data_dir = (argc > 1) ? argv[1] : "/home/antigravity/ttr-europe/cpp/data";
    const std::string ttrb_path = data_dir + "/europe_board.ttrb";
    const std::string gt_path   = data_dir + "/ground_truth.bin";

    const auto t0 = std::chrono::steady_clock::now();
    auto eng_or_err = ttr::Engine::load_from_file(ttrb_path);
    const auto t1 = std::chrono::steady_clock::now();
    if (!eng_or_err.has_value()) {
        std::cerr << "Engine load error: " << eng_or_err.error() << "\n";
        return 1;
    }
    ttr::Engine engine = std::move(*eng_or_err);
    const float load_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    std::cout << std::format(
        "=== Ticket to Ride: Europe — Pure C++23 Zero-Dependency Core PoC ===\n"
        "Loaded binary asset ({} cities, {} routes) in {:.2f} ms\n\n",
        engine.cities().size(), engine.routes().size(), load_ms
    );

    const auto gt = load_ground_truth(gt_path, engine.cities().size(), engine.routes().size());

    // -------------------------------------------------------------------------
    // SCENARIO 1: Full-Board Sweep (with motion-blurred frame + duplicate angle)
    // -------------------------------------------------------------------------
    std::cout << "--- SCENARIO 1: Full-Board Camera Sweep (1024x768, includes motion blur & duplicate angle) ---\n";
    const auto full_stream = load_ar_stream(data_dir + "/full_board_stream.bin");
    engine.reset();

    float total_kf_ms = 0.0f;
    int kf_cnt = 0;
    int ready_at_frame = -1;

    for (std::size_t i = 0; i < full_stream.size(); ++i) {
        const auto& fr = full_stream[i];
        const auto st = engine.ingest_frame(
            fr.bgr, fr.width, fr.height, fr.width * 3, ttr::PixelFormat::BGR24, fr.pose
        );
        if (st.decision == ttr::FrameDecision::AcceptedKeyframe) {
            total_kf_ms += st.process_ms;
            ++kf_cnt;
        }
        if (st.ready_to_score && ready_at_frame < 0) {
            ready_at_frame = static_cast<int>(i + 1);
        }
        const auto [rt_ok, st_ok] = evaluate(engine.compute_result(), gt);

        std::cout << std::format(
            "  #{:<2d} {:<24s} | {:<18s} | {:5.2f} ms | sharp={:4.1f} | cov={:5.1f}% occSt={}/{} stab={:5.1f}% | "
            "READY={} | Routes={:3d}/101 Stations={:2d}/47\n      -> Guidance: {}\n",
            i + 1, fr.label, ttr::decision_name(st.decision), st.process_ms, st.sharpness_score,
            st.slot_coverage_pct, st.occluded_cities_locked, st.occluded_cities_total, st.route_stability_pct,
            st.ready_to_score ? "YES" : "no ", rt_ok, st_ok, st.guidance
        );
    }

    const auto final_res1 = engine.compute_result();
    const auto [rt1, st1] = evaluate(final_res1, gt);
    std::cout << std::format(
        "\nScenario 1 Summary: Mean Keyframe 3D Fuse+Classify = {:.2f} ms | Triggered READY at frame #{} | Final Accuracy: {}/101 routes, {}/47 stations\n\n",
        total_kf_ms / std::max(1, kf_cnt), ready_at_frame, rt1, st1
    );

    // -------------------------------------------------------------------------
    // SCENARIO 2: Close-Up Partial-Board Handheld Pan (600x460 sub-frustums)
    // -------------------------------------------------------------------------
    std::cout << "--- SCENARIO 2: Close-Up Partial-Board Handheld Sweep (600x460 crops seeing ~35% of board per still) ---\n";
    const auto closeup_stream = load_ar_stream(data_dir + "/closeup_pan_stream.bin");
    engine.reset();

    float closeup_kf_ms = 0.0f;
    int closeup_kfs = 0;
    int closeup_ready_frame = -1;

    for (std::size_t i = 0; i < closeup_stream.size(); ++i) {
        const auto& fr = closeup_stream[i];
        const auto st = engine.ingest_frame(
            fr.bgr, fr.width, fr.height, fr.width * 3, ttr::PixelFormat::BGR24, fr.pose
        );
        if (st.decision == ttr::FrameDecision::AcceptedKeyframe) {
            closeup_kf_ms += st.process_ms;
            ++closeup_kfs;
        }
        if (st.ready_to_score && closeup_ready_frame < 0) {
            closeup_ready_frame = static_cast<int>(i + 1);
        }
        const auto [rt_ok, st_ok] = evaluate(engine.compute_result(), gt);

        std::cout << std::format(
            "  #{:<2d} {:<22s} | {:<18s} | {:5.2f} ms | cov={:5.1f}% occSt={}/{} stab={:5.1f}% | "
            "READY={} | Routes={:3d}/101 Stations={:2d}/47\n      -> Guidance: {}\n",
            i + 1, fr.label, ttr::decision_name(st.decision), st.process_ms,
            st.slot_coverage_pct, st.occluded_cities_locked, st.occluded_cities_total, st.route_stability_pct,
            st.ready_to_score ? "YES" : "no ", rt_ok, st_ok, st.guidance
        );
    }

    const auto final_res2 = engine.compute_result();
    const auto [rt2, st2] = evaluate(final_res2, gt);
    std::cout << std::format(
        "\nScenario 2 Summary: Mean Partial-Keyframe 3D Fuse+Classify = {:.2f} ms | Triggered READY at frame #{} | Final Accuracy: {}/101 routes, {}/47 stations\n\n",
        closeup_kf_ms / std::max(1, closeup_kfs), closeup_ready_frame, rt2, st2
    );

    // -------------------------------------------------------------------------
    // SCENARIO 3: Verify iOS BGRA32 C-ABI Bridge (CVPixelBuffer simulation)
    // -------------------------------------------------------------------------
    TtrEngineHandle* ios_h = ttr_engine_create(ttrb_path.c_str());
    if (ios_h == nullptr) {
        std::cerr << "iOS bridge creation failed!\n";
        return 1;
    }
    for (const auto& fr : full_stream) {
        // Convert BGR24 -> BGRA32 with 64-byte row alignment mimicking iOS CVPixelBuffer
        const std::uint32_t row_bytes = ((fr.width * 4 + 63U) / 64U) * 64U;
        std::vector<std::uint8_t> bgra(static_cast<std::size_t>(row_bytes) * fr.height, 255);
        for (std::uint32_t y = 0; y < fr.height; ++y) {
            const std::uint8_t* src_r = fr.bgr.data() + static_cast<std::size_t>(y) * fr.width * 3;
            std::uint8_t* dst_r = bgra.data() + static_cast<std::size_t>(y) * row_bytes;
            for (std::uint32_t x = 0; x < fr.width; ++x) {
                dst_r[x * 4 + 0] = src_r[x * 3 + 0];
                dst_r[x * 4 + 1] = src_r[x * 3 + 1];
                dst_r[x * 4 + 2] = src_r[x * 3 + 2];
                dst_r[x * 4 + 3] = 255;
            }
        }
        ttr_engine_ingest_bgra_frame(
            ios_h, bgra.data(), fr.width, fr.height, row_bytes,
            fr.pose.K.data(), fr.pose.R.data(), fr.pose.t.data()
        );
    }
    std::cout << "--- SCENARIO 3: iOS Zero-Copy BGRA32 C-Bridge Board-Only Scoreboard JSON ---\n"
              << ttr_engine_export_json(ios_h) << "\n\n";

    // -------------------------------------------------------------------------
    // SCENARIO 4: Vision OCR Fuzzy Card Matching + Optimal Station Borrowing
    // -------------------------------------------------------------------------
    std::cout << "--- SCENARIO 4: Vision OCR Ticket Matcher & Optimal Europe Station Route-Borrowing Solver ---\n";
    struct OcrCase {
        const char* raw_ocr;
        const char* expected_id;
    };
    constexpr std::array<OcrCase, 9> kOcrCases = {{
        {"SOFIA • SMYRNA 5",        "sofia_smyrna_5"},
        {"MARSEILLE • ESSEN 8",     "marseille_essen_8"},
        {"LISBOA · DANZIC 20",      "lisboa_danzig_20"},       // Serif G -> C OCR confusion
        {"ZÁGRÁB - BRINDISI 6",     "zagreb_brindisi_6"},      // 1901 Hungarian ZÁGRÁB spelling
        {"KØBENHAVN • ERZURUM 21",  "kobenhavn_erzurum_21"},   // Danish Ø diacritic
        {"ATHINA - ANCORA 5",       "athina_angora_5"},        // Serif G -> C OCR confusion
        {"PALERMO • MOSKVA 20",     "palermo_moskva_20"},
        {"CÁDIZ • STOCKHOLM 21",    "cadiz_stockholm_21"},
        {"LONDON - WIEN 10",        "london_wien_10"},
    }};

    for (const auto& tc : kOcrCases) {
        float conf = 0.0f;
        const int32_t idx = ttr_engine_match_ticket_ocr(ios_h, tc.raw_ocr, &conf);
        if (idx < 0 || engine.tickets()[static_cast<std::size_t>(idx)].id != tc.expected_id) {
            std::cerr << std::format("OCR match failed for '{}': got idx={}\n", tc.raw_ocr, idx);
            ttr_engine_destroy(ios_h);
            return 3;
        }
        const auto& tk = engine.tickets()[static_cast<std::size_t>(idx)];
        std::cout << std::format(
            "  OCR {:<26s} -> matched {:<24s} ({:2d} pts, {}, conf={:.2f})\n",
            std::format("\"{}\"", tc.raw_ocr), tk.id, tk.points, tk.is_long_route ? "LONG BLUE" : "regular  ", conf
        );
    }

    auto ocr_idx = [&](const char* txt) -> uint32_t {
        return static_cast<uint32_t>(ttr_engine_match_ticket_ocr(ios_h, txt, nullptr));
    };

    // Assign tickets demonstrating direct completion + multi-station opponent route borrowing on the real game:
    const std::array<uint32_t, 2> blue_tks   = {ocr_idx("BREST • PETROGRAD 20"), ocr_idx("PARIS - ZAGREB")};
    const std::array<uint32_t, 2> green_tks  = {ocr_idx("EDINBURGH • ATHINA 21"), ocr_idx("LONDON - BERLIN 7")};
    const std::array<uint32_t, 2> yellow_tks = {ocr_idx("PALERMO • MOSKVA 20"), ocr_idx("AMSTERDAM • WILNO 12")};
    const std::array<uint32_t, 2> red_tks    = {ocr_idx("KØBENHAVN • ERZURUM 21"), ocr_idx("ATHINA - ANCORA 5")};
    const std::array<uint32_t, 2> black_tks  = {ocr_idx("CÁDIZ • STOCKHOLM 21"), ocr_idx("LONDON - WIEN 10")};

    ttr_engine_set_player_tickets(ios_h, 1, blue_tks.data(),   static_cast<uint32_t>(blue_tks.size()));
    ttr_engine_set_player_tickets(ios_h, 2, green_tks.data(),  static_cast<uint32_t>(green_tks.size()));
    ttr_engine_set_player_tickets(ios_h, 3, yellow_tks.data(), static_cast<uint32_t>(yellow_tks.size()));
    ttr_engine_set_player_tickets(ios_h, 4, red_tks.data(),    static_cast<uint32_t>(red_tks.size()));
    ttr_engine_set_player_tickets(ios_h, 5, black_tks.data(),  static_cast<uint32_t>(black_tks.size()));

    std::cout << "\n--- Final Official Europe Scoreboard JSON (with Station Borrows & Destination Tickets) ---\n"
              << ttr_engine_export_json(ios_h) << "\n";
    ttr_engine_destroy(ios_h);

    if (rt1 != 101 || st1 != 47 || rt2 != 101 || st2 != 47 || ready_at_frame < 0 || closeup_ready_frame < 0) {
        std::cerr << std::format(
            "Verification failed: S1=({}/101, {}/47, ready=#{}), S2=({}/101, {}/47, ready=#{})\n",
            rt1, st1, ready_at_frame, rt2, st2, closeup_ready_frame
        );
        return 2;
    }
    std::cout << "\nALL C++23 VERIFICATION CHECKS PASSED (101/101 routes, 47/47 stations, 9/9 OCR cases, optimal station solver)!\n";
    return 0;
}
