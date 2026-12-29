#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TtrEngineHandle TtrEngineHandle;

typedef struct TtrScanStatusC {
    uint8_t decision;            // 0=AcceptedKeyframe, 1=RejectedBlur, 2=RejectedLowAngle, 3=OffBoard, 4=SkippedRedundant
    uint8_t ready_to_score;      // 1 when enough multi-view data has been collected!
    float sharpness_score;
    float elevation_deg;
    float azimuth_deg;
    float process_ms;
    uint32_t frames_seen;
    uint32_t keyframes_fused;
    float slot_coverage_pct;
    uint32_t occluded_cities_total;
    uint32_t occluded_cities_locked;
    float route_stability_pct;
    char guidance[160];
} TtrScanStatusC;

// Initialize engine from bundled `europe_board.ttrb` path inside iOS app bundle.
TtrEngineHandle* ttr_engine_create(const char* ttrb_path);
void ttr_engine_destroy(TtrEngineHandle* handle);
void ttr_engine_reset(TtrEngineHandle* handle);

// Zero-copy iOS ARKit callback entry point (kCVPixelFormatType_32BGRA from ARFrame.capturedImage).
// K_row_major9, R_row_major9, t_cm3 represent camera intrinsics and board-to-camera pose in cm.
TtrScanStatusC ttr_engine_ingest_bgra_frame(
    TtrEngineHandle* handle,
    const uint8_t* bgra_base_addr,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    const float* K_row_major9,
    const float* R_row_major9,
    const float* t_cm3
);

// Return static catalog of all 46 official Europe Destination Tickets as UTF-8 JSON (valid until next catalog call).
const char* ttr_engine_ticket_catalog_json(TtrEngineHandle* handle);

// Fuzzy-match raw Apple Vision OCR text (e.g. "SOFIA • SMYRNA 5", "LISBOA · DANZIC 20", "ZÁGRÁB - BRINDISI 6")
// against the 46 official Europe Destination Tickets. Returns ticket index [0..45], or -1 if no confident match.
int32_t ttr_engine_match_ticket_ocr(
    TtrEngineHandle* handle,
    const char* raw_ocr_text,
    float* out_confidence
);

// Assign held Destination Ticket indices [0..45] for player_color (1=Blue, 2=Green, 3=Yellow, 4=Red, 5=Black).
// Automatically computes optimal Europe Station route borrowing on next ttr_engine_export_json() call.
void ttr_engine_set_player_tickets(
    TtrEngineHandle* handle,
    uint8_t player_color,
    const uint32_t* ticket_indices,
    uint32_t count
);

void ttr_engine_clear_tickets(TtrEngineHandle* handle);

// Export current reconstructed digital board, optimal station borrows, & final score state as UTF-8 JSON.
const char* ttr_engine_export_json(TtrEngineHandle* handle);

#ifdef __cplusplus
}
#endif
