#pragma once
// Gm/ID-based analog circuit sizing LUT and inverse lookup (MOS-AK Silicon Valley Dec 2024).
// Stores dimensionless efficiency (gm/Id), current density (Id/W), intrinsic gain (gm/gds),
// transit frequency (fT), and overdrive proxy (V* = 2*Id/gm) across Vgs sweep points.

#include <string>
#include <vector>

namespace acutesim {

struct GmidPoint {
    double vgs = 0.0;
    double id = 0.0;      // A
    double gm = 0.0;      // S
    double gds = 0.0;     // S
    double cgg = 0.0;     // F
    double gmid = 0.0;    // gm / Id [1/V]
    double jd = 0.0;      // Id / W [A/m]
    double av0 = 0.0;     // gm / gds [V/V]
    double ft = 0.0;      // gm / (2*pi*cgg) [Hz]
    double vstar = 0.0;   // 2 * Id / gm [V]
};

struct GmidSizeResult {
    bool valid = false;
    double widthM = 0.0;
    double lengthM = 0.0;
    double vgs = 0.0;
    double gmid = 0.0;
    double av0 = 0.0;
    double ftHz = 0.0;
    double vstar = 0.0;
    std::string error;
};

class GmidTable {
public:
    void clear() { pts_.clear(); }
    void setGeometry(double widthM, double lengthM) { refW_ = widthM; refL_ = lengthM; }
    void addSample(double vgs, double id, double gm, double gds, double cgg);
    void finalize();  // sorts by decreasing gm/Id (weak -> strong inversion)

    const std::vector<GmidPoint>& points() const { return pts_; }

    // Given target gm/Id [1/V] and desired drain current targetId [A], linearly interpolates
    // Id/W, Vgs, gm/gds, fT, and returns required width W = targetId / (Id/W).
    GmidSizeResult sizeForTarget(double targetGmid, double targetIdA) const;

    // Sizes for a target transconductance targetGm [S] at targetGmid [1/V] (Id = targetGm / targetGmid).
    GmidSizeResult sizeForGm(double targetGmid, double targetGmS) const;

private:
    double refW_ = 1e-6;
    double refL_ = 1e-6;
    std::vector<GmidPoint> pts_;
};

}  // namespace acutesim
