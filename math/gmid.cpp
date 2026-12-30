#include "math/gmid.h"

#include <algorithm>
#include <cmath>

namespace acutesim {

void GmidTable::setGeometry(double widthM, double lengthM) {
    if (widthM > 0.0) refW_ = widthM;
    if (lengthM > 0.0) refL_ = lengthM;
    for (auto& p : pts_) p.jd = p.id / refW_;
}

void GmidTable::addSample(double vgs, double id, double gm, double gds, double cgg) {
    if (!(id > 0.0) || !(gm > 0.0) || !(refW_ > 0.0)) return;
    GmidPoint p;
    p.vgs = vgs;
    p.id = id;
    p.gm = gm;
    p.gds = gds;
    p.cgg = cgg;
    p.gmid = gm / id;
    p.jd = id / refW_;
    p.av0 = gds > 0.0 ? gm / gds : 0.0;
    p.ft = cgg > 0.0 ? gm / (2.0 * M_PI * cgg) : 0.0;
    p.vstar = 2.0 * id / gm;
    pts_.push_back(p);
}

void GmidTable::finalize() {
    std::sort(pts_.begin(), pts_.end(), [](const GmidPoint& a, const GmidPoint& b) {
        return a.gmid > b.gmid;
    });
}

GmidSizeResult GmidTable::sizeForTarget(double targetGmid, double targetIdA) const {
    GmidSizeResult out;
    if (pts_.size() < 2) {
        out.error = "gmid: table needs at least 2 valid samples";
        return out;
    }
    if (!(targetGmid > 0.0) || !(targetIdA > 0.0)) {
        out.error = "gmid: target gm/Id and Id must be > 0";
        return out;
    }
    // pts_ is sorted by descending gmid (pts_.front().gmid >= pts_.back().gmid).
    if (targetGmid > pts_.front().gmid || targetGmid < pts_.back().gmid) {
        out.error = "gmid: target gm/Id is outside table range";
        return out;
    }
    size_t hi = 1;
    while (hi + 1 < pts_.size() && pts_[hi].gmid > targetGmid) ++hi;
    const GmidPoint& a = pts_[hi - 1];
    const GmidPoint& b = pts_[hi];
    const double span = a.gmid - b.gmid;
    const double t = span > 0.0 ? (a.gmid - targetGmid) / span : 0.0;
    // Log-linear interpolation for current density (exponential in subthreshold/moderate inversion).
    const double logJd = std::log(a.jd) + t * (std::log(b.jd) - std::log(a.jd));
    const double jd = std::exp(logJd);
    if (!(jd > 0.0) || !std::isfinite(jd)) {
        out.error = "gmid: non-finite interpolated current density";
        return out;
    }
    out.valid = true;
    out.lengthM = refL_;
    out.widthM = targetIdA / jd;
    out.gmid = targetGmid;
    out.vgs = a.vgs + t * (b.vgs - a.vgs);
    out.av0 = a.av0 + t * (b.av0 - a.av0);
    out.ftHz = a.ft + t * (b.ft - a.ft);
    out.vstar = 2.0 / targetGmid;
    return out;
}

GmidSizeResult GmidTable::sizeForGm(double targetGmid, double targetGmS) const {
    if (!(targetGmid > 0.0) || !(targetGmS > 0.0)) {
        GmidSizeResult out;
        out.error = "gmid: target gm/Id and gm must be > 0";
        return out;
    }
    return sizeForTarget(targetGmid, targetGmS / targetGmid);
}

}  // namespace acutesim
