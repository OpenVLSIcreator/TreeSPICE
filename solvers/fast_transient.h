// A fast transient for circuits of transistors, resistors and capacitors (.options fast): nonlinear block relaxation on the
// GPU or on every CPU core, where the general path factors one matrix of the whole circuit (fast_transient.cpp).
#pragma once
#include "fast_kernel.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace fast {

// A circuit as the kernel reads it. Nodes [0, nodes) are unknown, those after them driven (the first is ground).
struct Plan {
    std::vector<Kind> kinds;
    std::vector<Element> elements;
    std::vector<Table> tables;
    std::vector<F4> cells;
    std::vector<float> values;
    std::vector<unsigned> pins, fanAt, slotOf;  // the slots that load node g are fanAt[g] ... fanAt[g + 1] - 1; slotOf: each pin's
    std::vector<unsigned> kindOf;  // by block
    std::vector<unsigned> watch;   // the nodes read at every point
    unsigned nodes = 0, driven = 0;
    size_t transistors = 0;
};

constexpr std::pair<int, int> kSizes[] = {{1, 4}, {2, 8}, {4, 16}, {8, 16}, {16, 32}, {32, 32}};  // (own nodes, pins) a block is compiled for
inline int sizeOf(const Kind& k) {
    for (int i = 0; i < 6; ++i) if ((int)k.n <= kSizes[i].first && (int)k.p <= kSizes[i].second) return i;
    return -1;
}

// Where the sweeps run. It holds the voltages, the last three points, the charges and the slots.
class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string name() const = 0;
    virtual void begin(const std::vector<float>& v, const Step& s) = 0;  // every node's voltage, as the last point and those before it, and its charges
    // A step's sweeps: from the guess (driven nodes at their new values) when `driven` is given, else on from where they were.
    // The blocks still awake after the last one (0: solved), and the step's error.
    struct Result { unsigned awake; float error; };
    virtual Result sweep(const Step& s, const float* driven, int sweeps) = 0;
    virtual void accept(const Step& s) = 0;  // the sweeps' end is the last point now
    virtual const float* last() = 0;         // the last point, every node
    double solved = 0;                       // elements evaluated so far (on a GPU that shares its memory: blocks; on another: 0)
    // Between two steps another backend can go on with its memory: what is where in it and the last sweep's number, and back
    virtual bool lend(Mem&, unsigned& /*sweep*/) { return false; }
    virtual void take(const Mem&, unsigned /*sweep*/) {}
};
std::unique_ptr<Backend> cpuBackend(const Plan& plan);
std::unique_ptr<Backend> eitherBackend(const Plan& plan, std::unique_ptr<Backend> gpu);  // that GPU for busy steps and the CPU for quiet ones, where they share memory; else the GPU
std::unique_ptr<Backend> gpuBackend(const Plan& plan, std::string& why);  // null, and why, without a GPU it can use (fast_metal.mm, fast_webgpu.cpp)

}  // namespace fast
