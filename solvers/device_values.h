#pragma once
// The operating values of devices at a simulator's last solution: what ngspice answers to @device[name] (its names and signs for the
// models it has built in, a compiled model's own operating-point variables by their names), and one set of terminal values, the same
// for every transistor whatever its model (docs/device-values.md), for .options savedevices.
#include "../physics/circuitsim.h"

#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace acutesim { namespace devices {

using Values = std::vector<std::pair<std::string_view, double>>;  // names live as long as the process

struct Device {
    std::string name;   // ngspice's, lower case: m1, or m.x1.m1 inside a subcircuit
    std::string model;  // mos1, bjt, diode, r ... or the compiled model's module
    std::string kind;   // whose terminal values common gives: mos, jfet, bjt, diode, or "" (none)
    std::function<void(Values &)> own;     // the model's values, at the solution the simulator holds when it is called
    std::function<void(Values &)> common;  // the kind's, always the same names; NaN: this model does not say (empty: no kind)
};

// Calls f with every device whose name `want` takes. A device's functions hold until the netlist or the simulator goes.
void forEach(const CircuitSim &sim, const TensorNetlist &nl, const std::function<bool(const std::string &)> &want, const std::function<void(Device &&)> &f);

// The value called name: the model's own, else the common one; false: neither has it. has: every name there is, when it fails.
bool find(const Device &d, const std::string &name, double &value, std::string *has = nullptr);

}}  // namespace acutesim::devices
