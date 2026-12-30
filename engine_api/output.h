// Output selection and formatting for a finished analysis: the netlist's .print/.save/.probe
// expressions (v(a), v(a,b)*2, i(v1), vdb(out), db(), mag(), ph(), real(), imag()), the ngspice
// .print text table, ngspice raw files (ascii and binary) that ngspice, gwave, Xschem and
// KLayout read, RFC 4180 CSV tables, IEEE 1364 VCD waveforms (GTKWave, Surfer, NovyWave),
// and structured convergence-ladder diagnostics.
#pragma once
#include "simulation_dto.h"

#include <complex>
#include <iosfwd>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#ifndef ENGINE_API
  #define ENGINE_API
#endif

namespace acutesim {

struct OutputTable {
    std::string plotName;   // "Transient Analysis", "AC Analysis", "DC transfer characteristic", "Operating Point"
    std::string scaleName;  // "time", "frequency", "v-sweep", "i-sweep"; "" for .op
    bool complexData = false;
    std::vector<double> scale;
    struct Column { std::string name, type; std::vector<std::complex<double>> values; bool isComplex = false; };  // isComplex: the .print shows re,im
    std::vector<Column> columns;
    std::vector<std::string> options;  // "Option:" lines of the plot's header, "name = value"
};

struct VcdOptions {
    double threshold = std::numeric_limits<double>::quiet_NaN();  // finite: also emit 1-bit wire signals (>= threshold -> 1)
    bool includeAnalog = true;   // emit $var real 64 for each column
    bool includeDigital = true;  // emit $var wire 1 for digitalNodes/digitalEvents
    std::optional<std::string> date;  // std::nullopt: local time via localtime_r; "" or text: emitted verbatim
    std::string version = "treespice";
    std::string scope = "treespice";
};

struct VcdDigitalEvent {
    double time = 0.0;
    int node = 0;
    std::string value;  // ngspice 12-state (0s/1r/Uz/...) or 0/1/x/z
};

// "tran", "ac", "dc" or "op".
ENGINE_API std::string analysisName(const compute::orchestration::SimulationResponseDTO& r);

// Evaluate `specs` over the response; an empty list (or "all") selects every node voltage and branch current.
// Throws std::runtime_error on an unknown node or source, or on a device current (not supported yet).
ENGINE_API OutputTable selectOutputs(const compute::orchestration::SimulationResponseDTO& r,
                                     const std::vector<std::string>& specs);

// A nested .dc / .temp run as one response per value of the outer sweeps (for the .print tables); any other
// response comes back whole.
ENGINE_API std::vector<compute::orchestration::SimulationResponseDTO> splitByOuter(
    const compute::orchestration::SimulationResponseDTO& r);

// The specs of the response's netlist cards of `kind` ('p' print, 's' save/probe) that apply to its analysis.
ENGINE_API std::vector<std::string> requestedSpecs(const compute::orchestration::SimulationResponseDTO& r, char kind);

// ngspice's .print layout (Index, scale, columns; a complex value prints as "re,<tab>im").
ENGINE_API void writeTable(std::ostream& os, const OutputTable& t, const std::string& title);

// RFC 4180 CSV table (header row, then one row per point; complex columns split into <name>_re,<name>_im).
ENGINE_API void writeCsv(std::ostream& os, const OutputTable& t);

// IEEE 1364 Value Change Dump (VCD) for GTKWave, Surfer and NovyWave.
// Throws std::runtime_error if t.complexData is true.
ENGINE_API void writeVcd(std::ostream& os, const OutputTable& t,
                         const std::vector<std::string>& digitalNodes = {},
                         const std::vector<VcdDigitalEvent>& digitalEvents = {},
                         const VcdOptions& opts = {});

// Structured convergence-ladder diagnostics from SimulationResponseDTO (convergence telemetry + solverProvenance).
ENGINE_API std::string formatDiagnostics(const compute::orchestration::SimulationResponseDTO& r,
                                         const std::string& analysis = "");

// One plot of an ngspice raw file; call again to append another plot to the same stream.
// `date`: std::nullopt formats current local time via localtime_r; any engaged value is written verbatim.
ENGINE_API void writeRaw(std::ostream& os, const OutputTable& t, const std::string& title, bool ascii,
                         const std::optional<std::string>& date = std::nullopt);
// writeRaw in parts, for rows that stream: the header of t's columns (their names and types; values unused) for
// `points` rows, then each row k (the scale value first when t has one)
ENGINE_API void writeRawHeader(std::ostream& os, const OutputTable& t, size_t points, const std::string& title, bool ascii,
                               const std::optional<std::string>& date = std::nullopt);
// .options savedevices: a plot per table, "Device Operating Points: <kind>" (a model's own values: "Device Operating Points: <module>
// (own)"), a point per device; the first column, device, is its number, and the header's "Option: device<number> = <name>" its name
// (header lines ngspice reads and keeps). A value the model does not give is NaN.
ENGINE_API void writeDeviceTables(std::ostream& os, const compute::orchestration::SimulationResponseDTO& r, const std::string& title, bool ascii,
                                  const std::optional<std::string>& date = std::nullopt);
// The same to read: a line per device
ENGINE_API void printDeviceTables(std::ostream& os, const compute::orchestration::SimulationResponseDTO& r);
ENGINE_API void writeRawRow(std::ostream& os, size_t k, const std::vector<std::complex<double>>& row, bool complexData, bool ascii);

}  // namespace acutesim
