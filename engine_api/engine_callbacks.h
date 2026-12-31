#pragma once
#include <atomic>
#include <functional>
#include <string>

namespace acutesim {

enum class LogLevel { DEBUG, INFO, WARN, ERROR };

struct EngineCallbacks {
    std::function<void(float)>                  progress        = [](float){};
    std::function<bool()>                       cancelRequested = []{ return false; };
    std::function<void(LogLevel, std::string)>  log             = [](LogLevel, std::string){};

    // Fine-grained simulation hooks
    std::function<void(int, double)>            onConvergenceStep = [](int, double){};
    std::function<void(double, double)>         onTimeStep        = [](double, double){};
    std::function<void(int, int)>               onProgress        = [](int, int){};
};

// Set, every analysis running in this process ends with an error at its next linear solve, and none starts until it is cleared: for a program that
// has the engine inside it and no process to stop. A session's own cancel() ends that one.
inline std::atomic<bool>& stopAll() {
    static std::atomic<bool> flag{false};
    return flag;
}

} // namespace acutesim
