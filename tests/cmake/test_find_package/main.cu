#include "flamegpu/flamegpu.h"

// Minimal flamegpu model including some device code.

FLAMEGPU_AGENT_FUNCTION(noop_fn, flamegpu::MessageNone, flamegpu::MessageNone) {
    return flamegpu::ALIVE;
}

int main(int argc, const char** argv) {
    flamegpu::ModelDescription model("CMake find_package test");
    flamegpu::AgentDescription agent = model.newAgent("agent");
    agent.newVariable<float>("x", 0.0f);
    agent.newFunction("noop", noop_fn);

    flamegpu::CUDASimulation sim(model);
    sim.SimulationConfig().steps = 1;
    sim.simulate();
    return 0;
}
