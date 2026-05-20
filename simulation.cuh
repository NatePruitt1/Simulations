#ifndef SIMULATION_CUH
#define SIMULATION_CUH

#include "body.cuh"

void perform_step(body* bodies, long bodyCount, double dt);

#endif // SIMULATION_CUH