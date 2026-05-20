#ifndef GRAVITY_CUH
#define GRAVITY_CUH

#include "body.cuh"

__global__ void body_perform_gravity(
    body* bodies, long bodyCount, double dt);

#endif // GRAVITY_CUH