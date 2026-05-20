#include "simulation.cuh"
#include "body.cuh"
#include "gravity.cuh"

void perform_step(body* bodies, long bodyCount, double dt) {
  // Calculate the acceleration for each body using newtonian gravity.
  // This uses the a gpu kernel to calculate the acceleration for each body in parallel
  // on a separate thread.
  int blockSize = 256;
  int numBlocks = (bodyCount + blockSize - 1) / blockSize;
  body_perform_gravity<<<numBlocks, blockSize>>>(bodies, bodyCount, dt);

  // Update the position of each body using the velocity and the time step.
  body_translate<<<numBlocks, blockSize>>>(bodies, dt);
}