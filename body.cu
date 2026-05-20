#include "body.cuh"
#include <stdio.h>

__global__ void body_translate(body* bodies, double dt) {
  int idx = (blockDim.x * blockIdx.x) + threadIdx.x;
  
  bodies[idx].position.x += bodies[idx].velocity.x * dt;
  bodies[idx].position.y += bodies[idx].velocity.y * dt;
  bodies[idx].position.z += bodies[idx].velocity.z * dt;
}

void save_bodies(FILE* file, body* bodies, int bodyCount) {
  for(int i = 0; i < bodyCount; i += 1) {
    fwrite(&(bodies[i].position.x), sizeof(double), 1, file);
    fwrite(&(bodies[i].position.y), sizeof(double), 1, file);
    fwrite(&(bodies[i].position.z), sizeof(double), 1, file);
  }
}