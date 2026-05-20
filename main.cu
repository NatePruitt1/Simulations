#include "body.cuh"
#include "gravity.cuh"
#include "simulation.cuh"
#include <stdio.h>
#include <stdlib.h>

double randomDouble(double min, double max) {
    // Calculate the scaling factor
    double scale = (double)rand() / (double)RAND_MAX; /* [0, 1.0] */
    // Scale and shift the value to the desired range [min, max)
    return min + scale * (max - min); 
}

int main(int argc, char** argv) {
  FILE* simFile = fopen(argv[1], "wb");

  if(simFile == NULL) {
    perror("Failed to open file for writing.\n");
    return -1;
  }

  long bodyCount = atol(argv[2]);
  long totalSeconds = atol(argv[3]);
  double delta = atof(argv[4]);
  double objSize = atof(argv[5]);
  long steps_per_save = atol(argv[6]);

  fwrite(&bodyCount, sizeof(long), 1, simFile);
  fwrite(&totalSeconds, sizeof(long), 1, simFile);
  fwrite(&delta, sizeof(double), 1, simFile);

  body* bodies = (body*)calloc(bodyCount, sizeof(body));
  body* dev_bodies;
  cudaError_t err = cudaMalloc(&dev_bodies, bodyCount * sizeof(body));
  
  if(err != cudaSuccess) {
    perror("Failed to allocate initial bodies.\n");
    return -1;
  }

  printf("Size (in mb) of bodies: %ld\n", sizeof(body) * bodyCount / 1000000);

  for(long i = 1; i < bodyCount; i += 1) {
    double phi = randomDouble(0, 2.0 * 3.1415);
    double theta = randomDouble(0, 2.0 * 3.1415);
    double r = randomDouble(0, objSize);
    bodies[i].position.x = r * sin(phi) * cos(theta);
    bodies[i].position.y = r * sin(phi) * sin(theta);
    bodies[i].position.z = r * cos(phi);
    bodies[i].mass = randomDouble(1e12, 1e15);
  }
  
  printf("Bodies created.\n");

  save_bodies(simFile, bodies, bodyCount);
  
  printf("Bodies saved.\n");

  err = cudaMemcpy(dev_bodies, bodies, bodyCount * sizeof(body), cudaMemcpyHostToDevice);
  if(err != cudaSuccess) {
    perror("Failed to copy initial bodies.\n");
    return -1;
  }
  
  for(long i = 0; i < totalSeconds; i += 1) {

    perform_step(dev_bodies, bodyCount, delta);

    if(i % steps_per_save == 0) {
      cudaDeviceSynchronize();

      printf("Copy memory\n");
      err = cudaMemcpy(bodies, dev_bodies, bodyCount * sizeof(body), cudaMemcpyDeviceToHost);
    
      if(err != cudaSuccess) {
        perror("Failed to copy resulting bodies.\n");
        return -1;
      } 
    
      printf("Save memory\n");
      save_bodies(simFile, bodies, bodyCount);
    }
  }
  return 0;
}

