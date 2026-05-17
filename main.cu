#include <ctime>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <driver_types.h>
#include <vector_functions.h>
#include <vector_types.h>

// EP is a softening factor to prevent infinite forces when two bodies are very close.
#define EP 10.0

struct Body_s {
  double3 position;
  double3 velocity;
  double mass;
};

typedef struct Body_s body;

__global__ void check_body_collision(body* bodies, long bodyCount) {
  int idx = (blockDim.x * blockIdx.x) + threadIdx.x;
  for(int i = 0; i < bodyCount; i += 1) {
    if(i == idx) continue;
    body other = bodies[i];
    double3 r;
    r.x = other.position.x - bodies[idx].position.x;
    r.y = other.position.y - bodies[idx].position.y;
    r.z = other.position.z - bodies[idx].position.z;

    double distSq = r.x * r.x + r.y * r.y + r.z * r.z;
    if(distSq < EP * EP) {
      // Collision detected, handle it here (e.g., merge bodies, bounce, etc.)
      // This is a placeholder for collision handling logic.
    }
  }
}

__global__ void calculate_body_acceleration(body* bodies, long bodyCount, double G, double dt) {
  int idx = (blockDim.x * blockIdx.x) + threadIdx.x;
  double3 acc = make_double3(0.0, 0.0, 0.0);

  for(int i = 0; i < bodyCount; i += 1) {
    if(i == idx) continue;
    body other = bodies[i];
    double3 r;
    r.x = other.position.x - bodies[idx].position.x;
    r.y = other.position.y - bodies[idx].position.y;
    r.z = other.position.z - bodies[idx].position.z;

    double bot = (r.x * r.x + r.y * r.y + r.z * r.z) + EP * EP;
    bot = bot * bot * bot;
    double invDist = 1.0/sqrt(bot);

    double massDist = other.mass * invDist;
    acc.x += r.x * massDist;
    acc.y += r.y * massDist;
    acc.z += r.z * massDist;
  }

  acc.x *= G;
  acc.y *= G;
  acc.z *= G;

  bodies[idx].velocity.x += acc.x * dt;
  bodies[idx].velocity.y += acc.y * dt;
  bodies[idx].velocity.z += acc.z * dt;
}

__global__ void translate_body(body* bodies, double dt) {
  int idx = (blockDim.x * blockIdx.x) + threadIdx.x;
  
  bodies[idx].position.x += bodies[idx].velocity.x * dt;
  bodies[idx].position.y += bodies[idx].velocity.y * dt;
  bodies[idx].position.z += bodies[idx].velocity.z * dt;
}

void calc_steps(body* bodies, int bodyCount, double G, double dt, long steps) {
  for(long i = 0; i < steps; i += 1) {
    calculate_body_acceleration<<<(bodyCount + 511)/512, 512>>>(bodies, bodyCount, G, dt);
    translate_body<<<(bodyCount + 511)/512, 512>>>(bodies, dt);
  }
}

double randomDouble(double min, double max) {
    // Calculate the scaling factor
    double scale = (double)rand() / (double)RAND_MAX; /* [0, 1.0] */
    // Scale and shift the value to the desired range [min, max)
    return min + scale * (max - min); 
}

void save_bodies(FILE* file, body* bodies, int bodyCount) {
  for(int i = 0; i < bodyCount; i += 1) {
    fwrite(&(bodies[i].position.x), sizeof(double), 1, file);
    fwrite(&(bodies[i].position.y), sizeof(double), 1, file);
    fwrite(&(bodies[i].position.z), sizeof(double), 1, file);
  }
}

int main(int argc, char** argv) {
  FILE* simFile = fopen(argv[1], "wb");

  long bodyCount = 512 * 20;
  double delta = 0.1; // 1 tenth of a second
  long stepSize = 10l * 60l;
  long totalSeconds = 60 * 12;

  printf("size of stepsize: %ld, steps: %ld\n", sizeof(stepSize), stepSize);
  
  fwrite(&bodyCount, sizeof(long), 1, simFile);
  fwrite(&totalSeconds, sizeof(long), 1, simFile);

  double massMin = 1000.0;
  double massMax = 100000.0;
  double objSize = 100.0;
  double objDist = 1000.0;

  body* bodies = (body*)calloc(bodyCount, sizeof(body));
  body* dev_bodies;
  cudaError_t err = cudaMalloc(&dev_bodies, bodyCount * sizeof(body));
  
  if(err != cudaSuccess) {
    perror("Failed to allocate initial bodies.\n");
    return -1;
  }

  printf("Size (in mb) of bodies: %ld\n", sizeof(body) * bodyCount / 1000000);

  bodies[0].mass = 1000000000000000.0;
  long i = 1;
  for(i = 1; i < bodyCount/2; i += 1) {
    double phi = randomDouble(0, 2.0 * 3.1415);
    double theta = randomDouble(0, 2.0 * 3.1415);
    double r = randomDouble(0, objSize);
    bodies[i].position.x = (objDist) + r * sin(phi) * cos(theta);
    bodies[i].position.y = (objDist) + r * sin(phi) * sin(theta);
    bodies[i].position.z = (objDist) + r * cos(phi);
    bodies[i].velocity.x = -5.0;
    bodies[i].mass = randomDouble(massMin, massMax);
  }
  for(;i < bodyCount; i += 1) {
    double phi = randomDouble(0, 2.0 * 3.1415);
    double theta = randomDouble(0, 2.0 * 3.1415);
    double r = randomDouble(0, objSize);
    bodies[i].position.x = (-objDist) - r * sin(phi) * cos(theta);
    bodies[i].position.y = (-objDist) - r * sin(phi) * sin(theta);
    bodies[i].position.z = (-objDist) - r * cos(phi);
    bodies[i].velocity.y = 5.0;
    bodies[i].mass = randomDouble(massMin, massMax);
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
    printf("Start %ld step.\n", i);  
    calc_steps(dev_bodies, bodyCount, 6.67430e-11, delta, stepSize);
    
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
  return 0;
}

