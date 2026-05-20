#include "gravity.cuh"
#include "body.cuh"

static const double EP = 10.0;
static const double G = 6.67430e-11;

// Calculate the acceleration for each body using newtonian gravity.
// This uses the a gpu kernel to calculate the acceleration for each body in parallel
// on a separate thread.
__global__ void body_perform_gravity(body* bodies, long bodyCount, double dt) {
  int idx = (blockDim.x * blockIdx.x) + threadIdx.x;
  double3 acc = make_double3(0.0, 0.0, 0.0);

  for(int i = 0; i < bodyCount; i += 1) {
    // Skip self, the softening factor means that the reciprocal
    // force will not be a large number (possibly)
    if(i == idx) continue;

    body other = bodies[i];
    
    // Calculate the distance between the bodies.
    double3 r;
    r.x = other.position.x - bodies[idx].position.x;
    r.y = other.position.y - bodies[idx].position.y;
    r.z = other.position.z - bodies[idx].position.z;
    
    // Calculate the distance plus the softening factor to the power
    // of 3/2.
    double bot = (r.x * r.x + r.y * r.y + r.z * r.z) + EP * EP;
    bot = bot * bot * bot;
    double invDist = 1.0/sqrt(bot);

    // Apply the mass to the calculation.
    double massDist = other.mass * invDist;
    acc.x += r.x * massDist;
    acc.y += r.y * massDist;
    acc.z += r.z * massDist;
  }

  // Apply the gravitational constant to the acceleration.
  acc.x *= G;
  acc.y *= G;
  acc.z *= G;

  // Update the velocity of the body using the acceleration and the time step.
  bodies[idx].velocity.x += acc.x * dt;
  bodies[idx].velocity.y += acc.y * dt;
  bodies[idx].velocity.z += acc.z * dt;
}