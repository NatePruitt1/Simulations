#ifndef BODY_CUH
#define BODY_CUH

#include <stdio.h>

struct Body_s {
  double mass;
  double3 position;
  double3 velocity;
};

typedef struct Body_s body;

__global__ void body_translate(body* bodies, double dt);
void save_bodies(FILE* file, body* bodies, int bodyCount);

#endif // BODY_CUH