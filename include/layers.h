#ifndef LAYERS_H
#define LAYERS_H

#include "tensor.h"

typedef struct {
  Tensor *weight;
  Tensor *bias;
  Tensor *dw;
  Tensor *db;
  float *x;
  int in_features;
  int out_features;
} Linear;

typedef struct {
  Tensor *weight;
  Tensor *bias;
  Tensor *dw;
  Tensor *db;
  float *x;
  int in_ch, out_ch, filter_size, stride, padding;
} Conv2D;


Linear *linear_new(int in, int out);
void linear_free(Linear *layer);
void linear_forward(Linear *self, const Tensor *x, Tensor *y);
void linear_grad(Linear *self, const Tensor *dy, Tensor *dx);


Conv2D *conv2d_new(int in_ch, int out_ch, int filter_size,
                   int stride, int padding, int in_h, int in_w);
void conv2d_free(Conv2D *l);
void conv2d_forward(Conv2D *l, Tensor *in_tens, Tensor *out_tens);
void conv2d_backward();

void ReLU(Tensor *tensor);
void Sigmoid(Tensor *tensor);
void Tanh(Tensor *tensor);
void LeakyReLU(Tensor *tensor);
void GELU(Tensor *tensor);
void Softmax(Tensor *tensor);

#endif
