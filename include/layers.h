#ifndef LAYERS_H
#define LAYERS_H

#include "tensor.h"

typedef struct {
  Tensor *weight, *bias, *dw, *db;
  float *x;                 // сохранённый вход для backward
  int in_features, out_features;
} Linear;

typedef struct {
  Tensor *weight, *bias, *dw, *db;
  float *x;                 // сохранённый вход для backward
  int in_ch, out_ch, filter_size, stride, padding;
  int in_h, in_w;
} Conv2D;

typedef struct {            // average pooling (как в оригинальном LeNet-5)
  int size, stride;
  int ch, in_h, in_w;
} Pool2D;

Linear *linear_new(int in, int out);
void linear_free(Linear *l);
void linear_forward(Linear *l, const Tensor *x, Tensor *y);
void linear_backward(Linear *l, const Tensor *dy, Tensor *dx);   // dx может быть NULL
void linear_step(Linear *l, float alpha, int batch);

Conv2D *conv2d_new(int in_ch, int out_ch, int filter_size, int stride, int padding,
                   int in_h, int in_w);
void conv2d_free(Conv2D *l);
void conv2d_forward(Conv2D *l, const Tensor *in, Tensor *out);
void conv2d_backward(Conv2D *l, const Tensor *dout, Tensor *dx); // dx может быть NULL
void conv2d_step(Conv2D *l, float alpha, int batch);

Pool2D *pool_new(int size, int stride, int ch, int in_h, int in_w);
void pool_free(Pool2D *p);
void pool_forward(Pool2D *p, const Tensor *in, Tensor *out);
void pool_backward(Pool2D *p, const Tensor *dout, Tensor *dx);   // dx может быть NULL

void ReLU(Tensor *t);
void Sigmoid(Tensor *t);
void Tanh(Tensor *t);
void LeakyReLU(Tensor *t, float alpha);
void GELU(Tensor *t);
void Softmax(Tensor *t);

#endif
