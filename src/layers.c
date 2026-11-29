#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "layers.h"
#include "tensor.h"


//
// Linear layer
//
Linear *linear_new(int in, int out) {
  Linear *l = calloc(1, sizeof(Linear));
  if (!l) return NULL;

  l->in_features = in;
  l->out_features = out;
  l->weight = tensor_new(2, (int[]){out, in});
  l->bias   = tensor_new(1, (int[]){out});
  l->dw     = tensor_new(2, (int[]){out, in});
  l->db     = tensor_new(1, (int[]){out});
  l->x      = malloc(in * sizeof(float));

  if (!l->weight || !l->bias || !l->dw || !l->db || !l->x) {
    linear_free(l);
    return NULL;
  }

  tensor_zero(l->dw);
  tensor_zero(l->db);
  return l;
}

void linear_free(Linear *l) {
  if (!l) return;
  if (l->weight) tensor_free(l->weight);
  if (l->bias)   tensor_free(l->bias);
  if (l->dw)     tensor_free(l->dw);
  if (l->db)     tensor_free(l->db);
  free(l->x);
  free(l);
}

void linear_forward(Linear *self, const Tensor *x, Tensor *y) {
  int in = self->in_features;
  int out = self->out_features;

  memcpy(self->x, x->data, in * sizeof(float));

  for (int i = 0; i < out; i++) {
    float s = self->bias->data[i];
    for (int j = 0; j < in; j++) {
      s += self->weight->data[i * in + j] * x->data[j];
    }
    y->data[i] = s;
  }
}

void linear_grad(Linear *self, const Tensor *dy, Tensor *dx) {
  int in = self->in_features;
  int out = self->out_features;

  for (int j = 0; j < in; j++)
    dx->data[j] = 0;

  for (int i = 0; i < out; i++) {
    float g = dy->data[i];
    self->db->data[i] += g;
    for (int j = 0; j < in; j++) {
      self->dw->data[i * in + j] += g * self->x[j];
      dx->data[j] += self->weight->data[i * in + j] * g;
    }
  }
}



//
// Conv2D Layer
//
Conv2D *conv2d_new(int in_ch, int out_ch, int filter_size,
                   int stride, int padding, int in_h, int in_w) {
  Conv2D *l = calloc(1, sizeof(Conv2D));
  if (!l) return NULL;

  l->in_ch       = in_ch;
  l->out_ch      = out_ch;
  l->filter_size = filter_size;
  l->stride      = stride;
  l->padding     = padding;

  l->weight = tensor_new(4, (int[]){out_ch, in_ch, filter_size, filter_size});
  l->bias   = tensor_new(1, (int[]){out_ch});
  l->dw     = tensor_new(4, (int[]){out_ch, in_ch, filter_size, filter_size});
  l->db     = tensor_new(1, (int[]){out_ch});
  l->x      = malloc(in_ch * in_h * in_w * sizeof(float));

  if (!l->weight || !l->bias || !l->dw || !l->db || !l->x) {
    conv2d_free(l);
    return NULL;
  }

  tensor_zero(l->dw);
  tensor_zero(l->db);
  return l;
}

void conv2d_free(Conv2D *l) {
  if (!l) return;
  if (l->weight) tensor_free(l->weight);
  if (l->bias)   tensor_free(l->bias);
  if (l->dw)     tensor_free(l->dw);
  if (l->db)     tensor_free(l->db);
  free(l->x);
  free(l);
}

void conv2d_forward(Conv2D *l, Tensor *in_tens, Tensor *out_tens) {
  int H = in_tens->shape[1];
  int W = in_tens->shape[2];
  int out_h = (H + 2 * l->padding - l->filter_size) / l->stride + 1;
  int out_w = (W + 2 * l->padding - l->filter_size) / l->stride + 1;

  l->in_h = H;
  l->in_w = W;
  memcpy(l->x, in_tens->data, sizeof(float) * l->in_ch * H * W);

  for (int out_ch = 0; out_ch < l->out_ch; out_ch++) {
    for (int out_y = 0; out_y < out_h; out_y++) {
      for (int out_x = 0; out_x < out_w; out_x++) {
        float sum = l->bias->data[out_ch];
        for (int in_ch = 0; in_ch < l->in_ch; in_ch++) {
          for (int ky = 0; ky < l->filter_size; ky++) {
            for (int kx = 0; kx < l->filter_size; kx++) {
              int in_y = out_y * l->stride + ky - l->padding;
              int in_x = out_x * l->stride + kx - l->padding;

              if (in_y < 0 || in_y >= H || in_x < 0 || in_x >= W) continue;

              float w = l->weight->data[((out_ch * l->in_ch + in_ch) * l->filter_size + ky) * l->filter_size + kx];
              float x = in_tens->data[(in_ch * H + in_y) * W + in_x];
              sum += w * x;
            }
          }
        }
        out_tens->data[(out_ch * out_h + out_y) * out_w + out_x] = sum;
      }
    }
  }
}

void conv2d_backward(Conv2D *l, Tensor *dout_tens, Tensor *dx_tens) {
  int H = l->in_h;
  int W = l->in_w;
  int out_h = dout_tens->shape[1];
  int out_w = dout_tens->shape[2];

  memset(dx_tens->data, 0, sizeof(float) * l->in_ch * H * W);

  for (int out_ch = 0; out_ch < l->out_ch; out_ch++) {
    for (int out_y = 0; out_y < out_h; out_y++) {
      for (int out_x = 0; out_x < out_w; out_x++) {
        float g = dout_tens->data[(out_ch * out_h + out_y) * out_w + out_x];

        l->db->data[out_ch] += g;

        for (int in_ch = 0; in_ch < l->in_ch; in_ch++) {
          for (int ky = 0; ky < l->filter_size; ky++) {
            for (int kx = 0; kx < l->filter_size; kx++) {
              int in_y = out_y * l->stride + ky - l->padding;
              int in_x = out_x * l->stride + kx - l->padding;

              if (in_y < 0 || in_y >= H || in_x < 0 || in_x >= W) continue;

              int wi = ((out_ch * l->in_ch + in_ch) * l->filter_size + ky) * l->filter_size + kx;
              int xi = (in_ch * H + in_y) * W + in_x;

              l->dw->data[wi]   += g * l->x[xi];
              dx_tens->data[xi] += g * l->weight->data[wi];
            }
          }
        }
      }
    }
  }
}



//
// Activation Layers
//
void ReLU(Tensor *tensor) {
  int size = tensor->size;

  for (int i = 0; i < size; i++) {
    tensor->data[i] = tensor->data[i] > 0 ? tensor->data[i] : 0;
  }
}

void Sigmoid(Tensor *tensor) {
  int size = tensor->size;

  for (int i = 0; i < size; i++) {
    tensor->data[i] = 1 / (1 + expf(-tensor->data[i]));
  }
}

void Tanh(Tensor *tensor) {
  int size = tensor->size;

  for (int i = 0; i < size; i++) {
    tensor->data[i] = tanhf(tensor->data[i]);
  }
}

void LeakyReLU(Tensor *tensor, float alpha) {
  int size = tensor->size;

  for (int i = 0; i < size; i++) {
    float x = tensor->data[i];
    tensor->data[i] = x > 0 ? x : alpha * x;
  }
}

void GELU(Tensor *tensor) {
  int size = tensor->size;

  for (int i = 0; i < size; i++) {
    float x = tensor->data[i];
    tensor->data[i] = 0.5f * x * (1.0f + erff(x * 0.70710678f));
  }
}

void Softmax(Tensor *tensor) {
  int size = tensor->size;

  float max = tensor->data[0];
  for (int i = 1; i < size; i++) {
    if (tensor->data[i] > max) max = tensor->data[i];
  }

  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    tensor->data[i] = expf(tensor->data[i] - max);
    sum += tensor->data[i];
  }

  for (int i = 0; i < size; i++) {
    tensor->data[i] /= sum;
  }
}
