#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "layers.h"
#include "tensor.h"

//
// Linear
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
  tensor_free(l->weight);
  tensor_free(l->bias);
  tensor_free(l->dw);
  tensor_free(l->db);
  free(l->x);
  free(l);
}

void linear_forward(Linear *l, const Tensor *x, Tensor *y) {
  int in = l->in_features, out = l->out_features;
  memcpy(l->x, x->data, in * sizeof(float));

  for (int i = 0; i < out; i++) {
    float s = l->bias->data[i];
    const float *w = &l->weight->data[i * in];
    for (int j = 0; j < in; j++)
      s += w[j] * x->data[j];
    y->data[i] = s;
  }
}

void linear_backward(Linear *l, const Tensor *dy, Tensor *dx) {
  int in = l->in_features, out = l->out_features;

  if (dx)
    for (int j = 0; j < in; j++) dx->data[j] = 0;

  for (int i = 0; i < out; i++) {
    float g = dy->data[i];
    l->db->data[i] += g;
    for (int j = 0; j < in; j++) {
      l->dw->data[i * in + j] += g * l->x[j];
      if (dx) dx->data[j] += l->weight->data[i * in + j] * g;
    }
  }
}

void linear_step(Linear *l, float alpha, int batch) {
  for (int i = 0; i < l->weight->size; i++) {
    l->weight->data[i] -= alpha * l->dw->data[i] / batch;
    l->dw->data[i] = 0;
  }
  for (int i = 0; i < l->bias->size; i++) {
    l->bias->data[i] -= alpha * l->db->data[i] / batch;
    l->db->data[i] = 0;
  }
}

//
// Conv2D
//
Conv2D *conv2d_new(int in_ch, int out_ch, int filter_size, int stride, int padding,
                   int in_h, int in_w) {
  Conv2D *l = calloc(1, sizeof(Conv2D));
  if (!l) return NULL;

  l->in_ch = in_ch;
  l->out_ch = out_ch;
  l->filter_size = filter_size;
  l->stride = stride;
  l->padding = padding;
  l->in_h = in_h;
  l->in_w = in_w;

  int ws[] = {out_ch, in_ch, filter_size, filter_size};
  l->weight = tensor_new(4, ws);
  l->bias   = tensor_new(1, (int[]){out_ch});
  l->dw     = tensor_new(4, ws);
  l->db     = tensor_new(1, (int[]){out_ch});
  l->x      = malloc(sizeof(float) * in_ch * in_h * in_w);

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
  tensor_free(l->weight);
  tensor_free(l->bias);
  tensor_free(l->dw);
  tensor_free(l->db);
  free(l->x);
  free(l);
}

void conv2d_forward(Conv2D *l, const Tensor *in, Tensor *out) {
  int H = l->in_h, W = l->in_w;
  int K = l->filter_size;
  int out_h = (H + 2 * l->padding - K) / l->stride + 1;
  int out_w = (W + 2 * l->padding - K) / l->stride + 1;

  memcpy(l->x, in->data, sizeof(float) * l->in_ch * H * W);

  for (int oc = 0; oc < l->out_ch; oc++)
    for (int oy = 0; oy < out_h; oy++)
      for (int ox = 0; ox < out_w; ox++) {
        float sum = l->bias->data[oc];
        for (int ic = 0; ic < l->in_ch; ic++)
          for (int ky = 0; ky < K; ky++) {
            int iy = oy * l->stride + ky - l->padding;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < K; kx++) {
              int ix = ox * l->stride + kx - l->padding;
              if (ix < 0 || ix >= W) continue;
              sum += l->weight->data[((oc * l->in_ch + ic) * K + ky) * K + kx] *
                     l->x[(ic * H + iy) * W + ix];
            }
          }
        out->data[(oc * out_h + oy) * out_w + ox] = sum;
      }
}

void conv2d_backward(Conv2D *l, const Tensor *dout, Tensor *dx) {
  int H = l->in_h, W = l->in_w;
  int K = l->filter_size;
  int out_h = dout->shape[1], out_w = dout->shape[2];

  if (dx) memset(dx->data, 0, sizeof(float) * l->in_ch * H * W);

  for (int oc = 0; oc < l->out_ch; oc++)
    for (int oy = 0; oy < out_h; oy++)
      for (int ox = 0; ox < out_w; ox++) {
        float g = dout->data[(oc * out_h + oy) * out_w + ox];
        l->db->data[oc] += g;

        for (int ic = 0; ic < l->in_ch; ic++)
          for (int ky = 0; ky < K; ky++) {
            int iy = oy * l->stride + ky - l->padding;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < K; kx++) {
              int ix = ox * l->stride + kx - l->padding;
              if (ix < 0 || ix >= W) continue;
              int wi = ((oc * l->in_ch + ic) * K + ky) * K + kx;
              int xi = (ic * H + iy) * W + ix;
              l->dw->data[wi] += g * l->x[xi];
              if (dx) dx->data[xi] += g * l->weight->data[wi];
            }
          }
      }
}

void conv2d_step(Conv2D *l, float alpha, int batch) {
  for (int i = 0; i < l->weight->size; i++) {
    l->weight->data[i] -= alpha * l->dw->data[i] / batch;
    l->dw->data[i] = 0;
  }
  for (int i = 0; i < l->bias->size; i++) {
    l->bias->data[i] -= alpha * l->db->data[i] / batch;
    l->db->data[i] = 0;
  }
}

//
// Average pooling
//
Pool2D *pool_new(int size, int stride, int ch, int in_h, int in_w) {
  Pool2D *p = calloc(1, sizeof(Pool2D));
  if (!p) return NULL;
  p->size = size;
  p->stride = stride;
  p->ch = ch;
  p->in_h = in_h;
  p->in_w = in_w;
  return p;
}

void pool_free(Pool2D *p) { free(p); }

void pool_forward(Pool2D *p, const Tensor *in, Tensor *out) {
  int H = p->in_h, W = p->in_w, K = p->size;
  int out_h = (H - K) / p->stride + 1;
  int out_w = (W - K) / p->stride + 1;
  float inv = 1.0f / (K * K);

  for (int c = 0; c < p->ch; c++)
    for (int oy = 0; oy < out_h; oy++)
      for (int ox = 0; ox < out_w; ox++) {
        float s = 0;
        for (int ky = 0; ky < K; ky++)
          for (int kx = 0; kx < K; kx++)
            s += in->data[(c * H + oy * p->stride + ky) * W + ox * p->stride + kx];
        out->data[(c * out_h + oy) * out_w + ox] = s * inv;
      }
}

void pool_backward(Pool2D *p, const Tensor *dout, Tensor *dx) {
  if (!dx) return;
  int H = p->in_h, W = p->in_w, K = p->size;
  int out_h = dout->shape[1], out_w = dout->shape[2];
  float inv = 1.0f / (K * K);

  memset(dx->data, 0, sizeof(float) * p->ch * H * W);
  for (int c = 0; c < p->ch; c++)
    for (int oy = 0; oy < out_h; oy++)
      for (int ox = 0; ox < out_w; ox++) {
        float g = dout->data[(c * out_h + oy) * out_w + ox] * inv;
        for (int ky = 0; ky < K; ky++)
          for (int kx = 0; kx < K; kx++)
            dx->data[(c * H + oy * p->stride + ky) * W + ox * p->stride + kx] += g;
      }
}

//
// Activations
//
void ReLU(Tensor *t) {
  for (int i = 0; i < t->size; i++)
    t->data[i] = t->data[i] > 0 ? t->data[i] : 0;
}

void Sigmoid(Tensor *t) {
  for (int i = 0; i < t->size; i++)
    t->data[i] = 1.0f / (1.0f + expf(-t->data[i]));
}

void Tanh(Tensor *t) {
  for (int i = 0; i < t->size; i++)
    t->data[i] = tanhf(t->data[i]);
}

void LeakyReLU(Tensor *t, float alpha) {
  for (int i = 0; i < t->size; i++) {
    float x = t->data[i];
    t->data[i] = x > 0 ? x : alpha * x;
  }
}

void GELU(Tensor *t) {
  for (int i = 0; i < t->size; i++) {
    float x = t->data[i];
    t->data[i] = 0.5f * x * (1.0f + erff(x * 0.70710678f));
  }
}

void Softmax(Tensor *t) {
  float max = t->data[0];
  for (int i = 1; i < t->size; i++)
    if (t->data[i] > max) max = t->data[i];

  float sum = 0.0f;
  for (int i = 0; i < t->size; i++) {
    t->data[i] = expf(t->data[i] - max);
    sum += t->data[i];
  }
  for (int i = 0; i < t->size; i++)
    t->data[i] /= sum;
}
