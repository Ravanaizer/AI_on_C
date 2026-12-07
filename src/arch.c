#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "arch.h"

Arch *arch_new(int ndim, const int *in_shape) {
  Arch *a = calloc(1, sizeof(Arch));
  if (!a) return NULL;
  a->act[0] = tensor_new(ndim, in_shape);
  a->grad[0] = tensor_new(ndim, in_shape);
  if (!a->act[0] || !a->grad[0]) {
    arch_free(a);
    return NULL;
  }
  return a;
}

static int push_layer(Arch *a, LayerType type, ActType act, void *impl,
                      int ndim, const int *out_shape) {
  int n = a->n;
  if (!impl) return -1;
  a->act[n + 1] = tensor_new(ndim, out_shape);
  a->grad[n + 1] = tensor_new(ndim, out_shape);
  if (!a->act[n + 1] || !a->grad[n + 1]) return -1;
  a->layers[n] = (Layer){type, act, impl};
  a->n++;
  return 0;
}

int arch_add_conv(Arch *a, int out_ch, int k, int stride, int pad, ActType act) {
  if (a->n >= MAX_LAYERS) return -1;
  Tensor *in = a->act[a->n];
  if (in->ndim != 3) return -1;
  int C = in->shape[0], H = in->shape[1], W = in->shape[2];
  int oh = (H + 2 * pad - k) / stride + 1;
  int ow = (W + 2 * pad - k) / stride + 1;
  return push_layer(a, L_CONV, act, conv2d_new(C, out_ch, k, stride, pad, H, W),
                    3, (int[]){out_ch, oh, ow});
}

int arch_add_pool(Arch *a, int k) {
  if (a->n >= MAX_LAYERS) return -1;
  Tensor *in = a->act[a->n];
  if (in->ndim != 3) return -1;
  int C = in->shape[0], H = in->shape[1], W = in->shape[2];
  return push_layer(a, L_POOL, ACT_NONE, pool_new(k, k, C, H, W),
                    3, (int[]){C, (H - k) / k + 1, (W - k) / k + 1});
}

int arch_add_linear(Arch *a, int out, ActType act) {
  if (a->n >= MAX_LAYERS) return -1;
  int in = a->act[a->n]->size;   // flatten: линейный слой смотрит на data
  return push_layer(a, L_LINEAR, act, linear_new(in, out), 1, (int[]){out});
}

// LeNet-5: 1x28x28 -> conv5x5(pad2) 6x28x28 -> pool 6x14x14 -> conv5x5 16x10x10
//          -> pool 16x5x5 -> fc120 -> fc84 -> fc10
Arch *arch_lenet5(void) {
  Arch *a = arch_new(3, (int[]){3, 32, 32});
  if (!a) return NULL;
  if (arch_add_conv(a, 6, 5, 1, 0, ACT_SIGMOID) || arch_add_pool(a, 2) ||
      arch_add_conv(a, 16, 5, 1, 0, ACT_SIGMOID) || arch_add_pool(a, 2) ||
      arch_add_linear(a, 120, ACT_SIGMOID) || arch_add_linear(a, 84, ACT_SIGMOID) ||
      arch_add_linear(a, 10, ACT_NONE)) {
    arch_free(a);
    return NULL;
  }
  return a;
}

void arch_free(Arch *a) {
  if (!a) return;
  for (int i = 0; i < a->n; i++) {
    Layer *L = &a->layers[i];
    switch (L->type) {
      case L_LINEAR: linear_free(L->impl); break;
      case L_CONV:   conv2d_free(L->impl); break;
      case L_POOL:   pool_free(L->impl);   break;
    }
  }
  // push_layer мог упасть, не увеличив n, но уже создав тензоры
  for (int i = 0; i <= MAX_LAYERS; i++) {
    tensor_free(a->act[i]);
    tensor_free(a->grad[i]);
  }
  free(a);
}

void arch_init_random(Arch *a) {
  for (int i = 0; i < a->n; i++) {
    Layer *L = &a->layers[i];
    if (L->type == L_LINEAR) {
      Linear *l = L->impl;
      float b = 1.0f / sqrtf((float)l->in_features);
      tensor_rand_range(l->weight, -b, b);
      tensor_zero(l->bias);
    } else if (L->type == L_CONV) {
      Conv2D *l = L->impl;
      float b = 1.0f / sqrtf((float)(l->in_ch * l->filter_size * l->filter_size));
      tensor_rand_range(l->weight, -b, b);
      tensor_zero(l->bias);
    }
  }
}

static void act_forward(ActType t, Tensor *x) {
  switch (t) {
    case ACT_RELU:    ReLU(x);    break;
    case ACT_TANH:    Tanh(x);    break;
    case ACT_SIGMOID: Sigmoid(x); break;
    case ACT_NONE:    break;
  }
}

// y - выход активации (уже посчитан в forward), g - dL/dy; на выходе g = dL/d(pre-act)
static void act_backward(ActType t, const Tensor *y, Tensor *g) {
  for (int i = 0; i < g->size; i++) {
    float v = y->data[i];
    switch (t) {
      case ACT_RELU:    g->data[i] *= v > 0 ? 1.0f : 0.0f; break;
      case ACT_TANH:    g->data[i] *= 1.0f - v * v;        break;
      case ACT_SIGMOID: g->data[i] *= v * (1.0f - v);      break;
      case ACT_NONE:    break;
    }
  }
}

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

Tensor *arch_forward(Arch *a) {
  for (int i = 0; i < a->n; i++) {
    Layer *L = &a->layers[i];
    double t0 = now_s();
    switch (L->type) {
      case L_LINEAR: linear_forward(L->impl, a->act[i], a->act[i + 1]); break;
      case L_CONV:   conv2d_forward(L->impl, a->act[i], a->act[i + 1]); break;
      case L_POOL:   pool_forward(L->impl, a->act[i], a->act[i + 1]);   break;
    }
    act_forward(L->act, a->act[i + 1]);
    a->t_fwd[i] += now_s() - t0;
  }
  a->n_fwd++;
  return a->act[a->n];
}

void arch_backward(Arch *a) {
  a->n_bwd++;
  for (int i = a->n - 1; i >= 0; i--) {
    Layer *L = &a->layers[i];
    double t0 = now_s();
    act_backward(L->act, a->act[i + 1], a->grad[i + 1]);
    Tensor *dx = i > 0 ? a->grad[i] : NULL;   // градиент по входу сети не нужен
    switch (L->type) {
      case L_LINEAR: linear_backward(L->impl, a->grad[i + 1], dx); break;
      case L_CONV:   conv2d_backward(L->impl, a->grad[i + 1], dx); break;
      case L_POOL:   pool_backward(L->impl, a->grad[i + 1], dx);   break;
    }
    a->t_bwd[i] += now_s() - t0;
  }
}

void arch_step(Arch *a, float alpha, int batch) {
  for (int i = 0; i < a->n; i++) {
    Layer *L = &a->layers[i];
    if (L->type == L_LINEAR) linear_step(L->impl, alpha, batch);
    else if (L->type == L_CONV) conv2d_step(L->impl, alpha, batch);
  }
}

//
// Loss
//
float loss_MSE(const float *y, const float *target, int n) {
  float loss = 0;
  for (int i = 0; i < n; i++)
    loss += (target[i] - y[i]) * (target[i] - y[i]);
  return loss / n;
}

void loss_MSE_grad(const float *y, const float *target, float *dy, int n) {
  for (int i = 0; i < n; i++)
    dy[i] = 2.0f * (y[i] - target[i]) / n;
}

float loss_CE_grad(const float *logits, int label, float *dy, int n) {
  float max = logits[0];
  for (int i = 1; i < n; i++)
    if (logits[i] > max) max = logits[i];

  float sum = 0;
  for (int i = 0; i < n; i++) {
    dy[i] = expf(logits[i] - max);
    sum += dy[i];
  }
  for (int i = 0; i < n; i++)
    dy[i] /= sum;

  float loss = -logf(dy[label] + 1e-12f);
  dy[label] -= 1.0f;
  return loss;
}

//
// Gradient check: сеть целиком, loss = cross-entropy
//
static void layer_params(Layer *L, Tensor **w, Tensor **b, Tensor **dw, Tensor **db) {
  *w = *b = *dw = *db = NULL;
  if (L->type == L_LINEAR) {
    Linear *l = L->impl; *w = l->weight; *b = l->bias; *dw = l->dw; *db = l->db;
  } else if (L->type == L_CONV) {
    Conv2D *l = L->impl; *w = l->weight; *b = l->bias; *dw = l->dw; *db = l->db;
  }
}

static float ce_loss(Arch *a, int label) {
  Tensor *out = arch_forward(a);
  float tmp[64];
  return loss_CE_grad(out->data, label, tmp, out->size);
}

void arch_grad_check(Arch *a) {
  int label = 3;
  tensor_rand_range(a->act[0], 0, 1);

  for (int i = 0; i < a->n; i++) {
    Tensor *w, *b, *dw, *db;
    layer_params(&a->layers[i], &w, &b, &dw, &db);
    if (w) { tensor_zero(dw); tensor_zero(db); }
  }

  Tensor *out = arch_forward(a);
  loss_CE_grad(out->data, label, a->grad[a->n]->data, out->size);
  arch_backward(a);

  const float eps = 1e-2f;
  float worst = 0;
  for (int i = 0; i < a->n; i++) {
    Tensor *w, *b, *dw, *db;
    layer_params(&a->layers[i], &w, &b, &dw, &db);
    if (!w) continue;

    for (int t = 0; t < 8; t++) {
      Tensor *p = t < 6 ? w : b, *dp = t < 6 ? dw : db;
      int k = rand() % p->size;
      float old = p->data[k];
      p->data[k] = old + eps; float lp = ce_loss(a, label);
      p->data[k] = old - eps; float lm = ce_loss(a, label);
      p->data[k] = old;
      float num = (lp - lm) / (2 * eps), ana = dp->data[k];
      float err = fabsf(num - ana) / (fabsf(num) + fabsf(ana) + 1e-3f);  // 1e-3: защита от шума float на малых градиентах
      if (err > worst) worst = err;
      printf("layer %d %s[%5d] analytic % .6f numeric % .6f rel.err %.1e\n",
             i, t < 6 ? "w" : "b", k, ana, num, err);
    }
  }
  printf("worst relative error: %.2e  (%s)\n", worst, worst < 1e-2f ? "OK" : "BAD");
}

//
// Profiler
//
static const char *layer_name(LayerType t) {
  return t == L_LINEAR ? "linear" : t == L_CONV ? "conv" : "pool";
}

static void shape_str(const Tensor *t, char *buf, size_t n) {
  int o = 0;
  for (int i = 0; i < t->ndim && o < (int)n; i++)
    o += snprintf(buf + o, n - o, i ? "x%d" : "%d", t->shape[i]);
}

// умножений-сложений (MAC) за один forward слоя
static double layer_macs(const Arch *a, int i) {
  const Layer *L = &a->layers[i];
  const Tensor *out = a->act[i + 1];
  if (L->type == L_LINEAR) {
    const Linear *l = L->impl;
    return (double)l->in_features * l->out_features;
  } else if (L->type == L_CONV) {
    const Conv2D *l = L->impl;
    return (double)out->size * l->in_ch * l->filter_size * l->filter_size;
  }
  const Pool2D *p = L->impl;
  return (double)out->size * p->size * p->size;
}

long arch_num_params(const Arch *a) {
  long n = 0;
  for (int i = 0; i < a->n; i++) {
    const Layer *L = &a->layers[i];
    if (L->type == L_LINEAR) {
      const Linear *l = L->impl; n += l->weight->size + l->bias->size;
    } else if (L->type == L_CONV) {
      const Conv2D *l = L->impl; n += l->weight->size + l->bias->size;
    }
  }
  return n;
}

void arch_profile_reset(Arch *a) {
  memset(a->t_fwd, 0, sizeof(a->t_fwd));
  memset(a->t_bwd, 0, sizeof(a->t_bwd));
  a->n_fwd = a->n_bwd = 0;
}

static void profile_to(const Arch *a, FILE *f, int csv) {
  double tf = 0, tb = 0;
  for (int i = 0; i < a->n; i++) { tf += a->t_fwd[i]; tb += a->t_bwd[i]; }
  double cf = a->n_fwd > 0 ? (double)a->n_fwd : 1, cb = a->n_bwd > 0 ? (double)a->n_bwd : 1;

  if (csv)
    fprintf(f, "layer,type,in_shape,out_shape,macs,fwd_ms,bwd_ms,fwd_pct,bwd_pct,total_pct,gflops\n");
  else
    fprintf(f, "%-3s %-7s %-12s %-12s %10s %9s %9s %6s\n",
            "#", "type", "in", "out", "MACs", "fwd ms", "bwd ms", "%time");

  for (int i = 0; i < a->n; i++) {
    char in[32], out[32];
    shape_str(a->act[i], in, sizeof in);
    shape_str(a->act[i + 1], out, sizeof out);
    double macs = layer_macs(a, i);
    double fwd = a->t_fwd[i] / cf * 1e3, bwd = a->t_bwd[i] / cb * 1e3;  // мс на пример
    double tot = tf + tb > 0 ? 100.0 * (a->t_fwd[i] + a->t_bwd[i]) / (tf + tb) : 0;
    // forward = 2*MAC флопов; backward ~ 2x forward (dw и dx) = 4*MAC
    double gflops = (a->t_fwd[i] + a->t_bwd[i]) > 0
                        ? (2.0 * macs * a->n_fwd + 4.0 * macs * a->n_bwd) /
                              (a->t_fwd[i] + a->t_bwd[i]) * 1e-9 : 0;
    if (csv)
      fprintf(f, "%d,%s,%s,%s,%.0f,%.6f,%.6f,%.2f,%.2f,%.2f,%.3f\n", i, layer_name(a->layers[i].type),
              in, out, macs, fwd, bwd, tf > 0 ? 100.0 * a->t_fwd[i] / tf : 0,
              tb > 0 ? 100.0 * a->t_bwd[i] / tb : 0, tot, gflops);
    else
      fprintf(f, "%-3d %-7s %-12s %-12s %10.0f %9.4f %9.4f %5.1f%%\n", i,
              layer_name(a->layers[i].type), in, out, macs, fwd, bwd, tot);
  }
  if (!csv)
    fprintf(f, "per sample: fwd %.4f ms, bwd %.4f ms, params %ld\n",
            tf / cf * 1e3, tb / cb * 1e3, arch_num_params(a));
}

void arch_profile_print(const Arch *a) { profile_to(a, stdout, 0); }

int arch_profile_write(const Arch *a, const char *path) {
  FILE *f = fopen(path, "w");
  if (!f) return -1;
  profile_to(a, f, 1);
  return fclose(f);
}
