#ifndef ARCH_H
#define ARCH_H

#include "layers.h"
#include "tensor.h"

#define MAX_LAYERS 16

typedef enum { L_LINEAR, L_CONV, L_POOL } LayerType;
typedef enum { ACT_NONE, ACT_RELU, ACT_TANH, ACT_SIGMOID } ActType;
typedef struct { LayerType type; ActType act; void *impl; } Layer;

typedef struct {
  int n;                         // число слоёв
  Layer layers[MAX_LAYERS];
  Tensor *act[MAX_LAYERS + 1];   // act[0] - вход, act[n] - выход сети
  Tensor *grad[MAX_LAYERS + 1];  // dL/d(act[i])
  double t_fwd[MAX_LAYERS];      // профайлер: накопленное время слоя, секунды
  double t_bwd[MAX_LAYERS];
  long n_fwd, n_bwd;             // число вызовов forward / backward (forward ещё идёт в eval)
} Arch;

// Сеть строится так: arch_new(форма входа), затем arch_add_*.
// Форма входа {C,H,W}; act[0] можно заполнять напрямую.
Arch *arch_new(int ndim, const int *in_shape);
void arch_free(Arch *a);

// каждая функция возвращает 0 при успехе, -1 при ошибке
int arch_add_conv(Arch *a, int out_ch, int k, int stride, int pad, ActType act);
int arch_add_pool(Arch *a, int k);                       // stride = k
int arch_add_linear(Arch *a, int out, ActType act);      // вход разворачивается (flatten)

Arch *arch_lenet5(void);                                 // 1x28x28 -> 10

void arch_init_random(Arch *a);
Tensor *arch_forward(Arch *a);
void arch_backward(Arch *a);                             // dL/d(выход) должен лежать в grad[n]
void arch_step(Arch *a, float alpha, int batch);

float loss_MSE(const float *y, const float *target, int n);
void loss_MSE_grad(const float *y, const float *target, float *dy, int n);
// softmax + cross-entropy; пишет dL/d(logits) в dy, возвращает loss
float loss_CE_grad(const float *logits, int label, float *dy, int n);

void arch_grad_check(Arch *a);

// Профайлер (время каждого слоя замеряется внутри arch_forward / arch_backward)
long arch_num_params(const Arch *a);
void arch_profile_reset(Arch *a);
void arch_profile_print(const Arch *a);                  // таблица в stdout
int arch_profile_write(const Arch *a, const char *path); // CSV для MLflow                           // численная проверка градиентов

#endif
