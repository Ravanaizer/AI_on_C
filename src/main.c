#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "arch.h"
#include "dataset.h"

#define SEED 666
#define TRAIN_MAX 60000
#define TEST_MAX 10000
#define EPOCHS 10
#define BATCH 32
#define ALPHA 0.05f
#define CLASSES 10
#define LOG_EVERY 50  // писать строку в лог каждые N батчей
#define QUICK_TEST 1000 // на скольких тестовых примерах считать быструю точность
#define N_VAL 5000

#ifndef DATASET_DIR
#define DATASET_DIR "./"
#endif


static const float MEAN[3] = {0.4914f, 0.4822f, 0.4465f};
static const float STD[3]  = {0.2470f, 0.2435f, 0.2616f};

static void load_input(float *dst, const DataSample *s) {
  for (int c = 0; c < 3; c++)
    for (int p = 0; p < 1024; p++)
      dst[c * 1024 + p] = (s->pixels[c * 1024 + p] / 255.0f - MEAN[c]) / STD[c];
}

static float accuracy(Arch *net, const DataSample *data, const int *idx, int n) {
  int correct = 0;
  for (int i = 0; i < n; i++) {
    const DataSample *s = &data[idx ? idx[i] : i];
    load_input(net->act[0]->data, s);
    Tensor *out = arch_forward(net);
    int best = 0;
    for (int k = 1; k < CLASSES; k++)
      if (out->data[k] > out->data[best])
        best = k;
    if (best == s->label)
      correct++;
  }
  return (float)correct / n;
}

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void log_row(FILE *f, long step, int epoch, double loss, float acc) {
  fprintf(f, "%ld,%d,%f,%f\n", step, epoch, loss, acc);
  fflush(f);
}

int main(int argc, char **argv) {
  const char *cifar_dir = argc > 1 ? argv[1] : DATASET_DIR;
  char test_path[512];
  snprintf(test_path, sizeof test_path, "%s/test_batch.bin", cifar_dir);
  srand(SEED);

  if (argc > 1 && strcmp(argv[1], "--check") == 0) {  // ./lenet --check
    Arch *t = arch_lenet5();
    if (!t)
      return 1;
    arch_init_random(t);
    arch_grad_check(t);
    arch_free(t);
    return 0;
  }

  DataSample *train = malloc(sizeof(DataSample) * TRAIN_MAX);
  DataSample *test = malloc(sizeof(DataSample) * TEST_MAX);
  int *idx = malloc(sizeof(int) * TRAIN_MAX);
  if (!train || !test || !idx) {fprintf(stderr, "Idices error: idx, train, test"); return 1;}

  int n_train_all = 0;
  for (int b = 1; b <= 5; b++) {
    char p[512];
    snprintf(p, sizeof p, "%s/data_batch_%d.bin", cifar_dir, b);
    int n = load_cifar_batch(train + n_train_all, p);
    if (n <= 0) { fprintf(stderr, "Read file error: %s\n", p); return 1; }
    n_train_all += n;
  }
  int n_test = load_cifar_batch(test, test_path);
  // fprintf(stderr, "train=%d test=%d\n", n_train_all, n_test);
  if (n_train_all <= 0 || n_test <= 0) {
    fprintf(stderr, "Data not load: train=%d test=%d\n", n_train_all, n_test);
    return 1;
  }

  Arch *net = arch_lenet5();
  // fprintf(stderr, "net=%p\n", (void *)net);
  if (!net) { fprintf(stderr, "arch_lenet5 return NULL\n"); return 1; }
  arch_init_random(net);

  FILE *pf = fopen("params.csv", "w");   // гиперпараметры -> MLflow params
  if (pf) {
    fprintf(pf, "key,value\nepochs,%d\nbatch,%d\nalpha,%g\nloss,cross_entropy\n"
                "n_train_all,%d\nn_test,%d\nn_params,%ld\narch,LeNet-5\n",
            EPOCHS, BATCH, (double)ALPHA, n_train_all, n_test, arch_num_params(net));
    fclose(pf);
  }

  FILE *log = fopen("training.csv", "w");
  if (!log)
    return 1;
  fprintf(log, "step,epoch,train_loss,test_acc\n");
  fflush(log);
  FILE *ep = fopen("epochs.csv", "w");
  if (!ep)
    return 1;
  fprintf(ep, "epoch,train_loss,test_acc,val_acc,train_s,eval_s,samples_per_s\n");
  fflush(ep);

  for (int i = 0; i < n_train_all; i++)
    idx[i] = i;

  shuffle_indices(idx, n_train_all);
  int n_train = n_train_all - N_VAL;
  int *val_idx = idx + n_train;

  Tensor *dy = net->grad[net->n];
  long step = 0;
  double win_loss = 0;
  int win_n = 0;

  float best_val = -1, test_at_best = 0;
  int best_epoch = 0;

  for (int epoch = 1; epoch <= EPOCHS; epoch++) {
    shuffle_indices(idx, n_train);
    double loss_sum = 0;
    double t_epoch = now_s(), t_eval = 0;

    for (int start = 0; start < n_train; start += BATCH) {
      int cnt = n_train - start < BATCH ? n_train - start : BATCH;

      for (int k = 0; k < cnt; k++) {
        const DataSample *s = &train[idx[start + k]];

        load_input(net->act[0]->data, s);
        Tensor *out = arch_forward(net);

        double l = loss_CE_grad(out->data, s->label, dy->data, CLASSES);
        loss_sum += l;
        win_loss += l;
        win_n++;
        arch_backward(net);
      }
      arch_step(net, ALPHA, cnt);

      step++;
      if (step % LOG_EVERY == 0) {
        int n_quick = n_test < QUICK_TEST ? n_test : QUICK_TEST;
        double te = now_s();
        float qacc = accuracy(net, test, NULL, n_quick);
        t_eval += now_s() - te;
        log_row(log, step, epoch, win_loss / win_n, qacc);
        win_loss = 0;
        win_n = 0;
      }
    }

    double te = now_s();
    float val_acc = accuracy(net, train, val_idx, N_VAL);
    float acc = accuracy(net, test, NULL, n_test);
    t_eval += now_s() - te;
    if (val_acc > best_val) { best_val = val_acc; best_epoch = epoch; test_at_best = acc; }
    double t_train = now_s() - t_epoch - t_eval;
    printf("epoch %2d  loss %.5f  acc %.4f  train %.1fs  eval %.1fs  %.0f samples/s  val %.4f\n",
           epoch, loss_sum / n_train, acc, t_train, t_eval, n_train / t_train, val_acc);
    fprintf(ep, "%d,%f,%f,%f,%f,%f,%f\n", epoch, loss_sum / n_train, acc, val_acc,
            t_train, t_eval, n_train / t_train);
    fflush(ep);
    if (win_n > 0) {
      log_row(log, step, epoch, win_loss / win_n, acc);
      win_loss = 0;
      win_n = 0;
    }
  }

  fclose(log);
  printf("best epoch %d: val %.4f, test %.4f\n", best_epoch, best_val, test_at_best);
  fclose(ep);
  printf("\nProfile (ms per try):\n");
  arch_profile_print(net);
  arch_profile_write(net, "profile.csv");
  arch_free(net);
  free(idx);
  free(test);
  free(train);
  return 0;
}
