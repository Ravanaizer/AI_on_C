#ifndef DATASET_H
#define DATASET_H

#define NUM_PIXELS 3072

typedef struct {
  int label;
  unsigned char pixels[NUM_PIXELS];
} DataSample;

// Возвращает число реально загруженных примеров, -1 при ошибке открытия
int load_mnist(DataSample *dataset, const char *filename, int max_samples);
int load_cifar_batch(DataSample *ds, const char *path) ;

// Перемешивает массив индексов (Fisher-Yates), сами примеры не копируются
void shuffle_indices(int *idx, int n);

#endif
