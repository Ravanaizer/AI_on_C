#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "embed.h"

#define AG_LINE 16384 // длиннее строки в AG News не бывает

static char *copy_str(const char *s) {
  size_t n = strlen(s) + 1;
  char *p = malloc(n);
  if (p)
    memcpy(p, s, n);
  return p;
}

/* ---------- датасет ---------- */

int ag_push_back(AG_News *ds, int label, const char *text) {
  if (ds->size == ds->capacity) {
    size_t ncap = ds->capacity ? ds->capacity * 2 : 1024;
    int *nl = realloc(ds->label, ncap * sizeof(int));
    if (!nl)
      return -1;
    ds->label = nl;
    char **na = realloc(ds->articles, ncap * sizeof(char *));
    if (!na)
      return -1;
    ds->articles = na;
    ds->capacity = ncap;
  }
  char *copy = copy_str(text);
  if (!copy)
    return -1;
  ds->label[ds->size] = label;
  ds->articles[ds->size] = copy;
  ds->size++;
  return 0;
}

void ag_free(AG_News *ds) {
  if (!ds)
    return;
  for (size_t i = 0; i < ds->size; i++)
    free(ds->articles[i]);
  free(ds->articles);
  free(ds->label);
  free(ds->ids);
  free(ds->start);
  free(ds);
}

// Строка AG News: "3","Заголовок","Описание"  (класс 1..4, в кавычках).
// Разбирать кавычки не нужно: токенизатор всё, что не буква, считает пробелом.
// Нужно только достать класс и отрезать всё до первой запятой.
AG_News *new_dataset(const char *filename) {
  FILE *fp = fopen(filename, "r");
  if (!fp) {
    perror(filename);
    return NULL;
  }
  AG_News *ds = calloc(1, sizeof(AG_News));
  if (!ds) {
    fclose(fp);
    return NULL;
  }

  static char line[AG_LINE];
  while (fgets(line, sizeof line, fp)) {
    const char *p = line;
    while (*p && !isdigit((unsigned char)*p)) // пропускаем кавычку
      p++;
    if (!*p)
      continue;
    int label = *p - '1';
    const char *comma = strchr(p, ',');
    if (!comma || label < 0 || label > 3) // заголовок или мусор
      continue;
    if (ag_push_back(ds, label, comma + 1)) {
      ag_free(ds);
      fclose(fp);
      return NULL;
    }
  }
  fclose(fp);
  return ds;
}

/* ---------- токенизация ---------- */

// Достаёт следующее слово (только латинские буквы, в нижнем регистре) в buf.
// Возвращает указатель на место сразу после слова или NULL, если слов больше нет.
static const char *next_word(const char *p, char *buf) {
  while (*p && !isalpha((unsigned char)*p))
    p++;
  if (!*p)
    return NULL;
  int n = 0;
  while (isalpha((unsigned char)*p)) {
    if (n < MAX_WORD - 1)
      buf[n++] = (char)tolower((unsigned char)*p);
    p++;
  }
  buf[n] = 0;
  return p;
}

static unsigned hash_str(const char *s) { // FNV-1a
  unsigned h = 2166136261u;
  while (*s) {
    h ^= (unsigned char)*s++;
    h *= 16777619u;
  }
  return h;
}

/* ---------- счётчик слов (временный) ---------- */

typedef struct {
  char w[MAX_WORD];
  int count;
} Entry;

typedef struct {
  Entry *e;
  size_t cap; // степень двойки
  size_t used;
} Counter;

static Entry *counter_slot(Entry *e, size_t cap, const char *w) {
  size_t i = hash_str(w) & (cap - 1);
  while (e[i].w[0] && strcmp(e[i].w, w) != 0)
    i = (i + 1) & (cap - 1);
  return &e[i];
}

static int counter_grow(Counter *c) {
  size_t ncap = c->cap * 2;
  Entry *ne = calloc(ncap, sizeof(Entry));
  if (!ne)
    return -1;
  for (size_t i = 0; i < c->cap; i++)
    if (c->e[i].w[0])
      *counter_slot(ne, ncap, c->e[i].w) = c->e[i];
  free(c->e);
  c->e = ne;
  c->cap = ncap;
  return 0;
}

static int counter_add(Counter *c, const char *w) {
  if ((c->used + 1) * 2 > c->cap && counter_grow(c))
    return -1;
  Entry *s = counter_slot(c->e, c->cap, w);
  if (!s->w[0]) {
    strcpy(s->w, w);
    c->used++;
  }
  s->count++;
  return 0;
}

static int by_count_desc(const void *a, const void *b) {
  const Entry *x = *(const Entry *const *)a;
  const Entry *y = *(const Entry *const *)b;
  if (x->count != y->count)
    return y->count - x->count;
  return strcmp(x->w, y->w); // при равенстве - по алфавиту, чтобы порядок был стабильным
}

/* ---------- словарь ---------- */

void wordsvec_free(WordsVec *w) {
  if (!w)
    return;
  if (w->words)
    for (size_t i = 0; i < w->size; i++)
      free(w->words[i]);
  free(w->words);
  free(w->count);
  free(w->in);
  free(w->out);
  free(w->table);
  free(w);
}

int wordsvec_find(const WordsVec *w, const char *word) {
  size_t i = hash_str(word) & (w->table_size - 1);
  while (w->table[i] != -1) {
    if (strcmp(w->words[w->table[i]], word) == 0)
      return w->table[i];
    i = (i + 1) & (w->table_size - 1);
  }
  return -1;
}

WordsVec *new_wordsvec(const AG_News *ds, int min_count, int dim) {
  Counter c = {0};
  Entry **keep = NULL;
  WordsVec *w = NULL;

  // 1. считаем, сколько раз встретилось каждое слово
  c.cap = 1 << 16;
  c.e = calloc(c.cap, sizeof(Entry));
  if (!c.e)
    return NULL;

  char buf[MAX_WORD];
  for (size_t i = 0; i < ds->size; i++)
    for (const char *p = next_word(ds->articles[i], buf); p; p = next_word(p, buf))
      if (counter_add(&c, buf))
        goto fail;

  // 2. оставляем частые слова и сортируем: id 0 = самое частое
  keep = malloc((c.used ? c.used : 1) * sizeof(Entry *));
  if (!keep)
    goto fail;
  size_t n = 0;
  for (size_t i = 0; i < c.cap; i++)
    if (c.e[i].w[0] && c.e[i].count >= min_count)
      keep[n++] = &c.e[i];
  qsort(keep, n, sizeof(Entry *), by_count_desc);

  // 3. собираем WordsVec
  w = calloc(1, sizeof(WordsVec));
  if (!w)
    goto fail;
  w->size = n;
  w->dim = dim;
  size_t m = n ? n : 1;
  w->words = calloc(m, sizeof(char *));
  w->count = malloc(m * sizeof(int));
  w->in = malloc(m * dim * sizeof(float));
  w->out = calloc(m * dim, sizeof(float)); // нули
  w->table_size = 16;
  while (w->table_size < 2 * m)
    w->table_size *= 2;
  w->table = malloc(w->table_size * sizeof(int));
  if (!w->words || !w->count || !w->in || !w->out || !w->table)
    goto fail;

  for (size_t i = 0; i < w->table_size; i++)
    w->table[i] = -1;

  for (size_t id = 0; id < n; id++) {
    w->words[id] = copy_str(keep[id]->w);
    if (!w->words[id])
      goto fail;
    w->count[id] = keep[id]->count;
    size_t slot = hash_str(w->words[id]) & (w->table_size - 1);
    while (w->table[slot] != -1)
      slot = (slot + 1) & (w->table_size - 1);
    w->table[slot] = (int)id;
  }

  // эмбеддинги: маленький случайный шум (смысла в них пока нет)
  for (size_t i = 0; i < n * (size_t)dim; i++)
    w->in[i] = ((float)rand() / ((float)RAND_MAX + 1.0f) - 0.5f) / dim;

  free(keep);
  free(c.e);
  return w;

fail:
  wordsvec_free(w);
  free(keep);
  free(c.e);
  return NULL;
}

// Превращает каждую статью в список номеров слов (незнакомые слова пропускаются).
// После вызова статья i = ds->ids[ds->start[i] .. ds->start[i+1]).
int wordsvec_encode(const WordsVec *w, AG_News *ds) {
  free(ds->ids);
  free(ds->start);
  ds->ids = NULL;
  ds->start = malloc((ds->size + 1) * sizeof(size_t));
  if (!ds->start)
    return -1;

  char buf[MAX_WORD];
  size_t total = 0;
  for (size_t i = 0; i < ds->size; i++)
    for (const char *p = next_word(ds->articles[i], buf); p; p = next_word(p, buf))
      if (wordsvec_find(w, buf) >= 0)
        total++;

  ds->ids = malloc((total ? total : 1) * sizeof(int));
  if (!ds->ids)
    return -1;

  size_t pos = 0;
  for (size_t i = 0; i < ds->size; i++) {
    ds->start[i] = pos;
    for (const char *p = next_word(ds->articles[i], buf); p; p = next_word(p, buf)) {
      int id = wordsvec_find(w, buf);
      if (id >= 0)
        ds->ids[pos++] = id;
    }
  }
  ds->start[ds->size] = pos;
  return 0;
}

/* ---------- обучение ---------- */

#define W2V_WINDOW 5     // сколько слов смотрим влево и вправо
#define W2V_NEG 5        // сколько случайных "не соседей" на каждую пару
#define W2V_LR 0.025f    // начальный шаг обучения

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// Одна пара (центр, ctx). label = 1 для настоящего соседа, 0 для случайного слова.
// Двигает строку ctx в out сразу, а поправку для центра копит в grad.
// Возвращает ошибку этой пары.
static float step_pair(WordsVec *w, int center, int ctx, int label, float lr,
                       float *grad) {
  int dim = w->dim;
  const float *v = w->in + (size_t)center * dim;
  float *u = w->out + (size_t)ctx * dim;

  float dot = 0;
  for (int d = 0; d < dim; d++)
    dot += v[d] * u[d];
  float p = sigmoidf(dot);
  float g = (p - label) * lr;

  for (int d = 0; d < dim; d++) {
    grad[d] += g * u[d];
    u[d] -= g * v[d];
  }
  float q = label ? p : 1.0f - p;
  return -logf(q + 1e-7f);
}

// Обучает эмбеддинги (ds должен быть уже прогнан через wordsvec_encode)
// и в конце пишет их в текстовый файл: первая строка "V dim", дальше "слово числа...".
int wordsvec_learn(WordsVec *w, const AG_News *ds, int epochs, const char *filename) {
  int dim = w->dim;
  float *grad = malloc(dim * sizeof(float));
  if (!grad)
    return -1;

  for (int ep = 0; ep < epochs; ep++) {
    float lr = W2V_LR * (1.0f - (float)ep / epochs); // шаг линейно падает
    double loss = 0;
    long pairs = 0;

    for (size_t art = 0; art < ds->size; art++) {
      long a = (long)ds->start[art];
      long len = (long)ds->start[art + 1] - a;

      for (long pos = 0; pos < len; pos++) {
        int center = ds->ids[a + pos];
        float *v = w->in + (size_t)center * dim;

        for (int k = -W2V_WINDOW; k <= W2V_WINDOW; k++) {
          long j = pos + k;
          if (k == 0 || j < 0 || j >= len) // не выходим за границы статьи
            continue;
          int ctx = ds->ids[a + j];

          memset(grad, 0, dim * sizeof(float));
          loss += step_pair(w, center, ctx, 1, lr, grad); // настоящий сосед
          for (int n = 0; n < W2V_NEG; n++) {              // случайные слова
            int r = rand() % (int)w->size;
            if (r == ctx)
              continue;
            loss += step_pair(w, center, r, 0, lr, grad);
          }
          for (int d = 0; d < dim; d++) // центр двигаем после всех пар
            v[d] -= grad[d];
          pairs++;
        }
      }
    }
    printf("epoch %d  lr %.4f  loss %.4f\n", ep + 1, lr, pairs ? loss / pairs : 0.0);
  }
  free(grad);

  FILE *fp = fopen(filename, "w");
  if (!fp) {
    perror(filename);
    return -1;
  }
  fprintf(fp, "%zu %d\n", w->size, dim);
  for (size_t i = 0; i < w->size; i++) {
    fprintf(fp, "%s", w->words[i]);
    for (int d = 0; d < dim; d++)
      fprintf(fp, " %.6f", w->in[i * dim + d]);
    fputc('\n', fp);
  }
  fclose(fp);
  return 0;
}
