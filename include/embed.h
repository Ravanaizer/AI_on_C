#ifndef EMBED_H
#define EMBED_H

#include <stddef.h>

#define MAX_WORD 32 // слова длиннее обрезаются

typedef struct {
  size_t size;      // число статей
  size_t capacity;  // сколько влезает без realloc
  int *label;       // класс статьи: 0..3 (в файле 1..4)
  char **articles;  // исходные тексты
  int *ids;         // слова всех статей подряд (номера в словаре), см. wordsvec_encode
  size_t *start;    // статья i = ids[start[i] .. start[i+1]); длина size+1
} AG_News;

typedef struct {
  size_t size;      // слов в словаре
  int dim;
  char **words;     // words[id] - само слово (id 0 = самое частое)
  int *count;       // count[id] - сколько раз встретилось в датасете
  float *in;        // size*dim, строка id = эмбеддинг слова: in + id*dim
  float *out;       // size*dim, вспомогательная матрица для обучения
  int *table;       // хеш-таблица слово -> id (-1 = пусто)
  size_t table_size;
} WordsVec;

AG_News *new_dataset(const char *filename);
int ag_push_back(AG_News *ds, int label, const char *text);
void ag_free(AG_News *ds);

WordsVec *new_wordsvec(const AG_News *ds, int min_count, int dim);
int wordsvec_find(const WordsVec *w, const char *word);
int wordsvec_encode(const WordsVec *w, AG_News *ds);
void wordsvec_free(WordsVec *w);
int wordsvec_learn(WordsVec *w, const AG_News *ds, int epochs, const char *filename);

#endif
