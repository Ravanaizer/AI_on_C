<div align="center">

# LeNet-5 на чистом C

**Свёрточная сеть с нуля: тензоры, свёртки, backprop и SGD без единой библиотеки.**
Обучение на MNIST и CIFAR-10, трекинг экспериментов в MLflow.

![C](https://img.shields.io/badge/C-gcc%20-O3-00599C?logo=c&logoColor=white)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2?logo=mlflow&logoColor=white)
![Datasets](https://img.shields.io/badge/data-MNIST%20%7C%20CIFAR--10-8A2BE2)

<img src="./pic/mnist.jpg" alt="Метрики по эпохам, MNIST" width="92%">

</div>

---

## О проекте

Полная реализация LeNet-5 на C: прямой и обратный проход, градиентная проверка, профилирование по слоям. Всё, что нужно для обучения, написано вручную. Запуск обучения оборачивает `track.py`, который в реальном времени пишет в MLflow гиперпараметры, метрики и профиль.

```
Вход 3×32×32 ─► Conv 6@5×5 ─► Pool 2 ─► Conv 16@5×5 ─► Pool 2 ─► FC 120 ─► FC 84 ─► FC 10
                  ReLU                      ReLU                   ReLU       ReLU     (logits)
```

| Параметр | Значение |
|---|---|
| Оптимизатор | SGD, `alpha = 0.05` |
| Батч | 32 |
| Эпох | 10 |
| Функция потерь | кросс-энтропия |
| Валидация | 5000 примеров, отложены из обучающей выборки |
| Нормализация (CIFAR) | по среднему и std каждого канала |
| Сиды | 0, 42, 666 |

## Структура

```
.
├── src/            # arch.c, layers.c, tensor.c, dataset.c, main.c
├── include/        # заголовки
├── pic/            # графики из MLflow для этого README
└── track.py        # запуск ./lenet + логирование в MLflow
```

## Быстрый старт

```bash
pip install mlflow matplotlib

# сборка и запуск обучения с трекингом (CIFAR-10 в бинарном формате)
python track.py /path/to/cifar-10-batches-bin --build

# интерфейс MLflow
mlflow ui          # http://127.0.0.1:5000
```

Папка с данными должна содержать `data_batch_1..5.bin` и `test_batch.bin`.

Сборка вручную и проверка градиентов:

```bash
gcc -O3 -march=native -Wall -I include src/*.c -o lenet -lm
./lenet --check                  # численная проверка backprop
./lenet /path/to/cifar-10-batches-bin
```

## Что логируется

| Источник | Метрики |
|---|---|
| `training.csv`, каждые 50 шагов | `train_loss`, `test_acc_quick` |
| `epochs.csv`, каждая эпоха | `epoch/train_loss`, `epoch/test_acc`, `epoch/val_acc`, `epoch/train_s`, `epoch/eval_s`, `epoch/samples_per_s` |
| `profile.csv`, в конце | `prof/L*_fwd_ms`, `prof/L*_bwd_ms`, `prof/L*_total_pct`, `prof/L*_gflops` |
| `params.csv` | гиперпараметры запуска |
| Итог | `wall_time_s`, `exit_code`, исходники и `profile.png` как артефакты |

---

## Результаты

Все запуски повторялись на трёх сидах (0, 42, 666). Ниже значения на 10-й эпохе.

| Датасет | Активация | Test acc | Train loss | Обучение, с/эпоху |
|---|---|---|---|---|
| MNIST | ReLU | ≈ 0.989 | ≈ 0.02 | 38–40 |
| MNIST | tanh | ≈ 0.986–0.988 | ≈ 0.025 | 39–40 |
| CIFAR-10 | ReLU | ≈ 0.56–0.58 (пик ≈ 0.60 на 9-й эпохе) | ≈ 0.91–0.94 | 42–44 |
| CIFAR-10 | tanh | ≈ 0.535–0.55 | ≈ 1.07 | 43–48 |
| CIFAR-10 | sigmoid | ≈ 0.23–0.24 | ≈ 2.0–2.04 | 45–49 |

### MNIST

Сеть сходится за 2–3 эпохи, все активации и сиды дают почти одну и ту же кривую.

<table>
<tr>
<td width="50%"><img src="./pic/test_acc-mnist.jpg" alt="test acc, MNIST"></td>
<td width="50%"><img src="./pic/train_loss-mnist.jpg" alt="train loss, MNIST"></td>
</tr>
<tr>
<td align="center"><sub>Test accuracy: все шесть запусков в диапазоне 0.986–0.989</sub></td>
<td align="center"><sub>Train loss падает с ≈ 0.5 до ≈ 0.02 уже к третьей эпохе</sub></td>
</tr>
</table>

### CIFAR-10

Задача заметно сложнее: LeNet-5 с простым SGD упирается в потолок около 60%, и качество сильно зависит от активации.

<table>
<tr>
<td width="50%"><img src="./pic/test_acc-cifar.jpg" alt="test acc, CIFAR-10"></td>
<td width="50%"><img src="./pic/train_loss-cifar.jpg" alt="train loss, CIFAR-10"></td>
</tr>
<tr>
<td align="center"><sub>Test accuracy: ReLU и tanh против sigmoid</sub></td>
<td align="center"><sub>Train loss: sigmoid стоит на месте шесть эпох</sub></td>
</tr>
</table>

<div align="center">
<img src="./pic/val_acc-cifar.jpg" alt="val acc, CIFAR-10" width="60%">
<br><sub>Validation accuracy повторяет test: утечки между выборками нет</sub>
</div>

#### Разбор по активациям

<table>
<tr>
<td width="33%"><img src="./pic/relu-cifar.jpg" alt="ReLU, CIFAR-10"></td>
<td width="33%"><img src="./pic/tanh-cifar.jpg" alt="tanh, CIFAR-10"></td>
<td width="33%"><img src="./pic/sig-cifar.jpg" alt="sigmoid, CIFAR-10"></td>
</tr>
<tr>
<td align="center"><b>ReLU</b></td>
<td align="center"><b>tanh</b></td>
<td align="center"><b>sigmoid</b></td>
</tr>
</table>

---

## Наблюдения

- **ReLU быстрее всех учится и лучше всех обобщает.** На CIFAR-10 она обгоняет tanh на 2–4 п.п. по test accuracy, и train loss у неё ниже.
- **Sigmoid не учится первые 6 эпох.** Loss держится на ≈ 2.31, то есть на `ln(10)` (равновероятное угадывание), а accuracy на 0.10. Это затухающие градиенты в четырёх слоях с насыщающейся активацией. К 7–8-й эпохе сеть «прорывает» плато, но к концу обучения доходит лишь до ≈ 24%. Более длинный запуск или другая инициализация дали бы лучше.
- **На CIFAR-10 качество стагнирует, хотя loss падает.** Train loss уменьшается монотонно, а test и val accuracy колеблются в районе 0.56–0.60. Это начало переобучения и предел ёмкости маленькой сети. Следующие шаги: аугментация (flip, сдвиги), больше фильтров, затухание learning rate.
- **Разброс по сидам.** На MNIST он пренебрежимо мал, на CIFAR-10 доходит до 2–3 п.п. между сидами, поэтому сравнивать конфигурации по одному запуску нельзя.
- **Скорость.** Около 1000–1060 samples/s на CIFAR-10 с ReLU и ≈ 1500–1570 на MNIST. Sigmoid и tanh медленнее, вероятно из-за вычисления экспоненты.

## Планы

- [ ] 20 эпох и затухание learning rate
- [ ] Аугментация данных (flip, случайные сдвиги)
- [ ] Увеличение числа фильтров (6→32, 16→64)
- [ ] Метрики по классам и нормы градиентов по слоям в MLflow
