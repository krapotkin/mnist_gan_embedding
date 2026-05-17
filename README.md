# MNIST GAN и Embedding Training

Этот пакет предоставляет инструменты для обучения Conditional GAN и Embedding сетей на данных MNIST.

## 📁 Структура проекта

```
mnist_gan_embedding/
├── __init__.py          # Инициализация пакета
├── models.py            # Архитектуры моделей (GAN, EmbeddingNet)
├── train_gan.py         # Обучение Conditional GAN
├── train_embedding.py   # Обучение Embedding сети (triplet loss)
├── train_gan_stage2.py  # Улучшение GAN с использованием embedding
├── train_wgan_gp.py     # Обучение WGAN-GP (Wasserstein GAN)
├── clearml_logger.py    # Логгер для ClearML
├── visualize.py         # Визуализация реальных embedding
├── visualize_gen.py     # Визуализация embedding сгенерированных изображений
├── validate_gan.py      # Валидация GAN через embedding метрики
└── utils.py             # Утилитарные функции
```

## 🚀 Установка

```bash
pip install -e .
```

## 📖 Описание модулей

### 1. `models.py` — Архитектуры моделей

**ConditionalGenerator** — Генератор GAN с условной генерацией:
- Принимает латентный вектор и метку класса
- Генерирует изображения MNIST (28x28)
- Использует линейные слои с активацией LeakyReLU

**ConditionalDiscriminator** — Дискриминатор GAN с условной классификацией:
- Принимает изображение и метку класса
- Определяет подлинность изображения и его класс
- Использует линейные слои с LeakyReLU

**EmbeddingNet** — Сеть для извлечения embedding:
- Принимает изображение MNIST
- Выдаёт вектор embedding (128 измерений по умолчанию)
- Использует свёрточные слои для извлечения признаков

### 2. `train_gan.py` — Обучение Conditional GAN

Обучает базовую Conditional GAN на MNIST:
- **Генератор**: создаёт изображения на основе латентного вектора и класса
- **Дискриминатор**: различает реальные и сгенерированные изображения
- **Логирование**: TensorBoard + ClearML
- **Сохранение**: чекпоинты после каждого эпоха

**Основные параметры:**
- `--latent-dim`: размерность латентного вектора (200)
- `--batch-size`: размер батча (128)
- `--epochs`: количество эпох (30)
- `--lr`: скорость обучения (0.0001)

### 3. `train_embedding.py` — Обучение Embedding сети

Обучает сеть для извлечения семантических embedding:
- **Triplet loss**: минимизирует расстояние между похожими, максимизирует между разными
- **Анкор-позитив-негатив**: строит триплеты из изображений одного и разных классов
- **Логирование**: TensorBoard + ClearML (Triplet Loss, косинусные расстояния)

**Основные параметры:**
- `--margin`: маржа для triplet loss (0.5)
- `--embedding-dim`: размерность embedding (128)
- `--gan-checkpoint`: чекпоинт генератора для валидации

### 4. `train_gan_stage2.py` — Улучшение GAN с embedding

Второй этап обучения GAN с использованием pretrained embedding:
- **Feature-aware loss**: L1/L2 loss в пространстве embedding
- **Perceptual loss**: использование промежуточных слоёв embedding сети
- **Conditional embedding guidance**: использование сигналов класса из embedding

**Подходы:**
1. **Feature-aware loss**: генератор обучается создавать изображения с правильными embedding
2. **Perceptual loss**: сравнение промежуточных представлений
3. **Conditional guidance**: embedding как дополнительное условие для генератора

### 5. `train_wgan_gp.py` — Обучение WGAN-GP

Реализация Wasserstein GAN с Gradient Penalty для более стабильного обучения:
- **Wasserstein distance**: заменяет стандартный лосс GAN для предотвращения коллапса мод.
- **Gradient Penalty**: обеспечивает Lipschitz-непрерывность критика, штрафуя норму градиента.
- **Critic**: вместо дискриминатора используется критик, который оценивает «реалистичность» изображения скаляром.

**Основные параметры:**
- `--n-critic`: количество обновлений критика на одно обновление генератора (по умолчанию 5).
- `--lambda-gp`: коэффициент штрафа градиента (по умолчанию 10).

### 6. `clearml_logger.py` — Логгер для ClearML

Класс `ClearMLLogger` для интеграции с ClearML:
- **log_hyperparams()**: логирование гиперпараметров
- **log_scalars()**: логирование метрик (loss, accuracy и т.д.)
- **log_image()**: логирование изображений
- **finish()**: завершение задачи

**ClearML сервер:**
- Web UI: http://192.168.45.90:8080
- API: http://192.168.45.90:8008
- File Server: http://192.168.45.90:8081

### 7. `visualize.py` — Визуализация реальных embedding

Визуализирует embedding реальных изображений MNIST:
- t-SNE / PCA для 2D проекции
- Цветовая кодировка по классам
- Сохранение в PNG

### 8. `visualize_gen.py` — Визуализация embedding сгенерированных изображений

Визуализирует embedding сгенерированных изображений:
- Сравнение с реальными embedding
- Проверка качества генерации в пространстве embedding

### 9. `validate_gan.py` — Валидация GAN через embedding

Класс `ValidateMnistGan` для оценки качества GAN с помощью embedding сети:

**Методы класса:**
- `__init__()` — инициализация и загрузка моделей
- `load_real_embeddings()` — загрузка embedding реальных изображений
- `generate_embeddings()` — генерация embedding сгенерированных изображений
- `compute_centroid_similarity()` — сходство с центроидом класса
- `compute_nearest_distance()` — расстояние до ближайшего реального embedding
- `compute_class_separation()` — метрики разделения классов
- `compute_embedding_coverage()` — покрытие пространства embedding
- `compute_overall_score()` — итоговая метрика качества
- `validate()` — полный pipeline валидации
- `save_metrics()` — сохранение метрик в JSON

**Метрики:**
1. **avg_centroid_similarity** — среднее косинусное сходство с центроидом класса (чем выше, тем лучше)
2. **avg_nearest_distance** — среднее расстояние до ближайшего реального embedding (чем ниже, тем лучше)
3. **class_separation_score** — разница межклассового и внутриклассового расстояния (чем выше, тем лучше)
4. **embedding_coverage** — насколько хорошо сгенерированные embedding покрывают реальное пространство (чем выше, тем лучше)
5. **overall_gan_embedding_score** — взвешенная комбинация всех метрик (чем выше, тем лучше)

**Использование как класс:**
```python
from mnist_gan_embedding.validate_gan import ValidateMnistGan

validator = ValidateMnistGan(
    gan_checkpoint="generator.pth",
    embedding_checkpoint="embedding_net.pth"
)

metrics = validator.validate(data_dir="./data")
print(metrics['overall_gan_embedding_score'])
```

## 🛠️ Использование

### Обучение Conditional GAN

```bash
python -m mnist_gan_embedding.train_gan --output-dir /path/to/output
```

**Параметры:**
- `--output-dir`: директория для артефактов (по умолчанию: `./workspace/tmp/mnist_gan_embedding`)
- `--data-dir`: директория с MNIST (по умолчанию: `./workspace/datasets/MNIST`)
- `--latent-dim`: размерность латентного вектора (по умолчанию: 200)
- `--batch-size`: размер батча (по умолчанию: 128)
- `--lr`: скорость обучения (по умолчанию: 0.0001)
- `--epochs`: количество эпох (по умолчанию: 30)
- `--clearml-project`: имя проекта ClearML (по умолчанию: `mnist-gan-embedding`)
- `--clearml-task`: имя задачи ClearML (по умолчанию: `None`)
- `--disable-clearml`: отключить логирование ClearML

**Пример:**
```bash
python -m mnist_gan_embedding.train_gan \
  --output-dir /home/nanobot/.nanobot/workspace/tmp/mnist_gan_embedding \
  --data-dir /home/nanobot/.nanobot/workspace/datasets \
  --epochs 30 \
  --batch-size 128
```

### Обучение Embedding сети

```bash
python -m mnist_gan_embedding.train_embedding --output-dir /path/to/output
```

**Параметры:**
- `--output-dir`: директория для артефактов
- `--data-dir`: директория с MNIST
- `--batch-size`: размер батча (по умолчанию: 128)
- `--lr`: скорость обучения (по умолчанию: 0.0001)
- `--epochs`: количество эпох (по умолчанию: 20)
- `--margin`: маржа для triplet loss (по умолчанию: 0.5)
- `--embedding-dim`: размерность embedding (по умолчанию: 128)
- `--gan-checkpoint`: путь к чекпоинту GAN для валидации
- `--clearml-project`, `--clearml-task`, `--disable-clearml`: параметры ClearML

**Пример:**
```bash
python -m mnist_gan_embedding.train_embedding \
  --output-dir /home/nanobot/.nanobot/workspace/tmp/mnist_gan_embedding \
  --data-dir /home/nanobot/.nanobot/workspace/datasets \
  --epochs 20 \
  --margin 0.5
```

### Обучение Stage 2 GAN (с улучшением через embedding)

```bash
python -m mnist_gan_embedding.train_gan_stage2 --output-dir /path/to/output
```

**Параметры:**
- `--output-dir`: директория для артефактов
- `--data-dir`: директория с MNIST
- `--gan-checkpoint`: путь к pretrained генератору GAN
- `--embedding-checkpoint`: путь к pretrained embedding сети
- `--latent-dim`: размерность латентного вектора (по умолчанию: 200)
- `--batch-size`: размер батча (по умолчанию: 128)
- `--lr`: скорость обучения (по умолчанию: 0.0001)
- `--epochs`: количество эпох (по умолчанию: 10)
- `--use-feature-loss`: включить feature-aware loss (по умолчанию: true)
- `--no-feature-loss`: отключить feature-aware loss
- `--use-perceptual-loss`: включить perceptual loss (по умолчанию: true)
- `--no-perceptual-loss`: отключить perceptual loss
- `--use-conditional-embedding`: включить conditional embedding guidance (по умолчанию: true)
- `--no-conditional-embedding`: отключить conditional embedding guidance
- `--lambda-feat`: вес feature loss (по умолчанию: 0.1)
- `--lambda-perceptual`: вес perceptual loss (по умолчанию: 0.1)
- `--clearml-project`, `--clearml-task`, `--disable-clearml`: параметры ClearML

**Пример:**
```bash
python -m mnist_gan_embedding.train_gan_stage2 \
  --output-dir /home/nanobot/.nanobot/workspace/tmp/mnist_gan_embedding \
  --data-dir /home/nanobot/.nanobot/workspace/datasets \
  --epochs 10 \
  --use-feature-loss \
  --use-perceptual-loss
```

### Обучение WGAN-GP

```bash
python -m mnist_gan_embedding.train_wgan_gp --output-dir /path/to/output
```

**Параметры:**
- `--output-dir`: директория для артефактов
- `--data-dir`: директория с MNIST
- `--latent-dim`: размерность латентного вектора (по умолчанию: 100)
- `--batch-size`: размер батча (по умолчанию: 128)
- `--lr`: скорость обучения (по умолчанию: 0.00005)
- `--epochs`: количество эпох (по умолчанию: 50)
- `--n-critic`: количество шагов критика за шаг генератора (по умолчанию: 5)
- `--lambda-gp`: вес gradient penalty (по умолчанию: 10)
- `--clearml-project`, `--clearml-task`, `--disable-clearml`: параметры ClearML

### Визуализация реальных embedding

```bash
python -m mnist_gan_embedding.visualize
```

### Визуализация embedding сгенерированных изображений

```bash
python -m mnist_gan_embedding.visualize_gen
```

### Валидация GAN через embedding

```bash
python -m mnist_gan_embedding.validate_gan \
  --gan-checkpoint /path/to/generator.pth \
  --embedding-checkpoint /path/to/embedding_net.pth
```

**Параметры:**
- `--gan-checkpoint`: путь к чекпоинту генератора GAN (обязательно)
- `--embedding-checkpoint`: путь к чекпоинту embedding сети (обязательно)
- `--data-dir`: директория с MNIST (по умолчанию: `./workspace/datasets/MNIST`)
- `--output-dir`: директория для результатов (по умолчанию: `./workspace/tmp/mnist_gan_embedding`)
- `--num-samples-per-class`: количество сгенерированных образцов на класс (по умолчанию: 10)
- `--num-real-samples`: количество реальных образцов для сравнения (по умолчанию: 100)

**Пример:**
```bash
python -m mnist_gan_embedding.validate_gan \
  --gan-checkpoint ./workspace/tmp/mnist_gan_embedding/logs/gan_cgan/generator_epoch_030.pth \
  --embedding-checkpoint ./workspace/tmp/mnist_gan_embedding/logs/embedding/embedding_net_epoch_020.pth \
  --num-samples-per-class 20
```

**Результат:**
- JSON файл с метриками: `{output_dir}/validation/gan_validation_metrics.json`
- Вывод в консоль с подробной статистикой

## 📊 Вывод

- **GAN**: `{output_dir}/logs/gan_cgan/` (чекпоинты генератора/дискриминатора, логи TensorBoard)
- **Сгенерированные изображения GAN**: `{output_dir}/generated/`
- **Embedding**: `{output_dir}/logs/embedding/` (чекпоинты, логи TensorBoard, визуализации)
- **Stage 2 GAN**: `{output_dir}/logs/gan_stage2/` (улучшенные чекпоинты генератора/дискриминатора)
- **Сгенерированные изображения Stage 2**: `{output_dir}/generated_stage2/`
- **WGAN-GP**: `{output_dir}/logs/wgan_gp/` (чекпоинты генератора/критика, логи TensorBoard)

## 🎯 Типичный рабочий процесс

1. **Обучить Conditional GAN** (30 эпох)
   ```bash
   python -m mnist_gan_embedding.train_gan --epochs 30
   ```

2. **Обучить Embedding сеть** (20 эпох)
   ```bash
   python -m mnist_gan_embedding.train_embedding --epochs 20
   ```

3. **Валидация GAN через embedding** (оценка качества)
   ```bash
   python -m mnist_gan_embedding.validate_gan \
     --gan-checkpoint ./workspace/tmp/mnist_gan_embedding/logs/gan_cgan/generator_epoch_030.pth \
     --embedding-checkpoint ./workspace/tmp/mnist_gan_embedding/logs/embedding/embedding_net_epoch_020.pth
   ```

4. **Улучшить GAN с embedding** (10 эпох)
   ```bash
   python -m mnist_gan_embedding.train_gan_stage2 --epochs 10
   ```

5. **Повторить валидацию** (сравнение до и после улучшения)
   ```bash
   python -m mnist_gan_embedding.validate_gan \
     --gan-checkpoint ./workspace/tmp/mnist_gan_embedding/logs/gan_stage2/generator_epoch_010.pth \
     --embedding-checkpoint ./workspace/tmp/mnist_gan_embedding/logs/embedding/embedding_net_epoch_020.pth
   ```

6. **Визуализировать результаты**
   ```bash
   python -m mnist_gan_embedding.visualize
   python -m mnist_gan_embedding.visualize_gen
   ```

## 🔧 GPU поддержка

Все скрипты автоматически используют GPU, если он доступен:
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Для ускорения обучения на GPU используйте большие batch sizes.

## 📝 Логирование

- **TensorBoard**: `tensorboard --logdir {output_dir}/logs/`
- **ClearML**: http://192.168.45.90:8080

Оба инструмента работают параллельно без конфликтов.

## 📄 Лицензия

MIT License
