# 🧪 Журнал экспериментов: MNIST GAN & Embedding

Этот документ содержит историю запусков, параметры и результаты экспериментов по обучению GAN и Embedding сетей.

## 🛠️ Общие настройки среды
- **Venv:** `.venv` (Python 3.12)
- **GPU:** Доступен (CUDA)
- **Логирование:** ClearML + TensorBoard

---

## 📈 Этап 1: Conditional GAN (Базовое обучение)

### Эксперимент #1: Базовый запуск
- **Дата:** 2026-05-17
- **Скрипт:** `train_gan.py`
- **Параметры:**
    - `epochs`: 30
    - `batch-size`: 128
    - `latent-dim`: 200 (default)
    - `lr`: 0.0001 (default)
    - `output-dir`: `workspace/tmp/mnist_gan_embedding`
- **Результаты:**
    - **Статус:** ✅ Завершено успешно
    - **Финальный Loss (Epoch 30):** D loss: 1.0430, G loss: 1.2503
    - **ClearML Task ID:** `db05940fa53e4944ad3bae02580daeec`
    - **Чекпоинты:** `generator_epoch_030.pth`, `discriminator_epoch_030.pth`

---

## 🧠 Этап 2: Embedding Network (Triplet Loss)

### Эксперимент #1: Базовое обучение
- **Дата:** 2026-05-17
- **Скрипт:** `train_embedding.py`
- **Параметры:**
    - `epochs`: 20
    - `margin`: 0.5
    - `embedding-dim`: 128
    - `output-dir`: `workspace/tmp/mnist_gan_embedding`
- **Результаты:**
    - **Статус:** ✅ Завершено успешно
    - **Финальный Loss:** 0.0052
    - **Чекпоинт:** `embedding_net.pth`
- **Заметки:** Лосс падал стабильно, сеть успешно научилась разделять классы.

---

### Валидация Baseline (через EmbeddingNet)
- **Дата:** 2026-05-17
- **Скрипт:** `validate_gan.py`
- **Параметры:**
    - `gan-checkpoint`: `generator_epoch_030.pth`
    - `embedding-checkpoint`: `embedding_net.pth`
    - `num-samples-per-class`: 50
    - `num-real-samples`: 500
- **Метрики:**
    - **Overall Score:** 0.8630 (Общий взвешенный показатель качества)
    - **Centroid Similarity:** 0.7401 (Сходство с центроидом класса $\uparrow$)
    - **Nearest Distance:** 0.0105 (Расстояние до ближайшего реального образца $\downarrow$)
    - **Class Separation:** 0.7206 (Разделенность классов $\uparrow$)
    - **Coverage:** 1.0000 (Покрытие всех классов $\uparrow$)
- **Заметки:** Модель обучилась стабильно. Базовая генерация показывает высокий уровень точности (Nearest Distance очень низкий), что говорит о хорошем качестве воспроизведения признаков MNIST.

---

## 🚀 Этап 3: WGAN-GP (Wasserstein GAN)

### Эксперимент #1: Базовое обучение WGAN-GP
- **Дата:** 2026-05-17
- **Скрипт:** `train_wgan_gp.py`
- **Параметры:**
    - `epochs`: 50
    - `batch-size`: 128
    - `latent-dim`: 100
    - `n-critic`: 5
    - `lambda-gp`: 10.0
    - `lr`: 0.0002
- **Результаты:**
    - **Статус:** ✅ Завершено успешно
- **Валидация (WGAN-GP):**
    - **Overall Score:** 0.8340 (Baseline CGAN: 0.8630, Stage 2: 0.7871)
    - **Centroid Similarity:** 0.6827 (Baseline CGAN: 0.7401)
    - **Nearest Distance:** 0.0107 (Baseline CGAN: 0.0105)
    - **Class Separation:** 0.6620 (Baseline CGAN: 0.7206)
    - **Coverage:** 1.0000
- **Заметки:** WGAN-GP показал стабильное обучение, но чуть уступил базовому Conditional GAN по метрикам embedding.

## 🏁 Сводная таблица результатов

| Методика | Overall Score | Centroid Similarity | Nearest Distance | Class Separation | Coverage |
|---|---|---|---|---|---|
| **CGAN (Baseline)** | **0.8630** | **0.7401** | **0.0105** | **0.7206** | 1.0000 |
| **WGAN-GP** | 0.8340 | 0.6827 | 0.0107 | 0.6620 | 1.0000 |
| **CGAN (Stage 2)** | 0.7871 | 0.5909 | 0.0107 | 0.5654 | 1.0000 |
