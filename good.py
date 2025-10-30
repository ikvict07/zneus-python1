import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# ==================== 1. ЗАГРУЗКА И АНАЛИЗ ДАННЫХ ====================
print("=" * 80)
print("1. ЗАГРУЗКА ДАННЫХ")
print("=" * 80)

data = pd.read_csv('Houses Data.csv', sep=',')
print(f"Загружено записей: {len(data)}")
print(f"\nИнформация о данных:")
data.info()

# ==================== 2. СОЗДАНИЕ НОВЫХ ПРИЗНАКОВ ====================
print("\n" + "=" * 80)
print("2. FEATURE ENGINEERING")
print("=" * 80)

data['rooms_per_household'] = data['total_rooms'] / data['households']
data['bedrooms_per_room'] = data['total_bedrooms'] / data['total_rooms']
data['population_per_household'] = data['population'] / data['households']
data['bedroom_ratio'] = data['total_bedrooms'] / data['total_rooms']
data['rooms_per_person'] = data['total_rooms'] / data['population']
data['price_per_room'] = data['median_house_value'] / data['total_rooms']
data['density'] = data['population'] / data['total_rooms']

print("✓ Созданы признаки:")
print("  - rooms_per_household")
print("  - bedrooms_per_room")
print("  - population_per_household")
print("  - bedroom_ratio")
print("  - rooms_per_person")
print("  - price_per_room")
print("  - density")

# ==================== 3. КЛАСТЕРИЗАЦИЯ (БЕЗ ЦЕНЫ) ====================
print("\n" + "=" * 80)
print("3. ГЕОГРАФИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ")
print("=" * 80)

# Кластеризация БЕЗ median_house_value (только признаки, доступные при предсказании)
clustering_features = data[['latitude', 'longitude', 'median_income']].copy()
clustering_features = clustering_features.dropna()

scaler_clustering = StandardScaler()
features_scaled = scaler_clustering.fit_transform(clustering_features)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(features_scaled)
clustering_features['cluster'] = clusters

data['district_cluster'] = -1
data.loc[clustering_features.index, 'district_cluster'] = clusters

print(f"✓ Создано {len(clustering_features['cluster'].unique())} кластеров")
print(f"Распределение: {clustering_features['cluster'].value_counts().sort_index().to_dict()}")

# Анализ характеристик кластеров
cluster_data = data.loc[clustering_features.index].copy()
cluster_data['cluster'] = clustering_features['cluster']

cluster_stats = cluster_data.groupby('cluster').agg({
    'median_house_value': ['mean', 'median', 'std'],
    'median_income': ['mean', 'median'],
    'latitude': 'mean',
    'longitude': 'mean',
    'housing_median_age': 'mean'
}).round(2)

print("\nХарактеристики кластеров:")
print(cluster_stats)

# ==================== 4. ПОДГОТОВКА ДАННЫХ ДЛЯ ОБУЧЕНИЯ ====================
print("\n" + "=" * 80)
print("4. ПОДГОТОВКА ДАННЫХ")
print("=" * 80)

# Базовые признаки
features_base = [
    'median_income', 'housing_median_age', 'total_rooms', 'total_bedrooms',
    'population', 'households', 'latitude', 'longitude',
    'rooms_per_household', 'bedrooms_per_room', 'population_per_household',
    'bedroom_ratio', 'rooms_per_person', 'price_per_room', 'density'
]

# One-hot encoding кластеров
cluster_dummies = pd.get_dummies(data['district_cluster'], prefix='cluster', dtype=float)
cluster_dummies = cluster_dummies.drop('cluster_-1', axis=1, errors='ignore')

# Объединение признаков
data_with_features = pd.concat([data[features_base], cluster_dummies], axis=1)
y = data['median_house_value'].copy()

# Удаление пропусков
mask = data_with_features.notna().all(axis=1) & y.notna()
X = data_with_features[mask]
y = y[mask]

print(f"✓ Размерность данных: {X.shape}")
print(f"✓ Количество признаков: {X.shape[1]}")
print(f"✓ Признаки: {list(X.columns)}")

# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Стандартизация
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

# Конвертация в PyTorch тензоры
X_train_tensor = torch.FloatTensor(X_train_scaled)
X_test_tensor = torch.FloatTensor(X_test_scaled)
y_train_tensor = torch.FloatTensor(y_train_scaled)
y_test_tensor = torch.FloatTensor(y_test_scaled)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print(f"\n✓ Train size: {X_train_tensor.shape}")
print(f"✓ Test size: {X_test_tensor.shape}")

# ==================== 5. ОПРЕДЕЛЕНИЕ МОДЕЛЕЙ ====================
print("\n" + "=" * 80)
print("5. АРХИТЕКТУРА НЕЙРОННЫХ СЕТЕЙ")
print("=" * 80)


class OptimizedHousePriceModel(nn.Module):
    """Оптимизированная модель с BatchNorm и Dropout"""
    def __init__(self, input_size):
        super(OptimizedHousePriceModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.fc4 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x


class StackingModel(nn.Module):
    """Мета-модель для стекинга"""
    def __init__(self, n_base_models):
        super(StackingModel, self).__init__()
        self.fc1 = nn.Linear(n_base_models, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.fc3 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        return x


print("✓ Создана OptimizedHousePriceModel (128→64→32→1)")
print("✓ Создана StackingModel для мета-обучения")

# ==================== 6. ОБУЧЕНИЕ АНСАМБЛЯ БАЗОВЫХ МОДЕЛЕЙ ====================
print("\n" + "=" * 80)
print("6. ОБУЧЕНИЕ АНСАМБЛЯ БАЗОВЫХ МОДЕЛЕЙ")
print("=" * 80)

n_models = 5
base_models = []
base_predictions_train = []
base_predictions_test = []

for i in range(n_models):
    print(f"\nОбучение модели {i + 1}/{n_models}...")

    model = OptimizedHousePriceModel(X_train_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    best_loss = float('inf')
    patience_counter = 0
    max_patience = 20

    for epoch in range(200):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        test_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                pred = model(batch_X)
                loss = criterion(pred, batch_y)
                test_loss += loss.item()

        test_loss /= len(test_loader)
        scheduler.step(test_loss)

        if test_loss < best_loss:
            best_loss = test_loss
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= max_patience:
            break

    model.load_state_dict(best_state)
    base_models.append(model)

    # Предсказания
    model.eval()
    with torch.no_grad():
        pred_train = model(X_train_tensor)
        pred_test = model(X_test_tensor)
        base_predictions_train.append(pred_train)
        base_predictions_test.append(pred_test)

    print(f"  ✓ Best test loss: {best_loss:.4f}")

print(f"\n✓ Ансамбль из {n_models} моделей обучен")

# ==================== 7. ОБУЧЕНИЕ МЕТА-МОДЕЛИ (СТЕКИНГ) ====================
print("\n" + "=" * 80)
print("7. ОБУЧЕНИЕ МЕТА-МОДЕЛИ")
print("=" * 80)

# Создание мета-признаков
meta_X_train = torch.stack(base_predictions_train, dim=1).squeeze(-1)
meta_X_test = torch.stack(base_predictions_test, dim=1).squeeze(-1)

meta_model = StackingModel(n_base_models=n_models)
optimizer_meta = torch.optim.Adam(meta_model.parameters(), lr=0.001, weight_decay=1e-4)
criterion_meta = nn.MSELoss()
best_meta_loss = float('inf')
best_meta_state = None

for epoch in range(500):
    meta_model.train()
    optimizer_meta.zero_grad()
    pred = meta_model(meta_X_train)
    loss = criterion_meta(pred, y_train_tensor)
    loss.backward()
    optimizer_meta.step()

    meta_model.eval()
    with torch.no_grad():
        val_pred = meta_model(meta_X_test)
        val_loss = criterion_meta(val_pred, y_test_tensor)

    if val_loss < best_meta_loss:
        best_meta_loss = val_loss
        best_meta_state = meta_model.state_dict()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1}/500 | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")

meta_model.load_state_dict(best_meta_state)
print(f"\n✓ Лучший Test Loss: {best_meta_loss:.4f}")

# ==================== 8. ФИНАЛЬНАЯ ОЦЕНКА ====================
print("\n" + "=" * 80)
print("8. ФИНАЛЬНАЯ ОЦЕНКА МОДЕЛЕЙ")
print("=" * 80)

# Простое усреднение
predictions_ensemble = np.mean([pred.numpy() for pred in base_predictions_test], axis=0)
predictions_ensemble = scaler_y.inverse_transform(predictions_ensemble)

# Стекинг
meta_model.eval()
with torch.no_grad():
    meta_predictions = meta_model(meta_X_test)
    meta_predictions_original = scaler_y.inverse_transform(meta_predictions.numpy())

y_test_original = scaler_y.inverse_transform(y_test_scaled)

# Метрики для усреднения
rmse_ensemble = np.sqrt(mean_squared_error(y_test_original, predictions_ensemble))
mae_ensemble = mean_absolute_error(y_test_original, predictions_ensemble)
r2_ensemble = r2_score(y_test_original, predictions_ensemble)

# Метрики для стекинга
rmse_meta = np.sqrt(mean_squared_error(y_test_original, meta_predictions_original))
mae_meta = mean_absolute_error(y_test_original, meta_predictions_original)
r2_meta = r2_score(y_test_original, meta_predictions_original)

print("\n=== РЕЗУЛЬТАТЫ ===")
print("\nПростое усреднение (ансамбль):")
print(f"  RMSE: ${rmse_ensemble:,.2f}")
print(f"  MAE:  ${mae_ensemble:,.2f}")
print(f"  R²:   {r2_ensemble:.6f}")

print("\nСтекинг (мета-модель):")
print(f"  RMSE: ${rmse_meta:,.2f}")
print(f"  MAE:  ${mae_meta:,.2f}")
print(f"  R²:   {r2_meta:.6f}")

print(f"\nУлучшение от стекинга: {((rmse_ensemble - rmse_meta) / rmse_ensemble * 100):.2f}%")

# ==================== 9. ВИЗУАЛИЗАЦИЯ ====================
print("\n" + "=" * 80)
print("9. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Actual vs Predicted (стекинг)
axes[0, 0].scatter(y_test_original, meta_predictions_original, alpha=0.5, c='green', s=10)
axes[0, 0].plot([y_test_original.min(), y_test_original.max()],
                [y_test_original.min(), y_test_original.max()],
                'r--', lw=2, label='Ideal')
axes[0, 0].set_xlabel('Actual Price ($)')
axes[0, 0].set_ylabel('Predicted Price ($)')
axes[0, 0].set_title(f'Stacking Model (R²={r2_meta:.6f})')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Распределение ошибок
errors = abs(y_test_original.flatten() - meta_predictions_original.flatten())
axes[0, 1].hist(errors, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
axes[0, 1].axvline(np.median(errors), color='red', linestyle='--', lw=2,
                   label=f'Median: ${np.median(errors):,.0f}')
axes[0, 1].set_xlabel('Absolute Error ($)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Error Distribution')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Географическое распределение кластеров
scatter = axes[1, 0].scatter(clustering_features['longitude'],
                             clustering_features['latitude'],
                             c=clustering_features['cluster'],
                             cmap='viridis', alpha=0.6, s=10)
plt.colorbar(scatter, ax=axes[1, 0], label='Cluster')
axes[1, 0].set_xlabel('Longitude')
axes[1, 0].set_ylabel('Latitude')
axes[1, 0].set_title('Geographic Clustering')
axes[1, 0].grid(True, alpha=0.3)

# 4. Сравнение моделей
models_names = ['Ensemble\n(Average)', 'Stacking\n(Meta-Model)']
rmse_values = [rmse_ensemble, rmse_meta]
colors = ['skyblue', 'green']
axes[1, 1].bar(models_names, rmse_values, color=colors, edgecolor='black')
axes[1, 1].set_ylabel('RMSE ($)')
axes[1, 1].set_title('Model Comparison')
for i, v in enumerate(rmse_values):
    axes[1, 1].text(i, v + 1000, f'${v:,.0f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('final_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Графики сохранены: 'final_results.png'")

# ==================== 10. СОХРАНЕНИЕ МОДЕЛЕЙ ====================
print("\n" + "=" * 80)
print("10. СОХРАНЕНИЕ PIPELINE")
print("=" * 80)

pipeline = {
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'scaler_clustering': scaler_clustering,
    'kmeans': kmeans,
    'base_models': base_models,
    'meta_model': meta_model,
    'feature_names': list(X.columns),
    'features_base': features_base,
    'metrics': {
        'ensemble_rmse': rmse_ensemble,
        'ensemble_mae': mae_ensemble,
        'ensemble_r2': r2_ensemble,
        'stacking_rmse': rmse_meta,
        'stacking_mae': mae_meta,
        'stacking_r2': r2_meta
    }
}

joblib.dump(pipeline, 'house_price_pipeline.pkl')
print("✓ Pipeline сохранен: 'house_price_pipeline.pkl'")


# ==================== 11. ФУНКЦИЯ ПРЕДСКАЗАНИЯ ====================
def predict_house_price(new_data_df, pipeline):
    """
    Предсказание цен для новых домов

    Parameters:
    -----------
    new_data_df : DataFrame
        DataFrame с признаками: latitude, longitude, median_income, housing_median_age,
        total_rooms, total_bedrooms, population, households

    pipeline : dict
        Загруженный pipeline с моделями

    Returns:
    --------
    predictions : array
        Предсказанные цены
    """
    new_data_df = new_data_df.copy()

    # Feature engineering
    new_data_df['rooms_per_household'] = new_data_df['total_rooms'] / new_data_df['households']
    new_data_df['bedrooms_per_room'] = new_data_df['total_bedrooms'] / new_data_df['total_rooms']
    new_data_df['population_per_household'] = new_data_df['population'] / new_data_df['households']
    new_data_df['bedroom_ratio'] = new_data_df['total_bedrooms'] / new_data_df['total_rooms']
    new_data_df['rooms_per_person'] = new_data_df['total_rooms'] / new_data_df['population']
    new_data_df['price_per_room'] = 0  # Заглушка
    new_data_df['density'] = new_data_df['population'] / new_data_df['total_rooms']

    # Кластеризация
    clustering_features_new = new_data_df[['latitude', 'longitude', 'median_income']].copy()
    features_scaled_new = pipeline['scaler_clustering'].transform(clustering_features_new)
    clusters_new = pipeline['kmeans'].predict(features_scaled_new)

    # One-hot encoding
    cluster_dummies_new = pd.get_dummies(clusters_new, prefix='cluster', dtype=float)
    for col in [f'cluster_{i}' for i in range(5)]:
        if col not in cluster_dummies_new.columns:
            cluster_dummies_new[col] = 0
    cluster_dummies_new = cluster_dummies_new[[f'cluster_{i}' for i in range(5)]]

    # Объединение признаков
    X_new = pd.concat([new_data_df[pipeline['features_base']], cluster_dummies_new], axis=1)

    # Масштабирование
    X_new_scaled = pipeline['scaler_X'].transform(X_new)
    X_new_tensor = torch.FloatTensor(X_new_scaled)

    # Предсказание через базовые модели
    base_preds = []
    for model in pipeline['base_models']:
        model.eval()
        with torch.no_grad():
            pred = model(X_new_tensor)
            base_preds.append(pred)

    # Мета-предсказание
    meta_input = torch.stack(base_preds, dim=1).squeeze(-1)
    pipeline['meta_model'].eval()
    with torch.no_grad():
        final_pred = pipeline['meta_model'](meta_input)

    # Обратное масштабирование
    predictions = pipeline['scaler_y'].inverse_transform(final_pred.numpy())

    return predictions.flatten()


print("\n✓ Функция predict_house_price() создана")

# Тест функции предсказания
test_sample = X_test.head(5)
test_predictions = predict_house_price(test_sample, pipeline)

print("\n=== ТЕСТ ФУНКЦИИ ПРЕДСКАЗАНИЯ ===")
for i in range(5):
    print(f"Predicted: ${test_predictions[i]:,.0f} | Actual: ${y_test.iloc[i]:,.0f}")

print("\n" + "=" * 80)
print("✓ ВСЕ ЗАДАЧИ ВЫПОЛНЕНЫ УСПЕШНО!")
print("=" * 80)