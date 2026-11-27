# =====================================================
# EJEMPLO #07: CAPACIDAD PULMONAR Y ESTATURA (COMPACTO)
# =====================================================
print("+-+-+ 1. Importando librerías +-+-+")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
print("Emily Barraza NC = 0025")

def ejecutar_modelo(x_vals, y_vals, x_futuro, nom_x, nom_y, unidad_x, unidad_y, titulo):
    print(f"\n+-+-+ {titulo} +-+-+")
    datos = pd.DataFrame({nom_x: x_vals.flatten(), nom_y: y_vals})
    print(datos.head(3))

    X_train, X_test, y_train, y_test = train_test_split(datos[[nom_x]], datos[nom_y], test_size=0.2, random_state=7)
    modelo = LinearRegression().fit(X_train, y_train)
    pred = modelo.predict(X_test)

    print(f"MSE: {mean_squared_error(y_test, pred):.4f} | R2: {r2_score(y_test, pred):.3f}")
    print(f"Fórmula: {nom_y} = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * {nom_x}")

    y_futuro = modelo.predict(x_futuro)
    for x_f, y_f in zip(x_futuro.flatten()[:3], y_futuro[:3]):  # Muestra primeras 3 predicciones
        print(f"   {x_f:.2f} {unidad_x} -> {y_f:.2f} {unidad_y}")

    plt.figure(figsize=(10, 5))
    sns.set_theme(style="whitegrid")
    sns.scatterplot(x=X_train[nom_x], y=y_train, color='dodgerblue', s=80, label='Entrenamiento')
    sns.scatterplot(x=X_test[nom_x], y=y_test, color='crimson', s=100, marker='X', label='Prueba')
    plt.plot(x_vals, modelo.predict(x_vals), color='green', linewidth=2, label='Modelo')
    plt.plot(x_futuro, y_futuro, color='purple', linewidth=2, linestyle='--', marker='o', label='Predicción futura')
    plt.title(f"{titulo}\nEmily Barraza NC = 0025", fontsize=12, fontweight='bold')
    plt.xlabel(f"{nom_x} ({unidad_x})")
    plt.ylabel(f"{nom_y} ({unidad_y})")
    plt.legend()
    plt.tight_layout()
    plt.show()

# --- MODELO 1: Capacidad Pulmonar a partir de Estatura ---
np.random.seed(7)
est_1 = np.linspace(1.50, 1.79, 30).reshape(-1, 1)
cap_1 = 3.2 + 5.5 * (est_1.flatten() - 1.50) + np.random.normal(0, 0.20, 30)
ejecutar_modelo(est_1, cap_1, np.linspace(1.80, 1.89, 10).reshape(-1, 1),
                'Estatura', 'Capacidad_Pulmonar', 'm', 'L', 'Capacidad Pulmonar vs Estatura')

# --- MODELO 2: Estatura a partir de Capacidad Pulmonar ---
np.random.seed(7)
cap_2 = np.linspace(3.2, 4.9, 30).reshape(-1, 1)
est_2 = 1.50 + 0.18 * (cap_2.flatten() - 3.2) + np.random.normal(0, 0.03, 30)
ejecutar_modelo(cap_2, est_2, np.linspace(5.0, 5.9, 10).reshape(-1, 1),
                'Capacidad_Pulmonar', 'Estatura', 'L', 'm', 'Estatura vs Capacidad Pulmonar')

print("\nEmily Barraza NC = 0025")