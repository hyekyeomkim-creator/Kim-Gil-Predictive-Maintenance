import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title='Predicción de fallas industriales', layout='wide')
variables = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
labels = ['Temperatura del aire (K)', 'Temperatura del proceso (K)', 'Velocidad de rotación (rpm)', 'Torque (Nm)', 'Desgaste de herramienta (min)']

@st.cache_data
def cargar_datos():
    return pd.read_csv(Path(__file__).parent / 'ai4i2020.csv')

@st.cache_resource
def entrenar(df):
    X = pd.get_dummies(df[['Type'] + variables].copy(), columns=['Type'], dtype=int)
    y = df['Machine failure']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_test

df = cargar_datos()
model, X_train, X_test, y_test = entrenar(df)
y_pred = model.predict(X_test)
st.sidebar.title('Navegación')
opcion = st.sidebar.radio('Ir a:', ['1. Contexto', '2. Análisis Exploratorio (EDA)', '3. Evaluación del Modelo', '4. Simulador en Vivo'])
st.sidebar.caption('Ingeniería en Mecatrónica | UDEM')

if opcion == '1. Contexto':
    st.title('Predicción de fallas en maquinaria industrial')
    st.write('Hyekyeom Kim e Israel Gil')
    st.subheader('Problema y objetivo')
    st.write('Las fallas inesperadas pueden interrumpir la producción. El objetivo es clasificar condiciones de operación asociadas con fallas mediante Random Forest.')
    st.subheader('Dataset: AI4I 2020 Predictive Maintenance')
    st.write('Datos sintéticos obtenidos de Kaggle que representan condiciones industriales. Se eligieron por incluir variables de operación y una etiqueta de falla, adecuadas para clasificación supervisada.')
    a,b,c = st.columns(3)
    a.metric('Registros', len(df)); b.metric('Fallas', int(df['Machine failure'].sum())); c.metric('Valores faltantes', int(df.isna().sum().sum()))
    st.write('Se excluyen los identificadores y las etiquetas de tipos de falla para evitar fuga de información. El tipo de producto se codifica mediante one-hot encoding.')
    st.dataframe(df.head(20))
    st.caption('Fuente: Kaggle, AI4I 2020 Predictive Maintenance, Stephan Matzka.')
elif opcion == '2. Análisis Exploratorio (EDA)':
    st.title('Análisis exploratorio de datos')
    fig, ax = plt.subplots(figsize=(7,4))
    sns.countplot(data=df, x='Machine failure', ax=ax, color='steelblue')
    ax.set(xticks=[0,1], xticklabels=['Sin falla','Con falla'], xlabel='Estado', ylabel='Cantidad')
    st.pyplot(fig); plt.close(fig)
    st.write('Existe un desbalance de clases: solo el 3.39% de los registros presenta fallas.')
    variable = st.selectbox('Variable de operación', variables)
    a,b = st.columns(2)
    fig, ax = plt.subplots(); sns.histplot(df[variable], bins=30, ax=ax); a.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(); sns.boxplot(data=df, x='Machine failure', y=variable, ax=ax); ax.set(xticks=[0,1], xticklabels=['Sin falla','Con falla']); b.pyplot(fig); plt.close(fig)
    st.write('En los registros con falla se observa mayor torque y desgaste, y menor mediana de velocidad de rotación.')
    fig, ax = plt.subplots(figsize=(9,6)); sns.heatmap(df[variables+['Machine failure']].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
elif opcion == '3. Evaluación del Modelo':
    st.title('Evaluación del modelo Random Forest')
    st.write('Se utilizan 100 árboles, pesos de clase balanceados y una división estratificada de 80% para entrenamiento y 20% para prueba. Random Forest permite modelar relaciones no lineales.')
    cols = st.columns(4)
    for col, nombre, funcion in zip(cols, ['Accuracy','Precision','Recall','F1-score'], [accuracy_score,precision_score,recall_score,f1_score]):
        col.metric(nombre, f'{funcion(y_test,y_pred):.2%}')
    cm = confusion_matrix(y_test,y_pred,labels=[0,1])
    fig, ax = plt.subplots(figsize=(6,4)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Sin falla','Con falla'], yticklabels=['Sin falla','Con falla'], ax=ax); ax.set(xlabel='Predicción',ylabel='Valor real'); st.pyplot(fig); plt.close(fig)
    st.write(f'El modelo detectó {cm[1,1]} fallas y omitió {cm[1,0]}. Una exactitud alta no garantiza una buena detección de fallas.')
    importancia = pd.Series(model.feature_importances_, index=X_train.columns).sort_values()
    fig, ax = plt.subplots(figsize=(9,5)); importancia.plot.barh(ax=ax,color='steelblue'); ax.set(xlabel='Importancia relativa'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.write('La importancia de las variables no implica causalidad.')
else:
    st.title('Simulador en vivo')
    st.write('Modifique las condiciones de operación para obtener una clasificación del modelo.')
    defaults = [302.0,310.0,1350,60.0,220]
    valores = {}
    cols = st.columns(2)
    for i,(v,label,default) in enumerate(zip(variables,labels,defaults)):
        tipo = type(default)
        valores[v] = cols[i%2].slider(label, tipo(df[v].min()), tipo(df[v].max()), default, step=1 if tipo is int else 0.1)
    tipo = st.selectbox('Tipo de producto', ['L','M','H'])
    for t in ['H','L','M']:
        valores['Type_'+t] = int(tipo==t)
    nuevo = pd.DataFrame([valores])[X_train.columns]
    pred = model.predict(nuevo)[0]
    prob = model.predict_proba(nuevo)[0][1]
    if pred == 1: st.warning('Resultado: Posible falla')
    else: st.success('Resultado: Funcionamiento normal')
    st.metric('Probabilidad estimada de falla', f'{prob:.2%}')
    st.progress(float(prob))
    st.caption('Estimación no calibrada del modelo, entrenado con datos sintéticos. No sustituye una inspección industrial.')
