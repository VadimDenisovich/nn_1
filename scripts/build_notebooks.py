from pathlib import Path
import textwrap
import nbformat as nbf
ROOT = Path(__file__).resolve().parent.parent
COMMON = '''
from pathlib import Path
import os, random, sys, platform
os.environ['MPLCONFIGDIR'] = str(Path.cwd() / '.cache' / 'matplotlib')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from IPython.display import display, Markdown
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)
DEVICE = torch.device('cpu')  # воспроизводимый запуск, ускоритель не требуется
DATA = Path('data'); DATA.mkdir(exist_ok=True)
ARTIFACTS = Path('artifacts'); ARTIFACTS.mkdir(exist_ok=True)
plt.rcParams.update({'figure.figsize': (9, 4), 'axes.grid': True, 'grid.alpha': .25})
print(f'Python {platform.python_version()} | NumPy {np.__version__} | pandas {pd.__version__} | PyTorch {torch.__version__}')
print('Устройство:', DEVICE, '| seed:', SEED)
'''
def md(s): return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s): return nbf.v4.new_code_cell(textwrap.dedent(s).strip())
def save(name,cells):
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13.7'}})
    nbf.write(nb,ROOT/name)

save('lab_01_activation_functions.ipynb',[
md(r'''# Лабораторная работа №1. Искусственный нейрон и функции активации
**Цель:** реализовать шесть функций активации, их производные и нейрон; исследовать графики.

Нейрон вычисляет $z=\sum_i w_i x_i+b$, затем $y=f(z)$. Нелинейная активация позволяет сети описывать нелинейные зависимости.

| Функция | Формула | Производная |
|---|---|---|
| Тождественная | $x$ | $1$ |
| Ступенька | $\mathbf{1}[x\geq 0]$ | $0$ при $x\ne0$; в нуле не существует |
| Сигмоида | $\sigma(x)=1/(1+e^{-x})$ | $\sigma(x)(1-\sigma(x))$ |
| tanh | $\tanh(x)$ | $1-\tanh^2(x)$ |
| arctan | $\arctan(x)$ | $1/(1+x^2)$ |
| Softsign | $x/(1+|x|)$ | $1/(1+|x|)^2$ |

Источник: «Лабораторные НС (1 семестр).pdf», работа №1. Все вычисления ниже выполняются локально.'''),code(COMMON),
code('''def sigmoid(x):
    x = np.asarray(x, dtype=float)
    # logaddexp избегает переполнения exp при больших отрицательных x.
    return np.exp(-np.logaddexp(0, -x))

def step_derivative(x):
    x = np.asarray(x, dtype=float)
    return np.where(x == 0, np.nan, 0.0)

activations = {
    'Тождественная': (lambda x: np.asarray(x, dtype=float), lambda x: np.ones_like(x, dtype=float)),
    'Ступенька': (lambda x: (np.asarray(x) >= 0).astype(float), step_derivative),
    'Сигмоида': (sigmoid, lambda x: sigmoid(x) * (1 - sigmoid(x))),
    'tanh': (np.tanh, lambda x: 1 - np.tanh(x)**2),
    'arctan': (np.arctan, lambda x: 1 / (1 + np.asarray(x)**2)),
    'Softsign': (lambda x: np.asarray(x)/(1+np.abs(x)), lambda x: 1/(1+np.abs(x))**2),
}

def neuron(x, w, b, activation):
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    if x.shape != w.shape or x.ndim != 1:
        raise ValueError('Вход и веса должны быть одномерными массивами одинаковой длины.')
    z = float(x @ w + b)
    return z, float(activation(z))

rows = []
for inputs in ([1, 0], [0, 1], [1, 1], [0, 0]):
    for name, (f, _) in activations.items():
        z, y = neuron(inputs, [.6, -.4], .3, f)
        rows.append({'Вход': str(inputs), 'Функция': name, 'z': z, 'Выход': y})
display(pd.DataFrame(rows).round(5))
assert np.isclose(neuron([1, 0], [.6, -.4], .3, activations['Ступенька'][0])[0], .9)
assert neuron([1, 0], [.6, -.4], .3, activations['Ступенька'][0])[1] == 1
'''),code('''x = np.linspace(-5, 5, 1001)
fig, axes = plt.subplots(3, 2, figsize=(12, 11))
for ax, (name, (f, df)) in zip(axes.flat, activations.items()):
    ax.plot(x, f(x), label='f(x)', linewidth=2)
    ax.plot(x, df(x), '--', label="f′(x)")
    if name == 'Ступенька':
        ax.plot(0, 0, 'o', markerfacecolor='white', markeredgecolor='tab:orange')
        ax.annotate('f′(0) не существует', (0, 0), xytext=(.6, .4))
    ax.set(title=name, xlabel='x', ylabel='Значение')
    ax.legend()
fig.tight_layout()
plt.show()
'''),code('''# Проверяем аналитические производные центральной конечной разностью.
points = np.array([-2., -.5, .5, 2.])
checks = []
for name, (f, df) in activations.items():
    h = 1e-5
    numeric = (f(points+h)-f(points-h))/(2*h)
    error = np.max(np.abs(numeric-df(points)))
    checks.append({'Функция': name, 'Максимальная ошибка производной': error})
    assert error < 1e-6
assert np.isnan(step_derivative(0))
assert np.all(np.isfinite(sigmoid(np.array([-1000, 0, 1000]))))
display(pd.DataFrame(checks))
print('Проверки нейрона, производных и численной устойчивости пройдены.')
'''),md('''## Выводы
Реализованы все шесть активаций и нейрон. Для примера из задания получено z = 0,9 и пороговый выход 1. Численная проверка подтверждает аналитические производные в проверенных точках.

Сигмоида, tanh, arctan и softsign насыщаются: при больших по модулю аргументах их производные стремятся к нулю. У тождественной функции производная постоянна. Ступенька подходит для порогового решения, но её обычная производная равна нулю вне точки разрыва и отсутствует в нуле, что препятствует стандартному градиентному обучению.''')])

save('lab_02_perceptron.ipynb',[
md(r'''# Лабораторная работа №2. Однослойный перцептрон
**Цель:** обучить AND и OR классическим методом и правилом Хебба, сравнить количество эпох, остановку по MAE и проверить XOR.

Перцептрон: $\hat y=\mathbf{1}[w^Tx+b\ge0]$. Классическое обновление: $w\leftarrow w+\eta(y-\hat y)x$, $b\leftarrow b+\eta(y-\hat y)$.

Для обучаемого с учителем правила Хебба применим биполярное кодирование $x_b=2x-1$, $t_b=2y-1$. За один проход накапливаем $w\leftarrow w+x_bt_b$, $b\leftarrow b+t_b$. Это правило корреляции, а не минимизация ошибки. Источник: методичка, работа №2.'''),code(COMMON),code('''X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
targets = {'AND': np.array([0, 0, 0, 1]), 'OR': np.array([0, 1, 1, 1]), 'XOR': np.array([0, 1, 1, 0])}
display(pd.DataFrame({'x1': X[:, 0], 'x2': X[:, 1], **targets}))

def predict(X, w, b):
    return (X @ w + b >= 0).astype(int)

def train_perceptron(X, y, epochs, lr=.1, target_mae=None):
    w, b, history = np.zeros(X.shape[1]), 0., []
    for epoch in range(epochs):
        for xi, yi in zip(X, y):
            error = yi - int(xi @ w + b >= 0)
            w += lr * error * xi
            b += lr * error
        mae = np.mean(np.abs(y-predict(X, w, b)))
        history.append(mae)
        if target_mae is not None and mae <= target_mae:
            break
    return w, b, np.array(history)

def train_hebb(X, y):
    xb, tb = 2*X-1, 2*y-1
    wb, bb = xb.T @ tb, float(tb.sum())
    # wb·(2x-1)+bb = (2wb)·x + (bb-sum(wb))
    return 2*wb, bb-wb.sum()
'''),code('''experiments, prediction_rows, models, histories = [], [], {}, {}
for task in ('AND', 'OR'):
    y = targets[task]
    for epochs in [1, 5, 10, 50]:
        w, b, history = train_perceptron(X, y, epochs)
        experiments.append({'Задача': task, 'Метод': 'Классический', 'Эпохи': len(history), 'MAE': history[-1], 'w1': w[0], 'w2': w[1], 'b': b})
        histories[(task, str(epochs))] = history
    w, b, history = train_perceptron(X, y, 1000, target_mae=.01)
    experiments.append({'Задача': task, 'Метод': 'До MAE ≤ 0.01', 'Эпохи': len(history), 'MAE': history[-1], 'w1': w[0], 'w2': w[1], 'b': b})
    models[(task, 'Классический')] = (w, b)
    wh, bh = train_hebb(X, y)
    models[(task, 'Хебб')] = (wh, bh)
    experiments.append({'Задача': task, 'Метод': 'Хебб', 'Эпохи': 1, 'MAE': np.abs(y-predict(X, wh, bh)).mean(), 'w1': wh[0], 'w2': wh[1], 'b': bh})
    for method in ['Классический', 'Хебб']:
        w, b = models[(task, method)]
        yp = predict(X, w, b)
        assert np.array_equal(yp, y)
        for xi, truth, pred in zip(X, y, yp):
            prediction_rows.append({'Задача': task, 'Метод': method, 'x1': xi[0], 'x2': xi[1], 'Цель': truth, 'Прогноз': pred})
results = pd.DataFrame(experiments)
display(results.round(4))
display(pd.DataFrame(prediction_rows))
'''),code('''fig, axes = plt.subplots(2, 2, figsize=(11, 9))
gx, gy = np.meshgrid(np.linspace(-.4, 1.4, 200), np.linspace(-.4, 1.4, 200))
for ax, ((task, method), (w, b)) in zip(axes.flat, models.items()):
    score = w[0]*gx + w[1]*gy + b
    ax.contourf(gx, gy, score >= 0, levels=[-.5, .5, 1.5], cmap='coolwarm', alpha=.2)
    ax.contour(gx, gy, score, levels=[0], colors='black')
    ax.scatter(X[:,0], X[:,1], c=targets[task], cmap='coolwarm', s=110, edgecolors='k')
    ax.set(title=f'{task}: {method}', xlabel='x1', ylabel='x2', aspect='equal')
plt.tight_layout(); plt.show()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, task in zip(axes, ['AND', 'OR']):
    for n in [1, 5, 10, 50]:
        h = histories[(task, str(n))]
        ax.plot(np.arange(1, len(h)+1), h, label=f'{n} эпох')
    ax.set(title=task, xlabel='Эпоха', ylabel='MAE'); ax.legend()
plt.tight_layout(); plt.show()
'''),code('''w, b, xor_history = train_perceptron(X, targets['XOR'], 1000, target_mae=.01)
xor_pred = predict(X, w, b)
display(pd.DataFrame({'x1': X[:,0], 'x2': X[:,1], 'XOR': targets['XOR'], 'Прогноз': xor_pred}))
print(f'XOR: эпох={len(xor_history)}, итоговый MAE={xor_history[-1]:.2f}; порог достигнут: {xor_history[-1] <= .01}')
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(np.arange(1, len(xor_history)+1), xor_history)
axes[0].set(xlabel='Эпоха', ylabel='MAE', title='Обучение XOR')
axes[1].scatter(X[:,0], X[:,1], c=targets['XOR'], cmap='coolwarm', s=120, edgecolors='k')
score = w[0]*gx+w[1]*gy+b
if score.min() < 0 < score.max(): axes[1].contour(gx, gy, score, levels=[0], colors='black')
axes[1].set(xlabel='x1', ylabel='x2', title='XOR: итоговая прямая')
plt.tight_layout(); plt.show()
stop_rows = results[results['Метод'] == 'До MAE ≤ 0.01']
display(Markdown('## Выводы\\n' + '; '.join(f"{r['Задача']}: нулевая ошибка достигнута за {r['Эпохи']} эпох" for _, r in stop_rows.iterrows()) + '. Оба метода правильно воспроизвели AND и OR. Увеличение числа эпох после сходимости не меняет качество. Для XOR остановка произошла по лимиту эпох, а не по требуемой ошибке.'))
'''),md(r'''**Почему XOR не решается одним перцептроном.** Для нулей в точках (0,0) и (1,1) нужны $b<0$ и $w_1+w_2+b<0$. Для единиц (1,0) и (0,1) нужны $w_1+b\ge0$ и $w_2+b\ge0$. Сложив последние неравенства, получаем $w_1+w_2+b\ge-b>0$: противоречие. Причина в архитектуре, а не в недостаточном числе эпох.''')])

save('lab_03_mlp.ipynb',[
md(r'''# Лабораторная работа №3. MLP для нелинейной классификации
**Задание:** сгенерировать двумерные данные, построить сеть 2 → 4 (ReLU) → 1 (sigmoid), выполнить разделение 80/20 и обучение 1000 эпох, оценить accuracy.

Скрытый слой $h=\max(0,W_1x+b_1)$ формирует нелинейное представление; выход $p=\sigma(W_2h+b_2)$ интерпретируется как вероятность класса 1. Обучение минимизирует бинарную кросс-энтропию. Источник: методичка, работа №3.'''),code(COMMON),code('''from sklearn.datasets import make_moons
X, y = make_moons(n_samples=1000, noise=.15, random_state=SEED)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
scaler = StandardScaler().fit(X_train)
xt = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
yt = torch.tensor(y_train[:,None], dtype=torch.float32)
x_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
print('Обучение:', len(X_train), '| Тест:', len(X_test))
plt.scatter(X_train[:,0], X_train[:,1], c=y_train, cmap='coolwarm', s=15, label='Обучение')
plt.scatter(X_test[:,0], X_test[:,1], c=y_test, cmap='coolwarm', s=30, marker='x', label='Тест')
plt.xlabel('x1'); plt.ylabel('x2'); plt.title('make_moons'); plt.legend(); plt.show()
'''),code('''model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid()).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=.03)
criterion = nn.BCELoss()
losses = []
for epoch in range(1000):
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(xt), yt)
    loss.backward(); optimizer.step()
    losses.append(loss.item())
    if (epoch+1) % 200 == 0:
        print(f'Эпоха {epoch+1:4d}/1000 | BCE = {loss.item():.5f}')
assert len(losses) == 1000
print(model)
plt.plot(np.arange(1,1001), losses)
plt.xlabel('Эпоха'); plt.ylabel('BCE'); plt.title('Потери на обучении'); plt.show()
'''),code('''model.eval()
with torch.no_grad():
    probabilities = model(x_test).numpy().ravel()
accuracy = accuracy_score(y_test, probabilities >= .5)
display(pd.DataFrame({'Метрика': ['Accuracy'], 'Тест': [accuracy]}))
display(pd.DataFrame({'Цель': y_test[:12], 'P(класс 1)': probabilities[:12], 'Прогноз': (probabilities[:12]>=.5).astype(int)}))
gx, gy = np.meshgrid(np.linspace(X[:,0].min()-.3, X[:,0].max()+.3, 220), np.linspace(X[:,1].min()-.3, X[:,1].max()+.3, 180))
with torch.no_grad():
    gp = model(torch.tensor(scaler.transform(np.c_[gx.ravel(),gy.ravel()]), dtype=torch.float32)).numpy().reshape(gx.shape)
plt.contourf(gx, gy, gp, levels=np.linspace(0,1,11), cmap='coolwarm', alpha=.6)
plt.colorbar(label='P(класс 1)'); plt.contour(gx,gy,gp,levels=[.5],colors='black')
plt.scatter(X_test[:,0],X_test[:,1],c=y_test,cmap='coolwarm',edgecolors='k',s=24)
plt.xlabel('x1'); plt.ylabel('x2'); plt.title('Граница MLP и тестовые данные'); plt.show()
torch.save({'state_dict': model.state_dict(), 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}, ARTIFACTS/'lab03_mlp.pt')
display(Markdown(f'## Выводы\\nПосле 1000 эпох BCE снизилась с {losses[0]:.4f} до {losses[-1]:.4f}; тестовая accuracy = **{accuracy:.3f}**. Скрытый слой формирует нелинейную границу. Масштабирование обучено только на тренировочных примерах; тест не использовался для обновления весов.'))
''')])

save('lab_04_optimizers_dropout.ipynb',[
md('''# Лабораторная работа №4. Оптимизаторы и Dropout
**Цель:** сравнить SGD, Adam и RMSProp без Dropout и с несколькими его значениями.

SGD, Adam и RMSProp — оптимизаторы, а не отдельные классификаторы. Классификатор во всех экспериментах один: MLP 20 → 32 → 16 → 1. Dropout во время обучения случайно зануляет активации с вероятностью p и масштабирует оставшиеся; в режиме `eval()` он выключен.

Используем 2000 объектов `make_classification`, фиксированное стратифицированное разбиение 60/20/20, 200 эпох и seed 11, 22, 33. Для всех вариантов одного seed начальные веса и порядок мини-батчей одинаковы. Learning rate задан заранее: SGD 0,05 (momentum 0,9), Adam 0,003, RMSProp 0,001. Это сравнение конкретных настроек, а не доказательство универсального превосходства оптимизатора. Источник: методичка, работа №4.'''),code(COMMON),code('''from sklearn.datasets import make_classification
from copy import deepcopy
X, y = make_classification(n_samples=2000, n_features=20, n_informative=12, n_redundant=4, class_sep=1., flip_y=.03, random_state=SEED)
X_dev, X_test, y_dev, y_test = train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_dev,y_dev,test_size=.25,stratify=y_dev,random_state=SEED)
scaler = StandardScaler().fit(X_train)
xt, xv, xe = [torch.tensor(scaler.transform(a),dtype=torch.float32) for a in (X_train,X_val,X_test)]
yt, yv = [torch.tensor(a[:,None],dtype=torch.float32) for a in (y_train,y_val)]
print('Train / validation / test:',len(xt),len(xv),len(xe))

def make_model(p):
    return nn.Sequential(nn.Linear(20,32), nn.ReLU(), nn.Dropout(p), nn.Linear(32,16), nn.ReLU(), nn.Dropout(p), nn.Linear(16,1))

def make_optimizer(name, params):
    if name == 'SGD': return torch.optim.SGD(params,lr=.05,momentum=.9)
    if name == 'Adam': return torch.optim.Adam(params,lr=.003)
    return torch.optim.RMSprop(params,lr=.001)
'''),code('''records, histories = [], {}
criterion = nn.BCEWithLogitsLoss()
for seed in [11,22,33]:
    torch.manual_seed(seed)
    initial = deepcopy(make_model(0).state_dict())
    for p in [0., .2, .5]:
        for name in ['SGD','Adam','RMSProp']:
            model = make_model(p); model.load_state_dict(initial)
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            optimizer = make_optimizer(name, model.parameters())
            history, best_loss, best_epoch, best_weights = [], float('inf'), 0, None
            for epoch in range(200):
                model.train()
                order = torch.randperm(len(xt), generator=generator)
                total = 0.
                for indices in order.split(128):
                    optimizer.zero_grad()
                    loss = criterion(model(xt[indices]),yt[indices])
                    loss.backward(); optimizer.step()
                    total += loss.item()*len(indices)
                model.eval()
                with torch.no_grad(): val_loss = criterion(model(xv), yv).item()
                history.append([total/len(xt),val_loss])
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch+1
                    best_weights = deepcopy(model.state_dict())
            model.load_state_dict(best_weights); model.eval()
            with torch.no_grad(): pred = (torch.sigmoid(model(xe)).numpy().ravel() >= .5)
            records.append({'seed': seed, 'Оптимизатор': name, 'Dropout': p, 'Лучшая эпоха': best_epoch, 'Validation BCE': best_loss, 'Accuracy': accuracy_score(y_test,pred), 'F1': f1_score(y_test,pred)})
            histories[(seed,p,name)] = np.array(history)
    print(f'Завершён seed={seed}: 9 экспериментов')
results = pd.DataFrame(records)
assert len(results) == 27
results.to_csv(ARTIFACTS/'lab04_experiments.csv',index=False)
display(results.round(4))
summary = results.groupby(['Оптимизатор','Dropout'])[['Accuracy','F1','Validation BCE']].agg(['mean','std'])
display(summary.round(4))
'''),code('''fig, axes = plt.subplots(2,3,figsize=(15,8),sharex=True)
for col, p in enumerate([0.,.2,.5]):
    for name in ['SGD','Adam','RMSProp']:
        h = np.stack([histories[(seed,p,name)] for seed in [11,22,33]])
        for row in [0,1]:
            mean, std = h[:,:,row].mean(0), h[:,:,row].std(0,ddof=1)
            axes[row,col].plot(np.arange(1,201),mean,label=name)
            axes[row,col].fill_between(np.arange(1,201),mean-std,mean+std,alpha=.12)
            axes[row,col].set(title=f'Dropout={p}: '+('train' if row==0 else 'validation'),xlabel='Эпоха',ylabel='BCE')
            axes[row,col].legend()
plt.tight_layout(); plt.show()
means = results.groupby(['Оптимизатор','Dropout'])[['Accuracy','F1','Validation BCE']].mean()
best = means['Validation BCE'].idxmin()
lines = ['## Выводы', f'По средней validation BCE лучший вариант: **{best[0]}, Dropout={best[1]}**. Его средняя тестовая accuracy: {means.loc[best,"Accuracy"]:.3f}; F1: {means.loc[best,"F1"]:.3f}.']
for name in ['SGD','Adam','RMSProp']:
    base = means.loc[(name,0.),'Accuracy']
    lines.append(f'{name}: accuracy без Dropout {base:.3f}; изменение при p=0,2: {means.loc[(name,.2),"Accuracy"]-base:+.3f}, при p=0,5: {means.loc[(name,.5),"Accuracy"]-base:+.3f}.')
lines.append('Регуляризация не обязана повышать качество: сильный Dropout может приводить к недообучению. Разброс в таблице отражает три инициализации на одном разбиении; он не является доверительным интервалом по всем возможным данным. Чекпоинты выбирались по валидации, тест использован только для итогового сравнения.')
display(Markdown('\\n\\n'.join(lines)))
''')])
DOWNLOAD = '''
import urllib.request, hashlib

def download_cached(url, destination):
    destination = Path(destination)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + '.part')
        try:
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as out:
                while chunk := response.read(1024*1024):
                    out.write(chunk)
            temporary.replace(destination)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f'Не удалось скачать {url}. Проверьте интернет; можно вручную сохранить файл в {destination.resolve()}') from exc
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    print(destination, '| bytes:', destination.stat().st_size, '| SHA256:', digest)
    return destination
'''
save('lab_05_cnn.ipynb',[
md('''# Лабораторная работа №5. CNN: человек или лошадь
**Задание:** загрузить изображения, выполнить аугментацию, обучить CNN и получить ROC-AUC > 0,6.

Используется **Horses or Humans**, указанный в [методичке через Kaggle](https://www.kaggle.com/datasets/sanikamal/horses-or-humans-dataset). Архивы того же учебного набора загружаются из открытого хранилища курса TensorFlow; учётная запись Kaggle не требуется. Это синтетические изображения, поэтому результат не характеризует точность на произвольных реальных фотографиях.

Из исходного train выделяем 20% на внутреннюю валидацию. Отдельный архив `validation-horse-or-human.zip` используем как **финальный тест**, не для выбора модели. Изображения приводим к 64×64, диапазону [0,1]; положительный класс — человек (1), лошадь — 0. Аугментация: горизонтальное отражение, небольшой поворот и изменение яркости только в train.

Сеть: три блока Conv-ReLU-MaxPool (16/32/64 канала), затем Linear 4096→64→1 с Dropout 0,3. BCEWithLogitsLoss получает логиты; для ROC-AUC применяем sigmoid. Чекпоинт выбираем по ROC-AUC внутренней валидации. Источник: методичка, работа №5.'''),code(COMMON),code(DOWNLOAD),code('''import zipfile
from PIL import Image, ImageOps, ImageEnhance
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve, ConfusionMatrixDisplay, confusion_matrix
from copy import deepcopy

base_url = 'https://storage.googleapis.com/tensorflow-1-public/course2/week3/'
for filename, split in [('horse-or-human.zip','train'), ('validation-horse-or-human.zip','test')]:
    archive = download_cached(base_url+filename, DATA/filename)
    folder = DATA/'horses_or_humans'/split
    if not (folder/'.complete').exists():
        folder.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (folder/member.filename).resolve()
                if not target.is_relative_to(folder.resolve()):
                    raise ValueError('Небезопасный путь в архиве')
            z.extractall(folder)
        (folder/'.complete').touch()

def collect(folder):
    rows=[]
    for label, name in enumerate(['horses','humans']):
        for path in sorted((folder/name).glob('*.png')):
            rows.append((path,label))
    if not rows: raise ValueError(f'В {folder} не найдены изображения')
    return rows

original_train = collect(DATA/'horses_or_humans'/'train')
test_rows = collect(DATA/'horses_or_humans'/'test')
train_rows, val_rows = train_test_split(original_train,test_size=.2,stratify=[r[1] for r in original_train],random_state=SEED)
assert not set(p for p,_ in train_rows) & set(p for p,_ in val_rows)
# Проверяем отсутствие идентичных файлов между частями.
content_hashes = [{hashlib.sha256(p.read_bytes()).hexdigest() for p,_ in rows} for rows in [train_rows,val_rows,test_rows]]
assert not (content_hashes[0]&content_hashes[1] or content_hashes[0]&content_hashes[2] or content_hashes[1]&content_hashes[2])
display(pd.DataFrame([{'Часть': name, 'Всего': len(rows), 'Лошади': sum(y==0 for _,y in rows), 'Люди': sum(y==1 for _,y in rows)} for name,rows in [('train',train_rows),('validation',val_rows),('test',test_rows)]]))
'''),code('''class Images(Dataset):
    def __init__(self, rows, augment=False):
        self.labels = [y for _,y in rows]
        self.images = []
        for path, _ in rows:
            with Image.open(path) as image:
                self.images.append(image.convert('RGB').resize((64,64),Image.Resampling.BILINEAR))
        self.augment = augment
    def __len__(self): return len(self.labels)
    def __getitem__(self, index):
        image = self.images[index].copy()
        if self.augment:
            if random.random() < .5: image = ImageOps.mirror(image)
            image = image.rotate(random.uniform(-12,12),resample=Image.Resampling.BILINEAR,fillcolor=(128,128,128))
            image = ImageEnhance.Brightness(image).enhance(random.uniform(.85,1.15))
        array = np.asarray(image,dtype=np.float32).copy()/255.
        return torch.from_numpy(array).permute(2,0,1), torch.tensor([self.labels[index]],dtype=torch.float32)

train_ds, val_ds = Images(train_rows,True), Images(val_rows)
train_loader = DataLoader(train_ds,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(SEED),num_workers=0)
val_loader = DataLoader(val_ds,batch_size=64,shuffle=False,num_workers=0)
fig, axes = plt.subplots(2,4,figsize=(12,6))
for i, ax in enumerate(axes.flat):
    image, label = train_ds[i]
    ax.imshow(image.permute(1,2,0)); ax.set_title('Человек' if label.item() else 'Лошадь'); ax.axis('off')
fig.suptitle('Примеры train после аугментации'); plt.tight_layout(); plt.show()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(64*8*8,64),nn.ReLU(),nn.Dropout(.3),nn.Linear(64,1))
    def forward(self,x): return self.network(x)

def evaluate(model,loader):
    model.eval(); total=0.; labels=[]; probabilities=[]
    with torch.no_grad():
        for xb,yb in loader:
            logits=model(xb)
            total += nn.functional.binary_cross_entropy_with_logits(logits,yb,reduction='sum').item()
            labels.extend(yb.numpy().ravel()); probabilities.extend(torch.sigmoid(logits).numpy().ravel())
    return total/len(labels), np.array(labels), np.array(probabilities)
'''),code('''torch.manual_seed(SEED); random.seed(SEED)
model = CNN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(),lr=.001)
criterion = nn.BCEWithLogitsLoss()
history, best_auc, best_epoch, best_weights = [], -1., 0, None
for epoch in range(30):
    model.train(); total=0.
    for xb,yb in train_loader:
        optimizer.zero_grad()
        loss=criterion(model(xb),yb)
        loss.backward(); optimizer.step()
        total += loss.item()*len(xb)
    val_loss, labels, probabilities = evaluate(model,val_loader)
    val_auc = roc_auc_score(labels,probabilities)
    history.append({'Эпоха':epoch+1,'Train BCE':total/len(train_ds),'Validation BCE':val_loss,'Validation ROC-AUC':val_auc})
    if val_auc > best_auc:
        best_auc, best_epoch, best_weights = val_auc, epoch+1, deepcopy(model.state_dict())
    if (epoch+1)%5 == 0: print(f'Эпоха {epoch+1:2d}/30 | train BCE {total/len(train_ds):.4f} | val BCE {val_loss:.4f} | val AUC {val_auc:.4f}')
model.load_state_dict(best_weights)
torch.save({'state_dict':model.state_dict(),'image_size':64,'classes':['horses','humans'],'best_epoch':best_epoch},ARTIFACTS/'lab05_cnn.pt')
training = pd.DataFrame(history)
training.to_csv(ARTIFACTS/'lab05_history.csv',index=False)
print(f'По внутренней валидации выбрана эпоха {best_epoch}, ROC-AUC={best_auc:.4f}')
fig,axes=plt.subplots(1,2,figsize=(12,4))
training.plot(x='Эпоха',y=['Train BCE','Validation BCE'],ax=axes[0]); axes[0].set_ylabel('BCE')
training.plot(x='Эпоха',y='Validation ROC-AUC',ax=axes[1]); axes[1].set_ylabel('ROC-AUC')
plt.tight_layout(); plt.show()
'''),code('''# Финальный тест: веса и настройки уже зафиксированы.
test_loader = DataLoader(Images(test_rows),batch_size=64,shuffle=False,num_workers=0)
test_loss, test_labels, test_prob = evaluate(model,test_loader)
test_auc = roc_auc_score(test_labels,test_prob)
test_pred = (test_prob >= .5).astype(int)
metrics = pd.DataFrame({'ROC-AUC':[test_auc],'Accuracy':[accuracy_score(test_labels,test_pred)],'F1':[f1_score(test_labels,test_pred)],'BCE':[test_loss]})
display(metrics.round(4))
metrics.to_csv(ARTIFACTS/'lab05_metrics.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(11,4))
fpr,tpr,_=roc_curve(test_labels,test_prob)
axes[0].plot(fpr,tpr,label=f'CNN AUC={test_auc:.3f}'); axes[0].plot([0,1],[0,1],'--',color='gray')
axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC на тесте'); axes[0].legend()
ConfusionMatrixDisplay(confusion_matrix(test_labels,test_pred),display_labels=['Лошадь','Человек']).plot(ax=axes[1],colorbar=False)
axes[1].set_title('Тест: порог 0,5'); plt.tight_layout(); plt.show()
assert test_auc > .6, f'Требуемая ROC-AUC не достигнута: {test_auc:.4f}'
display(Markdown(f'## Выводы\\nНа независимом тесте ROC-AUC = **{test_auc:.4f} > 0,6**: требование задания выполнено. Accuracy при пороге 0,5 составляет {accuracy_score(test_labels,test_pred):.3f}. Чекпоинт выбран на эпохе {best_epoch} по внутренней валидации. Аугментация применялась только к обучающим изображениям. ROC-AUC оценивает ранжирование вероятностей, поэтому высокая AUC не гарантирует идеальную классификацию при фиксированном пороге. Данные синтетические, и для переноса на реальные фото нужна отдельная проверка.'))
''')])

save('lab_06_time_series.ipynb',[
md(r'''# Лабораторная работа №6. Прогнозирование временного ряда с LSTM
**Цель:** найти датасет с временными метками и построить рекуррентную модель прогноза.

Данные: [ETTh1 на Hugging Face](https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets/blob/main/ETTh1.csv), [исходный проект ETT](https://github.com/zhouhaoyi/ETDataset). Цель `OT` — температура масла трансформатора; ещё шесть признаков описывают нагрузку. Под «рекурсивной» моделью в задании понимаем рекуррентную LSTM.

Прогнозируем `OT` на следующий час по 48 предыдущим часам семи признаков. LSTM имеет 32 скрытых компоненты; линейный слой преобразует последнее скрытое состояние в прогноз. Разбиение хронологическое 70/15/15%. Средние и стандартные отклонения вычисляются только на train. Чекпоинт выбирается по validation MSE.

Оценка **скользящая, на один шаг вперёд**: для каждого следующего часа уже известны реальные предыдущие наблюдения. Это не рекурсивный многошаговый прогноз. Базовый метод persistence возвращает последнее наблюдение OT. Источник задания: методичка, работа №6.'''),code(COMMON),code(DOWNLOAD),code('''from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import TensorDataset, DataLoader
from copy import deepcopy
url = 'https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets/resolve/main/ETTh1.csv'
path = download_cached(url,DATA/'ETTh1.csv')
df = pd.read_csv(path,parse_dates=['date']).sort_values('date').reset_index(drop=True)
assert df['date'].notna().all() and df['date'].is_unique
assert df['date'].diff().dropna().eq(pd.Timedelta(hours=1)).all(), 'Нарушен часовой шаг'
features = ['HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']
assert np.isfinite(df[features].to_numpy()).all()
display(df.head())
print('Размер:',df.shape,'| период:',df.date.min(),'—',df.date.max())
n = len(df); n_train=int(.7*n); n_val=int(.85*n)
scaler=StandardScaler().fit(df.loc[:n_train-1,features])
values=scaler.transform(df[features]).astype(np.float32)
window=48; target_col=features.index('OT')
# Индекс i — время ЦЕЛИ; вход содержит только i-48,...,i-1.
target_indices=np.arange(window,n)
inputs=np.stack([values[i-window:i] for i in target_indices])
labels=values[target_indices,target_col,None]
masks=[target_indices<n_train,(target_indices>=n_train)&(target_indices<n_val),target_indices>=n_val]
splits=[]
for mask in masks:
    splits.append(TensorDataset(torch.from_numpy(inputs[mask]),torch.from_numpy(labels[mask])))
train_ds,val_ds,test_ds=splits
assert target_indices[masks[0]].max() < target_indices[masks[1]].min()
assert target_indices[masks[1]].max() < target_indices[masks[2]].min()
display(pd.DataFrame([{'Часть':name,'Окон':int(mask.sum()),'Первая цель':df.date.iloc[target_indices[mask][0]],'Последняя цель':df.date.iloc[target_indices[mask][-1]]} for name,mask in zip(['train','validation','test'],masks)]))
fig,ax=plt.subplots(figsize=(12,4))
ax.plot(df.date,df.OT,linewidth=.6)
ax.axvline(df.date.iloc[n_train],color='orange',label='Начало validation')
ax.axvline(df.date.iloc[n_val],color='red',label='Начало test')
ax.set(xlabel='Время',ylabel='OT',title='ETTh1: температура масла'); ax.legend(); plt.tight_layout(); plt.show()
'''),md('''**Границы окон.** Первые валидационные и тестовые окна могут использовать историю из предыдущей части. Это корректно: история предшествует времени прогноза и доступна на тот момент. Ни одна обучающая цель не попадает в validation/test; нормализация не использует будущие значения.'''),code('''train_loader=DataLoader(train_ds,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED))
val_loader=DataLoader(val_ds,batch_size=256,shuffle=False)
test_loader=DataLoader(test_ds,batch_size=256,shuffle=False)

class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(len(features),32,batch_first=True)
        self.head=nn.Linear(32,1)
    def forward(self,x):
        sequence,_=self.lstm(x)
        return self.head(sequence[:,-1,:])

def predict_loader(model,loader):
    model.eval(); out=[]
    with torch.no_grad():
        for xb,_ in loader: out.append(model(xb).numpy())
    return np.concatenate(out).ravel()

torch.manual_seed(SEED)
model=Forecaster().to(DEVICE)
optimizer=torch.optim.Adam(model.parameters(),lr=.001)
criterion=nn.MSELoss()
history=[]; best_loss=float('inf'); best_weights=None; best_epoch=0
for epoch in range(30):
    model.train(); total=0.
    for xb,yb in train_loader:
        optimizer.zero_grad(); loss=criterion(model(xb),yb)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
        total+=loss.item()*len(xb)
    val_pred=predict_loader(model,val_loader)
    val_loss=mean_squared_error(labels[masks[1]].ravel(),val_pred)
    history.append([total/len(train_ds),val_loss])
    if val_loss < best_loss:
        best_loss,best_epoch,best_weights=val_loss,epoch+1,deepcopy(model.state_dict())
    if (epoch+1)%5==0: print(f'Эпоха {epoch+1}/30 | train MSE={history[-1][0]:.5f} | validation MSE={val_loss:.5f}')
model.load_state_dict(best_weights)
torch.save({'state_dict':model.state_dict(),'features':features,'window':window,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'best_epoch':best_epoch},ARTIFACTS/'lab06_lstm.pt')
print('Лучшая эпоха по validation MSE:',best_epoch)
plt.plot(np.arange(1,len(history)+1),np.array(history),label=['Train','Validation'])
plt.xlabel('Эпоха'); plt.ylabel('MSE в нормализованной шкале'); plt.legend(); plt.title('Обучение LSTM'); plt.show()
'''),code('''test_indices=target_indices[masks[2]]
pred_scaled=predict_loader(model,test_loader)
pred=pred_scaled*scaler.scale_[target_col]+scaler.mean_[target_col]
truth=df.OT.to_numpy()[test_indices]
baseline=df.OT.to_numpy()[test_indices-1]
metrics=pd.DataFrame([{'Модель':name,'MAE':mean_absolute_error(truth,p),'RMSE':np.sqrt(mean_squared_error(truth,p))} for name,p in [('LSTM',pred),('Последнее значение',baseline)]]).set_index('Модель')
display(metrics.round(4))
metrics.to_csv(ARTIFACTS/'lab06_metrics.csv')
forecast=pd.DataFrame({'date':df.date.iloc[test_indices].to_numpy(),'Факт':truth,'LSTM':pred,'Последнее значение':baseline})
forecast.to_csv(ARTIFACTS/'lab06_predictions.csv',index=False)
fig,axes=plt.subplots(2,1,figsize=(13,8))
forecast.plot(x='date',y=['Факт','LSTM'],ax=axes[0],linewidth=.8)
forecast.iloc[:168].plot(x='date',y=['Факт','LSTM','Последнее значение'],ax=axes[1],linewidth=1.)
axes[0].set_title('Весь тестовый период'); axes[1].set_title('Первые 7 суток теста')
for ax in axes: ax.set_xlabel('Время'); ax.set_ylabel('OT')
plt.tight_layout(); plt.show()
relative=100*(1-metrics.loc['LSTM','MAE']/metrics.loc['Последнее значение','MAE'])
comparison = f'на {relative:.1f}% ниже' if relative>=0 else f'на {-relative:.1f}% выше'
display(Markdown(f"## Выводы\\nLSTM: MAE = **{metrics.loc['LSTM','MAE']:.4f}**, RMSE = **{metrics.loc['LSTM','RMSE']:.4f}**. MAE нейросети {comparison}, чем у прогноза последним значением. Результат относится к часовому горизонту и выбранному хронологическому разбиению. Высокая инерционность ряда делает persistence сильным базовым методом; нейросеть не обязана его превосходить. Нормализация обучена на train, эпоха {best_epoch} выбрана по validation, тест использован только для финальной оценки."))
''')])
print('Созданы шесть ноутбуков.')
