import numpy as np

# Активаційна функція порогового типу (функція Хевісайда)
def activation(v):
    return 1 if v >= 0 else 0

# Реалізація нейрона, що відтворює логічну операцію OR(x1, x2)
# Параметри: W1=1, W2=1, W0=-0.5
# Рівняння розділяючої прямої: x1 + x2 = 0.5
def neuron_OR(x1, x2):
    W1, W2, W0 = 1, 1, -0.5
    v = W1*x1 + W2*x2 + W0
    return activation(v)

# Реалізація нейрона, що відтворює логічну операцію AND(x1, x2)
# Параметри: W1=1, W2=1, W0=-1.5
# Рівняння розділяючої прямої: x1 + x2 = 1.5
def neuron_AND(x1, x2):
    W1, W2, W0 = 1, 1, -1.5
    v = W1*x1 + W2*x2 + W0
    return activation(v)

# Двошарова реалізація нейрона XOR на основі композиції OR та AND
# Тотожність: XOR = OR AND NOT(AND)
# Вихідний нейрон отримує y1=OR(x1,x2), y2=AND(x1,x2)
# Параметри вихідного нейрона: Wy1=1, Wy2=-1, W0=-0.5
# Рівняння розділяючої прямої у просторі (y1, y2): y1 - y2 = 0.5
def neuron_XOR(x1, x2):
    y1 = neuron_OR(x1, x2)   # сигнал з нейрона OR прихованого шару
    y2 = neuron_AND(x1, x2)  # сигнал з нейрона AND прихованого шару
    Wy1, Wy2, W0 = 1, -1, -0.5
    v = Wy1*y1 + Wy2*y2 + W0
    return activation(v)

# Перевірка коректності роботи нейронів на повній множині вхідних значень
print('Тестування нейронів OR, AND, XOR:')
print(f'{'x1':>4} {'x2':>4} | {'OR':>4} {'AND':>5} | {'XOR':>4}')
print('-' * 35)
inputs = [(0,0), (0,1), (1,0), (1,1)]
for x1, x2 in inputs:
    or_out  = neuron_OR(x1, x2)
    and_out = neuron_AND(x1, x2)
    xor_out = neuron_XOR(x1, x2)
    print(f'{x1:>4} {x2:>4} | {or_out:>4} {and_out:>5} | {xor_out:>4}')
