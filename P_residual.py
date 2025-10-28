import matplotlib.pyplot as plt

def read_log_file(filename):
    sweeps = []
    p_residuals = []
    with open(filename, 'r') as file:
        for line in file:
            if line.startswith('sweep:'):
                sweep_value = float(line.split(':')[1].strip().rstrip(','))
                sweeps.append(sweep_value)
            elif line.startswith('p residual:'):
                p_residual_value = float(line.split(':')[1].strip().rstrip(','))
                p_residuals.append(p_residual_value)
    return sweeps, p_residuals

filename = 'timecheck2.txt'
sweeps, p_residuals = read_log_file(filename)

plt.plot(sweeps, p_residuals)
plt.xlabel('Шаг по времени')
plt.ylabel('Мера остатка давления')
plt.title('Зависимость меры остатка давления от шага по времени')
plt.grid(True)
plt.show()
