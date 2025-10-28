import os
import re
import matplotlib.pyplot as plt
import matplotlib.animation as animation

folders = [
    "Tr_phase_distribution",
    "Interface",
    "Eth_phase_distribution",
    "Triglycerides",
    "Diglycerides",
    "Monglycerides",
    "Ethanol",
    "Biodiesel",
    "Glycerol",
]

base_dir = r"results\timelogs"
time_pattern = re.compile(r"_time_(\d+\.\d+)\.png$")

all_times = set()
folder_files = {}

for folder in folders:
    folder_path = os.path.join(base_dir, folder)
    files = [f for f in os.listdir(folder_path) if f.endswith('.png')]
    times = []
    for f in files:
        m = time_pattern.search(f)
        if m:
            times.append(m.group(1))
            all_times.add(m.group(1))
    folder_files[folder] = {t: os.path.join(folder_path, f"{folder}_time_{t}.png") for t in times}

sorted_times = sorted(all_times, key=lambda x: float(x))

fig = plt.figure(figsize=(15, 10))
fig.suptitle("Состояние системы", fontsize=16)
axes = [fig.add_subplot(3, 3, i+1) for i in range(9)]

def update(frame):
    time_str = sorted_times[frame]
    for ax, folder in zip(axes, folders):
        ax.clear()
        img_path = folder_files[folder].get(time_str)
        #img_path = img_path.replace("Diglycerides_time", "Diglycerides _time") if "Diglycerides_time" in img_path else img_path
        if img_path and os.path.exists(img_path):
            img = plt.imread(img_path)
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, 'Нет изображения', ha='center', va='center')
        ax.set_title(folder)
        ax.axis('off')

ani = animation.FuncAnimation(fig, update, frames=len(sorted_times), interval=10, repeat=True)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
